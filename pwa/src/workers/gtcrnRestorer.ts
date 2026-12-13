import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession } from "./ortSession.ts";
import { downsampleTo16kMono } from "./vadGate.ts";

export const GTCRN_SAMPLE_RATE = 16000;
export const GTCRN_N_FFT = 512;
export const GTCRN_HOP = 256;
export const GTCRN_BINS = (GTCRN_N_FFT >> 1) + 1; // 257

export interface GtcrnRestoreOptions {
  /** Blend factor [0..1] controlling how strongly GTCRN suppresses residual music bleed (default 0.78). */
  wet?: number;
  /** Minimum gain floor inside suppressed residual bins (default 0.04 = -28 dB). */
  floorGain?: number;
}

const CONV_SHAPE = [2, 1, 16, 16, 33] as const;
const TRA_SHAPE = [2, 3, 1, 1, 16] as const;
const INTER_SHAPE = [2, 1, 33, 16] as const;

let cachedSqrtHann512: Float32Array | null = null;
function getSqrtHann512(): Float32Array {
  if (!cachedSqrtHann512) {
    cachedSqrtHann512 = new Float32Array(GTCRN_N_FFT);
    const step = (Math.PI * 2) / GTCRN_N_FFT;
    for (let i = 0; i < GTCRN_N_FFT; i++) {
      cachedSqrtHann512[i] = Math.sqrt(Math.max(0, 0.5 - 0.5 * Math.cos(step * i)));
    }
  }
  return cachedSqrtHann512;
}

const fullBandWinCache = new Map<number, { win: Float32Array; winSq: Float32Array }>();
function getFullBandHann(n: number): { win: Float32Array; winSq: Float32Array } {
  let entry = fullBandWinCache.get(n);
  if (!entry) {
    const win = new Float32Array(n);
    const winSq = new Float32Array(n);
    const step = (Math.PI * 2) / n;
    for (let i = 0; i < n; i++) {
      const w = 0.5 - 0.5 * Math.cos(step * i);
      win[i] = w;
      winSq[i] = w * w;
    }
    entry = { win, winSq };
    fullBandWinCache.set(n, entry);
  }
  return entry;
}

/**
 * Compute per-frame 0..8 kHz (257 bins @ 16 kHz) residual suppression gains via GTCRN ONNX.
 */
export async function computeGtcrnGainMasks(
  mono16k: Float32Array,
  session: OrtSession,
  opts: GtcrnRestoreOptions = {}
): Promise<{ masks: Float32Array; numFrames: number }> {
  // Center-pad by half-frame (256 samples @ 16 kHz) so frame t matches time t * GTCRN_HOP / 16000
  const pad16k = GTCRN_N_FFT >> 1;
  const numFrames = 1 + Math.floor(mono16k.length / GTCRN_HOP);
  const masks = new Float32Array(numFrames * GTCRN_BINS);
  const wet = Math.max(0, Math.min(1, opts.wet ?? 0.48));
  const floorGain = Math.max(0.005, Math.min(0.5, opts.floorGain ?? 0.04));

  const fft512 = getFastRealFft(GTCRN_N_FFT);
  const win512 = getSqrtHann512();
  const timeFrame = new Float32Array(GTCRN_N_FFT);
  const frameRe = new Float32Array(GTCRN_BINS);
  const frameIm = new Float32Array(GTCRN_BINS);
  const mixBuf = new Float32Array(GTCRN_BINS * 2);

  const convCache = new Float32Array(2 * 1 * 16 * 16 * 33);
  const traCache = new Float32Array(2 * 3 * 1 * 1 * 16);
  const interCache = new Float32Array(2 * 1 * 33 * 16);

  const mixName = session.inputs?.[0]?.name ?? "mix";
  const convName = session.inputs?.[1]?.name ?? "conv_cache";
  const traName = session.inputs?.[2]?.name ?? "tra_cache";
  const interName = session.inputs?.[3]?.name ?? "inter_cache";
  const enhOutName = session.outputs?.[0]?.name ?? "enh";
  const convOutName = session.outputs?.[1]?.name ?? "conv_cache_out";
  const traOutName = session.outputs?.[2]?.name ?? "tra_cache_out";
  const interOutName = session.outputs?.[3]?.name ?? "inter_cache_out";

  for (let t = 0; t < numFrames; t++) {
    const off = t * GTCRN_HOP - pad16k;
    for (let i = 0; i < GTCRN_N_FFT; i++) {
      const idx = off + i;
      const s = idx >= 0 && idx < mono16k.length ? mono16k[idx] : 0;
      timeFrame[i] = s * win512[i];
    }
    fft512.forward(timeFrame, frameRe, frameIm);
    for (let k = 0; k < GTCRN_BINS; k++) {
      mixBuf[k * 2] = frameRe[k];
      mixBuf[k * 2 + 1] = frameIm[k];
    }

    await session.runWithConsumer(
      {
        [mixName]: { data: mixBuf, dims: [1, GTCRN_BINS, 1, 2], type: "float32" },
        [convName]: { data: convCache, dims: [...CONV_SHAPE], type: "float32" },
        [traName]: { data: traCache, dims: [...TRA_SHAPE], type: "float32" },
        [interName]: { data: interCache, dims: [...INTER_SHAPE], type: "float32" },
      },
      (outputs) => {
        const enh = (outputs[enhOutName] ?? outputs[Object.keys(outputs)[0]])?.data as
          | Float32Array
          | undefined;
        const cOut = (outputs[convOutName] ?? outputs[Object.keys(outputs)[1]])?.data as
          | Float32Array
          | undefined;
        const tOut = (outputs[traOutName] ?? outputs[Object.keys(outputs)[2]])?.data as
          | Float32Array
          | undefined;
        const iOut = (outputs[interOutName] ?? outputs[Object.keys(outputs)[3]])?.data as
          | Float32Array
          | undefined;
        if (cOut) convCache.set(cOut.subarray(0, convCache.length));
        if (tOut) traCache.set(tOut.subarray(0, traCache.length));
        if (iOut) interCache.set(iOut.subarray(0, interCache.length));

        const base = t * GTCRN_BINS;
        if (!enh || enh.length < GTCRN_BINS * 2) {
          masks.fill(1.0, base, base + GTCRN_BINS);
          return;
        }
        for (let k = 0; k < GTCRN_BINS; k++) {
          const mr = mixBuf[k * 2];
          const mi = mixBuf[k * 2 + 1];
          const er = enh[k * 2];
          const ei = enh[k * 2 + 1];
          const inMag = Math.hypot(mr, mi);
          const enhMag = Math.hypot(er, ei);
          const rawRatio = inMag > 1e-7 ? Math.max(floorGain, Math.min(1, enhMag / inMag)) : floorGain;
          masks[base + k] = 1 - wet * (1 - rawRatio);
        }
      }
    );
  }

  return { masks, numFrames };
}

/**
 * Apply GTCRN's 16 kHz residual bleed mask onto full-band 44.1 kHz / 48 kHz channels
 * in-place, preserving original stereo phase and >8 kHz vocal sibilants while scrubbing
 * residual music bleed & harmonic ringing.
 */
export async function runGtcrnRestorerInPlace(
  channels: Float32Array[],
  sampleRate: number,
  session: OrtSession,
  opts: GtcrnRestoreOptions = {}
): Promise<void> {
  const numChannels = channels.length;
  const totalSamples = channels[0]?.length ?? 0;
  if (numChannels === 0 || totalSamples < GTCRN_N_FFT || sampleRate <= 0) return;

  const mono16k = downsampleTo16kMono(channels, sampleRate);
  if (mono16k.length < GTCRN_N_FFT) return;

  const { masks, numFrames } = await computeGtcrnGainMasks(mono16k, session, opts);
  if (numFrames === 0) return;

  const nFft = sampleRate >= 40000 ? 2048 : 1024;
  const hop = nFft >> 2; // ~11.6 ms @ 44.1 kHz
  const bins = (nFft >> 1) + 1;
  const pad = nFft >> 1;
  const tFull = 1 + Math.floor(totalSamples / hop);
  const { win, winSq } = getFullBandHann(nFft);
  const fft = getFastRealFft(nFft);
  const timeFrame = new Float32Array(nFft);
  const frameRe = new Float32Array(bins);
  const frameIm = new Float32Array(bins);
  const timeOut = new Float32Array(nFft);
  const outLen = (tFull - 1) * hop + nFft;
  const ola = new Float32Array(outLen);
  const env = new Float32Array(outLen);

  // Pre-map full-band bin k -> GTCRN 16 kHz bin (0..256 covering 0..8 kHz)
  const nyqOut = sampleRate * 0.5;
  const binMap = new Int32Array(bins);
  for (let k = 0; k < bins; k++) {
    const hz = (k / (bins - 1)) * nyqOut;
    if (hz <= 8000) {
      binMap[k] = Math.min(GTCRN_BINS - 1, Math.round((hz / 8000) * (GTCRN_BINS - 1)));
    } else {
      binMap[k] = -1; // Guided by 4..8 kHz vocal presence average
    }
  }

  for (let ch = 0; ch < numChannels; ch++) {
    const x = channels[ch];
    const len = x.length;
    ola.fill(0);
    env.fill(0);

    for (let t = 0; t < tFull; t++) {
      const gtIdx = Math.min(
        numFrames - 1,
        Math.round(((t * hop) / sampleRate) * (GTCRN_SAMPLE_RATE / GTCRN_HOP)) + 1
      );
      const maskBase = gtIdx * GTCRN_BINS;

      // Average 4..8 kHz speech mask (bins 128..256) to guide >8 kHz cymbal suppression
      let upperSum = 0;
      for (let b = 128; b < GTCRN_BINS; b++) upperSum += masks[maskBase + b];
      const upperGain = upperSum / (GTCRN_BINS - 128);

      const pos = t * hop - pad;
      for (let i = 0; i < nFft; i++) {
        const sIdx = pos + i;
        const s = sIdx >= 0 && sIdx < len ? x[sIdx] : 0;
        timeFrame[i] = s * win[i];
      }
      fft.forward(timeFrame, frameRe, frameIm);

      for (let k = 0; k < bins; k++) {
        const mapped = binMap[k];
        const g = mapped >= 0 ? masks[maskBase + mapped] : upperGain;
        frameRe[k] *= g;
        frameIm[k] *= g;
      }

      fft.inverse(frameRe, frameIm, timeOut);
      const outPos = t * hop;
      for (let i = 0; i < nFft; i++) {
        ola[outPos + i] += timeOut[i] * win[i];
        env[outPos + i] += winSq[i];
      }
    }

    for (let i = 0, j = pad; i < len && j < outLen; i++, j++) {
      const e = env[j];
      if (e > 1e-8) {
        x[i] = ola[j] / e;
      }
    }
  }
}
