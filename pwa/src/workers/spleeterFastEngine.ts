import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession, OrtTensorFeed, OrtTensorOutput } from "./ortSession.ts";

export const SPLEETER_N_FFT = 4096;
export const SPLEETER_HOP = 1024;
export const SPLEETER_BINS = 1024; // 0 .. 11,014 Hz
export const SPLEETER_HF_END_BIN = 1488; // ~16 kHz guided high-frequency air extension
export const SPLEETER_FRAME_MULT = 64; // U-Net downsamples 2^6 = 64x across 6 encoder levels

const hannCache = new Map<number, { win: Float32Array; winSq: Float32Array }>();
const stftScratch = new Map<
  number,
  { timeFrame: Float32Array; frameRe: Float32Array; frameIm: Float32Array; timeOut: Float32Array }
>();
const olaCache = new Map<number, { ola: Float32Array; env: Float32Array }>();

export function clearSpleeterEnginePool(): void {
  olaCache.clear();
  hannCache.clear();
  stftScratch.clear();
}

function getHannTables(n: number): { win: Float32Array; winSq: Float32Array } {
  let entry = hannCache.get(n);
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
    hannCache.set(n, entry);
  }
  return entry;
}

function getStftScratch(n: number) {
  let entry = stftScratch.get(n);
  if (!entry) {
    const bins = (n >> 1) + 1;
    entry = {
      timeFrame: new Float32Array(n),
      frameRe: new Float32Array(bins),
      frameIm: new Float32Array(bins),
      timeOut: new Float32Array(n),
    };
    stftScratch.set(n, entry);
  }
  return entry;
}

function getOlaBuffers(outLen: number): { ola: Float32Array; env: Float32Array } {
  let entry = olaCache.get(SPLEETER_N_FFT);
  if (!entry || entry.ola.length < outLen) {
    entry = {
      ola: new Float32Array(outLen),
      env: new Float32Array(outLen),
    };
    olaCache.set(SPLEETER_N_FFT, entry);
  } else {
    entry.ola.fill(0, 0, outLen);
    entry.env.fill(0, 0, outLen);
  }
  return entry;
}

function reflectIndex(i: number, n: number): number {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let idx = i % period;
  if (idx < 0) idx += period;
  return idx < n ? idx : period - idx;
}

export function padSpleeterFrames(frames: number): number {
  return Math.max(
    SPLEETER_FRAME_MULT,
    Math.ceil(Math.max(1, frames) / SPLEETER_FRAME_MULT) * SPLEETER_FRAME_MULT
  );
}

interface ChannelStft {
  re: Float32Array; // [T, fullBins]
  im: Float32Array; // [T, fullBins]
}

function computeChannelStftIntoMag(
  x: Float32Array,
  T: number,
  fullBins: number,
  magDest: Float32Array,
  magOffset: number
): ChannelStft {
  const N = x.length;
  const n = SPLEETER_N_FFT;
  const pad = n >> 1;
  const { win } = getHannTables(n);
  const { timeFrame, frameRe, frameIm } = getStftScratch(n);
  const realFft = getFastRealFft(n);

  const re = new Float32Array(T * fullBins);
  const im = new Float32Array(T * fullBins);

  for (let t = 0; t < T; t++) {
    const pos = t * SPLEETER_HOP - pad;
    if (pos < 0 || pos + n > N) {
      for (let i = 0; i < n; i++) {
        timeFrame[i] = x[reflectIndex(pos + i, N)] * win[i];
      }
    } else {
      for (let i = 0; i < n; i++) {
        timeFrame[i] = x[pos + i] * win[i];
      }
    }

    realFft.forward(timeFrame, frameRe, frameIm);
    const fullBase = t * fullBins;
    const magBase = magOffset + t * SPLEETER_BINS;
    for (let f = 0; f < fullBins; f++) {
      const rv = frameRe[f];
      const iv = frameIm[f];
      re[fullBase + f] = rv;
      im[fullBase + f] = iv;
      if (f < SPLEETER_BINS) {
        magDest[magBase + f] = Math.sqrt(rv * rv + iv * iv);
      }
    }
  }

  return { re, im };
}

function synthesizeMaskedChannel(
  stft: ChannelStft,
  N: number,
  T: number,
  fullBins: number,
  maskL: Float32Array,
  maskR: Float32Array | null,
  maskChOffset: number,
  hfAirPreserve: boolean,
  maskPower: number
): Float32Array {
  const n = SPLEETER_N_FFT;
  const pad = n >> 1;
  const outLen = (T - 1) * SPLEETER_HOP + n;
  const { win, winSq } = getHannTables(n);
  const { frameRe, frameIm, timeOut } = getStftScratch(n);
  const { ola, env } = getOlaBuffers(outLen);
  const realFft = getFastRealFft(n);

  const hfSpan = SPLEETER_HF_END_BIN - SPLEETER_BINS;
  const applySharpen = Math.abs(maskPower - 1) > 0.01;
  const avgStereoMask = maskR !== null;

  for (let t = 0; t < T; t++) {
    const fullBase = t * fullBins;
    const maskBase = maskChOffset + t * SPLEETER_BINS;
    const maskRBase = t * SPLEETER_BINS;

    let upperSum = 0;
    for (let f = 0; f < SPLEETER_BINS; f++) {
      let m = avgStereoMask
        ? 0.5 * (maskL[maskBase + f] + maskR![maskRBase + f])
        : maskL[maskBase + f];
      if (m < 0) m = 0;
      else if (m > 1) m = 1;
      if (applySharpen) {
        m = Math.pow(m, maskPower);
      }
      if (f >= 558) {
        upperSum += m;
      }
      frameRe[f] = stft.re[fullBase + f] * m;
      frameIm[f] = stft.im[fullBase + f] * m;
    }

    if (hfAirPreserve) {
      // Guided HF air preservation (11-16 kHz): retain natural vocal breath/sibilance
      // strictly when the 6-11 kHz speech band confirms vocal presence, while attenuating cymbals/music.
      const upperMean = upperSum / (SPLEETER_BINS - 558);
      const hfGate = Math.max(0, Math.min(1, (upperMean - 0.22) / 0.55)) * 0.5;
      for (let f = SPLEETER_BINS; f < SPLEETER_HF_END_BIN; f++) {
        const rolloff = 1 - (f - SPLEETER_BINS) / hfSpan;
        const mHf = hfGate * rolloff;
        frameRe[f] = stft.re[fullBase + f] * mHf;
        frameIm[f] = stft.im[fullBase + f] * mHf;
      }
      for (let f = SPLEETER_HF_END_BIN; f < fullBins; f++) {
        frameRe[f] = 0;
        frameIm[f] = 0;
      }
    } else {
      for (let f = SPLEETER_BINS; f < fullBins; f++) {
        frameRe[f] = 0;
        frameIm[f] = 0;
      }
    }

    realFft.inverse(frameRe, frameIm, timeOut);
    const pos = t * SPLEETER_HOP;
    for (let i = 0; i < n; i++) {
      ola[pos + i] += timeOut[i] * win[i];
      env[pos + i] += winSq[i];
    }
  }

  const out = new Float32Array(N);
  for (let i = 0, j = pad; i < N && j < outLen; i++, j++) {
    const e = env[j];
    if (e > 1e-8) {
      out[i] = ola[j] / e;
    }
  }
  return out;
}

export interface SpleeterFastOptions {
  session: OrtSession;
  hfAirPreserve?: boolean;
  maskPower?: number;
}

/**
 * Ultra-fast pure-Conv2D 2-stem Wiener vocal/speech isolator:
 * - Zero-allocation Float32 Real-FFT (n_fft=4096, hop=1024)
 * - Dynamic T padded to multiple of 64 (avoids wasted FLOPs on shorter live chunks)
 * - Optional guided 11-16 kHz high-frequency vocal air restoration
 */
export async function separateSpleeterChunk(
  channelData: Float32Array[],
  opts: SpleeterFastOptions
): Promise<Float32Array[]> {
  const numChannels = channelData.length;
  if (numChannels === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const fullBins = (SPLEETER_N_FFT >> 1) + 1;
  const T = 1 + Math.floor(N / SPLEETER_HOP);
  const Tpad = padSpleeterFrames(T);
  const channelPlane = Tpad * SPLEETER_BINS;

  const magTensor = new Float32Array(2 * channelPlane);
  const isMono = numChannels === 1;
  const stft0 = computeChannelStftIntoMag(channelData[0], T, fullBins, magTensor, 0);
  let stft1: ChannelStft | null = null;

  if (isMono) {
    // Duplicate mono magnitude spectrogram into channel 1 of [1, 2, T_pad, 1024].
    magTensor.copyWithin(channelPlane, 0, channelPlane);
  } else {
    stft1 = computeChannelStftIntoMag(channelData[1], T, fullBins, magTensor, channelPlane);
  }

  const inputName = opts.session.inputs?.[0]?.name ?? "x";
  const feeds: Record<string, OrtTensorFeed> = {
    [inputName]: { data: magTensor, dims: [1, 2, Tpad, SPLEETER_BINS], type: "float32" },
  };
  const hfAirPreserve = opts.hfAirPreserve ?? true;
  const maskPower = opts.maskPower ?? 1.15;

  const consumeOutputs = (outputs: Record<string, OrtTensorOutput>): Float32Array[] => {
    const outName = opts.session.outputs?.[0]?.name ?? "mask";
    const maskOut = (outputs[outName] ?? Object.values(outputs)[0])?.data as Float32Array;
    if (!maskOut) {
      throw new Error("spleeterFastEngine: missing output mask tensor");
    }
    if (isMono) {
      return [
        synthesizeMaskedChannel(
          stft0,
          N,
          T,
          fullBins,
          maskOut,
          maskOut.subarray(channelPlane),
          0,
          hfAirPreserve,
          maskPower
        ),
      ];
    }
    return [
      synthesizeMaskedChannel(stft0, N, T, fullBins, maskOut, null, 0, hfAirPreserve, maskPower),
      synthesizeMaskedChannel(
        stft1!,
        N,
        T,
        fullBins,
        maskOut,
        null,
        channelPlane,
        hfAirPreserve,
        maskPower
      ),
    ];
  };

  if (typeof opts.session.runWithConsumer === "function") {
    return opts.session.runWithConsumer(feeds, consumeOutputs);
  }
  const outputs = await opts.session.run(feeds);
  return consumeOutputs(outputs);
}
