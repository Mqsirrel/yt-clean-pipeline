import { getFastRealFft } from "./fastFft.ts";
import { separateMdxChunk, type MdxModelConfig } from "./mdxFastEngine.ts";
import type { OrtSession } from "./ortSession.ts";
import { applyMultiBandWienerInPlace, createWienerBuffers } from "./spectralClean.ts";

export interface DualPriorOptions {
  vocalSession: OrtSession;
  vocalConfig: Partial<MdxModelConfig>;
  instSession: OrtSession;
  instConfig: Partial<MdxModelConfig>;
  sampleRate?: number;
  denoiseTta?: boolean;
  /** Knee threshold for 4-band Posterior Wiener cleanup (default 0.38). */
  wienerKnee?: number;
  /** Exponent for Wiener mask shaping (default 1.25). */
  wienerGamma?: number;
  /** Minimum floor gain inside suppressed music bins (default 0.012). */
  wienerFloor?: number;
}

const FUSION_N_FFT = 4096;
const FUSION_HOP = 1024;
const FUSION_BINS = (FUSION_N_FFT >> 1) + 1;

let fusionHann: { win: Float32Array; winSq: Float32Array } | null = null;
function getFusionHann(): { win: Float32Array; winSq: Float32Array } {
  if (!fusionHann) {
    const win = new Float32Array(FUSION_N_FFT);
    const winSq = new Float32Array(FUSION_N_FFT);
    const step = (Math.PI * 2) / FUSION_N_FFT;
    for (let i = 0; i < FUSION_N_FFT; i++) {
      const w = 0.5 - 0.5 * Math.cos(step * i);
      win[i] = w;
      winSq[i] = w * w;
    }
    fusionHann = { win, winSq };
  }
  return fusionHann;
}

function reflectIdx(i: number, n: number): number {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let idx = i % period;
  if (idx < 0) idx += period;
  return idx < n ? idx : period - idx;
}

function stftChannel(
  x: Float32Array,
  T: number,
  reOut: Float32Array,
  imOut: Float32Array
): void {
  const N = x.length;
  const pad = FUSION_N_FFT >> 1;
  const { win } = getFusionHann();
  const fft = getFastRealFft(FUSION_N_FFT);
  const frame = new Float32Array(FUSION_N_FFT);
  const fRe = new Float32Array(FUSION_BINS);
  const fIm = new Float32Array(FUSION_BINS);

  for (let t = 0; t < T; t++) {
    const pos = t * FUSION_HOP - pad;
    if (pos < 0 || pos + FUSION_N_FFT > N) {
      for (let i = 0; i < FUSION_N_FFT; i++) {
        frame[i] = x[reflectIdx(pos + i, N)] * win[i];
      }
    } else {
      for (let i = 0; i < FUSION_N_FFT; i++) {
        frame[i] = x[pos + i] * win[i];
      }
    }
    fft.forward(frame, fRe, fIm);
    const base = t * FUSION_BINS;
    reOut.set(fRe, base);
    imOut.set(fIm, base);
  }
}

function istftChannel(reIn: Float32Array, imIn: Float32Array, T: number, N: number): Float32Array {
  const pad = FUSION_N_FFT >> 1;
  const outLen = (T - 1) * FUSION_HOP + FUSION_N_FFT;
  const { win, winSq } = getFusionHann();
  const fft = getFastRealFft(FUSION_N_FFT);
  const fRe = new Float32Array(FUSION_BINS);
  const fIm = new Float32Array(FUSION_BINS);
  const timeOut = new Float32Array(FUSION_N_FFT);
  const ola = new Float32Array(outLen);
  const env = new Float32Array(outLen);

  for (let t = 0; t < T; t++) {
    const base = t * FUSION_BINS;
    fRe.set(reIn.subarray(base, base + FUSION_BINS));
    fIm.set(imIn.subarray(base, base + FUSION_BINS));
    fft.inverse(fRe, fIm, timeOut);
    const pos = t * FUSION_HOP;
    for (let i = 0; i < FUSION_N_FFT; i++) {
      ola[pos + i] += timeOut[i] * win[i];
      env[pos + i] += winSq[i];
    }
  }

  const out = new Float32Array(N);
  for (let i = 0, j = pad; i < N && j < outLen; i++, j++) {
    const e = env[j];
    if (e > 1e-8) out[i] = ola[j] / e;
  }
  return out;
}

/**
 * Fuse a vocal extractor estimate `vA` and an instrumental-subtracted estimate `vB = x - iB`
 * via complex linear blending (0.65 * vA + 0.35 * vB) + 4-band Posterior Wiener + M/S cleanup.
 */
export function fuseDualPriorWaveforms(
  mixture: Float32Array[],
  vocA: Float32Array[],
  vocB: Float32Array[],
  opts: {
    sampleRate?: number;
    wienerKnee?: number;
    wienerGamma?: number;
    wienerFloor?: number;
  } = {}
): Float32Array[] {
  const numCh = mixture.length;
  if (numCh === 0) return [];
  const N = mixture[0].length;
  if (N === 0) return mixture.map(() => new Float32Array(0));

  const isMono = numCh === 1;
  const T = 1 + Math.floor(N / FUSION_HOP);
  const specLen = T * FUSION_BINS;

  const mixReL = new Float32Array(specLen);
  const mixImL = new Float32Array(specLen);
  const outReL = new Float32Array(specLen);
  const outImL = new Float32Array(specLen);
  const bReL = new Float32Array(specLen);
  const bImL = new Float32Array(specLen);

  stftChannel(mixture[0], T, mixReL, mixImL);
  stftChannel(vocA[0], T, outReL, outImL);
  stftChannel(vocB[0], T, bReL, bImL);

  const mixReR = isMono ? null : new Float32Array(specLen);
  const mixImR = isMono ? null : new Float32Array(specLen);
  const outReR = isMono ? null : new Float32Array(specLen);
  const outImR = isMono ? null : new Float32Array(specLen);
  const bReR = isMono ? null : new Float32Array(specLen);
  const bImR = isMono ? null : new Float32Array(specLen);

  if (!isMono) {
    stftChannel(mixture[1], T, mixReR!, mixImR!);
    stftChannel(vocA[1], T, outReR!, outImR!);
    stftChannel(vocB[1], T, bReR!, bImR!);
  }

  for (let idx = 0; idx < specLen; idx++) {
    outReL[idx] = 0.65 * outReL[idx] + 0.35 * bReL[idx];
    outImL[idx] = 0.65 * outImL[idx] + 0.35 * bImL[idx];
    if (!isMono) {
      outReR![idx] = 0.65 * outReR![idx] + 0.35 * bReR![idx];
      outImR![idx] = 0.65 * outImR![idx] + 0.35 * bImR![idx];
    }
  }

  applyMultiBandWienerInPlace(
    mixReL,
    mixImL,
    mixReR,
    mixImR,
    outReL,
    outImL,
    outReR,
    outImR,
    T,
    FUSION_BINS,
    isMono,
    createWienerBuffers(T, FUSION_BINS),
    {
      wienerKnee: opts.wienerKnee ?? 0.38,
      wienerGamma: opts.wienerGamma ?? 1.25,
      wienerFloor: opts.wienerFloor ?? 0.012,
      sampleRate: opts.sampleRate ?? 44100,
      nFft: FUSION_N_FFT,
      multiBandWiener: true,
      midSideSuppress: true,
    }
  );

  if (isMono) {
    return [istftChannel(outReL, outImL, T, N)];
  }
  return [
    istftChannel(outReL, outImL, T, N),
    istftChannel(outReR!, outImR!, T, N),
  ];
}

/**
 * Dual-Prior Consensus local separation: combines a dedicated Vocal extractor
 * and an Instrumental subtractor (mixture - Inst_HQ_5) sequentially so peak GPU
 * memory never holds two sessions' intermediates simultaneously.
 */
export async function separateDualPriorChunk(
  channelData: Float32Array[],
  opts: DualPriorOptions
): Promise<Float32Array[]> {
  const vocA = await separateMdxChunk(channelData, {
    session: opts.vocalSession,
    config: {
      ...opts.vocalConfig,
      wienerKnee: 0,
      hfAirPreserve: false,
      denoiseTta: Boolean(opts.denoiseTta),
    },
  });

  const instB = await separateMdxChunk(channelData, {
    session: opts.instSession,
    config: {
      ...opts.instConfig,
      wienerKnee: 0,
      hfAirPreserve: false,
      denoiseTta: false,
    },
  });

  const vocB = channelData.map((mixCh, ch) => {
    const instCh = instB[Math.min(ch, instB.length - 1)];
    const out = new Float32Array(mixCh.length);
    for (let i = 0; i < mixCh.length; i++) {
      out[i] = mixCh[i] - instCh[i];
    }
    return out;
  });

  return fuseDualPriorWaveforms(channelData, vocA, vocB, {
    sampleRate: opts.sampleRate,
    wienerKnee: opts.wienerKnee,
    wienerGamma: opts.wienerGamma,
    wienerFloor: opts.wienerFloor,
  });
}
