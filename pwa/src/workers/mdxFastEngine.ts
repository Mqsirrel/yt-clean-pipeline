import { getFastRealFft } from "./fastFft.ts";
import { getSmoothRealFft, type RealFftLike } from "./smoothFft.ts";
import type { OrtSession, OrtTensorFeed, OrtTensorOutput } from "./ortSession.ts";
import {
  applyMultiBandWienerInPlace,
  clearSpectralCleanCache,
  resolveMaxBatchTiles,
} from "./spectralClean.ts";

export const MDX_N_FFT = 6144;
export const MDX_HOP = 1024;
export const MDX_DIM_F = 2048;
export const MDX_DIM_T = 256;
export const MDX_TILE_OVERLAP_FRAMES = 32;
export const MDX_COMPENSATE = 1.035;

export interface MdxModelConfig {
  nFft: number;
  hop: number;
  dimF: number;
  dimT: number;
  tileOverlapFrames: number;
  compensate: number;
  denoiseTta: boolean;
  wienerKnee: number;
  wienerGamma: number;
  wienerFloor: number;
  hfAirPreserve: boolean;
  hfAirEndBin: number;
  sampleRate?: number;
  multiBandWiener?: boolean;
  midSideSuppress?: boolean;
}

export const DEFAULT_MDX_CONFIG: MdxModelConfig = {
  nFft: MDX_N_FFT,
  hop: MDX_HOP,
  dimF: MDX_DIM_F,
  dimT: MDX_DIM_T,
  tileOverlapFrames: MDX_TILE_OVERLAP_FRAMES,
  compensate: MDX_COMPENSATE,
  denoiseTta: false,
  wienerKnee: 0.4,
  wienerGamma: 1.2,
  wienerFloor: 0.03,
  hfAirPreserve: true,
  hfAirEndBin: 2438, // ~17.5 kHz @ 44.1 kHz, nFft=6144
  sampleRate: 44100,
  multiBandWiener: true,
  midSideSuppress: true,
};

function resolveRealFft(n: number): RealFftLike {
  if (n >= 16 && (n & (n - 1)) === 0) {
    return getFastRealFft(n);
  }
  return getSmoothRealFft(n);
}

const hannCache = new Map<number, { win: Float32Array; winSq: Float32Array }>();
const stftScratch = new Map<
  number,
  { timeFrame: Float32Array; frameRe: Float32Array; frameIm: Float32Array; timeOut: Float32Array }
>();

const EMPTY_F32 = new Float32Array(0);
const ENGINE_POOL_KEYS = [
  "tileTensor", "tileWeights", "stftReL", "stftImL", "stftReR", "stftImR",
  "hfReL", "hfImL", "hfReR", "hfImR", "outReL", "outImL", "outReR", "outImR",
  "weightSum", "wienerP", "wienerPs", "wienerPf", "frameUpperMean", "ola", "env",
] as const;
const enginePool = Object.fromEntries(
  ENGINE_POOL_KEYS.map((k) => [k, EMPTY_F32])
) as Record<(typeof ENGINE_POOL_KEYS)[number], Float32Array<ArrayBuffer>>;

export function clearMdxEnginePool(): void {
  for (const k of ENGINE_POOL_KEYS) enginePool[k] = EMPTY_F32;
  hannCache.clear();
  stftScratch.clear();
  clearSpectralCleanCache();
}

function ensureScratch(
  cur: Float32Array<ArrayBuffer>,
  needed: number,
  zeroLen = 0
): Float32Array<ArrayBuffer> {
  let buf = cur;
  if (buf.length < needed) {
    buf = new Float32Array(needed);
  }
  if (zeroLen > 0) {
    buf.fill(0, 0, zeroLen);
  }
  return buf;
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

function reflectIndex(i: number, n: number): number {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let idx = i % period;
  if (idx < 0) idx += period;
  return idx < n ? idx : period - idx;
}

function computeStftFramesInto(
  x: Float32Array,
  T: number,
  cfg: MdxModelConfig,
  reDest: Float32Array,
  imDest: Float32Array,
  hfReDest: Float32Array | null,
  hfImDest: Float32Array | null,
  hfCount: number
): void {
  const N = x.length;
  const { nFft: n, hop, dimF } = cfg;
  const pad = n >> 1;
  const { win } = getHannTables(n);
  const { timeFrame, frameRe, frameIm } = getStftScratch(n);
  const realFft = resolveRealFft(n);

  for (let t = 0; t < T; t++) {
    const pos = t * hop - pad;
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
    const base = t * dimF;
    reDest.set(frameRe.subarray(0, dimF), base);
    imDest.set(frameIm.subarray(0, dimF), base);
    if (hfCount > 0 && hfReDest && hfImDest) {
      const hfBase = t * hfCount;
      hfReDest.set(frameRe.subarray(dimF, dimF + hfCount), hfBase);
      hfImDest.set(frameIm.subarray(dimF, dimF + hfCount), hfBase);
    }
  }
}

function packTile(
  srcReL: Float32Array,
  srcImL: Float32Array,
  srcReR: Float32Array | null,
  srcImR: Float32Array | null,
  startFrame: number,
  T: number,
  dest: Float32Array,
  dimF: number,
  dimT: number
): void {
  const plane = dimF * dimT;
  const plane2 = plane * 2;
  const plane3 = plane * 3;
  const reR = srcReR ?? srcReL;
  const imR = srcImR ?? srcImL;
  const copyFrames = Math.min(dimT, Math.max(0, T - startFrame));

  if (copyFrames === 0) {
    dest.fill(0, 0, plane * 4);
    return;
  }

  for (let f = 0; f < dimF; f++) {
    const rowOff = f * dimT;
    for (let t = 0; t < copyFrames; t++) {
      const srcIdx = (startFrame + t) * dimF + f;
      dest[rowOff + t] = srcReL[srcIdx];
      dest[plane + rowOff + t] = srcImL[srcIdx];
      dest[plane2 + rowOff + t] = reR[srcIdx];
      dest[plane3 + rowOff + t] = imR[srcIdx];
    }
    if (copyFrames < dimT) {
      for (let t = copyFrames; t < dimT; t++) {
        const refT = reflectIndex(t, copyFrames);
        const srcIdx = (startFrame + refT) * dimF + f;
        dest[rowOff + t] = srcReL[srcIdx];
        dest[plane + rowOff + t] = srcImL[srcIdx];
        dest[plane2 + rowOff + t] = reR[srcIdx];
        dest[plane3 + rowOff + t] = imR[srcIdx];
      }
    }
  }
}

function synthesizeSpecToTime(
  outRe: Float32Array,
  outIm: Float32Array,
  T: number,
  N: number,
  cfg: MdxModelConfig,
  hfRe: Float32Array | null,
  hfIm: Float32Array | null,
  hfReOther: Float32Array | null,
  hfImOther: Float32Array | null,
  hfCount: number,
  frameUpperMean: Float32Array | null
): Float32Array {
  const { nFft: n, hop, dimF } = cfg;
  const pad = n >> 1;
  const fullBins = (n >> 1) + 1;
  const outLen = (T - 1) * hop + n;
  enginePool.ola = ensureScratch(enginePool.ola, outLen, outLen);
  enginePool.env = ensureScratch(enginePool.env, outLen, outLen);
  const ola = enginePool.ola;
  const env = enginePool.env;
  const { win, winSq } = getHannTables(n);
  const { frameRe, frameIm, timeOut } = getStftScratch(n);
  const realFft = resolveRealFft(n);

  const hfActive = hfCount > 0 && hfRe !== null && hfIm !== null && frameUpperMean !== null;
  const zeroStart = hfActive ? dimF + hfCount : dimF;
  for (let f = zeroStart; f < fullBins; f++) {
    frameRe[f] = 0;
    frameIm[f] = 0;
  }

  for (let t = 0; t < T; t++) {
    const base = t * dimF;
    frameRe.set(outRe.subarray(base, base + dimF), 0);
    frameIm.set(outIm.subarray(base, base + dimF), 0);

    if (hfActive) {
      const upperMean = frameUpperMean![t];
      // Cross-band coherent Mid-only HF bandwidth extension: retains center-panned vocal sibilants
      // while cutting stereo-panned cymbals/hi-hats by -18 dB (Side gain = 0.125).
      const hfGate = Math.max(0, Math.min(1, (upperMean - 0.28) / 0.48)) * 0.42;
      if (hfGate > 1e-4) {
        const hfBase = t * hfCount;
        const invSpan = 1 / hfCount;
        const hasStereoHf = hfReOther !== null && hfImOther !== null;
        for (let k = 0; k < hfCount; k++) {
          const mHf = hfGate * (1 - k * invSpan);
          const reThis = hfRe![hfBase + k];
          const imThis = hfIm![hfBase + k];
          if (hasStereoHf) {
            const reOther = hfReOther![hfBase + k];
            const imOther = hfImOther![hfBase + k];
            const midRe = 0.5 * (reThis + reOther);
            const midIm = 0.5 * (imThis + imOther);
            const sideRe = 0.5 * (reThis - reOther) * 0.125;
            const sideIm = 0.5 * (imThis - imOther) * 0.125;
            frameRe[dimF + k] = (midRe + sideRe) * mHf;
            frameIm[dimF + k] = (midIm + sideIm) * mHf;
          } else {
            frameRe[dimF + k] = reThis * mHf;
            frameIm[dimF + k] = imThis * mHf;
          }
        }
      } else {
        frameRe.fill(0, dimF, dimF + hfCount);
        frameIm.fill(0, dimF, dimF + hfCount);
      }
    }

    realFft.inverse(frameRe, frameIm, timeOut);
    const pos = t * hop;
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

export interface MdxFastOptions {
  session: OrtSession;
  config?: Partial<MdxModelConfig>;
  denoiseTta?: boolean;
}

/**
 * Pure-Conv2D UVR MDX-Net separation (supports both mdx-9703 [6144/2048] and Kim Vocal 2 [7680/3072]):
 * - Pooled zero-allocation Float32 STFT/iSTFT with contiguous tile packing/unpacking
 * - Optional Knee-Shaped Posterior Wiener spectral suppressor + guided HF vocal air preservation
 * - Optional denoise TTA ((f(x) - f(-x)) / 2) without retaining dual output tensors
 */
export async function separateMdxChunk(
  channelData: Float32Array[],
  opts: MdxFastOptions
): Promise<Float32Array[]> {
  const cfg: MdxModelConfig = {
    ...DEFAULT_MDX_CONFIG,
    ...opts.config,
    denoiseTta: opts.denoiseTta ?? opts.config?.denoiseTta ?? DEFAULT_MDX_CONFIG.denoiseTta,
  };

  const numChannels = channelData.length;
  if (numChannels === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const {
    nFft,
    hop,
    dimF,
    dimT,
    tileOverlapFrames,
    compensate,
    denoiseTta,
    wienerKnee,
    wienerGamma,
    wienerFloor,
    hfAirPreserve,
    hfAirEndBin,
  } = cfg;

  const isMono = numChannels === 1;
  const T = 1 + Math.floor(N / hop);
  const specLen = T * dimF;
  const fullBins = (nFft >> 1) + 1;
  const effectiveAirEnd =
    opts.config?.hfAirEndBin !== undefined
      ? hfAirEndBin
      : Math.round((17600 / (cfg.sampleRate ?? 44100)) * nFft);
  const hfEnd = Math.min(effectiveAirEnd, fullBins);
  const hfCount = hfAirPreserve && hfEnd > dimF ? hfEnd - dimF : 0;
  const hfLen = T * hfCount;

  enginePool.stftReL = ensureScratch(enginePool.stftReL, specLen);
  enginePool.stftImL = ensureScratch(enginePool.stftImL, specLen);
  if (!isMono) {
    enginePool.stftReR = ensureScratch(enginePool.stftReR, specLen);
    enginePool.stftImR = ensureScratch(enginePool.stftImR, specLen);
  }
  if (hfCount > 0) {
    enginePool.hfReL = ensureScratch(enginePool.hfReL, hfLen);
    enginePool.hfImL = ensureScratch(enginePool.hfImL, hfLen);
    if (!isMono) {
      enginePool.hfReR = ensureScratch(enginePool.hfReR, hfLen);
      enginePool.hfImR = ensureScratch(enginePool.hfImR, hfLen);
    }
  }

  computeStftFramesInto(
    channelData[0],
    T,
    cfg,
    enginePool.stftReL,
    enginePool.stftImL,
    hfCount > 0 ? enginePool.hfReL : null,
    hfCount > 0 ? enginePool.hfImL : null,
    hfCount
  );
  if (!isMono) {
    computeStftFramesInto(
      channelData[1],
      T,
      cfg,
      enginePool.stftReR,
      enginePool.stftImR,
      hfCount > 0 ? enginePool.hfReR : null,
      hfCount > 0 ? enginePool.hfImR : null,
      hfCount
    );
  }

  const stftReL = enginePool.stftReL;
  const stftImL = enginePool.stftImL;
  const stftReR = isMono ? null : enginePool.stftReR;
  const stftImR = isMono ? null : enginePool.stftImR;

  const inputName = opts.session.inputs?.[0]?.name ?? "input";
  const outName = opts.session.outputs?.[0]?.name ?? "output";
  const plane = dimF * dimT;
  const plane2 = plane * 2;
  const plane3 = plane * 3;
  const tileStride = 4 * plane;

  const stepFrames = Math.max(1, dimT - tileOverlapFrames);
  const tileStarts: number[] = [];
  for (let s = 0; s < T; s += stepFrames) {
    tileStarts.push(s);
    if (s + dimT >= T) break;
  }
  if (tileStarts.length >= 2 && T >= dimT && tileStarts[tileStarts.length - 1] + dimT > T) {
    tileStarts[tileStarts.length - 1] = T - dimT;
  }

  const maxBatch = resolveMaxBatchTiles(
    opts.session,
    opts.session.backend === "webgpu" ? 4 : 1
  );
  const batchCap = Math.min(maxBatch, Math.max(1, tileStarts.length));
  enginePool.tileTensor = ensureScratch(enginePool.tileTensor, batchCap * tileStride);
  enginePool.tileWeights = ensureScratch(enginePool.tileWeights, dimT);
  const tileWeights = enginePool.tileWeights;

  enginePool.outReL = ensureScratch(enginePool.outReL, specLen, specLen);
  enginePool.outImL = ensureScratch(enginePool.outImL, specLen, specLen);
  if (!isMono) {
    enginePool.outReR = ensureScratch(enginePool.outReR, specLen, specLen);
    enginePool.outImR = ensureScratch(enginePool.outImR, specLen, specLen);
  }
  enginePool.weightSum = ensureScratch(enginePool.weightSum, T, T);

  const outReL = enginePool.outReL;
  const outImL = enginePool.outImL;
  const outReR = isMono ? null : enginePool.outReR;
  const outImR = isMono ? null : enginePool.outImR;
  const weightSum = enginePool.weightSum;

  for (let batchStart = 0; batchStart < tileStarts.length; batchStart += batchCap) {
    const batchCount = Math.min(batchCap, tileStarts.length - batchStart);
    const tileTensor = enginePool.tileTensor.subarray(0, batchCount * tileStride);
    for (let b = 0; b < batchCount; b++) {
      packTile(
        stftReL,
        stftImL,
        stftReR,
        stftImR,
        tileStarts[batchStart + b],
        T,
        tileTensor.subarray(b * tileStride, (b + 1) * tileStride),
        dimF,
        dimT
      );
    }

    const accumulatePass = (
      outputs: Record<string, OrtTensorOutput>,
      scale: number,
      addWeights: boolean
    ) => {
      const rawAll = (outputs[outName] ?? Object.values(outputs)[0])?.data as Float32Array;
      if (!rawAll) {
        throw new Error("mdxFastEngine: missing output tensor");
      }
      for (let b = 0; b < batchCount; b++) {
        const ti = batchStart + b;
        const startFrame = tileStarts[ti];
        const validFrames = Math.min(dimT, T - startFrame);
        const rawOff = b * tileStride;
        const fadeIn =
          ti > 0 ? Math.min(tileOverlapFrames, Math.max(1, tileStarts[ti - 1] + dimT - startFrame), validFrames) : 0;
        const fadeOut =
          ti < tileStarts.length - 1
            ? Math.min(tileOverlapFrames, Math.max(1, startFrame + dimT - tileStarts[ti + 1]), validFrames)
            : 0;

        for (let t = 0; t < validFrames; t++) {
          let w = 1;
          if (fadeIn > 0 && t < fadeIn) {
            w = Math.min(w, (t + 0.5) / fadeIn);
          }
          if (fadeOut > 0 && t >= validFrames - fadeOut) {
            w = Math.min(w, (validFrames - t - 0.5) / fadeOut);
          }
          tileWeights[t] = w;
          if (addWeights) {
            weightSum[startFrame + t] += w;
          }
        }

        for (let f = 0; f < dimF; f++) {
          const rowOff = rawOff + f * dimT;
          if (isMono) {
            for (let t = 0; t < validFrames; t++) {
              const sw = tileWeights[t] * scale;
              const ft = rowOff + t;
              const dstIdx = (startFrame + t) * dimF + f;
              outReL[dstIdx] += 0.5 * (rawAll[ft] + rawAll[plane2 + ft]) * sw;
              outImL[dstIdx] += 0.5 * (rawAll[plane + ft] + rawAll[plane3 + ft]) * sw;
            }
          } else {
            for (let t = 0; t < validFrames; t++) {
              const sw = tileWeights[t] * scale;
              const ft = rowOff + t;
              const dstIdx = (startFrame + t) * dimF + f;
              outReL[dstIdx] += rawAll[ft] * sw;
              outImL[dstIdx] += rawAll[plane + ft] * sw;
              outReR![dstIdx] += rawAll[plane2 + ft] * sw;
              outImR![dstIdx] += rawAll[plane3 + ft] * sw;
            }
          }
        }
      }
    };

    const runPass = async (scale: number, addWeights: boolean) => {
      const feeds: Record<string, OrtTensorFeed> = {
        [inputName]: { data: tileTensor, dims: [batchCount, 4, dimF, dimT], type: "float32" },
      };
      if (typeof opts.session.runWithConsumer === "function") {
        await opts.session.runWithConsumer(feeds, (outputs) =>
          accumulatePass(outputs, scale, addWeights)
        );
      } else {
        const outputs = await opts.session.run(feeds);
        try {
          accumulatePass(outputs, scale, addWeights);
        } finally {
          for (const tensor of Object.values(outputs)) {
            (tensor as { dispose?: () => void })?.dispose?.();
          }
        }
      }
    };

    if (denoiseTta) {
      await runPass(0.5, true);
      for (let i = 0; i < tileTensor.length; i++) {
        tileTensor[i] = -tileTensor[i];
      }
      await runPass(-0.5, false);
    } else {
      await runPass(1.0, true);
    }
  }

  // Normalize tile overlap weights and apply model compensation in the spectral domain
  // before posterior Wiener estimation so implied music M = X - V uses exact vocal levels.
  const applyComp = Math.abs(compensate - 1.0) > 1e-6;
  for (let t = 0; t < T; t++) {
    const w = weightSum[t];
    if (w <= 1e-8) continue;
    const scale = (applyComp ? compensate : 1.0) / w;
    if (Math.abs(scale - 1.0) > 1e-5) {
      const base = t * dimF;
      for (let f = 0; f < dimF; f++) {
        const idx = base + f;
        outReL[idx] *= scale;
        outImL[idx] *= scale;
        if (outReR && outImR) {
          outReR[idx] *= scale;
          outImR[idx] *= scale;
        }
      }
    }
  }

  let frameUpperMean: Float32Array | null = null;
  if (wienerKnee > 0 || hfCount > 0) {
    enginePool.wienerP = ensureScratch(enginePool.wienerP, specLen);
    enginePool.wienerPs = ensureScratch(enginePool.wienerPs, specLen);
    enginePool.wienerPf = ensureScratch(enginePool.wienerPf, specLen);
    enginePool.frameUpperMean = ensureScratch(enginePool.frameUpperMean, T);
    frameUpperMean = enginePool.frameUpperMean;

    applyMultiBandWienerInPlace(
      stftReL, stftImL, stftReR, stftImR,
      outReL, outImL, outReR, outImR,
      T, dimF, isMono,
      { p: enginePool.wienerP, ps: enginePool.wienerPs, pf: enginePool.wienerPf, frameUpperMean },
      {
        wienerKnee, wienerGamma, wienerFloor,
        sampleRate: cfg.sampleRate ?? 44100,
        nFft,
        multiBandWiener: cfg.multiBandWiener ?? true,
        midSideSuppress: cfg.midSideSuppress ?? true,
      }
    );
  }

  const hfReL = hfCount > 0 ? enginePool.hfReL : null;
  const hfImL = hfCount > 0 ? enginePool.hfImL : null;
  if (isMono) {
    return [synthesizeSpecToTime(outReL, outImL, T, N, cfg, hfReL, hfImL, null, null, hfCount, frameUpperMean)];
  }
  const hfReR = hfCount > 0 ? enginePool.hfReR : null;
  const hfImR = hfCount > 0 ? enginePool.hfImR : null;
  return [
    synthesizeSpecToTime(outReL, outImL, T, N, cfg, hfReL, hfImL, hfReR, hfImR, hfCount, frameUpperMean),
    synthesizeSpecToTime(outReR!, outImR!, T, N, cfg, hfReR, hfImR, hfReL, hfImL, hfCount, frameUpperMean),
  ];
}
