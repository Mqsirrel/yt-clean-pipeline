import { getFastRealFft } from "./fastFft.ts";
import { getSmoothRealFft, type RealFftLike } from "./smoothFft.ts";
import type { OrtSession, OrtTensorFeed, OrtTensorOutput } from "./ortSession.ts";

export const MDX_N_FFT = 4096;
export const MDX_HOP = 1024;
export const MDX_DIM_F = 2048;
export const MDX_DIM_T = 256;
export const MDX_TILE_OVERLAP_FRAMES = 32;

export interface MdxModelConfig {
  nFft: number;
  hop: number;
  dimF: number;
  dimT: number;
  tileOverlapFrames: number;
  compensate: number;
  denoiseTta: boolean;
}

export const DEFAULT_MDX_CONFIG: MdxModelConfig = {
  nFft: MDX_N_FFT,
  hop: MDX_HOP,
  dimF: MDX_DIM_F,
  dimT: MDX_DIM_T,
  tileOverlapFrames: MDX_TILE_OVERLAP_FRAMES,
  compensate: 1.0,
  denoiseTta: false,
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

function computeStftFrames(
  x: Float32Array,
  T: number,
  cfg: MdxModelConfig
): { re: Float32Array; im: Float32Array } {
  const N = x.length;
  const { nFft: n, hop, dimF } = cfg;
  const pad = n >> 1;
  const { win } = getHannTables(n);
  const { timeFrame, frameRe, frameIm } = getStftScratch(n);
  const realFft = resolveRealFft(n);

  const re = new Float32Array(T * dimF);
  const im = new Float32Array(T * dimF);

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
    re.set(frameRe.subarray(0, dimF), base);
    im.set(frameIm.subarray(0, dimF), base);
  }

  return { re, im };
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
  const reR = srcReR ?? srcReL;
  const imR = srcImR ?? srcImL;
  dest.fill(0);

  const copyFrames = Math.min(dimT, Math.max(0, T - startFrame));
  for (let t = 0; t < copyFrames; t++) {
    const frameBase = (startFrame + t) * dimF;
    for (let f = 0; f < dimF; f++) {
      const ft = f * dimT + t;
      dest[ft] = srcReL[frameBase + f];
      dest[plane + ft] = srcImL[frameBase + f];
      dest[plane * 2 + ft] = reR[frameBase + f];
      dest[plane * 3 + ft] = imR[frameBase + f];
    }
  }
}

function synthesizeSpecToTime(
  outRe: Float32Array,
  outIm: Float32Array,
  T: number,
  N: number,
  cfg: MdxModelConfig
): Float32Array {
  const { nFft: n, hop, dimF, compensate } = cfg;
  const pad = n >> 1;
  const fullBins = (n >> 1) + 1;
  const outLen = (T - 1) * hop + n;
  const ola = new Float32Array(outLen);
  const env = new Float32Array(outLen);
  const { win, winSq } = getHannTables(n);
  const { frameRe, frameIm, timeOut } = getStftScratch(n);
  const realFft = resolveRealFft(n);

  for (let t = 0; t < T; t++) {
    const base = t * dimF;
    frameRe.set(outRe.subarray(base, base + dimF), 0);
    frameIm.set(outIm.subarray(base, base + dimF), 0);
    for (let f = dimF; f < fullBins; f++) {
      frameRe[f] = 0;
      frameIm[f] = 0;
    }

    realFft.inverse(frameRe, frameIm, timeOut);
    const pos = t * hop;
    for (let i = 0; i < n; i++) {
      ola[pos + i] += timeOut[i] * win[i];
      env[pos + i] += winSq[i];
    }
  }

  const out = new Float32Array(N);
  const applyComp = Math.abs(compensate - 1.0) > 1e-6;
  for (let i = 0, j = pad; i < N && j < outLen; i++, j++) {
    const e = env[j];
    if (e > 1e-8) {
      const sample = ola[j] / e;
      out[i] = applyComp ? sample * compensate : sample;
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
 * Pure-Conv2D UVR MDX-Net separation (supports both mdx-9703 [4096/2048] and Kim Vocal 2 [7680/3072]):
 * - Complex STFT/iSTFT with configurable [1, 4, dimF, dimT] tensor layout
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

  const { hop, dimF, dimT, tileOverlapFrames, denoiseTta } = cfg;
  const isMono = numChannels === 1;
  const T = 1 + Math.floor(N / hop);
  const stft0 = computeStftFrames(channelData[0], T, cfg);
  const stft1 = isMono ? null : computeStftFrames(channelData[1], T, cfg);

  const inputName = opts.session.inputs?.[0]?.name ?? "input";
  const outName = opts.session.outputs?.[0]?.name ?? "output";
  const plane = dimF * dimT;
  const tileTensor = new Float32Array(4 * plane);

  const outReL = new Float32Array(T * dimF);
  const outImL = new Float32Array(T * dimF);
  const outReR = isMono ? null : new Float32Array(T * dimF);
  const outImR = isMono ? null : new Float32Array(T * dimF);
  const weightSum = new Float32Array(T);

  const stepFrames = Math.max(1, dimT - tileOverlapFrames);
  const tileStarts: number[] = [];
  for (let s = 0; s < T; s += stepFrames) {
    tileStarts.push(s);
    if (s + dimT >= T) break;
  }

  for (let ti = 0; ti < tileStarts.length; ti++) {
    const startFrame = tileStarts[ti];
    const validFrames = Math.min(dimT, T - startFrame);
    packTile(
      stft0.re,
      stft0.im,
      stft1?.re ?? null,
      stft1?.im ?? null,
      startFrame,
      T,
      tileTensor,
      dimF,
      dimT
    );

    const accumulatePass = (
      outputs: Record<string, OrtTensorOutput>,
      scale: number,
      addWeights: boolean
    ) => {
      const raw = (outputs[outName] ?? Object.values(outputs)[0])?.data as Float32Array;
      if (!raw) {
        throw new Error("mdxFastEngine: missing output tensor");
      }
      const fadeIn = ti > 0 ? Math.min(tileOverlapFrames, validFrames) : 0;
      const fadeOut =
        ti < tileStarts.length - 1 ? Math.min(tileOverlapFrames, validFrames) : 0;

      for (let t = 0; t < validFrames; t++) {
        let w = 1;
        if (fadeIn > 0 && t < fadeIn) {
          w = Math.min(w, (t + 0.5) / fadeIn);
        }
        if (fadeOut > 0 && t >= validFrames - fadeOut) {
          w = Math.min(w, (validFrames - t - 0.5) / fadeOut);
        }
        const gFrame = startFrame + t;
        if (addWeights) {
          weightSum[gFrame] += w;
        }
        const sw = w * scale;
        const dstBase = gFrame * dimF;
        for (let f = 0; f < dimF; f++) {
          const ft = f * dimT + t;
          if (isMono) {
            outReL[dstBase + f] += 0.5 * (raw[ft] + raw[plane * 2 + ft]) * sw;
            outImL[dstBase + f] += 0.5 * (raw[plane + ft] + raw[plane * 3 + ft]) * sw;
          } else {
            outReL[dstBase + f] += raw[ft] * sw;
            outImL[dstBase + f] += raw[plane + ft] * sw;
            outReR![dstBase + f] += raw[plane * 2 + ft] * sw;
            outImR![dstBase + f] += raw[plane * 3 + ft] * sw;
          }
        }
      }
    };

    const runPass = async (scale: number, addWeights: boolean) => {
      const feeds: Record<string, OrtTensorFeed> = {
        [inputName]: { data: tileTensor, dims: [1, 4, dimF, dimT], type: "float32" },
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

  for (let t = 0; t < T; t++) {
    const w = weightSum[t];
    if (w > 1e-8 && Math.abs(w - 1) > 1e-5) {
      const invW = 1 / w;
      const base = t * dimF;
      for (let f = 0; f < dimF; f++) {
        outReL[base + f] *= invW;
        outImL[base + f] *= invW;
        if (outReR && outImR) {
          outReR[base + f] *= invW;
          outImR[base + f] *= invW;
        }
      }
    }
  }

  if (isMono) {
    return [synthesizeSpecToTime(outReL, outImL, T, N, cfg)];
  }
  return [
    synthesizeSpecToTime(outReL, outImL, T, N, cfg),
    synthesizeSpecToTime(outReR!, outImR!, T, N, cfg),
  ];
}
