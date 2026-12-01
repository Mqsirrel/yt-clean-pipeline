import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession, OrtTensorFeed, OrtTensorOutput } from "./ortSession.ts";

export const MDX_N_FFT = 4096;
export const MDX_HOP = 1024;
export const MDX_DIM_F = 2048;
export const MDX_DIM_T = 256;
export const MDX_TILE_OVERLAP_FRAMES = 32;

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

function computeStftFrames(x: Float32Array, T: number): { re: Float32Array; im: Float32Array } {
  const N = x.length;
  const n = MDX_N_FFT;
  const pad = n >> 1;
  const { win } = getHannTables(n);
  const { timeFrame, frameRe, frameIm } = getStftScratch(n);
  const realFft = getFastRealFft(n);

  const re = new Float32Array(T * MDX_DIM_F);
  const im = new Float32Array(T * MDX_DIM_F);

  for (let t = 0; t < T; t++) {
    const pos = t * MDX_HOP - pad;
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
    const base = t * MDX_DIM_F;
    re.set(frameRe.subarray(0, MDX_DIM_F), base);
    im.set(frameIm.subarray(0, MDX_DIM_F), base);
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
  dest: Float32Array
): void {
  const plane = MDX_DIM_F * MDX_DIM_T;
  const reR = srcReR ?? srcReL;
  const imR = srcImR ?? srcImL;
  dest.fill(0);

  const copyFrames = Math.min(MDX_DIM_T, Math.max(0, T - startFrame));
  for (let t = 0; t < copyFrames; t++) {
    const frameBase = (startFrame + t) * MDX_DIM_F;
    for (let f = 0; f < MDX_DIM_F; f++) {
      const ft = f * MDX_DIM_T + t;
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
  N: number
): Float32Array {
  const n = MDX_N_FFT;
  const pad = n >> 1;
  const fullBins = (n >> 1) + 1;
  const outLen = (T - 1) * MDX_HOP + n;
  const ola = new Float32Array(outLen);
  const env = new Float32Array(outLen);
  const { win, winSq } = getHannTables(n);
  const { frameRe, frameIm, timeOut } = getStftScratch(n);
  const realFft = getFastRealFft(n);

  for (let t = 0; t < T; t++) {
    const base = t * MDX_DIM_F;
    frameRe.set(outRe.subarray(base, base + MDX_DIM_F), 0);
    frameIm.set(outIm.subarray(base, base + MDX_DIM_F), 0);
    for (let f = MDX_DIM_F; f < fullBins; f++) {
      frameRe[f] = 0;
      frameIm[f] = 0;
    }

    realFft.inverse(frameRe, frameIm, timeOut);
    const pos = t * MDX_HOP;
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
}

/**
 * Studio-quality pure-Conv2D UVR MDX-Net 9703 separation:
 * - Zero LSTMs, FP16 Conv2D weights/compute for WebGPU acceleration
 * - Complex STFT/iSTFT with direct [1, 4, 2048, 256] tensor layout (5.94s per pass)
 */
export async function separateMdxChunk(
  channelData: Float32Array[],
  opts: MdxFastOptions
): Promise<Float32Array[]> {
  const numChannels = channelData.length;
  if (numChannels === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const isMono = numChannels === 1;
  const T = 1 + Math.floor(N / MDX_HOP);
  const stft0 = computeStftFrames(channelData[0], T);
  const stft1 = isMono ? null : computeStftFrames(channelData[1], T);

  const inputName = opts.session.inputs?.[0]?.name ?? "input";
  const outName = opts.session.outputs?.[0]?.name ?? "output";
  const tileTensor = new Float32Array(4 * MDX_DIM_F * MDX_DIM_T);
  const plane = MDX_DIM_F * MDX_DIM_T;

  const outReL = new Float32Array(T * MDX_DIM_F);
  const outImL = new Float32Array(T * MDX_DIM_F);
  const outReR = isMono ? null : new Float32Array(T * MDX_DIM_F);
  const outImR = isMono ? null : new Float32Array(T * MDX_DIM_F);
  const weightSum = new Float32Array(T);

  const stepFrames = Math.max(1, MDX_DIM_T - MDX_TILE_OVERLAP_FRAMES);
  const tileStarts: number[] = [];
  for (let s = 0; s < T; s += stepFrames) {
    tileStarts.push(s);
    if (s + MDX_DIM_T >= T) break;
  }

  for (let ti = 0; ti < tileStarts.length; ti++) {
    const startFrame = tileStarts[ti];
    const validFrames = Math.min(MDX_DIM_T, T - startFrame);
    packTile(
      stft0.re,
      stft0.im,
      stft1?.re ?? null,
      stft1?.im ?? null,
      startFrame,
      T,
      tileTensor
    );

    const feeds: Record<string, OrtTensorFeed> = {
      [inputName]: { data: tileTensor, dims: [1, 4, MDX_DIM_F, MDX_DIM_T], type: "float32" },
    };

    const accumulate = (outputs: Record<string, OrtTensorOutput>) => {
      const raw = (outputs[outName] ?? Object.values(outputs)[0])?.data as Float32Array;
      if (!raw) {
        throw new Error("mdxFastEngine: missing output tensor");
      }
      const fadeIn = ti > 0 ? Math.min(MDX_TILE_OVERLAP_FRAMES, validFrames) : 0;
      const fadeOut =
        ti < tileStarts.length - 1 ? Math.min(MDX_TILE_OVERLAP_FRAMES, validFrames) : 0;

      for (let t = 0; t < validFrames; t++) {
        let w = 1;
        if (fadeIn > 0 && t < fadeIn) {
          w = Math.min(w, (t + 0.5) / fadeIn);
        }
        if (fadeOut > 0 && t >= validFrames - fadeOut) {
          w = Math.min(w, (validFrames - t - 0.5) / fadeOut);
        }
        const gFrame = startFrame + t;
        weightSum[gFrame] += w;
        const dstBase = gFrame * MDX_DIM_F;
        for (let f = 0; f < MDX_DIM_F; f++) {
          const ft = f * MDX_DIM_T + t;
          if (isMono) {
            outReL[dstBase + f] += 0.5 * (raw[ft] + raw[plane * 2 + ft]) * w;
            outImL[dstBase + f] += 0.5 * (raw[plane + ft] + raw[plane * 3 + ft]) * w;
          } else {
            outReL[dstBase + f] += raw[ft] * w;
            outImL[dstBase + f] += raw[plane + ft] * w;
            outReR![dstBase + f] += raw[plane * 2 + ft] * w;
            outImR![dstBase + f] += raw[plane * 3 + ft] * w;
          }
        }
      }
    };

    if (typeof opts.session.runWithConsumer === "function") {
      await opts.session.runWithConsumer(feeds, accumulate);
    } else {
      accumulate(await opts.session.run(feeds));
    }
  }

  for (let t = 0; t < T; t++) {
    const w = weightSum[t];
    if (w > 1e-8 && Math.abs(w - 1) > 1e-5) {
      const invW = 1 / w;
      const base = t * MDX_DIM_F;
      for (let f = 0; f < MDX_DIM_F; f++) {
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
    return [synthesizeSpecToTime(outReL, outImL, T, N)];
  }
  return [
    synthesizeSpecToTime(outReL, outImL, T, N),
    synthesizeSpecToTime(outReR!, outImR!, T, N),
  ];
}
