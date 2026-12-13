import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession, OrtTensorFeed, OrtTensorOutput } from "./ortSession.ts";

export const MRX_WINDOWS = [1024, 2048, 8192] as const;
export const MRX_HOP = 256;
export const MRX_TARGET_DB = -27;

// Source index order in audiojs/mrx (sources: ["music", "dialogue", "effects"])
const SRC_MUSIC = 0;
const SRC_DIALOGUE = 1;
const SRC_EFFECTS = 2;

const hannF32Cache = new Map<number, { win: Float32Array; winSq: Float32Array }>();
const scratchCache = new Map<
  number,
  { timeFrame: Float32Array; frameRe: Float32Array; frameIm: Float32Array; timeOut: Float32Array }
>();
const olaCache = new Map<number, { ola: Float32Array; env: Float32Array }>();

export function clearMrxEnginePool(): void {
  olaCache.clear();
  hannF32Cache.clear();
  scratchCache.clear();
}

function getOlaBuffers(n: number, outLen: number): { ola: Float32Array; env: Float32Array } {
  let entry = olaCache.get(n);
  if (!entry || entry.ola.length < outLen) {
    entry = {
      ola: new Float32Array(outLen),
      env: new Float32Array(outLen),
    };
    olaCache.set(n, entry);
  } else {
    entry.ola.fill(0, 0, outLen);
    entry.env.fill(0, 0, outLen);
  }
  return entry;
}

/**
 * Cache-blocked transpose from frame-major [T, F] into bin-major [F, T]
 * so inner FFT synthesis stays sequential and L1-cache friendly across 4,097 bins.
 */
function transposeTfToFt(srcTf: Float32Array, dstFt: Float32Array, T: number, F: number): void {
  const BLOCK = 32;
  for (let t0 = 0; t0 < T; t0 += BLOCK) {
    const tMax = Math.min(T, t0 + BLOCK);
    for (let f0 = 0; f0 < F; f0 += BLOCK) {
      const fMax = Math.min(F, f0 + BLOCK);
      for (let t = t0; t < tMax; t++) {
        const srcRow = t * F;
        for (let f = f0; f < fMax; f++) {
          dstFt[f * T + t] = srcTf[srcRow + f];
        }
      }
    }
  }
}

function getHannTables(n: number): { win: Float32Array; winSq: Float32Array } {
  let entry = hannF32Cache.get(n);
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
    hannF32Cache.set(n, entry);
  }
  return entry;
}

function getScratch(n: number): {
  timeFrame: Float32Array;
  frameRe: Float32Array;
  frameIm: Float32Array;
  timeOut: Float32Array;
} {
  let entry = scratchCache.get(n);
  if (!entry) {
    const bins = (n >> 1) + 1;
    entry = {
      timeFrame: new Float32Array(n),
      frameRe: new Float32Array(bins),
      frameIm: new Float32Array(bins),
      timeOut: new Float32Array(n),
    };
    scratchCache.set(n, entry);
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

/**
 * Fast, zero-allocation RMS leveler estimating scalar gain toward MRX's -27 dBFS
 * training operating point (clamped to +/-24 dB, returning 1 for silence).
 */
export function estimateMrxInputScale(channelData: Float32Array[]): number {
  const numChannels = channelData.length;
  const len = channelData[0]?.length ?? 0;
  if (numChannels === 0 || len === 0) return 1;

  let sumSq = 0;
  let count = 0;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channelData[ch];
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      sumSq += v * v;
    }
    count += arr.length;
  }
  if (count === 0) return 1;
  const rms = Math.sqrt(sumSq / count);
  if (rms <= 1e-6) return 1;

  const db = 20 * Math.log10(rms);
  const gainDb = Math.max(-24, Math.min(24, MRX_TARGET_DB - db));
  return Math.pow(10, gainDb / 20);
}

interface CompactResolutionSpec {
  n: number;
  T: number;
  F: number;
  re: Float32Array;
  im: Float32Array;
}

function computeChannelSpecs(
  x: Float32Array,
  session: Pick<OrtSession, "inputs">
): { specs: (CompactResolutionSpec | null)[]; feeds: Record<string, OrtTensorFeed> } {
  const N = x.length;
  const T = 1 + Math.floor(N / MRX_HOP);
  const specs: (CompactResolutionSpec | null)[] = new Array(MRX_WINDOWS.length);
  const feeds: Record<string, OrtTensorFeed> = {};

  for (let r = 0; r < MRX_WINDOWS.length; r++) {
    const n = MRX_WINDOWS[r];
    const F = (n >> 1) + 1;
    const pad = n >> 1;
    const invSqrtN = 1 / Math.sqrt(n);
    const { win } = getHannTables(n);
    const { timeFrame, frameRe, frameIm } = getScratch(n);
    const realFft = getFastRealFft(n);

    const re = new Float32Array(T * F);
    const im = new Float32Array(T * F);
    const magTf = new Float32Array(T * F);

    for (let t = 0; t < T; t++) {
      const pos = t * MRX_HOP - pad;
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
      const rowBase = t * F;
      for (let f = 0; f < F; f++) {
        const rv = frameRe[f];
        const jv = frameIm[f];
        re[rowBase + f] = rv;
        im[rowBase + f] = jv;
        magTf[rowBase + f] = Math.sqrt(rv * rv + jv * jv) * invSqrtN;
      }
    }

    const mag = new Float32Array(F * T);
    transposeTfToFt(magTf, mag, T, F);

    specs[r] = { n, T, F, re, im };
    const inputName = session.inputs?.[r]?.name ?? `mag_${n}`;
    feeds[inputName] = { data: mag, dims: [1, F, T], type: "float32" };
  }

  return { specs, feeds };
}

function resolveOutputTensor(
  outputs: Record<string, OrtTensorOutput>,
  session: Pick<OrtSession, "outputs">,
  idx: number
): OrtTensorOutput {
  const expectedName = session.outputs?.[idx]?.name;
  if (expectedName && outputs[expectedName]) {
    return outputs[expectedName];
  }
  const vals = Object.values(outputs);
  if (!vals[idx]) {
    throw new Error(`mrxFastEngine: expected output tensor #${idx}`);
  }
  return vals[idx];
}

function synthesizeFusedChannel(
  N: number,
  specs: (CompactResolutionSpec | null)[],
  outputs: Record<string, OrtTensorOutput>,
  session: Pick<OrtSession, "outputs">,
  sfxWeight: number,
  invScale: number,
  musicInhibit = 0
): Float32Array {
  const acc = new Float32Array(N);

  for (let r = 0; r < MRX_WINDOWS.length; r++) {
    const spec = specs[r];
    if (!spec) continue;
    const { n, T, F, re, im } = spec;
    const pad = n >> 1;
    const FT = F * T;
    const musicBase = SRC_MUSIC * FT;
    const dlgBase = SRC_DIALOGUE * FT;
    const sfxBase = SRC_EFFECTS * FT;

    const maskData = resolveOutputTensor(outputs, session, r).data as Float32Array;
    const { win, winSq } = getHannTables(n);
    const { frameRe, frameIm, timeOut } = getScratch(n);
    const realFft = getFastRealFft(n);

    const outLen = (T - 1) * MRX_HOP + n;
    const { ola, env } = getOlaBuffers(n, outLen);

    for (let t = 0; t < T; t++) {
      const rowBase = t * F;
      if (musicInhibit > 0) {
        if (sfxWeight > 0) {
          const inhibitScale = musicInhibit / 1.5;
          for (let f = 0; f < F; f++) {
            const ftIdx = f * T + t;
            const mMusic = maskData[musicBase + ftIdx];
            const mDlg = maskData[dlgBase + ftIdx];
            const mSfx = maskData[sfxBase + ftIdx];
            const mRaw = mDlg + sfxWeight * mSfx;
            const fgPow = mRaw * mRaw;
            const musPow = mMusic * mMusic * inhibitScale;
            const post = fgPow / (fgPow + musPow + 1e-8);
            const gKeep =
              post < 0.45
                ? 0.005 + 0.995 * Math.pow(Math.max(0, post) / 0.45, 2.0)
                : 1.0;
            const m = mRaw * gKeep;
            frameRe[f] = re[rowBase + f] * m;
            frameIm[f] = im[rowBase + f] * m;
          }
        } else {
          const halfInhibit = 0.5 * musicInhibit;
          for (let f = 0; f < F; f++) {
            const ftIdx = f * T + t;
            const mMusic = maskData[musicBase + ftIdx];
            const mDlg = maskData[dlgBase + ftIdx];
            const dlgPow = mDlg * mDlg;
            const m = mDlg * (dlgPow / (dlgPow + halfInhibit * mMusic * mMusic + 1e-8));
            frameRe[f] = re[rowBase + f] * m;
            frameIm[f] = im[rowBase + f] * m;
          }
        }
      } else if (sfxWeight > 0) {
        for (let f = 0; f < F; f++) {
          const ftIdx = f * T + t;
          const m = maskData[dlgBase + ftIdx] + sfxWeight * maskData[sfxBase + ftIdx];
          frameRe[f] = re[rowBase + f] * m;
          frameIm[f] = im[rowBase + f] * m;
        }
      } else {
        for (let f = 0; f < F; f++) {
          const m = maskData[dlgBase + f * T + t];
          frameRe[f] = re[rowBase + f] * m;
          frameIm[f] = im[rowBase + f] * m;
        }
      }

      realFft.inverse(frameRe, frameIm, timeOut);
      const pos = t * MRX_HOP;
      for (let i = 0; i < n; i++) {
        ola[pos + i] += timeOut[i] * win[i];
        env[pos + i] += winSq[i];
      }
    }

    for (let i = 0, j = pad; i < N && j < outLen; i++, j++) {
      const e = env[j];
      if (e > 1e-8) {
        acc[i] += ola[j] / e;
      }
    }

    // Drop large Float32 STFT buffers as soon as each resolution is synthesized.
    specs[r] = null;
  }

  if (invScale !== 1) {
    for (let i = 0; i < N; i++) {
      acc[i] *= invScale;
    }
  }

  return acc;
}

export interface MrxFusedOptions {
  session: OrtSession;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  inputScale?: number;
  musicInhibit?: number;
}

/**
 * Memory-bounded, Float32 fused MRX separation:
 * - Single-pass fused mask `dialogue + sfxGain * effects` halves iSTFT work (1x iFFT vs 2x)
 * - Optional music-stem cross-inhibition strips drums/synths bleeding into effects/dialogue
 * - Uses 32 KB reusable frame buffers instead of ~90 MB Float64 matrices
 * - Consumes & immediately disposes native ONNX tensors inside runWithConsumer
 */
export async function separateMrxChunkFused(
  channelData: Float32Array[],
  opts: MrxFusedOptions
): Promise<Float32Array[]> {
  const numChannels = channelData.length;
  if (numChannels === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const scale = opts.inputScale ?? estimateMrxInputScale(channelData);
  const invScale = 1 / scale;
  const sfxWeight =
    opts.preset === "speech_sfx" ? Math.max(0, Math.min(1.5, opts.sfxGain)) : 0;
  const musicInhibit = Math.max(0, opts.musicInhibit ?? 0);

  const outChannels: Float32Array[] = new Array(numChannels);
  const scaledScratch = scale !== 1 ? new Float32Array(N) : null;

  for (let ch = 0; ch < numChannels; ch++) {
    const raw = channelData[ch];
    let proc = raw;
    if (scaledScratch) {
      for (let i = 0; i < N; i++) {
        scaledScratch[i] = raw[i] * scale;
      }
      proc = scaledScratch;
    }

    const { specs, feeds } = computeChannelSpecs(proc, opts.session);
    if (typeof opts.session.runWithConsumer === "function") {
      outChannels[ch] = await opts.session.runWithConsumer(feeds, (outputs) =>
        synthesizeFusedChannel(N, specs, outputs, opts.session, sfxWeight, invScale, musicInhibit)
      );
    } else {
      const outputs = await opts.session.run(feeds);
      outChannels[ch] = synthesizeFusedChannel(
        N,
        specs,
        outputs,
        opts.session,
        sfxWeight,
        invScale,
        musicInhibit
      );
    }
  }

  return outChannels;
}
