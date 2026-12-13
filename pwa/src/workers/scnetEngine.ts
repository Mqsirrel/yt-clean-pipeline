import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession } from "./ortSession.ts";
import { applyMultiBandWienerInPlace, createWienerBuffers } from "./spectralClean.ts";

const SCNET_N_FFT = 4096;
const SCNET_HOP = 1024;
const SCNET_BINS = (SCNET_N_FFT >> 1) + 1; // 2049
const SCNET_DEFAULT_FRAMES = 256;
const SCNET_SCALE = 1 / Math.sqrt(SCNET_N_FFT); // 1/64
const SCNET_VOCAL_STEM_IDX = 3; // DEMUCS stem order: drums, bass, other, vocals

const envCache = new Map<number, Float32Array>();
function getScnetEnvelope(frames: number): Float32Array {
  let env = envCache.get(frames);
  if (!env) {
    const envLen = (frames - 1) * SCNET_HOP + SCNET_N_FFT;
    env = new Float32Array(envLen);
    for (let t = 0; t < frames; t++) {
      const pos = t * SCNET_HOP;
      for (let i = 0; i < SCNET_N_FFT; i++) env[pos + i] += 1;
    }
    envCache.set(frames, env);
  }
  return env;
}

let cachedHann4096: { win: Float32Array; winSq: Float32Array } | null = null;
function getHann4096(): { win: Float32Array; winSq: Float32Array } {
  if (!cachedHann4096) {
    const win = new Float32Array(SCNET_N_FFT);
    const winSq = new Float32Array(SCNET_N_FFT);
    const step = (Math.PI * 2) / SCNET_N_FFT;
    for (let i = 0; i < SCNET_N_FFT; i++) {
      const w = 0.5 - 0.5 * Math.cos(step * i);
      win[i] = w;
      winSq[i] = w * w;
    }
    cachedHann4096 = { win, winSq };
  }
  return cachedHann4096;
}

function reflectIdx(i: number, n: number): number {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let idx = i % period;
  if (idx < 0) idx += period;
  return idx < n ? idx : period - idx;
}

function stftHannInto(
  x: Float32Array,
  T: number,
  reOut: Float32Array,
  imOut: Float32Array
): void {
  const N = x.length;
  const pad = SCNET_N_FFT >> 1;
  const { win } = getHann4096();
  const fft = getFastRealFft(SCNET_N_FFT);
  const frame = new Float32Array(SCNET_N_FFT);
  const fRe = new Float32Array(SCNET_BINS);
  const fIm = new Float32Array(SCNET_BINS);

  for (let t = 0; t < T; t++) {
    const pos = t * SCNET_HOP - pad;
    if (pos < 0 || pos + SCNET_N_FFT > N) {
      for (let i = 0; i < SCNET_N_FFT; i++) {
        frame[i] = x[reflectIdx(pos + i, N)] * win[i];
      }
    } else {
      for (let i = 0; i < SCNET_N_FFT; i++) {
        frame[i] = x[pos + i] * win[i];
      }
    }
    fft.forward(frame, fRe, fIm);
    const base = t * SCNET_BINS;
    reOut.set(fRe, base);
    imOut.set(fIm, base);
  }
}

function istftHann(reIn: Float32Array, imIn: Float32Array, T: number, N: number): Float32Array {
  const pad = SCNET_N_FFT >> 1;
  const outLen = (T - 1) * SCNET_HOP + SCNET_N_FFT;
  const { win, winSq } = getHann4096();
  const fft = getFastRealFft(SCNET_N_FFT);
  const fRe = new Float32Array(SCNET_BINS);
  const fIm = new Float32Array(SCNET_BINS);
  const timeOut = new Float32Array(SCNET_N_FFT);
  const ola = new Float32Array(outLen);
  const env = new Float32Array(outLen);

  for (let t = 0; t < T; t++) {
    const base = t * SCNET_BINS;
    fRe.set(reIn.subarray(base, base + SCNET_BINS));
    fIm.set(imIn.subarray(base, base + SCNET_BINS));
    fft.inverse(fRe, fIm, timeOut);
    const pos = t * SCNET_HOP;
    for (let i = 0; i < SCNET_N_FFT; i++) {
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
 * SCNet (Sparse Compression Network, INT8) vocal separation with `@audio/neural-separate`'s
 * complex STFT contract (`window='ones'`, `scale=1/sqrt(n)`, whole-chunk mean/std standardization)
 * followed by Hann-windowed 4-band Posterior Wiener + M/S bleed cleanup.
 */
export async function separateScnetChunk(
  channelData: Float32Array[],
  opts: {
    session: OrtSession;
    sampleRate?: number;
    wienerKnee?: number;
    wienerGamma?: number;
    wienerFloor?: number;
    onProgress?: (chunk: number, total: number) => void;
  }
): Promise<Float32Array[]> {
  const numCh = channelData.length;
  if (numCh === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const stereo = numCh >= 2 ? [channelData[0], channelData[1]] : [channelData[0], channelData[0]];
  let mean = 0;
  const totalCount = 2 * N;
  for (let c = 0; c < 2; c++) {
    const arr = stereo[c];
    for (let i = 0; i < N; i++) mean += arr[i];
  }
  mean /= totalCount;
  let variance = 0;
  for (let c = 0; c < 2; c++) {
    const arr = stereo[c];
    for (let i = 0; i < N; i++) {
      const d = arr[i] - mean;
      variance += d * d;
    }
  }
  const std = Math.sqrt(variance / totalCount) + 1e-8;
  const norm = stereo.map((src) => {
    const dst = new Float32Array(N);
    for (let i = 0; i < N; i++) dst[i] = (src[i] - mean) / std;
    return dst;
  });

  const dimT = opts.session.inputs?.[0]?.dims?.[3];
  const T = typeof dimT === "number" && dimT >= 32 && dimT % 2 === 0 ? dimT : SCNET_DEFAULT_FRAMES;
  const L = (T - 1) * SCNET_HOP;
  const step = Math.max(SCNET_HOP, Math.floor(L * 0.75));
  const fade = Math.max(SCNET_HOP, Math.min(Math.floor(L * 0.15), Math.floor((L - step) / 2)));
  const border = Math.min(L - step, Math.floor(L * 0.25));
  const wide = border > 0 && N > 2 * border;
  const x = wide
    ? norm.map((c) => {
        const padded = new Float32Array(N + 2 * border);
        for (let i = 0; i < padded.length; i++) padded[i] = c[reflectIdx(i - border, N)];
        return padded;
      })
    : norm;

  const M = x[0].length;
  const starts: number[] = [];
  for (let s = 0; ; s += step) {
    starts.push(s);
    if (s + L >= M) break;
  }
  if (starts.length >= 2 && starts[starts.length - 1] + L > M && M >= L) {
    starts[starts.length - 1] = M - L;
  }

  const outCount = numCh === 1 ? 1 : 2;
  const acc = Array.from({ length: outCount }, () => new Float64Array(M));
  const wSum = new Float64Array(M);
  const env = getScnetEnvelope(T);
  const fft = getFastRealFft(SCNET_N_FFT);
  const frameTime = new Float32Array(SCNET_N_FFT);
  const fRe = new Float32Array(SCNET_BINS);
  const fIm = new Float32Array(SCNET_BINS);
  const mixSpec = new Float32Array(4 * SCNET_BINS * T);
  const pad = SCNET_N_FFT >> 1;
  const olaLen = (T - 1) * SCNET_HOP + SCNET_N_FFT;
  const ola = new Float32Array(olaLen);
  const inName = opts.session.inputs?.[0]?.name ?? "mix_spec";
  const outName = opts.session.outputs?.[0]?.name ?? "stems_spec";
  const outC = opts.session.outputs?.[0]?.dims?.[1];
  const unscale = 1 / SCNET_SCALE;

  for (let k = 0; k < starts.length; k++) {
    opts.onProgress?.(k + 1, starts.length);
    const start = starts[k];
    const len = Math.min(L, M - start);
    const reflect = len > 1;

    for (let ch = 0; ch < 2; ch++) {
      const src = x[ch];
      const seg = new Float32Array(L);
      for (let i = 0; i < L; i++) {
        seg[i] = i < len ? src[start + i] : reflect ? src[start + reflectIdx(i, len)] : 0;
      }
      const zr = mixSpec.subarray(2 * ch * SCNET_BINS * T);
      const zi = mixSpec.subarray((2 * ch + 1) * SCNET_BINS * T);
      for (let t = 0; t < T; t++) {
        const pos = t * SCNET_HOP - pad;
        for (let i = 0; i < SCNET_N_FFT; i++) frameTime[i] = seg[reflectIdx(pos + i, L)];
        fft.forward(frameTime, fRe, fIm);
        for (let f = 0; f < SCNET_BINS; f++) {
          const ftIdx = f * T + t;
          zr[ftIdx] = fRe[f] * SCNET_SCALE;
          zi[ftIdx] = fIm[f] * SCNET_SCALE;
        }
      }
    }

    const stemsOut = Array.from({ length: outCount }, () => new Float32Array(L));
    await opts.session.runWithConsumer(
      { [inName]: { data: mixSpec, dims: [1, 4, SCNET_BINS, T], type: "float32" } },
      (outputs) => {
        const outTensor = outputs[outName] ?? outputs[Object.keys(outputs)[0]];
        const z = outTensor?.data as Float32Array;
        const isVocalOnly =
          outC === 4 || outTensor?.dims?.[1] === 4 || (outC !== 16 && z.length === 4 * SCNET_BINS * T);
        const vocalIdx = isVocalOnly ? 0 : SCNET_VOCAL_STEM_IDX;

        for (let ch = 0; ch < outCount; ch++) {
          const chBase = 2 * (vocalIdx * 2 + ch) * SCNET_BINS * T;
          ola.fill(0);
          for (let t = 0; t < T; t++) {
            for (let f = 0; f < SCNET_BINS; f++) {
              const ftIdx = f * T + t;
              fRe[f] = z[chBase + ftIdx] * unscale;
              fIm[f] = z[chBase + SCNET_BINS * T + ftIdx] * unscale;
            }
            fft.inverse(fRe, fIm, frameTime);
            const pos = t * SCNET_HOP;
            for (let i = 0; i < SCNET_N_FFT; i++) ola[pos + i] += frameTime[i];
          }
          const dst = stemsOut[ch];
          for (let i = 0; i < L; i++) {
            const e = env[pad + i];
            dst[i] = e > 1e-8 ? ola[pad + i] / e : 0;
          }
        }
      }
    );

    for (let i = 0; i < len; i++) {
      let w = 1;
      if (k > 0 && fade > 1 && i < fade) w = i / (fade - 1);
      if (k < starts.length - 1 && fade > 1 && i >= L - fade) {
        w = Math.min(w, (L - 1 - i) / (fade - 1));
      }
      wSum[start + i] += w;
      for (let ch = 0; ch < outCount; ch++) {
        acc[ch][start + i] += stemsOut[ch][i] * w;
      }
    }
  }

  const off = wide ? border : 0;
  let res: Float32Array[] = acc.map((a) => {
    const out = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const ws = wSum[i + off];
      out[i] = ws > 1e-8 ? (a[i + off] / ws) * std : 0;
    }
    return out;
  });

  const wienerKnee = opts.wienerKnee ?? 0.45;
  if (wienerKnee > 0 && N >= SCNET_N_FFT) {
    const Tw = 1 + Math.floor(N / SCNET_HOP);
    const specLen = Tw * SCNET_BINS;
    const isMono = numCh === 1;
    const mixReL = new Float32Array(specLen);
    const mixImL = new Float32Array(specLen);
    const outReL = new Float32Array(specLen);
    const outImL = new Float32Array(specLen);
    stftHannInto(channelData[0], Tw, mixReL, mixImL);
    stftHannInto(res[0], Tw, outReL, outImL);

    const mixReR = isMono ? null : new Float32Array(specLen);
    const mixImR = isMono ? null : new Float32Array(specLen);
    const outReR = isMono ? null : new Float32Array(specLen);
    const outImR = isMono ? null : new Float32Array(specLen);
    if (!isMono) {
      stftHannInto(channelData[1], Tw, mixReR!, mixImR!);
      stftHannInto(res[1], Tw, outReR!, outImR!);
    }

    applyMultiBandWienerInPlace(
      mixReL, mixImL, mixReR, mixImR,
      outReL, outImL, outReR, outImR,
      Tw, SCNET_BINS, isMono,
      createWienerBuffers(Tw, SCNET_BINS),
      {
        wienerKnee,
        wienerGamma: opts.wienerGamma ?? 1.5,
        wienerFloor: opts.wienerFloor ?? 0.01,
        sampleRate: opts.sampleRate ?? 44100,
        nFft: SCNET_N_FFT,
        multiBandWiener: true,
        midSideSuppress: true,
      }
    );

    res = isMono
      ? [istftHann(outReL, outImL, Tw, N)]
      : [istftHann(outReL, outImL, Tw, N), istftHann(outReR!, outImR!, Tw, N)];
  }

  return res;
}
