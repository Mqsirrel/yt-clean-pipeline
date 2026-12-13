import { getFastRealFft } from "./fastFft.ts";
import { createOrtSession, type OrtSession } from "./ortSession.ts";
import { applyMultiBandWienerInPlace, createWienerBuffers } from "./spectralClean.ts";

const ROFORMER_N_FFT = 2048;
const ROFORMER_HOP = 441;
const ROFORMER_BINS = (ROFORMER_N_FFT >> 1) + 1; // 1025
const ROFORMER_FRAMES = 801;
const ROFORMER_SEGMENT = (ROFORMER_FRAMES - 1) * ROFORMER_HOP; // 352800 (8.0s @ 44.1kHz)
const ROFORMER_STEP = Math.floor(ROFORMER_SEGMENT * 0.5);
const ROFORMER_FADE = Math.floor(ROFORMER_SEGMENT * 0.1);

export interface RoformerSessionHandle {
  session: OrtSession;
  backendName: "subgroup-webgpu" | "ort-webgpu";
  free: () => void;
}

let cachedHann2048: { win: Float32Array; winSq: Float32Array; env: Float32Array } | null = null;
function getHannTables(): { win: Float32Array; winSq: Float32Array; env: Float32Array } {
  if (!cachedHann2048) {
    const win = new Float32Array(ROFORMER_N_FFT);
    const winSq = new Float32Array(ROFORMER_N_FFT);
    const step = (Math.PI * 2) / ROFORMER_N_FFT;
    for (let i = 0; i < ROFORMER_N_FFT; i++) {
      const w = 0.5 - 0.5 * Math.cos(step * i);
      win[i] = w;
      winSq[i] = w * w;
    }
    const envLen = (ROFORMER_FRAMES - 1) * ROFORMER_HOP + ROFORMER_N_FFT;
    const env = new Float32Array(envLen);
    for (let t = 0; t < ROFORMER_FRAMES; t++) {
      const pos = t * ROFORMER_HOP;
      for (let i = 0; i < ROFORMER_N_FFT; i++) env[pos + i] += winSq[i];
    }
    cachedHann2048 = { win, winSq, env };
  }
  return cachedHann2048;
}

function reflectIdx(i: number, n: number): number {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let idx = i % period;
  if (idx < 0) idx += period;
  return idx < n ? idx : period - idx;
}

async function fetchVerifiedArrayBuffer(url: string): Promise<Uint8Array> {
  const res = await fetch(url, { mode: "same-origin" });
  const ct = res.headers.get("content-type") || "";
  if (!res.ok || ct.includes("text/html")) {
    throw new Error(`RoFormer asset fetch failed (${res.status}) for ${url}`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

/**
 * Load desktop WebGPU Mel-Band RoFormer lazily:
 * 1) Prefer custom subgroup-matrix WebGPU engine from `@audio/neural-separate/roformer.js` when GPU supports it.
 * 2) Fallback to ORT WebGPU (`mel-roformer.fp16.onnx`) proxied via same-origin `/models/roformer/`.
 */
export async function createDesktopRoformerSession(
  baseUrl: string,
  onProgress?: (pct: number, message?: string) => void
): Promise<RoformerSessionHandle> {
  const cleanBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  try {
    // Dynamic import stays isolated inside desktop-roformer lazy chunk (never precached on mobile)
    // @ts-expect-error @audio/neural-separate/roformer.js has no bundled .d.ts declaration
    const mod = (await import("@audio/neural-separate/roformer.js")) as {
      gpu: () => Promise<unknown | null>;
      engine: (meta: unknown, bytes: Uint8Array, device?: unknown | null) => Promise<{
        inputs: Array<{ name: string; dims: number[] }>;
        outputs: Array<{ name: string; dims: number[] }>;
        run: (feeds: Record<string, { data: Float32Array; dims: number[] }>) => Promise<Record<string, { data: Float32Array }>>;
        free?: () => void;
      } | null>;
    };
    const gpuDev = await mod.gpu();
    if (gpuDev) {
      onProgress?.(20, "Downloading Mel-Band RoFormer WebGPU kernels");
      const metaRes = await fetch(`${cleanBase}models/roformer/mel-roformer.engine.json`, { mode: "same-origin" });
      if (metaRes.ok) {
        const meta = await metaRes.json();
        const binBytes = await fetchVerifiedArrayBuffer(`${cleanBase}models/roformer/mel-roformer.engine.bin`);
        onProgress?.(85, "Compiling subgroup-matrix WebGPU shaders");
        const eng = await mod.engine(meta, binBytes, gpuDev);
        if (eng) {
          const fakeSession: OrtSession = {
            backend: "webgpu",
            inputs: eng.inputs.map((i) => ({ name: i.name, dims: i.dims, type: "float32" })),
            outputs: eng.outputs.map((o) => ({ name: o.name, dims: o.dims, type: "float32" })),
            async run(feeds) {
              const mapped: Record<string, { data: Float32Array; dims: number[] }> = {};
              for (const [k, v] of Object.entries(feeds)) {
                mapped[k] = { data: v.data as Float32Array, dims: [...v.dims] };
              }
              const res = await eng.run(mapped);
              const out: Record<string, { data: Float32Array; dims: number[]; type: "float32" }> = {};
              for (const [k, v] of Object.entries(res)) {
                out[k] = { data: v.data, dims: [...eng.outputs[0].dims], type: "float32" };
              }
              return out;
            },
            async runWithConsumer(feeds, consumer) {
              const out = await this.run(feeds);
              return consumer(out);
            },
            free() {
              eng.free?.();
            },
          };
          return { session: fakeSession, backendName: "subgroup-webgpu", free: () => eng.free?.() };
        }
      }
    }
  } catch {
    // Fallback cleanly to ORT WebGPU FP16 ONNX session
  }

  onProgress?.(25, "Downloading Mel-Band RoFormer (FP16)");
  const onnxBytes = await fetchVerifiedArrayBuffer(`${cleanBase}models/roformer/mel-roformer.fp16.onnx`);
  onProgress?.(85, "Initializing Mel-Band RoFormer WebGPU session");
  const ortSess = await createOrtSession(onnxBytes, {
    backend: "webgpu",
    threads: 1,
    sessionOptions: { graphOptimizationLevel: "all", enableMemPattern: true },
    webgpuOptions: { preferredLayout: "NCHW", validationMode: "disabled" },
  });
  return { session: ortSess, backendName: "ort-webgpu", free: () => ortSess.free() };
}

/**
 * Run desktop WebGPU Mel-Band RoFormer over a stereo/mono chunk with overlap-add + light Wiener cleanup.
 */
export async function separateRoformerChunk(
  channelData: Float32Array[],
  session: OrtSession,
  opts: { sampleRate?: number; wienerKnee?: number; onProgress?: (chunk: number, total: number) => void } = {}
): Promise<Float32Array[]> {
  const numCh = channelData.length;
  if (numCh === 0) return [];
  const N = channelData[0].length;
  if (N === 0) return channelData.map(() => new Float32Array(0));

  const stereo = numCh >= 2 ? [channelData[0], channelData[1]] : [channelData[0], channelData[0]];
  const L = ROFORMER_SEGMENT;
  const T = ROFORMER_FRAMES;
  const step = ROFORMER_STEP;
  const border = L - step;
  const wide = N > 2 * border;
  const x = wide
    ? stereo.map((c) => {
        const padded = new Float32Array(N + 2 * border);
        for (let i = 0; i < padded.length; i++) padded[i] = c[reflectIdx(i - border, N)];
        return padded;
      })
    : stereo;

  const M = x[0].length;
  const starts: number[] = [];
  for (let s = 0; ; s += step) {
    starts.push(s);
    if (s + L >= M) break;
  }

  const acc = [new Float64Array(M), new Float64Array(M)];
  const wSum = new Float64Array(M);
  const { win, env } = getHannTables();
  const fft = getFastRealFft(ROFORMER_N_FFT);
  const frameTime = new Float32Array(ROFORMER_N_FFT);
  const fRe = new Float32Array(ROFORMER_BINS);
  const fIm = new Float32Array(ROFORMER_BINS);
  const mixSpec = new Float32Array(4 * ROFORMER_BINS * T);
  const mixReL = new Float32Array(ROFORMER_BINS * T);
  const mixImL = new Float32Array(ROFORMER_BINS * T);
  const mixReR = new Float32Array(ROFORMER_BINS * T);
  const mixImR = new Float32Array(ROFORMER_BINS * T);
  const outReL = new Float32Array(ROFORMER_BINS * T);
  const outImL = new Float32Array(ROFORMER_BINS * T);
  const outReR = new Float32Array(ROFORMER_BINS * T);
  const outImR = new Float32Array(ROFORMER_BINS * T);
  const wienerBufs = createWienerBuffers(T, ROFORMER_BINS);
  const pad = ROFORMER_N_FFT >> 1;
  const olaLen = (T - 1) * ROFORMER_HOP + ROFORMER_N_FFT;
  const ola = new Float32Array(olaLen);
  const inName = session.inputs?.[0]?.name ?? "mix_spec";
  const outName = session.outputs?.[0]?.name ?? "stems_spec";

  for (let k = 0; k < starts.length; k++) {
    opts.onProgress?.(k + 1, starts.length);
    const start = starts[k];
    const len = Math.min(L, M - start);
    const reflect = len > L / 2;

    for (let ch = 0; ch < 2; ch++) {
      const src = x[ch];
      const seg = new Float32Array(L);
      for (let i = 0; i < L; i++) {
        seg[i] = i < len ? src[start + i] : reflect ? src[start + reflectIdx(i, len)] : 0;
      }
      const zr = mixSpec.subarray(2 * ch * ROFORMER_BINS * T);
      const zi = mixSpec.subarray((2 * ch + 1) * ROFORMER_BINS * T);
      for (let t = 0; t < T; t++) {
        const pos = t * ROFORMER_HOP - pad;
        for (let i = 0; i < ROFORMER_N_FFT; i++) frameTime[i] = seg[reflectIdx(pos + i, L)] * win[i];
        fft.forward(frameTime, fRe, fIm);
        for (let f = 0; f < ROFORMER_BINS; f++) {
          const ftIdx = f * T + t;
          zr[ftIdx] = fRe[f];
          zi[ftIdx] = fIm[f];
        }
      }
    }

    const stemsOut = [new Float32Array(L), new Float32Array(L)];
    await session.runWithConsumer(
      { [inName]: { data: mixSpec, dims: [1, 4, ROFORMER_BINS, T], type: "float32" } },
      (outputs) => {
        const z = (outputs[outName] ?? outputs[Object.keys(outputs)[0]])?.data as Float32Array;
        // Transpose [F, T] -> [T, F] for optional light Wiener smoothing + iSTFT
        for (let t = 0; t < T; t++) {
          const tfBase = t * ROFORMER_BINS;
          for (let f = 0; f < ROFORMER_BINS; f++) {
            const ftIdx = f * T + t;
            mixReL[tfBase + f] = mixSpec[ftIdx];
            mixImL[tfBase + f] = mixSpec[ROFORMER_BINS * T + ftIdx];
            mixReR[tfBase + f] = mixSpec[2 * ROFORMER_BINS * T + ftIdx];
            mixImR[tfBase + f] = mixSpec[3 * ROFORMER_BINS * T + ftIdx];
            outReL[tfBase + f] = z[ftIdx];
            outImL[tfBase + f] = z[ROFORMER_BINS * T + ftIdx];
            outReR[tfBase + f] = z[2 * ROFORMER_BINS * T + ftIdx];
            outImR[tfBase + f] = z[3 * ROFORMER_BINS * T + ftIdx];
          }
        }
        applyMultiBandWienerInPlace(
          mixReL, mixImL, mixReR, mixImR, outReL, outImL, outReR, outImR,
          T, ROFORMER_BINS, numCh === 1, wienerBufs,
          { wienerKnee: opts.wienerKnee ?? 0.25, wienerGamma: 1.15, wienerFloor: 0.04, sampleRate: opts.sampleRate ?? 44100, nFft: ROFORMER_N_FFT, multiBandWiener: true, midSideSuppress: true }
        );

        for (let ch = 0; ch < 2; ch++) {
          ola.fill(0);
          const re = ch === 0 ? outReL : outReR;
          const im = ch === 0 ? outImL : outImR;
          for (let t = 0; t < T; t++) {
            const tfBase = t * ROFORMER_BINS;
            fRe.set(re.subarray(tfBase, tfBase + ROFORMER_BINS));
            fIm.set(im.subarray(tfBase, tfBase + ROFORMER_BINS));
            fft.inverse(fRe, fIm, frameTime);
            const pos = t * ROFORMER_HOP;
            for (let i = 0; i < ROFORMER_N_FFT; i++) ola[pos + i] += frameTime[i] * win[i];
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
      if (k > 0 && i < ROFORMER_FADE) w = i / (ROFORMER_FADE - 1);
      if (k < starts.length - 1 && i >= L - ROFORMER_FADE) w = Math.min(w, (L - 1 - i) / (ROFORMER_FADE - 1));
      wSum[start + i] += w;
      acc[0][start + i] += stemsOut[0][i] * w;
      acc[1][start + i] += stemsOut[1][i] * w;
    }
  }

  const off = wide ? border : 0;
  const res: Float32Array[] = [];
  for (let ch = 0; ch < (numCh === 1 ? 1 : 2); ch++) {
    const out = new Float32Array(N);
    const a = acc[ch];
    for (let i = 0; i < N; i++) {
      const ws = wSum[i + off];
      out[i] = ws > 1e-8 ? a[i + off] / ws : 0;
    }
    res.push(out);
  }
  return res;
}
