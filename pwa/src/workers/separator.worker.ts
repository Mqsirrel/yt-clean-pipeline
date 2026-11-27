/// <reference lib="webworker" />
import separate, { models, REVISIONS } from "@audio/neural-separate";
import { crossfadeWindowInto, mixAndNormalizeStems } from "../lib/audioMath.ts";

export type OfflineModelId = "mrx" | "tiger";

export interface CacheCheckResult {
  mrx: boolean;
  tiger: boolean;
  webgpu: boolean;
}

type WorkerRequest =
  | { type: "check_cache" }
  | { type: "prefetch"; model: OfflineModelId }
  | {
      type: "separate";
      id: string;
      channelData: Float32Array[];
      sampleRate: number;
      model: OfflineModelId;
      preset: "speech_sfx" | "speech_only";
      sfxGain: number;
      loudnorm: boolean;
      baseUrl: string;
    };

const WINDOW_SEC = 60;
const OVERLAP_SEC = 2;

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function getHostedModelUrl(model: OfflineModelId): string {
  const preset = models[model];
  const rev = REVISIONS[model];
  return `https://huggingface.co/${preset.repo}/resolve/${rev}/${preset.file}`;
}

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: {
        requestAdapter: () => Promise<{
          info?: { isFallbackAdapter?: boolean; architecture?: string };
        } | null>;
      };
    };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return false;
    if (adapter.info?.isFallbackAdapter || adapter.info?.architecture === "swiftshader") {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function checkCacheStatus(): Promise<CacheCheckResult> {
  const webgpu = await hasWebGpuAdapter();
  if (typeof caches === "undefined") {
    return { mrx: false, tiger: false, webgpu };
  }
  const store = await caches.open("audio-neural");
  const [mrxHit, tigerHit] = await Promise.all([
    store.match(getHostedModelUrl("mrx")),
    store.match(getHostedModelUrl("tiger")),
  ]);
  return {
    mrx: Boolean(mrxHit),
    tiger: Boolean(tigerHit),
    webgpu,
  };
}

async function prefetchModel(model: OfflineModelId): Promise<void> {
  const url = getHostedModelUrl(model);
  const store = typeof caches !== "undefined" ? await caches.open("audio-neural") : null;
  if (store) {
    const hit = await store.match(url);
    if (hit) {
      const len = Number(hit.headers.get("content-length") || 1);
      self.postMessage({ type: "prefetch_progress", model, loaded: len, total: len });
      self.postMessage({ type: "prefetch_done", model });
      return;
    }
  }

  const res = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!res.ok) {
    throw new Error(`Failed to download ${model} (${res.status})`);
  }
  const total = Number(res.headers.get("content-length")) || null;
  const reader = res.body?.getReader?.();
  let blob: Blob;
  if (reader) {
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.length > 0) {
        chunks.push(value);
        loaded += value.length;
        self.postMessage({ type: "prefetch_progress", model, loaded, total });
      }
    }
    const parts: BlobPart[] = chunks.map(
      (c) => c.buffer.slice(c.byteOffset, c.byteOffset + c.byteLength) as ArrayBuffer
    );
    blob = new Blob(parts, { type: "application/octet-stream" });
  } else {
    blob = await res.blob();
    self.postMessage({
      type: "prefetch_progress",
      model,
      loaded: blob.size,
      total: total || blob.size,
    });
  }
  if (store) {
    await store.put(
      url,
      new Response(blob, {
        status: 200,
        statusText: "OK",
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(blob.size),
        },
      })
    );
  }
  self.postMessage({ type: "prefetch_done", model });
}

async function resolveWebGpuWasmPaths(
  baseUrl: string
): Promise<{ mjs: string; wasm: string; revoke: () => void }> {
  const ortBase = `${baseUrl}ort/`;
  const mjs = `${ortBase}ort-wasm-simd-threaded.asyncify.mjs`;
  const virtualWasmUrl = `${ortBase}ort-wasm-simd-threaded.asyncify.wasm`;

  const store = typeof caches !== "undefined" ? await caches.open("ytclean-pwa-v1") : null;
  let bytes: Uint8Array | null = null;
  if (store) {
    const hit = await store.match(virtualWasmUrl);
    if (hit) {
      bytes = new Uint8Array(await hit.arrayBuffer());
    }
  }

  if (!bytes) {
    const [r0, r1] = await Promise.all([
      fetch(`${virtualWasmUrl}.part0`),
      fetch(`${virtualWasmUrl}.part1`),
    ]);
    if (!r0.ok || !r1.ok) {
      throw new Error("Failed to load WebGPU WASM runtime chunks.");
    }
    const [b0, b1] = await Promise.all([
      r0.arrayBuffer().then((b) => new Uint8Array(b)),
      r1.arrayBuffer().then((b) => new Uint8Array(b)),
    ]);
    bytes = new Uint8Array(b0.length + b1.length);
    bytes.set(b0, 0);
    bytes.set(b1, b0.length);
    if (store) {
      const copy = new Uint8Array(bytes);
      await store
        .put(
          virtualWasmUrl,
          new Response(copy, { headers: { "Content-Type": "application/wasm" } })
        )
        .catch(() => {});
    }
  }

  const blobUrl = URL.createObjectURL(
    new Blob([bytes.buffer as ArrayBuffer], { type: "application/wasm" })
  );
  return {
    mjs,
    wasm: blobUrl,
    revoke: () => URL.revokeObjectURL(blobUrl),
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "check_cache") {
      const status = await checkCacheStatus();
      self.postMessage({ type: "cache_status", status });
      return;
    }

    if (msg.type === "prefetch") {
      await prefetchModel(msg.model);
      const status = await checkCacheStatus();
      self.postMessage({ type: "cache_status", status });
      return;
    }

    if (msg.type === "separate") {
      const t0 = performance.now();
      const wasmPrefix = `${msg.baseUrl}ort/`;
      const useWebGpu = msg.model === "tiger" && (await hasWebGpuAdapter());
      let backendUsed: "webgpu" | "wasm" = useWebGpu ? "webgpu" : "wasm";
      const targets = msg.preset === "speech_only" ? ["dialogue"] : ["dialogue", "effects"];
      const chunkOpts = msg.model === "mrx" ? { chunk: 8, overlap: 1 } : {};

      const runWindow = async (
        device: "webgpu" | "wasm",
        sliceData: Float32Array[],
        onChunkProgress: (chunk: number, totalChunks: number) => void
      ) => {
        let resolvedWasmPaths: string | { mjs: string; wasm: string } = wasmPrefix;
        let revokeBlob: (() => void) | null = null;
        if (device === "webgpu") {
          const wg = await resolveWebGpuWasmPaths(msg.baseUrl);
          resolvedWasmPaths = { mjs: wg.mjs, wasm: wg.wasm };
          revokeBlob = wg.revoke;
        }
        try {
          return await separate(sliceData, {
            sampleRate: msg.sampleRate,
            model: msg.model,
            device,
            targets,
            ...chunkOpts,
            weights: `${msg.baseUrl}models/`,
            wasmPaths: resolvedWasmPaths,
            progress: ({ chunk, totalChunks }) => onChunkProgress(chunk, totalChunks),
          });
        } finally {
          revokeBlob?.();
        }
      };

      const separateWithFallback = async (
        sliceData: Float32Array[],
        winIndex: number,
        totalWindows: number
      ) => {
        const basePct = 22 + (winIndex / totalWindows) * 64;
        const winSpan = 64 / totalWindows;
        const reportChunk = (chunk: number, totalChunks: number) => {
          const frac = (chunk - 0.5) / Math.max(1, totalChunks);
          const pct = Math.min(86, Math.round(basePct + frac * winSpan));
          self.postMessage({
            type: "progress",
            id: msg.id,
            pct,
            detail: "Removing music…",
          });
        };

        try {
          return await runWindow(backendUsed, sliceData, reportChunk);
        } catch (err) {
          if (backendUsed === "webgpu") {
            backendUsed = "wasm";
            self.postMessage({
              type: "progress",
              id: msg.id,
              pct: Math.round(basePct),
              detail: "Removing music…",
            });
            return await runWindow("wasm", sliceData, reportChunk);
          }
          throw err;
        }
      };

      const totalFrames = msg.channelData[0]?.length ?? 0;
      const numChannels = msg.channelData.length;
      const windowFrames = Math.round(WINDOW_SEC * msg.sampleRate);
      const overlapFrames = Math.round(OVERLAP_SEC * msg.sampleRate);

      let finalChannels: Float32Array[];

      if (totalFrames <= windowFrames + overlapFrames) {
        const sepResult = await separateWithFallback(msg.channelData, 0, 1);
        finalChannels = mixAndNormalizeStems(
          sepResult.stems.dialogue,
          sepResult.stems.effects ?? null,
          {
            preset: msg.preset,
            sfxGain: msg.sfxGain,
            loudnorm: msg.loudnorm,
            inPlace: true,
            postCleanup: true,
            sampleRate: msg.sampleRate,
          }
        );
      } else {
        // Bounded-RAM 60-second windowed processing so long videos never crash older iPhones
        const step = Math.max(1, windowFrames - overlapFrames);
        const starts: number[] = [];
        for (let s = 0; s < totalFrames; s += step) {
          starts.push(s);
          if (s + windowFrames >= totalFrames) break;
        }

        finalChannels = Array.from(
          { length: numChannels },
          () => new Float32Array(totalFrames)
        );

        for (let w = 0; w < starts.length; w++) {
          const start = starts[w];
          const end = Math.min(totalFrames, start + windowFrames);
          const sliceData = msg.channelData.map((ch) => ch.subarray(start, end));

          const sepResult = await separateWithFallback(sliceData, w, starts.length);
          const mixedWindow = mixAndNormalizeStems(
            sepResult.stems.dialogue,
            sepResult.stems.effects ?? null,
            {
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: false,
              inPlace: true,
              postCleanup: true,
              sampleRate: msg.sampleRate,
            }
          );

          const fadeIn = w > 0 ? overlapFrames : 0;
          const fadeOut = w < starts.length - 1 ? overlapFrames : 0;
          crossfadeWindowInto(finalChannels, mixedWindow, start, fadeIn, fadeOut);

          // Brief yield lets WebKit GC freed ONNX heap and keeps iPhone cooler + Cancel instant
          if (w < starts.length - 1) {
            await sleep(20);
          }
        }

        // Release input PCM buffers before final loudness pass
        for (let ch = 0; ch < msg.channelData.length; ch++) {
          msg.channelData[ch] = new Float32Array(0);
        }

        if (msg.loudnorm) {
          finalChannels = mixAndNormalizeStems(finalChannels, null, {
            preset: "speech_only",
            sfxGain: 0,
            loudnorm: true,
            inPlace: true,
            postCleanup: false,
            sampleRate: msg.sampleRate,
          });
        }
      }

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const transfers = finalChannels.map((c) => c.buffer);
      self.postMessage(
        {
          type: "done",
          id: msg.id,
          channelData: finalChannels,
          sampleRate: msg.sampleRate,
          modelUsed: msg.model === "tiger" ? "TIGER-DnR (INT8)" : "MRX-DnR (INT8)",
          backendUsed,
          elapsedSec,
        },
        transfers
      );
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.type === "separate" ? msg.id : undefined,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
