/// <reference lib="webworker" />
import separate, { models, REVISIONS } from "@audio/neural-separate";
import { mixAndNormalizeStems } from "../lib/audioMath.ts";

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

      const runSeparate = async (device: "webgpu" | "wasm") => {
        let resolvedWasmPaths: string | { mjs: string; wasm: string } = wasmPrefix;
        let revokeBlob: (() => void) | null = null;
        if (device === "webgpu") {
          const wg = await resolveWebGpuWasmPaths(msg.baseUrl);
          resolvedWasmPaths = { mjs: wg.mjs, wasm: wg.wasm };
          revokeBlob = wg.revoke;
        }
        try {
          return await separate(msg.channelData, {
            sampleRate: msg.sampleRate,
            model: msg.model,
            device,
            weights: `${msg.baseUrl}models/`,
            wasmPaths: resolvedWasmPaths,
            progress: ({ chunk, totalChunks }) => {
              const pct = 22 + Math.round((chunk / Math.max(1, totalChunks)) * 64);
              self.postMessage({
                type: "progress",
                id: msg.id,
                pct,
                detail: `Separating chunk ${chunk}/${totalChunks} (${msg.model.toUpperCase()} · ${device.toUpperCase()})...`,
              });
            },
          });
        } finally {
          revokeBlob?.();
        }
      };

      let sepResult;
      try {
        sepResult = await runSeparate(backendUsed);
      } catch (err) {
        if (backendUsed === "webgpu") {
          backendUsed = "wasm";
          self.postMessage({
            type: "progress",
            id: msg.id,
            pct: 25,
            detail: "WebGPU fallback to WASM CPU...",
          });
          sepResult = await runSeparate("wasm");
        } else {
          throw err;
        }
      }

      const dialogue = sepResult.stems.dialogue;
      const effects = sepResult.stems.effects ?? null;
      const cleanChannels = mixAndNormalizeStems(dialogue, effects, {
        preset: msg.preset,
        sfxGain: msg.sfxGain,
        loudnorm: msg.loudnorm,
      });

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const transfers = cleanChannels.map((c) => c.buffer);
      self.postMessage(
        {
          type: "done",
          id: msg.id,
          channelData: cleanChannels,
          sampleRate: sepResult.sampleRate,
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
