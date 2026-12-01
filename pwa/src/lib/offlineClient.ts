import type { CacheCheckResult, OfflineModelId } from "../workers/separator.worker.ts";

export interface OfflineSeparateResult {
  channelData: Float32Array[];
  sampleRate: number;
  modelUsed: string;
  backendUsed: "webgpu" | "wasm";
  elapsedSec: number;
}

export interface OfflineChunkResult {
  channelData: Float32Array[];
  sampleRate: number;
  backendUsed: "webgpu" | "wasm";
}

export interface OfflineStageEvent {
  stage: string;
  backend?: string;
  threads?: number;
  loadMs?: number;
  modelVariant?: string;
  fallbackFrom?: string;
  fallbackTo?: string;
  reason?: string;
}

class OfflineSeparatorClient {
  private worker: Worker | null = null;
  private counter = 0;

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL("../workers/separator.worker.ts", import.meta.url),
        { type: "module" }
      );
    }
    return this.worker;
  }

  private getBaseUrl(): string {
    return new URL("./", window.location.href).href;
  }

  async checkCache(): Promise<CacheCheckResult> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      const onMsg = (ev: MessageEvent) => {
        if (ev.data?.type === "cache_status") {
          cleanup();
          resolve(ev.data.status as CacheCheckResult);
        } else if (ev.data?.type === "error" && !ev.data?.id) {
          cleanup();
          reject(new Error(ev.data.message));
        }
      };
      const onErr = (err: ErrorEvent) => {
        cleanup();
        reject(new Error(err.message || "Worker error"));
      };
      const cleanup = () => {
        worker.removeEventListener("message", onMsg);
        worker.removeEventListener("error", onErr);
      };
      worker.addEventListener("message", onMsg);
      worker.addEventListener("error", onErr);
      worker.postMessage({ type: "check_cache" });
    });
  }

  async prefetch(
    model: OfflineModelId,
    onProgress?: (loaded: number, total: number | null) => void
  ): Promise<CacheCheckResult> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      let latestStatus: CacheCheckResult | null = null;
      const onMsg = (ev: MessageEvent) => {
        const d = ev.data;
        if (d?.type === "prefetch_progress" && d.model === model) {
          onProgress?.(d.loaded, d.total);
        } else if (d?.type === "cache_status") {
          latestStatus = d.status as CacheCheckResult;
          cleanup();
          resolve(latestStatus);
        } else if (d?.type === "error" && !d?.id) {
          cleanup();
          reject(new Error(d.message));
        }
      };
      const onErr = (err: ErrorEvent) => {
        cleanup();
        reject(new Error(err.message || "Prefetch worker error"));
      };
      const cleanup = () => {
        worker.removeEventListener("message", onMsg);
        worker.removeEventListener("error", onErr);
      };
      worker.addEventListener("message", onMsg);
      worker.addEventListener("error", onErr);
      worker.postMessage({ type: "prefetch", model });
    });
  }

  async releaseSession(): Promise<void> {
    const worker = this.worker;
    if (!worker) return;
    await new Promise<void>((resolve) => {
      const timer = window.setTimeout(() => {
        worker.removeEventListener("message", onMsg);
        resolve();
      }, 1000);
      const onMsg = (ev: MessageEvent) => {
        if (ev.data?.type === "session_released") {
          window.clearTimeout(timer);
          worker.removeEventListener("message", onMsg);
          resolve();
        }
      };
      worker.addEventListener("message", onMsg);
      worker.postMessage({ type: "release_session" });
    });
  }

  async separateChunk(params: {
    channelData: Float32Array[];
    sampleRate: number;
    model: OfflineModelId;
    preset: "speech_sfx" | "speech_only";
    sfxGain: number;
    loudnorm?: boolean;
    postCleanup?: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam?: boolean;
    forceSingleThread?: boolean;
    onStage?: (info: OfflineStageEvent) => void;
    signal?: AbortSignal;
  }): Promise<OfflineChunkResult> {
    if (params.signal?.aborted) {
      throw new Error("Cancelled");
    }

    const worker = this.ensureWorker();
    const id = `chk_${++this.counter}`;
    const transfers = params.channelData.map((c) => c.buffer);

    return new Promise((resolve, reject) => {
      const onAbort = () => {
        cleanup();
        this.worker?.terminate();
        this.worker = null;
        reject(new Error("Cancelled"));
      };
      const onMsg = (ev: MessageEvent) => {
        const d = ev.data;
        if (d?.id !== id) return;
        if (d.type === "stage") {
          params.onStage?.({
            stage: d.stage,
            backend: d.backend,
            threads: d.threads,
            loadMs: d.loadMs,
            modelVariant: d.modelVariant,
            fallbackFrom: d.fallbackFrom,
            fallbackTo: d.fallbackTo,
            reason: d.reason,
          });
        } else if (d.type === "chunk_done") {
          cleanup();
          resolve({
            channelData: d.channelData,
            sampleRate: d.sampleRate,
            backendUsed: d.backendUsed,
          });
        } else if (d.type === "error") {
          cleanup();
          reject(new Error(d.message || "Chunk separation failed"));
        }
      };
      const onErr = (err: ErrorEvent) => {
        cleanup();
        reject(new Error(err.message || "Worker crashed"));
      };
      const cleanup = () => {
        params.signal?.removeEventListener("abort", onAbort);
        worker.removeEventListener("message", onMsg);
        worker.removeEventListener("error", onErr);
      };
      params.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMsg);
      worker.addEventListener("error", onErr);

      worker.postMessage(
        {
          type: "separate_chunk",
          id,
          channelData: params.channelData,
          sampleRate: params.sampleRate,
          model: params.model,
          preset: params.preset,
          sfxGain: params.sfxGain,
          loudnorm: Boolean(params.loudnorm),
          postCleanup: params.postCleanup ?? true,
          denoiseTta: Boolean(params.denoiseTta),
          cascadeSpleeter: Boolean(params.cascadeSpleeter),
          lowRam: params.lowRam,
          forceSingleThread: params.forceSingleThread,
          baseUrl: this.getBaseUrl(),
        },
        transfers
      );
    });
  }

  async separate(params: {
    channelData: Float32Array[];
    sampleRate: number;
    model: OfflineModelId;
    preset: "speech_sfx" | "speech_only";
    sfxGain: number;
    loudnorm: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam?: boolean;
    forceSingleThread?: boolean;
    onStage?: (info: OfflineStageEvent) => void;
    onProgress?: (pct: number, detail: string) => void;
    signal?: AbortSignal;
  }): Promise<OfflineSeparateResult> {
    if (params.signal?.aborted) {
      throw new Error("Cancelled");
    }

    const worker = this.ensureWorker();
    const id = `sep_${++this.counter}`;
    const transfers = params.channelData.map((c) => c.buffer);

    return new Promise((resolve, reject) => {
      const onAbort = () => {
        cleanup();
        this.worker?.terminate();
        this.worker = null;
        reject(new Error("Cancelled"));
      };
      const onMsg = (ev: MessageEvent) => {
        const d = ev.data;
        if (d?.id !== id) return;
        if (d.type === "stage") {
          params.onStage?.({
            stage: d.stage,
            backend: d.backend,
            threads: d.threads,
            loadMs: d.loadMs,
            modelVariant: d.modelVariant,
            fallbackFrom: d.fallbackFrom,
            fallbackTo: d.fallbackTo,
            reason: d.reason,
          });
        } else if (d.type === "progress") {
          params.onProgress?.(d.pct, d.detail);
        } else if (d.type === "done") {
          cleanup();
          resolve({
            channelData: d.channelData,
            sampleRate: d.sampleRate,
            modelUsed: d.modelUsed,
            backendUsed: d.backendUsed,
            elapsedSec: d.elapsedSec,
          });
        } else if (d.type === "error") {
          cleanup();
          reject(new Error(d.message || "Offline separation failed"));
        }
      };
      const onErr = (err: ErrorEvent) => {
        cleanup();
        reject(new Error(err.message || "Worker crashed"));
      };
      const cleanup = () => {
        params.signal?.removeEventListener("abort", onAbort);
        worker.removeEventListener("message", onMsg);
        worker.removeEventListener("error", onErr);
      };
      params.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMsg);
      worker.addEventListener("error", onErr);

      worker.postMessage(
        {
          type: "separate",
          id,
          channelData: params.channelData,
          sampleRate: params.sampleRate,
          model: params.model,
          preset: params.preset,
          sfxGain: params.sfxGain,
          loudnorm: params.loudnorm,
          denoiseTta: Boolean(params.denoiseTta),
          cascadeSpleeter: Boolean(params.cascadeSpleeter),
          lowRam: params.lowRam,
          forceSingleThread: params.forceSingleThread,
          baseUrl: this.getBaseUrl(),
        },
        transfers
      );
    });
  }
}

export const offlineClient = new OfflineSeparatorClient();
