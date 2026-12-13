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
  chunkAction?: "passthrough" | "mute" | "separate";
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

export interface OfflineClientOptions {
  workerFactory?: () => Worker;
  getBaseUrl?: () => string;
}

/**
 * RPC client for separator.worker.ts with strict per-request correlation IDs.
 */
export class OfflineSeparatorClient {
  private worker: Worker | null = null;
  private counter = 0;
  private readonly workerFactory?: () => Worker;
  private readonly baseUrlOverride?: () => string;

  constructor(opts: OfflineClientOptions = {}) {
    this.workerFactory = opts.workerFactory;
    this.baseUrlOverride = opts.getBaseUrl;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = this.workerFactory
        ? this.workerFactory()
        : new Worker(new URL("../workers/separator.worker.ts", import.meta.url), {
            type: "module",
          });
    }
    return this.worker;
  }

  private getBaseUrl(): string {
    if (this.baseUrlOverride) return this.baseUrlOverride();
    return new URL("./", window.location.href).href;
  }

  private request<T>(opts: {
    id: string;
    payload: Record<string, unknown>;
    transfers?: Transferable[];
    signal?: AbortSignal;
    timeoutMs?: number;
    onTimeoutValue?: T;
    errorMessage?: string;
    onMessage: (
      data: Record<string, unknown>,
      resolve: (val: T) => void,
      reject: (err: Error) => void
    ) => void;
  }): Promise<T> {
    if (opts.signal?.aborted) {
      return Promise.reject(new Error("Cancelled"));
    }

    const worker = this.ensureWorker();
    const { id } = opts;

    return new Promise<T>((resolve, reject) => {
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | null = null;

      const cleanup = () => {
        if (timer !== null) {
          globalThis.clearTimeout(timer);
          timer = null;
        }
        opts.signal?.removeEventListener("abort", onAbort);
        worker.removeEventListener("message", onMsg);
        worker.removeEventListener("error", onErr);
      };

      const finishResolve = (val: T) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(val);
      };

      const finishReject = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };

      const onAbort = () => {
        cleanup();
        if (!settled) {
          settled = true;
          this.worker?.terminate();
          this.worker = null;
          reject(new Error("Cancelled"));
        }
      };

      const onErr = (err: ErrorEvent) => {
        finishReject(new Error(err.message || opts.errorMessage || "Worker crashed"));
      };

      const onMsg = (ev: MessageEvent) => {
        const d = ev.data as Record<string, unknown> | undefined;
        if (!d || d.id !== id) return;
        if (d.type === "error") {
          finishReject(
            new Error(
              typeof d.message === "string" && d.message
                ? d.message
                : opts.errorMessage || "Worker request failed"
            )
          );
          return;
        }
        opts.onMessage(d, finishResolve, finishReject);
      };

      if (opts.timeoutMs !== undefined) {
        timer = globalThis.setTimeout(() => {
          if (opts.onTimeoutValue !== undefined) {
            finishResolve(opts.onTimeoutValue);
          } else {
            finishReject(new Error("Worker request timed out"));
          }
        }, opts.timeoutMs);
      }

      opts.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMsg);
      worker.addEventListener("error", onErr);
      if (opts.transfers && opts.transfers.length > 0) {
        worker.postMessage({ ...opts.payload, id }, opts.transfers);
      } else {
        worker.postMessage({ ...opts.payload, id });
      }
    });
  }

  async checkCache(): Promise<CacheCheckResult> {
    const id = `cache_${++this.counter}`;
    return this.request<CacheCheckResult>({
      id,
      payload: { type: "check_cache" },
      errorMessage: "Worker error",
      onMessage: (d, resolve) => {
        if (d.type === "cache_status") {
          resolve(d.status as CacheCheckResult);
        }
      },
    });
  }

  async prefetch(
    model: OfflineModelId,
    onProgress?: (loaded: number, total: number | null) => void
  ): Promise<CacheCheckResult> {
    const id = `prefetch_${++this.counter}`;
    return this.request<CacheCheckResult>({
      id,
      payload: { type: "prefetch", model },
      errorMessage: "Prefetch worker error",
      onMessage: (d, resolve) => {
        if (d.type === "prefetch_progress" && d.model === model) {
          onProgress?.(d.loaded as number, (d.total as number | null) ?? null);
        } else if (d.type === "cache_status") {
          resolve(d.status as CacheCheckResult);
        }
      },
    });
  }

  async releaseSession(): Promise<void> {
    if (!this.worker) return;
    const id = `rel_${++this.counter}`;
    await this.request<void>({
      id,
      payload: { type: "release_session" },
      timeoutMs: 1000,
      onTimeoutValue: undefined,
      onMessage: (d, resolve) => {
        if (d.type === "session_released") {
          resolve();
        }
      },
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
    vadGate?: boolean;
    smartBypass?: boolean;
    voicePolish?: boolean;
    prevHadMusic?: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam?: boolean;
    forceSingleThread?: boolean;
    onStage?: (info: OfflineStageEvent) => void;
    signal?: AbortSignal;
  }): Promise<OfflineChunkResult> {
    const id = `chk_${++this.counter}`;
    const transfers = params.channelData.map((c) => c.buffer);
    return this.request<OfflineChunkResult>({
      id,
      transfers,
      signal: params.signal,
      errorMessage: "Chunk separation failed",
      payload: {
        type: "separate_chunk",
        channelData: params.channelData,
        sampleRate: params.sampleRate,
        model: params.model,
        preset: params.preset,
        sfxGain: params.sfxGain,
        loudnorm: Boolean(params.loudnorm),
        postCleanup: params.postCleanup ?? true,
        vadGate: params.vadGate ?? true,
        smartBypass: params.smartBypass ?? true,
        voicePolish: params.voicePolish ?? false,
        prevHadMusic: Boolean(params.prevHadMusic),
        denoiseTta: Boolean(params.denoiseTta),
        cascadeSpleeter: Boolean(params.cascadeSpleeter),
        lowRam: params.lowRam,
        forceSingleThread: params.forceSingleThread,
        baseUrl: this.getBaseUrl(),
      },
      onMessage: (d, resolve) => {
        if (d.type === "stage") {
          params.onStage?.(extractStageEvent(d));
        } else if (d.type === "chunk_done") {
          resolve({
            channelData: d.channelData as Float32Array[],
            sampleRate: d.sampleRate as number,
            backendUsed: d.backendUsed as "webgpu" | "wasm",
            chunkAction: d.chunkAction as "passthrough" | "mute" | "separate" | undefined,
          });
        }
      },
    });
  }

  async separate(params: {
    channelData: Float32Array[];
    sampleRate: number;
    model: OfflineModelId;
    preset: "speech_sfx" | "speech_only";
    sfxGain: number;
    loudnorm: boolean;
    vadGate?: boolean;
    smartBypass?: boolean;
    voicePolish?: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam?: boolean;
    forceSingleThread?: boolean;
    onStage?: (info: OfflineStageEvent) => void;
    onProgress?: (pct: number, detail: string) => void;
    signal?: AbortSignal;
  }): Promise<OfflineSeparateResult> {
    const id = `sep_${++this.counter}`;
    const transfers = params.channelData.map((c) => c.buffer);
    return this.request<OfflineSeparateResult>({
      id,
      transfers,
      signal: params.signal,
      errorMessage: "Offline separation failed",
      payload: {
        type: "separate",
        channelData: params.channelData,
        sampleRate: params.sampleRate,
        model: params.model,
        preset: params.preset,
        sfxGain: params.sfxGain,
        loudnorm: params.loudnorm,
        vadGate: params.vadGate ?? true,
        smartBypass: params.smartBypass ?? true,
        voicePolish: params.voicePolish ?? false,
        denoiseTta: Boolean(params.denoiseTta),
        cascadeSpleeter: Boolean(params.cascadeSpleeter),
        lowRam: params.lowRam,
        forceSingleThread: params.forceSingleThread,
        baseUrl: this.getBaseUrl(),
      },
      onMessage: (d, resolve) => {
        if (d.type === "stage") {
          params.onStage?.(extractStageEvent(d));
        } else if (d.type === "progress") {
          params.onProgress?.(d.pct as number, d.detail as string);
        } else if (d.type === "done") {
          resolve({
            channelData: d.channelData as Float32Array[],
            sampleRate: d.sampleRate as number,
            modelUsed: d.modelUsed as string,
            backendUsed: d.backendUsed as "webgpu" | "wasm",
            elapsedSec: d.elapsedSec as number,
          });
        }
      },
    });
  }
}

function extractStageEvent(d: Record<string, unknown>): OfflineStageEvent {
  return {
    stage: d.stage as string,
    backend: d.backend as string | undefined,
    threads: d.threads as number | undefined,
    loadMs: d.loadMs as number | undefined,
    modelVariant: d.modelVariant as string | undefined,
    fallbackFrom: d.fallbackFrom as string | undefined,
    fallbackTo: d.fallbackTo as string | undefined,
    reason: d.reason as string | undefined,
  };
}

export const offlineClient = new OfflineSeparatorClient();
