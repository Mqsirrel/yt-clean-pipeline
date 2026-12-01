import { logDiag } from "./diagnostics.ts";

export const LS_PENDING_CLOUD_JOB = "ytclean_pending_cloud_job_v1";
const PENDING_JOB_TTL_MS = 60 * 60 * 1000;
const MAX_OPFS_STAGE_BYTES = 350 * 1024 * 1024;
const STAGE_CHUNK_BYTES = 4 * 1024 * 1024;

export interface PendingCloudJob {
  provider?: "colab" | "hf";
  eventId: string;
  spaceUrl: string;
  jobId?: string;
  tunnelUrl?: string;
  sessionToken?: string;
  controllerUrl?: string;
  title: string;
  filename: string;
  mimeType: string;
  hasVideo: boolean;
  durationSec: number;
  preset: "speech_sfx" | "speech_only";
  dualTrack: boolean;
  opfsFileName: string | null;
  sessionHash?: string;
  tokenIndex?: number;
  createdAt: number;
}

export function savePendingCloudJob(job: PendingCloudJob): void {
  try {
    localStorage.setItem(LS_PENDING_CLOUD_JOB, JSON.stringify(job));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadPendingCloudJob(nowMs: number = Date.now()): PendingCloudJob | null {
  try {
    const raw = localStorage.getItem(LS_PENDING_CLOUD_JOB);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PendingCloudJob>;
    const hasColabFields = Boolean(parsed?.provider === "colab" && parsed.jobId && parsed.tunnelUrl && parsed.sessionToken);
    const hasHfFields = Boolean(parsed?.eventId && parsed?.spaceUrl);
    if ((!hasColabFields && !hasHfFields) || !parsed?.createdAt) {
      localStorage.removeItem(LS_PENDING_CLOUD_JOB);
      return null;
    }
    if (nowMs - parsed.createdAt > PENDING_JOB_TTL_MS) {
      const stale = parsed as PendingCloudJob;
      localStorage.removeItem(LS_PENDING_CLOUD_JOB);
      if (stale.opfsFileName) {
        void removeOpfsFile(stale.opfsFileName);
      }
      return null;
    }
    return parsed as PendingCloudJob;
  } catch {
    return null;
  }
}

export async function removeOpfsFile(fileName: string): Promise<void> {
  try {
    if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(fileName).catch(() => {});
    }
  } catch {
    // Ignore OPFS errors
  }
}

export async function clearPendingCloudJob(
  knownOpfsFileName?: string | null
): Promise<void> {
  const existing = loadPendingCloudJob();
  const toDelete = knownOpfsFileName ?? existing?.opfsFileName ?? null;
  try {
    localStorage.removeItem(LS_PENDING_CLOUD_JOB);
  } catch {
    // Ignore
  }
  if (toDelete) {
    await removeOpfsFile(toDelete);
  }
}

/**
 * Persist original media in OPFS (using dedicated sync worker on iOS Safari)
 * so if the user leaves the PWA during Cloud Boost and comes back later,
 * we can still remux the clean audio onto the original video.
 */
export async function stageOriginalFileInOpfs(
  file: File,
  runId?: string
): Promise<string | null> {
  if (
    file.size > MAX_OPFS_STAGE_BYTES ||
    typeof navigator === "undefined" ||
    !navigator.storage?.getDirectory
  ) {
    return null;
  }

  const fileName = `ytclean_src_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.bin`;
  try {
    const root = await navigator.storage.getDirectory();

    if (typeof Worker !== "undefined") {
      const staged = await stageViaWorker(root, file, fileName);
      if (staged) {
        logDiag("cloud_opfs_staged", {
          runId,
          sizeMb: Number((file.size / 1048576).toFixed(1)),
          mode: "sync-worker",
        });
        return fileName;
      }
    }

    const handle = await root.getFileHandle(fileName, { create: true });
    if (typeof handle.createWritable === "function") {
      const writable = (await handle.createWritable()) as unknown;
      if (writable instanceof WritableStream) {
        await file.stream().pipeTo(writable);
        logDiag("cloud_opfs_staged", {
          runId,
          sizeMb: Number((file.size / 1048576).toFixed(1)),
          mode: "writable",
        });
        return fileName;
      }
      await (writable as { close?: () => Promise<void> })?.close?.().catch(() => {});
    }
    await root.removeEntry(fileName).catch(() => {});
  } catch {
    await removeOpfsFile(fileName);
  }
  return null;
}

async function stageViaWorker(
  root: FileSystemDirectoryHandle,
  file: File,
  fileName: string
): Promise<boolean> {
  let worker: Worker | null = null;
  try {
    worker = new Worker(
      new URL("../workers/opfsWriter.worker.ts", import.meta.url),
      { type: "module" }
    );
  } catch {
    return false;
  }

  let msgId = 0;
  const pending = new Map<
    string,
    { resolve: () => void; reject: (err: Error) => void }
  >();

  worker.onmessage = (ev: MessageEvent) => {
    const d = ev.data;
    if (d?.type !== "ack" || typeof d.id !== "string") return;
    const entry = pending.get(d.id);
    if (!entry) return;
    pending.delete(d.id);
    if (d.ok) entry.resolve();
    else entry.reject(new Error(d.error || "OPFS worker write failed"));
  };

  worker.onerror = (err) => {
    for (const entry of pending.values()) {
      entry.reject(new Error(err.message || "OPFS worker crashed"));
    }
    pending.clear();
  };

  const rpc = (
    payload: Record<string, unknown>,
    transfers: Transferable[] = [],
    timeoutMs = 15000
  ) =>
    new Promise<void>((resolve, reject) => {
      if (!worker) {
        reject(new Error("OPFS worker terminated"));
        return;
      }
      const id = `stage_${++msgId}`;
      const timer = window.setTimeout(() => {
        pending.delete(id);
        reject(new Error("OPFS staging timed out"));
      }, timeoutMs);
      pending.set(id, {
        resolve: () => {
          window.clearTimeout(timer);
          resolve();
        },
        reject: (err) => {
          window.clearTimeout(timer);
          reject(err);
        },
      });
      worker.postMessage({ ...payload, id }, transfers);
    });

  try {
    await rpc({ type: "open", fileName }, [], 2500);
    for (let offset = 0; offset < file.size; offset += STAGE_CHUNK_BYTES) {
      const slice = file.slice(offset, Math.min(file.size, offset + STAGE_CHUNK_BYTES));
      const buf = await slice.arrayBuffer();
      await rpc({ type: "write", position: offset, buffer: buf }, [buf]);
    }
    await rpc({ type: "close" }, [], 5000);
    worker.terminate();
    worker = null;
    return true;
  } catch {
    if (worker) {
      await rpc({ type: "abort", fileName }, [], 1500).catch(() => {});
      worker.terminate();
      worker = null;
    }
    await root.removeEntry(fileName).catch(() => {});
    return false;
  }
}

export async function readPendingOriginalFile(
  job: PendingCloudJob
): Promise<File | null> {
  if (!job.opfsFileName) return null;
  try {
    if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
      return null;
    }
    const root = await navigator.storage.getDirectory();
    const handle = await root.getFileHandle(job.opfsFileName);
    const f = await handle.getFile();
    return new File([f], job.filename, {
      type: job.mimeType || f.type || "video/mp4",
    });
  } catch {
    return null;
  }
}
