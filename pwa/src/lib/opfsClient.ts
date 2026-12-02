import { logDiag } from "./diagnostics.ts";

export const OPFS_TEMP_PREFIX_RE = /^ytclean_(?:tmp|src|ckpt)_/;
const DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024;

export interface OpfsSyncWriter {
  writeAt(position: number, buffer: ArrayBuffer): Promise<void>;
  close(): Promise<void>;
  abort(): Promise<void>;
  getFile(): Promise<File>;
}

export interface OpenOpfsSyncWriterOptions {
  prefix?: string;
  openTimeoutMs?: number;
  writeTimeoutMs?: number;
  removeOnOpenFail?: boolean;
  workerFactory?: () => Worker;
  rootDir?: FileSystemDirectoryHandle;
}

/**
 * Split a slash-delimited path or segment array into parent directory segments and file name.
 */
export function splitOpfsPath(pathOrSegments: string | string[]): {
  dirPath: string[];
  fileName: string;
} {
  const parts = (Array.isArray(pathOrSegments) ? pathOrSegments : pathOrSegments.split("/"))
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0) {
    throw new Error("OPFS path must not be empty");
  }
  return {
    dirPath: parts.slice(0, -1),
    fileName: parts[parts.length - 1],
  };
}

async function resolveDir(
  root: FileSystemDirectoryHandle,
  dirPath: string[],
  create: boolean
): Promise<FileSystemDirectoryHandle> {
  let dir = root;
  for (const seg of dirPath) {
    dir = await dir.getDirectoryHandle(seg, { create });
  }
  return dir;
}

async function getRootDir(override?: FileSystemDirectoryHandle): Promise<FileSystemDirectoryHandle | null> {
  if (override) return override;
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
    return null;
  }
  return navigator.storage.getDirectory();
}

/**
 * Open a dedicated sync-access OPFS writer backed by opfsWriter.worker.ts.
 * Provides correlation IDs, per-call timeouts, and automatic cleanup on crash/abort.
 */
export async function openOpfsSyncWriter(
  pathOrSegments: string | string[],
  opts: OpenOpfsSyncWriterOptions = {}
): Promise<OpfsSyncWriter | null> {
  const root = await getRootDir(opts.rootDir);
  if (!root) return null;
  if (!opts.workerFactory && typeof Worker === "undefined") return null;

  const { dirPath, fileName } = splitOpfsPath(pathOrSegments);
  const prefix = opts.prefix ?? "opfs";
  const openTimeoutMs = opts.openTimeoutMs ?? 2500;
  const writeTimeoutMs = opts.writeTimeoutMs ?? 15000;
  const removeOnOpenFail = opts.removeOnOpenFail ?? true;

  let worker: Worker | null = null;
  try {
    worker = opts.workerFactory
      ? opts.workerFactory()
      : new Worker(new URL("../workers/opfsWriter.worker.ts", import.meta.url), {
          type: "module",
        });
  } catch {
    return null;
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

  worker.onerror = (err: ErrorEvent) => {
    const message = err?.message || "OPFS worker crashed";
    for (const entry of pending.values()) {
      entry.reject(new Error(message));
    }
    pending.clear();
  };

  const rpc = (
    payload: Record<string, unknown>,
    transfers: Transferable[] = [],
    timeoutMs = writeTimeoutMs
  ) =>
    new Promise<void>((resolve, reject) => {
      if (!worker) {
        reject(new Error("OPFS worker terminated"));
        return;
      }
      const id = `${prefix}_${++msgId}`;
      const timer = globalThis.setTimeout(() => {
        pending.delete(id);
        reject(new Error("OPFS worker timed out"));
      }, timeoutMs);
      pending.set(id, {
        resolve: () => {
          globalThis.clearTimeout(timer);
          resolve();
        },
        reject: (err) => {
          globalThis.clearTimeout(timer);
          reject(err);
        },
      });
      worker.postMessage({ ...payload, id }, transfers);
    });

  try {
    await rpc({ type: "open", fileName, dirPath }, [], openTimeoutMs);
  } catch {
    worker.terminate();
    worker = null;
    if (removeOnOpenFail) {
      const dir = await resolveDir(root, dirPath, false).catch(() => null);
      await dir?.removeEntry(fileName).catch(() => {});
    }
    return null;
  }

  const removeTargetEntry = async () => {
    const dir = await resolveDir(root, dirPath, false).catch(() => null);
    await dir?.removeEntry(fileName).catch(() => {});
  };

  return {
    writeAt: async (position: number, buffer: ArrayBuffer) => {
      await rpc({ type: "write", position, buffer }, [buffer], writeTimeoutMs);
    },
    close: async () => {
      if (!worker) return;
      try {
        await rpc({ type: "close" }, [], 5000);
      } finally {
        worker?.terminate();
        worker = null;
      }
    },
    abort: async () => {
      if (worker) {
        await rpc({ type: "abort", fileName, dirPath }, [], 1500).catch(() => {});
        worker.terminate();
        worker = null;
      }
      await removeTargetEntry();
    },
    getFile: async () => {
      const dir = await resolveDir(root, dirPath, false);
      const handle = await dir.getFileHandle(fileName);
      return handle.getFile();
    },
  };
}

/**
 * Stream a Blob into OPFS in bounded chunks via sync-access worker, falling back to createWritable().
 */
export async function writeBlobToOpfs(
  pathOrSegments: string | string[],
  blob: Blob,
  opts: {
    chunkBytes?: number;
    prefix?: string;
    workerFactory?: () => Worker;
    rootDir?: FileSystemDirectoryHandle;
  } = {}
): Promise<"sync-worker" | "writable" | null> {
  const root = await getRootDir(opts.rootDir);
  if (!root) return null;

  const chunkBytes = opts.chunkBytes ?? DEFAULT_CHUNK_BYTES;
  const { dirPath, fileName } = splitOpfsPath(pathOrSegments);

  const writer = await openOpfsSyncWriter(pathOrSegments, {
    prefix: opts.prefix ?? "stage",
    workerFactory: opts.workerFactory,
    rootDir: root,
  });
  if (writer) {
    try {
      for (let offset = 0; offset < blob.size; offset += chunkBytes) {
        const slice = blob.slice(offset, Math.min(blob.size, offset + chunkBytes));
        const buf = await slice.arrayBuffer();
        await writer.writeAt(offset, buf);
      }
      await writer.close();
      return "sync-worker";
    } catch {
      await writer.abort().catch(() => {});
    }
  }

  try {
    const dir = await resolveDir(root, dirPath, true);
    const handle = await dir.getFileHandle(fileName, { create: true });
    if (typeof handle.createWritable === "function") {
      const writable = (await handle.createWritable()) as unknown;
      if (writable instanceof WritableStream) {
        await blob.stream().pipeTo(writable);
        return "writable";
      }
      await (writable as { close?: () => Promise<void> })?.close?.().catch(() => {});
    }
    await dir.removeEntry(fileName).catch(() => {});
  } catch {
    const dir = await resolveDir(root, dirPath, false).catch(() => null);
    await dir?.removeEntry(fileName).catch(() => {});
  }
  return null;
}

/**
 * Read a File handle from OPFS if present, returning null when missing or unavailable.
 */
export async function readOpfsFile(
  pathOrSegments: string | string[],
  rootDir?: FileSystemDirectoryHandle
): Promise<File | null> {
  try {
    const root = await getRootDir(rootDir);
    if (!root) return null;
    const { dirPath, fileName } = splitOpfsPath(pathOrSegments);
    const dir = await resolveDir(root, dirPath, false);
    const handle = await dir.getFileHandle(fileName);
    return await handle.getFile();
  } catch {
    return null;
  }
}

/**
 * Best-effort removal of an OPFS file or directory entry.
 */
export async function removeOpfsEntry(
  pathOrSegments: string | string[],
  rootDir?: FileSystemDirectoryHandle
): Promise<void> {
  try {
    const root = await getRootDir(rootDir);
    if (!root) return;
    const { dirPath, fileName } = splitOpfsPath(pathOrSegments);
    const dir = await resolveDir(root, dirPath, false);
    await dir.removeEntry(fileName).catch(() => {});
  } catch {
    // Ignore missing OPFS entries
  }
}

/**
 * Move an OPFS file natively if supported, or stream-copy it in bounded chunks and remove the source.
 */
export async function moveOrCopyOpfsFile(
  src: string | string[],
  dst: string | string[],
  opts: { chunkBytes?: number; rootDir?: FileSystemDirectoryHandle } = {}
): Promise<boolean> {
  try {
    const root = await getRootDir(opts.rootDir);
    if (!root) return false;
    const srcParts = splitOpfsPath(src);
    const dstParts = splitOpfsPath(dst);
    const srcDir = await resolveDir(root, srcParts.dirPath, false);
    const srcHandle = (await srcDir.getFileHandle(srcParts.fileName)) as FileSystemFileHandle & {
      move?: (dir: FileSystemDirectoryHandle, name: string) => Promise<void>;
    };
    const dstDir = await resolveDir(root, dstParts.dirPath, true);
    if (typeof srcHandle.move === "function") {
      try {
        await srcHandle.move(dstDir, dstParts.fileName);
        return true;
      } catch {
        // Fall through to streaming copy
      }
    }
    const srcFile = await srcHandle.getFile();
    const written = await writeBlobToOpfs([ ...dstParts.dirPath, dstParts.fileName ], srcFile, {
      chunkBytes: opts.chunkBytes,
      prefix: "move",
      rootDir: root,
    });
    if (!written) return false;
    await srcDir.removeEntry(srcParts.fileName).catch(() => {});
    return true;
  } catch {
    return false;
  }
}

/**
 * Remove orphaned ytclean_tmp_*, ytclean_src_*, and ytclean_ckpt_* files from root OPFS
 * without touching preserved active entries or subdirectories (such as library/).
 */
export async function gcOrphanOpfsTempFiles(opts: {
  keepNames?: Iterable<string>;
  rootDir?: FileSystemDirectoryHandle;
} = {}): Promise<{ removed: number; kept: number }> {
  let removed = 0;
  let kept = 0;
  try {
    const root = await getRootDir(opts.rootDir);
    if (!root) return { removed, kept };

    const keep = new Set<string>(opts.keepNames ?? []);
    const dirWithIter = root as FileSystemDirectoryHandle & {
      entries?: () => AsyncIterable<[string, FileSystemHandle]>;
      keys?: () => AsyncIterable<string>;
    };

    const candidates: string[] = [];
    if (typeof dirWithIter.entries === "function") {
      for await (const [name, handle] of dirWithIter.entries()) {
        if (handle?.kind === "directory") continue;
        if (OPFS_TEMP_PREFIX_RE.test(name)) candidates.push(name);
      }
    } else if (typeof dirWithIter.keys === "function") {
      for await (const name of dirWithIter.keys()) {
        if (OPFS_TEMP_PREFIX_RE.test(name)) candidates.push(name);
      }
    }

    for (const name of candidates) {
      if (keep.has(name)) {
        kept += 1;
        continue;
      }
      try {
        await root.removeEntry(name);
        removed += 1;
      } catch {
        // Ignore locked or already-removed entries
      }
    }
  } catch {
    // Ignore OPFS unavailable / restricted
  }
  return { removed, kept };
}

/**
 * Run boot-time orphan temp-file GC and record an opfs_gc diagnostic entry when files are removed.
 */
export async function gcBootOrphanOpfsTempFiles(
  keepNames: Array<string | null | undefined>
): Promise<{ removed: number; kept: number }> {
  const activeNames = keepNames.filter((n): n is string => Boolean(n));
  const res = await gcOrphanOpfsTempFiles({ keepNames: activeNames });
  if (res.removed > 0) {
    logDiag("opfs_gc", res);
  }
  return res;
}
