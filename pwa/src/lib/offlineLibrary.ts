import {
  moveOrCopyOpfsFile,
  readOpfsFile,
  removeOpfsEntry,
  writeBlobToOpfs,
} from "./opfsClient.ts";

export interface OfflineLibraryItem {
  id: string;
  title: string;
  filename: string;
  mimeType: string;
  hasVideo: boolean;
  sizeBytes: number;
  durationSec: number;
  engine: string;
  preset: string;
  elapsedSec: number;
  createdAt: string;
  storageBackend?: "opfs" | "idb";
  opfsPath?: string;
  blob?: Blob;
}

export const OPFS_LIBRARY_DIR = "library";

export function getLibraryOpfsPath(id: string): string {
  return `${OPFS_LIBRARY_DIR}/${id}.mp4`;
}

const DB_NAME = "ytclean-offline-v1";
const STORE_NAME = "items";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex("createdAt", "createdAt", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveLibraryItem(item: OfflineLibraryItem): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(item);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function getLibraryItem(id: string): Promise<OfflineLibraryItem | null> {
  const db = await openDb();
  const item = await new Promise<OfflineLibraryItem | null>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).get(id);
    req.onsuccess = () => resolve((req.result as OfflineLibraryItem | undefined) ?? null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return item;
}

export async function listLibraryItems(): Promise<OfflineLibraryItem[]> {
  const db = await openDb();
  const items = await new Promise<OfflineLibraryItem[]>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => resolve((req.result as OfflineLibraryItem[]) || []);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return items.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function deleteLibraryItem(
  id: string,
  opts: { rootDir?: FileSystemDirectoryHandle } = {}
): Promise<void> {
  const existing = await getLibraryItem(id).catch(() => null);
  const opfsTarget = existing?.opfsPath ?? getLibraryOpfsPath(id);
  await removeOpfsEntry(opfsTarget, opts.rootDir);

  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function renameLibraryItem(id: string, newTitle: string): Promise<void> {
  const clean = newTitle.trim();
  if (!clean) return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const getReq = store.get(id);
    getReq.onsuccess = () => {
      const existing = getReq.result as OfflineLibraryItem | undefined;
      if (existing) {
        const ext = existing.filename.includes(".")
          ? existing.filename.slice(existing.filename.lastIndexOf("."))
          : existing.hasVideo
            ? ".mp4"
            : ".m4a";
        store.put({
          ...existing,
          title: clean,
          filename: `${clean} [clean]${ext}`,
        });
      }
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function clearLibrary(
  opts: { rootDir?: FileSystemDirectoryHandle } = {}
): Promise<void> {
  try {
    const root =
      opts.rootDir ??
      (typeof navigator !== "undefined" && navigator.storage?.getDirectory
        ? await navigator.storage.getDirectory()
        : null);
    if (root) {
      await root.removeEntry(OPFS_LIBRARY_DIR, { recursive: true }).catch(async () => {
        const libDir = await root
          .getDirectoryHandle(OPFS_LIBRARY_DIR, { create: false })
          .catch(() => null);
        const dirIter = libDir as
          | (FileSystemDirectoryHandle & { keys?: () => AsyncIterable<string> })
          | null;
        if (dirIter && typeof dirIter.keys === "function") {
          for await (const key of dirIter.keys()) {
            await dirIter.removeEntry(key).catch(() => {});
          }
        }
      });
    }
  } catch {
    // Ignore OPFS errors during clear
  }

  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function getStorageSummary(): Promise<{ count: number; totalBytes: number }> {
  const items = await listLibraryItems();
  const totalBytes = items.reduce((acc, it) => acc + (it.sizeBytes || it.blob?.size || 0), 0);
  return { count: items.length, totalBytes };
}

export const MAX_MATERIALIZE_BYTES = 256 * 1024 * 1024;

/**
 * OPFS-backed File blobs can become unreadable on WebKit (video error 4, share failure)
 * once the temp file is removed. Copy into RAM so IndexedDB stores real bytes when OPFS is unavailable.
 */
export async function materializeBlobForStorage(
  blob: Blob,
  mimeType: string
): Promise<{ blob: Blob; materialized: boolean }> {
  if (blob.size <= 0 || blob.size > MAX_MATERIALIZE_BYTES) {
    return { blob, materialized: false };
  }
  try {
    const buf = await blob.arrayBuffer();
    return { blob: new Blob([buf], { type: mimeType }), materialized: true };
  } catch {
    return { blob, materialized: false };
  }
}

/**
 * Persist cleaned media into OPFS (`library/<id>.mp4`) with metadata-only IndexedDB records,
 * removing the 256 MB RAM ceiling for long videos. Falls back to IndexedDB Blob storage
 * only when OPFS is unavailable (e.g., Private Browsing).
 */
export async function saveLibraryItemFromMedia(
  meta: Omit<OfflineLibraryItem, "blob" | "storageBackend" | "opfsPath" | "sizeBytes">,
  media: {
    blob?: Blob;
    opfsTempFileName?: string;
    mimeType: string;
    cleanupTemp?: () => Promise<void>;
  },
  opts: { rootDir?: FileSystemDirectoryHandle; workerFactory?: () => Worker } = {}
): Promise<{ item: OfflineLibraryItem; storageBackend: "opfs" | "idb" }> {
  const opfsPath = getLibraryOpfsPath(meta.id);
  let storedInOpfs = false;

  if (media.opfsTempFileName) {
    storedInOpfs = await moveOrCopyOpfsFile(media.opfsTempFileName, opfsPath, {
      rootDir: opts.rootDir,
    });
  }
  if (!storedInOpfs && media.blob) {
    const mode = await writeBlobToOpfs(opfsPath, media.blob, {
      prefix: "lib",
      rootDir: opts.rootDir,
      workerFactory: opts.workerFactory,
    });
    storedInOpfs = Boolean(mode);
  }

  if (storedInOpfs) {
    const opfsFile = await readOpfsFile(opfsPath, opts.rootDir);
    if (opfsFile && opfsFile.size > 0) {
      const item: OfflineLibraryItem = {
        ...meta,
        sizeBytes: opfsFile.size,
        storageBackend: "opfs",
        opfsPath,
      };
      await saveLibraryItem(item);
      if (media.opfsTempFileName) {
        await removeOpfsEntry(media.opfsTempFileName, opts.rootDir).catch(() => {});
      }
      return { item, storageBackend: "opfs" };
    }
    await removeOpfsEntry(opfsPath, opts.rootDir).catch(() => {});
  }

  if (!media.blob) {
    throw new Error("Cleaned media output is empty or unavailable.");
  }

  const mat = await materializeBlobForStorage(media.blob, media.mimeType);
  const item: OfflineLibraryItem = {
    ...meta,
    sizeBytes: mat.blob.size,
    storageBackend: "idb",
    blob: mat.blob,
  };
  await saveLibraryItem(item);
  const persisted = await getLibraryItem(item.id).catch(() => null);
  if (mat.materialized && persisted && persisted.blob && persisted.blob.size > 0) {
    await media.cleanupTemp?.();
  }
  return {
    item: persisted && persisted.blob && persisted.blob.size > 0 ? persisted : item,
    storageBackend: "idb",
  };
}

/**
 * Resolve a readable Blob/File for a library item from OPFS (preferred) or legacy IndexedDB.
 */
export async function getLibraryItemBlob(
  item: OfflineLibraryItem,
  opts: { rootDir?: FileSystemDirectoryHandle } = {}
): Promise<Blob> {
  const mimeType = item.mimeType || (item.hasVideo ? "video/mp4" : "audio/mp4");
  if (item.opfsPath) {
    const file = await readOpfsFile(item.opfsPath, opts.rootDir);
    if (file) {
      return file.type ? file : new Blob([file], { type: mimeType });
    }
  }
  if (item.blob) {
    return item.blob.type ? item.blob : new Blob([item.blob], { type: mimeType });
  }
  throw new Error("Saved media file is no longer available in offline storage.");
}
