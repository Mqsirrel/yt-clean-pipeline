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
  blob: Blob;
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

export async function deleteLibraryItem(id: string): Promise<void> {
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

export async function clearLibrary(): Promise<void> {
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
 * once the temp file is removed. Copy into RAM so IndexedDB stores real bytes.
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
