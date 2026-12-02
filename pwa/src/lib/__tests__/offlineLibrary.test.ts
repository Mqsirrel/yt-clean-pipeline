import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  clearLibrary,
  deleteLibraryItem,
  getLibraryItem,
  getLibraryItemBlob,
  getLibraryOpfsPath,
  saveLibraryItemFromMedia,
  type OfflineLibraryItem,
} from "../offlineLibrary.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = join(__dirname, "../../..");

function installMockIndexedDb() {
  const store = new Map<string, OfflineLibraryItem>();
  const mockIdb = {
    open: () => {
      const req: Record<string, unknown> = { result: null, error: null };
      const db = {
        objectStoreNames: { contains: () => true },
        createObjectStore: () => ({ createIndex: () => {} }),
        close: () => {},
        transaction: (_name: string, _mode: string) => {
          const tx: Record<string, unknown> = { oncomplete: null, onerror: null, error: null };
          const objStore = {
            put: (val: OfflineLibraryItem) => {
              store.set(val.id, val);
              queueMicrotask(() => (tx.oncomplete as (() => void) | null)?.());
            },
            get: (id: string) => {
              const gReq: Record<string, unknown> = { result: store.get(id), onsuccess: null };
              queueMicrotask(() => (gReq.onsuccess as (() => void) | null)?.());
              return gReq;
            },
            getAll: () => {
              const aReq: Record<string, unknown> = {
                result: Array.from(store.values()),
                onsuccess: null,
              };
              queueMicrotask(() => (aReq.onsuccess as (() => void) | null)?.());
              return aReq;
            },
            delete: (id: string) => {
              store.delete(id);
              queueMicrotask(() => (tx.oncomplete as (() => void) | null)?.());
            },
            clear: () => {
              store.clear();
              queueMicrotask(() => (tx.oncomplete as (() => void) | null)?.());
            },
          };
          tx.objectStore = () => objStore;
          return tx;
        },
      };
      req.result = db;
      queueMicrotask(() => (req.onsuccess as (() => void) | null)?.());
      return req;
    },
  };
  vi.stubGlobal("indexedDB", mockIdb);
  return store;
}

function createMemoryOpfsDir(): FileSystemDirectoryHandle & {
  files: Map<string, Uint8Array>;
  dirs: Map<string, ReturnType<typeof createMemoryOpfsDir>>;
} {
  const files = new Map<string, Uint8Array>();
  const dirs = new Map<string, ReturnType<typeof createMemoryOpfsDir>>();
  const dir = {
    kind: "directory" as const,
    name: "root",
    files,
    dirs,
    async getDirectoryHandle(name: string, opts?: { create?: boolean }) {
      let sub = dirs.get(name);
      if (!sub) {
        if (!opts?.create) throw new Error(`Missing dir ${name}`);
        sub = createMemoryOpfsDir();
        dirs.set(name, sub);
      }
      return sub;
    },
    async getFileHandle(name: string, opts?: { create?: boolean }) {
      if (!files.has(name)) {
        if (!opts?.create) throw new Error(`Missing file ${name}`);
        files.set(name, new Uint8Array(0));
      }
      return {
        kind: "file" as const,
        name,
        async getFile() {
          const bytes = files.get(name) ?? new Uint8Array(0);
          return new File([bytes.slice()], name, { type: "video/mp4" });
        },
        async createWritable() {
          const chunks: Uint8Array[] = [];
          return new WritableStream<Uint8Array>({
            write(chunk) {
              chunks.push(new Uint8Array(chunk));
            },
            close() {
              const total = chunks.reduce((s, c) => s + c.length, 0);
              const out = new Uint8Array(total);
              let off = 0;
              for (const c of chunks) {
                out.set(c, off);
                off += c.length;
              }
              files.set(name, out);
            },
          });
        },
      };
    },
    async removeEntry(name: string) {
      files.delete(name);
      dirs.delete(name);
    },
    async *keys() {
      for (const k of files.keys()) yield k;
      for (const k of dirs.keys()) yield k;
    },
  };
  return dir as unknown as FileSystemDirectoryHandle & {
    files: Map<string, Uint8Array>;
    dirs: Map<string, ReturnType<typeof createMemoryOpfsDir>>;
  };
}

describe("OPFS-backed offlineLibrary & SW range streaming", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("promotes temp OPFS MP4 to library/<id>.mp4 with metadata-only IndexedDB record", async () => {
    const idbStore = installMockIndexedDb();
    const root = createMemoryOpfsDir();
    const payload = new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112, 105, 115, 111, 109]);
    root.files.set("ytclean_tmp_99.mp4", payload);

    const saved = await saveLibraryItemFromMedia(
      {
        id: "clip-1",
        title: "Demo",
        filename: "Demo [clean].mp4",
        mimeType: "video/mp4",
        hasVideo: true,
        durationSec: 12.5,
        engine: "On-device",
        preset: "Voice only",
        elapsedSec: 1.4,
        createdAt: "2026-12-02T00:00:00.000Z",
      },
      {
        opfsTempFileName: "ytclean_tmp_99.mp4",
        mimeType: "video/mp4",
      },
      { rootDir: root }
    );

    expect(saved.storageBackend).toBe("opfs");
    expect(saved.item.storageBackend).toBe("opfs");
    expect(saved.item.opfsPath).toBe(getLibraryOpfsPath("clip-1"));
    expect(saved.item.sizeBytes).toBe(payload.byteLength);
    expect(saved.item.blob).toBeUndefined();
    expect(idbStore.get("clip-1")?.blob).toBeUndefined();
    expect(root.files.has("ytclean_tmp_99.mp4")).toBe(false);
    expect(root.dirs.get("library")?.files.get("clip-1.mp4")).toEqual(payload);

    const resolved = await getLibraryItemBlob(saved.item, { rootDir: root });
    expect(new Uint8Array(await resolved.arrayBuffer())).toEqual(payload);
  });

  it("streams Blob to OPFS when no temp file exists, and cleans up OPFS on deleteLibraryItem & clearLibrary", async () => {
    installMockIndexedDb();
    const root = createMemoryOpfsDir();
    const blobBytes = new Uint8Array([1, 2, 3, 4, 5, 6]);

    const res = await saveLibraryItemFromMedia(
      {
        id: "clip-2",
        title: "Cloud Clip",
        filename: "Cloud Clip [clean].mp4",
        mimeType: "video/mp4",
        hasVideo: true,
        durationSec: 5,
        engine: "Colab GPU",
        preset: "Voice + SFX",
        elapsedSec: 2,
        createdAt: "2026-12-02T00:01:00.000Z",
      },
      {
        blob: new Blob([blobBytes], { type: "video/mp4" }),
        mimeType: "video/mp4",
      },
      { rootDir: root, workerFactory: () => { throw new Error("no worker"); } }
    );

    expect(res.storageBackend).toBe("opfs");
    expect(root.dirs.get("library")?.files.has("clip-2.mp4")).toBe(true);

    await deleteLibraryItem("clip-2", { rootDir: root });
    expect(await getLibraryItem("clip-2")).toBeNull();
    expect(root.dirs.get("library")?.files.has("clip-2.mp4")).toBe(false);

    await saveLibraryItemFromMedia(
      {
        id: "clip-3",
        title: "Third",
        filename: "Third [clean].m4a",
        mimeType: "audio/mp4",
        hasVideo: false,
        durationSec: 3,
        engine: "On-device",
        preset: "Voice only",
        elapsedSec: 0.9,
        createdAt: "2026-12-02T00:02:00.000Z",
      },
      { blob: new Blob([blobBytes], { type: "audio/mp4" }), mimeType: "audio/mp4" },
      { rootDir: root, workerFactory: () => { throw new Error("no worker"); } }
    );
    await clearLibrary({ rootDir: root });
    expect(await getLibraryItem("clip-3")).toBeNull();
    expect(root.dirs.has("library")).toBe(false);
  });

  it("falls back to IndexedDB Blob when OPFS is unavailable and still reads legacy IDB items", async () => {
    installMockIndexedDb();
    vi.stubGlobal("navigator", {});
    const bytes = new Uint8Array([9, 8, 7, 6]);
    const res = await saveLibraryItemFromMedia(
      {
        id: "clip-idb",
        title: "Private Browsing",
        filename: "Private Browsing [clean].mp4",
        mimeType: "video/mp4",
        hasVideo: true,
        durationSec: 2,
        engine: "On-device",
        preset: "Voice only",
        elapsedSec: 1,
        createdAt: "2026-12-02T00:03:00.000Z",
      },
      { blob: new Blob([bytes], { type: "video/mp4" }), mimeType: "video/mp4" }
    );

    expect(res.storageBackend).toBe("idb");
    expect(res.item.blob?.size).toBe(4);
    const resolved = await getLibraryItemBlob(res.item);
    expect(new Uint8Array(await resolved.arrayBuffer())).toEqual(bytes);
  });

  it("wires public/sw.js to read item.opfsPath from OPFS before item.blob for HTTP 206 ranges", () => {
    const swSrc = readFileSync(join(pwaRoot, "public", "sw.js"), "utf8");
    expect(swSrc).toContain("readOpfsLibraryFile");
    expect(swSrc).toContain("item?.opfsPath");
    expect(swSrc).toContain("navigator?.storage?.getDirectory");
    expect(swSrc).toContain("status: 206");
  });
});
