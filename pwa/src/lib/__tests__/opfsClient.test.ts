import { describe, expect, it, vi } from "vitest";
import {
  gcOrphanOpfsTempFiles,
  openOpfsSyncWriter,
  readOpfsFile,
  removeOpfsEntry,
  splitOpfsPath,
  writeBlobToOpfs,
} from "../opfsClient.ts";

class MockOpfsWorker {
  private listeners = new Map<string, Set<(ev: unknown) => void>>();
  public onmessage: ((ev: MessageEvent) => void) | null = null;
  public onerror: ((ev: ErrorEvent) => void) | null = null;
  public posted: Array<Record<string, unknown>> = [];
  public terminated = false;
  private responder: (msg: Record<string, unknown>, worker: MockOpfsWorker) => void;

  constructor(responder: (msg: Record<string, unknown>, worker: MockOpfsWorker) => void) {
    this.responder = responder;
  }

  addEventListener(type: string, fn: (ev: unknown) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(fn);
  }

  removeEventListener(type: string, fn: (ev: unknown) => void) {
    this.listeners.get(type)?.delete(fn);
  }

  emitMessage(data: unknown) {
    const ev = { data } as MessageEvent;
    this.onmessage?.(ev);
    for (const fn of this.listeners.get("message") ?? []) fn(ev);
  }

  emitError(message: string) {
    const ev = { message } as ErrorEvent;
    this.onerror?.(ev);
    for (const fn of this.listeners.get("error") ?? []) fn(ev);
  }

  postMessage(msg: Record<string, unknown>) {
    this.posted.push(msg);
    this.responder(msg, this);
  }

  terminate() {
    this.terminated = true;
  }
}

function createMemoryOpfsDir(): FileSystemDirectoryHandle & {
  files: Map<string, Uint8Array>;
  dirs: Map<string, ReturnType<typeof createMemoryOpfsDir>>;
  removed: string[];
} {
  const files = new Map<string, Uint8Array>();
  const dirs = new Map<string, ReturnType<typeof createMemoryOpfsDir>>();
  const removed: string[] = [];

  const dir = {
    kind: "directory" as const,
    name: "root",
    files,
    dirs,
    removed,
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
      removed.push(name);
      files.delete(name);
      dirs.delete(name);
    },
    async *entries() {
      for (const [name] of files) {
        yield [name, { kind: "file", name }] as [string, FileSystemHandle];
      }
      for (const [name] of dirs) {
        yield [name, { kind: "directory", name }] as [string, FileSystemHandle];
      }
    },
  };

  return dir as unknown as FileSystemDirectoryHandle & {
    files: Map<string, Uint8Array>;
    dirs: Map<string, ReturnType<typeof createMemoryOpfsDir>>;
    removed: string[];
  };
}

describe("opfsClient unified RPC & orphan temp-file GC", () => {
  it("splits paths into dirPath and fileName", () => {
    expect(splitOpfsPath("ytclean_tmp_1.mp4")).toEqual({
      dirPath: [],
      fileName: "ytclean_tmp_1.mp4",
    });
    expect(splitOpfsPath(["library", "clip-123.mp4"])).toEqual({
      dirPath: ["library"],
      fileName: "clip-123.mp4",
    });
  });

  it("opens, writes, closes, and supports nested dirPath via opfsWriter RPC", async () => {
    const root = createMemoryOpfsDir();
    let mockWorker!: MockOpfsWorker;

    const writer = await openOpfsSyncWriter(["library", "abc.mp4"], {
      prefix: "lib",
      rootDir: root,
      workerFactory: () => {
        mockWorker = new MockOpfsWorker((msg, w) => {
          queueMicrotask(() => {
            if (msg.type === "open") {
              root.dirs.set("library", createMemoryOpfsDir());
              root.dirs.get("library")!.files.set(String(msg.fileName), new Uint8Array([1, 2, 3]));
            }
            w.emitMessage({ type: "ack", id: msg.id, ok: true });
          });
        });
        return mockWorker as unknown as Worker;
      },
    });

    expect(writer).not.toBeNull();
    const buf = new Uint8Array([9, 8, 7]).buffer;
    await writer!.writeAt(0, buf);
    const f = await writer!.getFile();
    expect(f.name).toBe("abc.mp4");
    await writer!.close();

    expect(mockWorker.posted.map((m) => m.type)).toEqual(["open", "write", "close"]);
    expect(mockWorker.posted[0].dirPath).toEqual(["library"]);
    expect(mockWorker.terminated).toBe(true);
  });

  it("propagates worker errors and cleans up on open timeout or abort", async () => {
    const root = createMemoryOpfsDir();
    root.files.set("ytclean_tmp_fail.mp4", new Uint8Array([1]));

    const failedOpen = await openOpfsSyncWriter("ytclean_tmp_fail.mp4", {
      openTimeoutMs: 25,
      rootDir: root,
      workerFactory: () => new MockOpfsWorker(() => {}) as unknown as Worker,
    });
    expect(failedOpen).toBeNull();
    expect(root.files.has("ytclean_tmp_fail.mp4")).toBe(false);

    let activeWorker!: MockOpfsWorker;
    const writer = await openOpfsSyncWriter("ytclean_tmp_err.mp4", {
      rootDir: root,
      workerFactory: () => {
        activeWorker = new MockOpfsWorker((msg, w) => {
          queueMicrotask(() => {
            if (msg.type === "open") w.emitMessage({ type: "ack", id: msg.id, ok: true });
            else if (msg.type === "write") w.emitError("disk full");
            else w.emitMessage({ type: "ack", id: msg.id, ok: true });
          });
        });
        return activeWorker as unknown as Worker;
      },
    });

    await expect(writer!.writeAt(0, new ArrayBuffer(4))).rejects.toThrow("disk full");
    await writer!.abort();
    expect(activeWorker.terminated).toBe(true);
    expect(root.files.has("ytclean_tmp_err.mp4")).toBe(false);
  });

  it("streams blobs via createWritable fallback and reads/removes entries cleanly", async () => {
    const root = createMemoryOpfsDir();
    const mode = await writeBlobToOpfs(
      ["library", "item1.mp4"],
      new Blob([new Uint8Array([10, 20, 30, 40])], { type: "video/mp4" }),
      {
        rootDir: root,
        workerFactory: () => {
          throw new Error("worker blocked");
        },
      }
    );
    expect(mode).toBe("writable");
    const file = await readOpfsFile(["library", "item1.mp4"], root);
    expect(file).not.toBeNull();
    expect(new Uint8Array(await file!.arrayBuffer())).toEqual(new Uint8Array([10, 20, 30, 40]));

    await removeOpfsEntry(["library", "item1.mp4"], root);
    expect(await readOpfsFile(["library", "item1.mp4"], root)).toBeNull();
  });

  it("sweeps orphan ytclean_* temp files on boot without deleting kept jobs or library/", async () => {
    const root = createMemoryOpfsDir();
    root.files.set("ytclean_tmp_orphan1.mp4", new Uint8Array([1]));
    root.files.set("ytclean_src_orphan2.bin", new Uint8Array([2]));
    root.files.set("ytclean_ckpt_orphan3.pcm", new Uint8Array([3]));
    root.files.set("ytclean_src_active.bin", new Uint8Array([4]));
    root.files.set("ytclean_ckpt_active.pcm", new Uint8Array([5]));
    root.files.set("unrelated_user_file.txt", new Uint8Array([6]));
    const libDir = createMemoryOpfsDir();
    libDir.files.set("saved-clip.mp4", new Uint8Array([7]));
    root.dirs.set("library", libDir);

    const res = await gcOrphanOpfsTempFiles({
      keepNames: ["ytclean_src_active.bin", "ytclean_ckpt_active.pcm"],
      rootDir: root,
    });

    expect(res).toEqual({ removed: 3, kept: 2 });
    expect(root.files.has("ytclean_tmp_orphan1.mp4")).toBe(false);
    expect(root.files.has("ytclean_src_orphan2.bin")).toBe(false);
    expect(root.files.has("ytclean_ckpt_orphan3.pcm")).toBe(false);
    expect(root.files.has("ytclean_src_active.bin")).toBe(true);
    expect(root.files.has("ytclean_ckpt_active.pcm")).toBe(true);
    expect(root.files.has("unrelated_user_file.txt")).toBe(true);
    expect(root.dirs.get("library")?.files.has("saved-clip.mp4")).toBe(true);
    vi.restoreAllMocks();
  });
});
