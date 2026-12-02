/// <reference lib="webworker" />

interface OpfsOpenMsg {
  type: "open";
  id: string;
  fileName: string;
  dirPath?: string[];
}

interface OpfsWriteMsg {
  type: "write";
  id: string;
  position: number;
  buffer: ArrayBuffer;
}

interface OpfsCloseMsg {
  type: "close";
  id: string;
}

interface OpfsAbortMsg {
  type: "abort";
  id: string;
  fileName: string;
  dirPath?: string[];
}

type OpfsRequest = OpfsOpenMsg | OpfsWriteMsg | OpfsCloseMsg | OpfsAbortMsg;

interface SyncHandleLike {
  write(data: BufferSource, options?: { at?: number }): number;
  flush(): void;
  close(): void;
}

let targetDir: FileSystemDirectoryHandle | null = null;
let syncHandle: SyncHandleLike | null = null;

async function resolveDir(
  dirPath: string[] | undefined,
  create: boolean
): Promise<FileSystemDirectoryHandle> {
  let dir = await navigator.storage.getDirectory();
  if (dirPath && dirPath.length > 0) {
    for (const seg of dirPath) {
      dir = await dir.getDirectoryHandle(seg, { create });
    }
  }
  return dir;
}

function reply(id: string, ok: boolean, error?: string): void {
  self.postMessage({ type: "ack", id, ok, error });
}

self.onmessage = async (event: MessageEvent<OpfsRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "open") {
      if (!navigator.storage?.getDirectory) {
        reply(msg.id, false, "OPFS unavailable");
        return;
      }
      targetDir = await resolveDir(msg.dirPath, true);
      const handle = (await targetDir.getFileHandle(msg.fileName, {
        create: true,
      })) as FileSystemFileHandle & {
        createSyncAccessHandle?: () => Promise<SyncHandleLike>;
      };
      if (typeof handle.createSyncAccessHandle !== "function") {
        await targetDir.removeEntry(msg.fileName).catch(() => {});
        targetDir = null;
        reply(msg.id, false, "createSyncAccessHandle unavailable");
        return;
      }
      syncHandle = await handle.createSyncAccessHandle();
      reply(msg.id, true);
      return;
    }

    if (msg.type === "write") {
      if (!syncHandle) {
        reply(msg.id, false, "OPFS handle not open");
        return;
      }
      const view = new Uint8Array(msg.buffer);
      syncHandle.write(view, { at: msg.position });
      reply(msg.id, true);
      return;
    }

    if (msg.type === "close") {
      if (syncHandle) {
        syncHandle.flush();
        syncHandle.close();
        syncHandle = null;
      }
      targetDir = null;
      reply(msg.id, true);
      return;
    }

    if (msg.type === "abort") {
      try {
        syncHandle?.close();
      } catch {
        // Ignore close error on abort
      }
      syncHandle = null;
      const dir =
        targetDir ??
        (typeof navigator.storage?.getDirectory === "function"
          ? await resolveDir(msg.dirPath, false).catch(() => null)
          : null);
      if (dir) {
        await dir.removeEntry(msg.fileName).catch(() => {});
      }
      targetDir = null;
      reply(msg.id, true);
    }
  } catch (err) {
    reply(msg.id, false, err instanceof Error ? err.message : String(err));
  }
};
