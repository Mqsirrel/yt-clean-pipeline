/// <reference lib="webworker" />

interface OpfsOpenMsg {
  type: "open";
  id: string;
  fileName: string;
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
}

type OpfsRequest = OpfsOpenMsg | OpfsWriteMsg | OpfsCloseMsg | OpfsAbortMsg;

interface SyncHandleLike {
  write(data: BufferSource, options?: { at?: number }): number;
  flush(): void;
  close(): void;
}

let rootDir: FileSystemDirectoryHandle | null = null;
let syncHandle: SyncHandleLike | null = null;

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
      rootDir = await navigator.storage.getDirectory();
      const handle = (await rootDir.getFileHandle(msg.fileName, {
        create: true,
      })) as FileSystemFileHandle & {
        createSyncAccessHandle?: () => Promise<SyncHandleLike>;
      };
      if (typeof handle.createSyncAccessHandle !== "function") {
        await rootDir.removeEntry(msg.fileName).catch(() => {});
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
      if (rootDir) {
        await rootDir.removeEntry(msg.fileName).catch(() => {});
      }
      reply(msg.id, true);
    }
  } catch (err) {
    reply(msg.id, false, err instanceof Error ? err.message : String(err));
  }
};
