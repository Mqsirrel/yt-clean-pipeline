import { logDiag } from "../diagnostics.ts";
import type { RemuxResult } from "../media.ts";
import {
  getLibraryItemBlob,
  saveLibraryItemFromMedia,
  type OfflineLibraryItem,
} from "../offlineLibrary.ts";
import type { JobEngineLabel } from "./types.ts";

export interface PersistCleanedResultParams {
  remuxed: RemuxResult;
  title: string;
  engineLabel: JobEngineLabel;
  preset: "speech_sfx" | "speech_only";
  elapsedSec: number;
  runId: string;
  probeMp4Header?: boolean;
}

/**
 * Persist cleaned media into OPFS (`library/<id>.mp4`) with metadata-only IndexedDB storage
 * (falling back to IndexedDB Blob only when OPFS is unavailable) and return the library item.
 */
export async function persistCleanedResult(
  params: PersistCleanedResultParams
): Promise<OfflineLibraryItem> {
  const { remuxed, runId } = params;
  const id = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`;

  const { item, storageBackend } = await saveLibraryItemFromMedia(
    {
      id,
      title: params.title,
      filename: remuxed.filename,
      mimeType: remuxed.mimeType,
      hasVideo: remuxed.hasVideo,
      durationSec: remuxed.durationSec,
      engine: params.engineLabel,
      preset: params.preset === "speech_sfx" ? "Voice + SFX" : "Voice only",
      elapsedSec: params.elapsedSec,
      createdAt: new Date().toISOString(),
    },
    {
      blob: remuxed.blob,
      opfsTempFileName: remuxed.opfsTempFileName,
      mimeType: remuxed.mimeType,
      cleanupTemp: remuxed.cleanupTemp,
    }
  );

  if (params.probeMp4Header) {
    try {
      const probeBlob = await getLibraryItemBlob(item);
      const head = new Uint8Array(await probeBlob.slice(0, 12).arrayBuffer());
      const tail = new Uint8Array(
        await probeBlob.slice(Math.max(0, probeBlob.size - 8)).arrayBuffer()
      );
      const brand = String.fromCharCode(
        head[4] ?? 0,
        head[5] ?? 0,
        head[6] ?? 0,
        head[7] ?? 0
      );
      logDiag("blob_probe", {
        runId,
        storageBackend,
        size: probeBlob.size,
        brand,
        headLen: head.length,
        tailLen: tail.length,
      });
    } catch (probeErr) {
      logDiag("blob_probe_failed", {
        runId,
        msg: probeErr instanceof Error ? probeErr.message : String(probeErr),
      });
    }
  }

  return item;
}
