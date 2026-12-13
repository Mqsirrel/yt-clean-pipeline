import { openOpfsSyncWriter, readOpfsFile } from "./opfsClient.ts";
import type { OfflineModelId } from "./modelsManifest.ts";
import { removeOpfsFile } from "./pendingCloudJob.ts";

export const LS_LOCAL_CKPT = "ytclean_local_ckpt_v1";
export const LOCAL_CKPT_MIN_DURATION_SEC = 45;
const LOCAL_CKPT_TTL_MS = 60 * 60 * 1000;

export interface LocalCheckpoint {
  id: string;
  title: string;
  filename: string;
  mimeType: string;
  hasVideo: boolean;
  durationSec: number;
  sampleRate: number;
  outChannels: number;
  preset: "speech_sfx" | "speech_only";
  model?: OfflineModelId;
  sfxGain: number;
  loudnorm: boolean;
  dualTrack: boolean;
  origOpfsFileName: string | null;
  pcmOpfsFileName: string;
  emittedFrames: number;
  resumeFromSec: number;
  createdAt: number;
}

export interface LocalCheckpointWriter {
  appendPlanar: (channels: Float32Array[]) => Promise<void>;
  close: () => Promise<void>;
  abort: () => Promise<void>;
}

export function saveLocalCheckpoint(ckpt: LocalCheckpoint): void {
  try {
    localStorage.setItem(LS_LOCAL_CKPT, JSON.stringify(ckpt));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadLocalCheckpoint(nowMs: number = Date.now()): LocalCheckpoint | null {
  try {
    const raw = localStorage.getItem(LS_LOCAL_CKPT);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<LocalCheckpoint>;
    if (
      !parsed?.id ||
      !parsed?.pcmOpfsFileName ||
      !parsed?.createdAt ||
      typeof parsed.emittedFrames !== "number" ||
      parsed.emittedFrames <= 0
    ) {
      localStorage.removeItem(LS_LOCAL_CKPT);
      return null;
    }
    if (nowMs - parsed.createdAt > LOCAL_CKPT_TTL_MS) {
      const stale = parsed as LocalCheckpoint;
      localStorage.removeItem(LS_LOCAL_CKPT);
      void removeOpfsFile(stale.pcmOpfsFileName);
      if (stale.origOpfsFileName) {
        void removeOpfsFile(stale.origOpfsFileName);
      }
      return null;
    }
    return parsed as LocalCheckpoint;
  } catch {
    return null;
  }
}

export async function clearLocalCheckpoint(
  known?: { pcmOpfsFileName?: string | null; origOpfsFileName?: string | null }
): Promise<void> {
  const existing = loadLocalCheckpoint();
  const pcmName = known?.pcmOpfsFileName ?? existing?.pcmOpfsFileName ?? null;
  const origName = known?.origOpfsFileName ?? existing?.origOpfsFileName ?? null;
  try {
    localStorage.removeItem(LS_LOCAL_CKPT);
  } catch {
    // Ignore
  }
  await Promise.all([
    pcmName ? removeOpfsFile(pcmName) : Promise.resolve(),
    origName ? removeOpfsFile(origName) : Promise.resolve(),
  ]);
}

export async function readCheckpointOriginalFile(
  ckpt: LocalCheckpoint
): Promise<File | null> {
  if (!ckpt.origOpfsFileName) return null;
  const f = await readOpfsFile(ckpt.origOpfsFileName);
  if (!f) return null;
  return new File([f], ckpt.filename, {
    type: ckpt.mimeType || f.type || "video/mp4",
  });
}

function interleaveFloat32(channels: Float32Array[]): ArrayBuffer {
  const outChannels = Math.max(1, channels.length);
  const frames = channels[0]?.length ?? 0;
  if (outChannels === 1) {
    return new Float32Array(channels[0]).buffer;
  }
  const interleaved = new Float32Array(frames * outChannels);
  for (let i = 0; i < frames; i++) {
    const base = i * outChannels;
    for (let ch = 0; ch < outChannels; ch++) {
      interleaved[base + ch] = channels[ch][i];
    }
  }
  return interleaved.buffer;
}

/**
 * Opens an incremental OPFS writer backed by opfsWriter.worker.ts (dedicated sync access handle)
 * for appending interleaved Float32 clean PCM chunks safely across iOS Safari runs.
 */
export async function createLocalCheckpointWriter(
  pcmOpfsFileName: string,
  outChannels: number,
  initialFrames = 0
): Promise<LocalCheckpointWriter | null> {
  const writer = await openOpfsSyncWriter(pcmOpfsFileName, {
    prefix: "ckpt",
    removeOnOpenFail: initialFrames === 0,
  });
  if (!writer) {
    return null;
  }

  let byteCursor = Math.max(0, initialFrames) * Math.max(1, outChannels) * 4;

  return {
    appendPlanar: async (channels: Float32Array[]) => {
      const frames = channels[0]?.length ?? 0;
      if (frames === 0) return;
      const buf = interleaveFloat32(channels);
      const writeAt = byteCursor;
      byteCursor += buf.byteLength;
      await writer.writeAt(writeAt, buf);
    },
    close: () => writer.close(),
    abort: () => writer.abort(),
  };
}

/**
 * Stream previously saved interleaved Float32 PCM frames from OPFS in bounded 2s slices.
 */
export async function replayCheckpointPcmToSource(
  pcmOpfsFileName: string,
  outChannels: number,
  emittedFrames: number,
  sampleRate: number,
  onSlice: (channels: Float32Array[], sliceEndSec: number) => Promise<void>
): Promise<void> {
  if (
    emittedFrames <= 0 ||
    typeof navigator === "undefined" ||
    !navigator.storage?.getDirectory
  ) {
    return;
  }

  const root = await navigator.storage.getDirectory();
  const handle = await root.getFileHandle(pcmOpfsFileName);
  const file = await handle.getFile();
  const chCount = Math.max(1, outChannels);
  const expectedBytes = emittedFrames * chCount * 4;
  if (file.size < expectedBytes) {
    throw new Error("Local checkpoint PCM file is incomplete.");
  }

  const batchFramesMax = Math.max(1024, sampleRate * 2);
  let frameCursor = 0;
  while (frameCursor < emittedFrames) {
    const count = Math.min(batchFramesMax, emittedFrames - frameCursor);
    const startByte = frameCursor * chCount * 4;
    const endByte = startByte + count * chCount * 4;
    const ab = await file.slice(startByte, endByte).arrayBuffer();
    const flat = new Float32Array(ab);

    let planar: Float32Array[];
    if (chCount === 1) {
      planar = [flat];
    } else {
      planar = Array.from({ length: chCount }, () => new Float32Array(count));
      for (let i = 0; i < count; i++) {
        const base = i * chCount;
        for (let ch = 0; ch < chCount; ch++) {
          planar[ch][i] = flat[base + ch];
        }
      }
    }

    frameCursor += count;
    await onSlice(planar, frameCursor / sampleRate);
  }
}
