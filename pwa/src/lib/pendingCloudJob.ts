import { logDiag } from "./diagnostics.ts";
import { readOpfsFile, removeOpfsEntry, writeBlobToOpfs } from "./opfsClient.ts";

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
  await removeOpfsEntry(fileName);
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
  if (file.size > MAX_OPFS_STAGE_BYTES) {
    return null;
  }

  const fileName = `ytclean_src_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.bin`;
  const mode = await writeBlobToOpfs(fileName, file, {
    chunkBytes: STAGE_CHUNK_BYTES,
    prefix: "stage",
  });
  if (!mode) {
    return null;
  }
  logDiag("cloud_opfs_staged", {
    runId,
    sizeMb: Number((file.size / 1048576).toFixed(1)),
    mode,
  });
  return fileName;
}

export async function readPendingOriginalFile(
  job: PendingCloudJob
): Promise<File | null> {
  if (!job.opfsFileName) return null;
  const f = await readOpfsFile(job.opfsFileName);
  if (!f) return null;
  return new File([f], job.filename, {
    type: job.mimeType || f.type || "video/mp4",
  });
}
