import { logDiag } from "../diagnostics.ts";
import {
  estimateCloudQuotaSec,
  parseHfTokens,
  recordLocalQuotaUsage,
  type HFPresetQuota,
} from "../hfQuota.ts";
import {
  normalizeSpaceUrl,
  resumeHFSpaceJob,
  separateOnHFSpace,
  type HFPreset,
} from "../hfSpace.ts";
import { remuxWithCleanM4a, type RemuxResult } from "../media.ts";
import {
  clearPendingCloudJob,
  readPendingOriginalFile,
  savePendingCloudJob,
  type PendingCloudJob,
} from "../pendingCloudJob.ts";
import type { ProgressFn, ProviderOutcome } from "./types.ts";

export interface RunHfJobParams {
  spaceUrl: string;
  hfToken: string;
  file: File;
  title: string;
  hasVideo: boolean;
  durationSec: number;
  audioBlob: Blob;
  audioFilename: string;
  preset: "speech_sfx" | "speech_only";
  hfPreset: HFPreset;
  sfxGain: number;
  loudnorm: boolean;
  dualTrack: boolean;
  restoreVoice: boolean;
  pushToken?: string;
  runId: string;
  signal: AbortSignal;
  opfsStagePromise: Promise<string | null>;
  onPendingJobChange: (job: PendingCloudJob | null) => void;
  onRefreshQuota: () => void;
  onProgress: ProgressFn;
}

/**
 * Run Hugging Face Space separation, manage token quota/rotation, and remux clean output.
 */
export async function runHfJob(params: RunHfJobParams): Promise<ProviderOutcome> {
  let cloudCompleted = false;
  const hfRes = await separateOnHFSpace({
    spaceUrl: params.spaceUrl,
    hfToken: params.hfToken,
    audioBlob: params.audioBlob,
    filename: params.audioFilename,
    preset: params.hfPreset,
    sfxGain: params.sfxGain,
    loudnorm: params.loudnorm,
    restoreVoice: params.restoreVoice,
    pushToken: params.pushToken,
    durationSec: params.durationSec,
    onEventId: (eventId, meta) => {
      const baseJob: PendingCloudJob = {
        provider: "hf",
        eventId,
        spaceUrl: meta?.spaceUrl || normalizeSpaceUrl(params.spaceUrl),
        title: params.title,
        filename: params.file.name,
        mimeType: params.file.type || "video/mp4",
        hasVideo: params.hasVideo,
        durationSec: params.durationSec,
        preset: params.preset,
        dualTrack: params.dualTrack,
        opfsFileName: null,
        sessionHash: meta?.sessionHash,
        tokenIndex: meta?.tokenIndex ?? 0,
        createdAt: Date.now(),
      };
      savePendingCloudJob(baseJob);
      params.onPendingJobChange(baseJob);
      logDiag("cloud_event_saved", {
        runId: params.runId,
        provider: "hf",
        hasVideo: params.hasVideo,
        tokenIdx: meta?.tokenIndex ?? 0,
      });
      void params.opfsStagePromise.then((opfsName) => {
        if (opfsName && !cloudCompleted) {
          const updated = { ...baseJob, opfsFileName: opfsName };
          savePendingCloudJob(updated);
          params.onPendingJobChange(updated);
        }
      });
    },
    onTokenRotate: (nextIndex, totalCount) => {
      logDiag("fallback", {
        runId: params.runId,
        from: "hf_token",
        to: `hf_token_${nextIndex}`,
        total: totalCount,
      });
    },
    onProgress: params.onProgress,
    signal: params.signal,
  });

  const tokens = parseHfTokens(params.hfToken);
  const usedToken = tokens[hfRes.tokenIndexUsed ?? 0] ?? tokens[0];
  if (usedToken) {
    const spentSec =
      hfRes.reservedGpuSec ??
      estimateCloudQuotaSec(params.durationSec, params.hfPreset, params.restoreVoice, true);
    recordLocalQuotaUsage(usedToken, spentSec);
    params.onRefreshQuota();
  }

  const remuxed = await remuxWithCleanM4a(
    params.file,
    hfRes.cleanBlob,
    params.title,
    params.onProgress,
    { dualTrack: params.dualTrack, runId: params.runId }
  );
  cloudCompleted = true;
  await clearPendingCloudJob(await params.opfsStagePromise);
  params.onPendingJobChange(null);
  return { remuxed, engineLabel: "Cloud boost" };
}

export interface ResumeHfPendingParams {
  job: PendingCloudJob;
  hfToken: string;
  runId: string;
  signal: AbortSignal;
  onRefreshQuota: () => void;
  onProgress: ProgressFn;
}

/**
 * Resume an in-flight HF Space job and remux with its OPFS-staged original video if present.
 */
export async function resumeHfPendingJob(
  params: ResumeHfPendingParams
): Promise<ProviderOutcome> {
  const { job } = params;
  const hfRes = await resumeHFSpaceJob({
    spaceUrl: job.spaceUrl,
    hfToken: params.hfToken,
    eventId: job.eventId,
    preset: job.preset === "speech_only" ? "speech_only" : "speech_sfx",
    tokenIndex: job.tokenIndex,
    sessionHash: job.sessionHash,
    durationSec: job.durationSec,
    onProgress: params.onProgress,
    signal: params.signal,
  });

  const tokens = parseHfTokens(params.hfToken);
  const usedToken = tokens[hfRes.tokenIndexUsed ?? job.tokenIndex ?? 0] ?? tokens[0];
  if (usedToken) {
    const resumePreset: HFPresetQuota =
      job.preset === "speech_only" ? "speech_only" : "speech_sfx";
    const spentSec =
      hfRes.reservedGpuSec ??
      estimateCloudQuotaSec(job.durationSec, resumePreset, false, true);
    recordLocalQuotaUsage(usedToken, spentSec);
    params.onRefreshQuota();
  }

  const origFile = job.hasVideo ? await readPendingOriginalFile(job) : null;
  const remuxed: RemuxResult = origFile
    ? await remuxWithCleanM4a(origFile, hfRes.cleanBlob, job.title, params.onProgress, {
        dualTrack: job.dualTrack,
        runId: params.runId,
      })
    : {
        blob: hfRes.cleanBlob,
        filename: `${job.title} [clean].m4a`,
        mimeType: "audio/mp4",
        hasVideo: false,
        durationSec: job.durationSec,
      };

  return { remuxed, engineLabel: "Cloud boost" };
}
