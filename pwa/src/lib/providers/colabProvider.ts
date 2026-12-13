import {
  normalizeControllerUrl,
  resumeColabJob,
  submitAndAwaitColabJob,
  wakeColab,
  type ColabControllerStatus,
} from "../colabClient.ts";
import { isValidPairingCode, reconnectPairedColab } from "../colabPairing.ts";
import { logDiag } from "../diagnostics.ts";
import { remuxWithCleanM4a, type RemuxResult } from "../media.ts";
import {
  clearPendingCloudJob,
  readPendingOriginalFile,
  savePendingCloudJob,
  type PendingCloudJob,
} from "../pendingCloudJob.ts";
import type { ProgressFn, ProviderOutcome } from "./types.ts";

export interface RunColabJobParams {
  controllerUrl: string;
  accessKey: string;
  directTunnelUrl?: string;
  directToken?: string;
  pairCode?: string;
  file: File;
  title: string;
  hasVideo: boolean;
  durationSec: number;
  audioBlob: Blob;
  audioFilename: string;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  vadGate?: boolean;
  smartBypass?: boolean;
  restoreVoice?: boolean;
  preferOpus?: boolean;
  dualTrack: boolean;
  quality: "fast" | "balanced" | "high" | "studio";
  pushToken?: string;
  runId: string;
  signal: AbortSignal;
  opfsStagePromise: Promise<string | null>;
  onColabReady: (status: ColabControllerStatus) => void;
  onDirectTunnelUpdated?: (url: string, token: string) => void;
  onPendingJobChange: (job: PendingCloudJob | null) => void;
  onProgress: ProgressFn;
}

/**
 * Wake Colab GPU, submit compressed audio, track resumable job metadata, and remux clean output.
 */
export async function runColabJob(params: RunColabJobParams): Promise<ProviderOutcome> {
  let cloudCompleted = false;
  let directTunnel = (params.directTunnelUrl || "").trim().replace(/\/+$/, "");
  let directToken = (params.directToken || "").trim();
  let isDirect = Boolean(directTunnel && directToken);
  const canPair = Boolean(params.pairCode && isValidPairingCode(params.pairCode));

  let wakeInfo: { tunnelUrl: string; sessionToken: string };
  if (isDirect) {
    params.onProgress(22, "Connecting to Colab GPU...");
    wakeInfo = { tunnelUrl: directTunnel, sessionToken: directToken };
  } else if (!params.controllerUrl.trim() && canPair) {
    params.onProgress(22, "Finding paired Colab GPU...");
    const paired = await reconnectPairedColab(params.pairCode!, "", params.signal);
    if (!paired) {
      throw new Error("No running Colab found for your pairing code — press Play in Colab first.");
    }
    isDirect = true;
    directTunnel = paired.tunnelUrl;
    directToken = paired.token;
    params.onDirectTunnelUpdated?.(paired.tunnelUrl, paired.token);
    params.onColabReady(paired.status);
    wakeInfo = { tunnelUrl: paired.tunnelUrl, sessionToken: paired.token };
  } else {
    params.onProgress(22, "Waking Colab GPU...");
    const wakeRes = await wakeColab(params.controllerUrl, params.accessKey, {
      signal: params.signal,
      runId: params.runId,
    });
    params.onColabReady({
      status: "ready",
      tunnelUrl: wakeRes.tunnelUrl,
      sessionToken: wakeRes.sessionToken,
      gpuTier: wakeRes.gpuTier,
      gpuName: wakeRes.gpuName,
      modelReady: wakeRes.modelReady,
      activeJobs: wakeRes.activeJobs,
      queueDepth: wakeRes.queueDepth,
      idleTimeoutSec: wakeRes.idleTimeoutSec,
      idleRemainingSec: wakeRes.idleTimeoutSec,
      usageSummary: wakeRes.usageSummary,
    });
    wakeInfo = { tunnelUrl: wakeRes.tunnelUrl, sessionToken: wakeRes.sessionToken };
  }

  const submitWith = (targetWake: { tunnelUrl: string; sessionToken: string }, tunnelForMeta: string) =>
    submitAndAwaitColabJob({
      controllerUrl: isDirect ? "" : params.controllerUrl,
      accessKey: isDirect ? "" : params.accessKey,
      directMode: isDirect,
      wakeInfo: targetWake,
      audioBlob: params.audioBlob,
      filename: params.audioFilename,
      preset: params.preset,
      sfxGain: params.sfxGain,
      loudnorm: params.loudnorm,
      vadGate: params.vadGate ?? true,
      smartBypass: params.smartBypass ?? true,
      restoreVoice: params.restoreVoice ?? false,
      preferOpus: params.preferOpus ?? false,
      quality: params.quality,
      title: params.title,
      pushToken: params.pushToken,
      pushOrigin: typeof window !== "undefined" ? window.location.origin : undefined,
      runId: params.runId,
      onJobCreated: (meta) => {
        const baseJob: PendingCloudJob = {
          provider: "colab",
          eventId: meta.jobId,
          spaceUrl: isDirect ? tunnelForMeta : normalizeControllerUrl(params.controllerUrl),
          jobId: meta.jobId,
          tunnelUrl: meta.tunnelUrl,
          sessionToken: meta.sessionToken,
          controllerUrl: isDirect ? "" : normalizeControllerUrl(params.controllerUrl),
          title: params.title,
          filename: params.file.name,
          mimeType: params.file.type || "video/mp4",
          hasVideo: params.hasVideo,
          durationSec: params.durationSec,
          preset: params.preset,
          dualTrack: params.dualTrack,
          opfsFileName: null,
          createdAt: Date.now(),
        };
        savePendingCloudJob(baseJob);
        params.onPendingJobChange(baseJob);
        logDiag("cloud_event_saved", {
          runId: params.runId,
          provider: "colab",
          hasVideo: params.hasVideo,
          queuePos: meta.queuePosition,
        });
        void params.opfsStagePromise.then((opfsName) => {
          if (opfsName && !cloudCompleted) {
            const updated = { ...baseJob, opfsFileName: opfsName };
            savePendingCloudJob(updated);
            params.onPendingJobChange(updated);
          }
        });
      },
      onProgress: params.onProgress,
      signal: params.signal,
    });

  let colabRes: Awaited<ReturnType<typeof submitAndAwaitColabJob>>;
  try {
    colabRes = await submitWith(wakeInfo, directTunnel);
  } catch (err) {
    if (
      !isDirect ||
      !canPair ||
      (err instanceof DOMException && err.name === "AbortError")
    ) {
      throw err;
    }
    const refreshed = await reconnectPairedColab(params.pairCode!, "", params.signal);
    if (
      !refreshed ||
      (refreshed.tunnelUrl === wakeInfo.tunnelUrl && refreshed.token === wakeInfo.sessionToken)
    ) {
      throw err;
    }
    params.onDirectTunnelUpdated?.(refreshed.tunnelUrl, refreshed.token);
    params.onColabReady(refreshed.status);
    colabRes = await submitWith(
      { tunnelUrl: refreshed.tunnelUrl, sessionToken: refreshed.token },
      refreshed.tunnelUrl
    );
  }

  const remuxed = await remuxWithCleanM4a(
    params.file,
    colabRes.cleanBlob,
    params.title,
    params.onProgress,
    { dualTrack: params.dualTrack, runId: params.runId }
  );
  cloudCompleted = true;
  await clearPendingCloudJob(await params.opfsStagePromise);
  params.onPendingJobChange(null);
  return { remuxed, engineLabel: "Colab GPU" };
}

export interface ResumeColabPendingParams {
  job: PendingCloudJob;
  runId: string;
  signal: AbortSignal;
  onProgress: ProgressFn;
}

/**
 * Resume a previously submitted Colab GPU job and remux with its OPFS-staged original video if present.
 */
export async function resumeColabPendingJob(
  params: ResumeColabPendingParams
): Promise<ProviderOutcome> {
  const { job } = params;
  const colabRes = await resumeColabJob({
    jobId: job.jobId!,
    tunnelUrl: job.tunnelUrl!,
    sessionToken: job.sessionToken!,
    runId: params.runId,
    onProgress: params.onProgress,
    signal: params.signal,
  });

  const origFile = job.hasVideo ? await readPendingOriginalFile(job) : null;
  const remuxed: RemuxResult = origFile
    ? await remuxWithCleanM4a(origFile, colabRes.cleanBlob, job.title, params.onProgress, {
        dualTrack: job.dualTrack,
        runId: params.runId,
      })
    : {
        blob: colabRes.cleanBlob,
        filename: `${job.title} [clean].m4a`,
        mimeType: "audio/mp4",
        hasVideo: false,
        durationSec: job.durationSec,
      };

  return { remuxed, engineLabel: "Colab GPU" };
}
