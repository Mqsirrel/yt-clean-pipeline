import {
  clearLocalCheckpoint,
  readCheckpointOriginalFile,
  type LocalCheckpoint,
} from "../localCheckpoint.ts";
import { streamSeparateAndRemux } from "../media.ts";
import { LS_INFLIGHT_SEP } from "../smartRouter.ts";
import type { OfflineModelId } from "../../workers/separator.worker.ts";
import type { ProgressFn, ProviderOutcome } from "./types.ts";

export interface RunDeviceJobParams {
  file: File;
  title: string;
  model: OfflineModelId;
  isModelCached: boolean;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  vadGate?: boolean;
  dualTrack: boolean;
  cascadeSpleeter: boolean;
  safeLowRam: boolean;
  runId: string;
  signal: AbortSignal;
  onProgress: ProgressFn;
  onClearPendingCheckpoint: () => void;
  onRefreshCache: () => void;
}

/**
 * Execute on-device neural separation and streaming MP4/M4A remuxing.
 */
export async function runDeviceJob(params: RunDeviceJobParams): Promise<ProviderOutcome> {
  params.onProgress(
    10,
    params.isModelCached ? "Reading audio…" : "Downloading engine (once)…"
  );
  await clearLocalCheckpoint().catch(() => {});
  params.onClearPendingCheckpoint();
  try {
    localStorage.setItem(LS_INFLIGHT_SEP, "1");
  } catch {
    // Ignore storage errors
  }

  const remuxed = await streamSeparateAndRemux({
    file: params.file,
    baseName: params.title,
    model: params.model,
    preset: params.preset,
    sfxGain: params.sfxGain,
    loudnorm: params.loudnorm,
    vadGate: params.vadGate,
    dualTrack: params.dualTrack,
    cascadeSpleeter: params.cascadeSpleeter,
    safeLowRam: params.safeLowRam,
    enableCheckpoint: true,
    runId: params.runId,
    onProgress: params.onProgress,
    signal: params.signal,
  });

  params.onRefreshCache();
  return { remuxed, engineLabel: "On-device" };
}

export interface ResumeDeviceCheckpointParams {
  checkpoint: LocalCheckpoint;
  safeLowRam: boolean;
  runId: string;
  signal: AbortSignal;
  onProgress: ProgressFn;
  onClearPendingCheckpoint: () => void;
}

/**
 * Resume an interrupted on-device separation job from its OPFS PCM checkpoint.
 */
export async function resumeDeviceCheckpointJob(
  params: ResumeDeviceCheckpointParams
): Promise<ProviderOutcome & { origSizeBytes: number }> {
  const { checkpoint: ckpt } = params;
  const origFile = await readCheckpointOriginalFile(ckpt);
  if (!origFile) {
    await clearLocalCheckpoint(ckpt);
    params.onClearPendingCheckpoint();
    throw new Error("Original media for resume is no longer in offline storage.");
  }

  try {
    localStorage.setItem(LS_INFLIGHT_SEP, "1");
  } catch {
    // Ignore storage errors
  }

  const remuxed = await streamSeparateAndRemux({
    file: origFile,
    baseName: ckpt.title,
    model: "mrx",
    preset: ckpt.preset,
    sfxGain: ckpt.sfxGain,
    loudnorm: ckpt.loudnorm,
    dualTrack: ckpt.dualTrack,
    safeLowRam: params.safeLowRam,
    enableCheckpoint: true,
    resumeCheckpoint: ckpt,
    runId: params.runId,
    onProgress: params.onProgress,
    signal: params.signal,
  });

  return { remuxed, engineLabel: "On-device", origSizeBytes: origFile.size };
}
