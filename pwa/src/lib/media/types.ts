import type { LocalCheckpoint } from "../localCheckpoint.ts";
import type { OfflineModelId } from "../../workers/separator.worker.ts";

export const TARGET_SEPARATION_SAMPLE_RATE = 44100;
export const FAST_MONO_THRESHOLD_SEC = 20;
export const LONG_MONO_THRESHOLD_SEC = 90;
export const STREAM_WINDOW_SEC = 4.0;
export const STREAM_OVERLAP_SEC = 0.4;
export const MAX_CLOUD_AUDIO_UPLOAD_BYTES = 40 * 1024 * 1024;
export const MP4_COPY_AUDIO_CODECS = new Set(["aac", "mp3", "opus", "flac"]);

export interface Mp4FastStartConfig {
  fastStart: "reserve" | false;
  maxVideoPackets: number | undefined;
  maxAudioPackets: number | undefined;
}

/**
 * Compute Safe MP4 Fast Start ("reserve") metadata limits so moov atom lands at the
 * start of the output MP4 without buffering all chunks in RAM.
 */
export function computeMp4FastStartConfig(durationSec: number): Mp4FastStartConfig {
  if (Number.isFinite(durationSec) && durationSec > 0 && durationSec < 14400) {
    return {
      fastStart: "reserve",
      maxVideoPackets: Math.max(6000, Math.ceil(durationSec * 150) + 6000),
      maxAudioPackets: Math.max(6000, Math.ceil(durationSec * 100) + 6000),
    };
  }
  return {
    fastStart: false,
    maxVideoPackets: undefined,
    maxAudioPackets: undefined,
  };
}

export interface MediaInspection {
  hasVideo: boolean;
  hasAudio: boolean;
  durationSec: number;
  videoCodec: string | null;
  audioCodec: string | null;
  videoWidth?: number | null;
  videoHeight?: number | null;
  audioChannels?: number | null;
  audioSampleRate?: number | null;
  container?: string | null;
}

export interface RemuxResult {
  blob: Blob;
  filename: string;
  mimeType: string;
  hasVideo: boolean;
  durationSec: number;
  opfsTempFileName?: string;
  cleanupTemp?: () => Promise<void>;
}

export interface StreamSeparateRemuxParams {
  file: File;
  baseName: string;
  model: OfflineModelId;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  vadGate?: boolean;
  smartBypass?: boolean;
  voicePolish?: boolean;
  dualTrack?: boolean;
  denoiseTta?: boolean;
  cascadeSpleeter?: boolean;
  safeLowRam?: boolean;
  enableCheckpoint?: boolean;
  resumeCheckpoint?: LocalCheckpoint;
  runId?: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

export interface StreamSeparateRemuxResult extends RemuxResult {
  backendUsed: "webgpu" | "wasm";
  modelUsed: string;
}
