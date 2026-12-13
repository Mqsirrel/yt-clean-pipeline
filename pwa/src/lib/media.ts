export { isMobileOrIos } from "./platform.ts";
export {
  computeMp4FastStartConfig,
  FAST_MONO_THRESHOLD_SEC,
  LONG_MONO_THRESHOLD_SEC,
  MAX_CLOUD_AUDIO_UPLOAD_BYTES,
  STREAM_OVERLAP_SEC,
  STREAM_WINDOW_SEC,
  TARGET_SEPARATION_SAMPLE_RATE,
  type MediaInspection,
  type Mp4FastStartConfig,
  type RemuxResult,
  type StreamSeparateRemuxParams,
  type StreamSeparateRemuxResult,
} from "./media/types.ts";
export {
  compactAudioForCloudUpload,
  decodeAudioToPcm,
  extractCompressedAudio,
  inspectMediaFile,
} from "./media/inspect.ts";
export { remuxWithCleanM4a, remuxWithCleanPcm } from "./media/remux.ts";
export { streamSeparateAndRemux } from "./media/streamPipeline.ts";
