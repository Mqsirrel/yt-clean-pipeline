import {
  AudioBufferSource,
  BufferTarget,
  EncodedAudioPacketSource,
  EncodedPacketSink,
  EncodedVideoPacketSource,
  type Input,
  type InputAudioTrack,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  StreamTarget,
} from "mediabunny";
import { resamplePolyphase } from "../resampler.ts";
import {
  LOCAL_CKPT_MIN_DURATION_SEC,
  saveLocalCheckpoint,
  type LocalCheckpoint,
} from "../localCheckpoint.ts";
import { getModelEntry, type OfflineModelId } from "../modelsManifest.ts";
import { InterleavedPacketPumper, prepareDualOriginalAudioTrack } from "./target.ts";
import {
  STREAM_WINDOW_SEC,
  TARGET_SEPARATION_SAMPLE_RATE,
  type MediaInspection,
  type Mp4FastStartConfig,
} from "./types.ts";

export interface StreamWindowConfig {
  winSec: number;
  ovSec: number;
  yieldMs: number;
}

/**
 * Resolve streaming window duration, overlap, and UI yield interval per model and RAM profile.
 */
export function resolveStreamWindowConfig(
  model: OfflineModelId,
  safeLowRam: boolean,
  effectiveLowRam: boolean,
  isMobile: boolean
): StreamWindowConfig {
  if (model === "spleeter") {
    return { winSec: safeLowRam ? 5.94 : 11.88, ovSec: 0.4, yieldMs: 0 };
  }
  if (model === "mdx" || model === "vocft" || model === "dual_prior") {
    return effectiveLowRam
      ? { winSec: 2.97, ovSec: 0.25, yieldMs: 0 }
      : { winSec: 5.94, ovSec: 0.4, yieldMs: 0 };
  }
  if (model === "kim") {
    return effectiveLowRam
      ? { winSec: 2.97, ovSec: 0.25, yieldMs: 4 }
      : { winSec: 5.94, ovSec: 0.4, yieldMs: 0 };
  }
  if (model === "roformer") {
    return { winSec: 8.0, ovSec: 0.8, yieldMs: 0 };
  }
  if (model === "scnet") {
    return { winSec: 5.92, ovSec: 0.5, yieldMs: 0 };
  }
  if (model === "mrx") {
    return safeLowRam
      ? { winSec: 2.0, ovSec: 0.25, yieldMs: 20 }
      : isMobile
        ? { winSec: 3.0, ovSec: 0.25, yieldMs: 8 }
        : { winSec: STREAM_WINDOW_SEC, ovSec: 0.35, yieldMs: 5 };
  }
  return { winSec: 12.0, ovSec: 1.0, yieldMs: 25 };
}

/**
 * Resolve the user-facing model label from the central model manifest.
 */
export function getStreamModelUsedLabel(
  model: OfflineModelId,
  cascadeSpleeter: boolean
): string {
  const meta = getModelEntry(model);
  if (cascadeSpleeter && meta.cascadeDisplayLabel) {
    return meta.cascadeDisplayLabel;
  }
  return meta.displayLabel;
}

/**
 * Silence-window fast-skip check: windows below -55 dBFS RMS and -42 dBFS peak
 * need zero neural inference.
 */
export function isSilentAudioWindow(sliceData: Float32Array[]): boolean {
  let peakAbs = 0;
  let sumSq = 0;
  let sampleCount = 0;
  for (let ch = 0; ch < sliceData.length; ch++) {
    const arr = sliceData[ch];
    for (let i = 0; i < arr.length; i += 8) {
      const v = arr[i];
      const abs = v < 0 ? -v : v;
      if (abs > peakAbs) peakAbs = abs;
      sumSq += v * v;
      sampleCount += 1;
    }
  }
  const rms = sampleCount > 0 ? Math.sqrt(sumSq / sampleCount) : 0;
  return rms < 0.0018 && peakAbs < 0.008;
}

/**
 * Pop exactly `count` frames from the front of per-channel pending chunk queues.
 */
export function takePendingFrames(
  pendingChunks: Float32Array[][],
  outChannels: number,
  count: number
): Float32Array[] {
  const out = Array.from({ length: outChannels }, () => new Float32Array(count));
  for (let ch = 0; ch < outChannels; ch++) {
    let written = 0;
    const queue = pendingChunks[ch];
    while (written < count && queue.length > 0) {
      const head = queue[0];
      const take = Math.min(count - written, head.length);
      out[ch].set(head.subarray(0, take), written);
      written += take;
      if (take < head.length) {
        queue[0] = head.subarray(take);
      } else {
        queue.shift();
      }
    }
  }
  return out;
}

/**
 * Clone the trailing `tailCount` frames from planar channels for next-window overlap prepend.
 */
export function cloneChannelTail(
  arrs: Float32Array[],
  tailCount: number
): Float32Array[] {
  const len = arrs[0]?.length ?? 0;
  const take = Math.min(len, tailCount);
  const offset = len - take;
  return arrs.map((ch) => new Float32Array(ch.subarray(offset, len)));
}

/**
 * Append a decoded WebAudio/Mediabunny AudioBuffer into planar 44.1 kHz pending queues.
 */
export function appendDecodedBufferToPending(
  buf: AudioBuffer,
  skipSamples: number,
  downmixMono: boolean,
  outChannels: number,
  pendingChunks: Float32Array[][]
): number {
  const srcRate = buf.sampleRate;
  const bufCh = buf.numberOfChannels;
  const sliceLen = buf.length - skipSamples;

  if (downmixMono) {
    const mono = new Float32Array(sliceLen);
    const scale = 1 / bufCh;
    for (let ch = 0; ch < bufCh; ch++) {
      const src = buf.getChannelData(ch);
      for (let i = 0; i < sliceLen; i++) {
        mono[i] += src[skipSamples + i] * scale;
      }
    }
    const resampled = resamplePolyphase(mono, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
    pendingChunks[0].push(resampled);
    return resampled.length;
  }

  let addedFrames = 0;
  for (let ch = 0; ch < outChannels; ch++) {
    const rawCh = buf.getChannelData(Math.min(ch, bufCh - 1));
    const copy = new Float32Array(skipSamples > 0 ? rawCh.subarray(skipSamples) : rawCh);
    const resampled = resamplePolyphase(copy, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
    pendingChunks[ch].push(resampled);
    if (ch === 0) addedFrames = resampled.length;
  }
  return addedFrames;
}

export interface StreamOutputSetup {
  output: Output<Mp4OutputFormat, BufferTarget | StreamTarget>;
  cleanAudioSource: AudioBufferSource;
  hasVideoTrack: boolean;
  vPumper: InterleavedPacketPumper | null;
  origAPumper: InterleavedPacketPumper | null;
}

/**
 * Configure Mediabunny MP4 output, clean AAC/Opus audio track, passthrough video track,
 * and optional second Original audio track.
 */
export async function setupStreamOutputTracks(params: {
  input: Input;
  info: MediaInspection;
  chosenCodec: "aac" | "opus";
  audioTrack: InputAudioTrack;
  dualTrack: boolean;
  fsCfg: Mp4FastStartConfig;
  target: BufferTarget | StreamTarget;
}): Promise<StreamOutputSetup> {
  const { input, info, chosenCodec, audioTrack, dualTrack, fsCfg, target } = params;
  const origLang = await audioTrack.getLanguageCode();
  const output = new Output({
    format: new Mp4OutputFormat({ fastStart: fsCfg.fastStart }),
    target,
  });

  const cleanAudioSource = new AudioBufferSource({
    codec: chosenCodec,
    bitrate: QUALITY_HIGH,
  });
  output.addAudioTrack(cleanAudioSource, {
    name: "Clean",
    languageCode: origLang,
    disposition: { default: true },
    maximumPacketCount: fsCfg.maxAudioPackets,
  });

  let vPumper: InterleavedPacketPumper | null = null;
  let origAPumper: InterleavedPacketPumper | null = null;
  let hasVideoTrack = false;

  const videoTrack = info.hasVideo ? await input.getPrimaryVideoTrack() : null;
  if (videoTrack) {
    const vCodec = await videoTrack.getCodec();
    if (vCodec) {
      const [vConfig, rotation, vLang] = await Promise.all([
        videoTrack.getDecoderConfig(),
        videoTrack.getRotation(),
        videoTrack.getLanguageCode(),
      ]);
      const videoSource = new EncodedVideoPacketSource(vCodec);
      output.addVideoTrack(videoSource, {
        rotation,
        languageCode: vLang,
        decoderConfig: vConfig ?? undefined,
        maximumPacketCount: fsCfg.maxVideoPackets,
      });
      vPumper = new InterleavedPacketPumper(
        new EncodedPacketSink(videoTrack),
        videoSource,
        vConfig
      );
      hasVideoTrack = true;
    }
  }

  const dualMeta = hasVideoTrack
    ? await prepareDualOriginalAudioTrack(audioTrack, dualTrack)
    : null;
  if (dualMeta) {
    const origAudioSource = new EncodedAudioPacketSource(dualMeta.codec);
    output.addAudioTrack(origAudioSource, {
      name: "Original",
      languageCode: dualMeta.lang,
      disposition: { default: false },
      decoderConfig: dualMeta.config ?? undefined,
      maximumPacketCount: fsCfg.maxAudioPackets,
    });
    origAPumper = new InterleavedPacketPumper(
      new EncodedPacketSink(dualMeta.track),
      origAudioSource,
      dualMeta.config
    );
  }

  await output.start();
  return { output, cleanAudioSource, hasVideoTrack, vPumper, origAPumper };
}

/**
 * Serialized async mux write queue tracking mux time and backpressure wait time.
 */
export function createStreamWriteQueue() {
  let prevWrite: Promise<void> = Promise.resolve();
  let writeError: unknown = null;
  let muxMs = 0;
  let muxWaitMs = 0;

  const enqueue = async (fn: () => Promise<void>) => {
    const tWait0 = performance.now();
    await prevWrite;
    muxWaitMs += performance.now() - tWait0;
    if (writeError) throw writeError;
    prevWrite = (async () => {
      const tMux0 = performance.now();
      try {
        await fn();
      } finally {
        muxMs += performance.now() - tMux0;
      }
    })().catch((err) => {
      writeError = err;
    });
  };

  const flush = async () => {
    const tWait0 = performance.now();
    await prevWrite;
    muxWaitMs += performance.now() - tWait0;
    if (writeError) throw writeError;
  };

  return {
    enqueue,
    flush,
    addMuxMs: (delta: number) => {
      muxMs += delta;
    },
    getStats: () => ({ muxMs, muxWaitMs }),
  };
}

/**
 * Prepend overlapping tail frames from the previous window onto fresh input frames.
 */
export function prependOverlapTail(
  tailRaw: Float32Array[] | null,
  freshInput: Float32Array[],
  outChannels: number
): Float32Array[] {
  const prependFrames = tailRaw?.[0]?.length ?? 0;
  const freshLen = freshInput[0]?.length ?? 0;
  if (!tailRaw || prependFrames === 0) return freshInput;
  return Array.from({ length: outChannels }, (_, ch) => {
    const combined = new Float32Array(prependFrames + freshLen);
    combined.set(tailRaw[ch], 0);
    combined.set(freshInput[ch], prependFrames);
    return combined;
  });
}

export {
  replayCheckpointPcmToSource,
  createLocalCheckpointWriter,
  clearLocalCheckpoint,
  LOCAL_CKPT_MIN_DURATION_SEC,
  type LocalCheckpointWriter,
} from "../localCheckpoint.ts";

/**
 * Initialize checkpoint writer and replay previously emitted PCM frames on resume.
 */
export async function initAndReplayCheckpoint(params: {
  useCheckpoint: boolean;
  resumeCheckpoint?: LocalCheckpoint;
  pcmOpfsFileName: string;
  outChannels: number;
  emittedFrames: number;
  resumeFromSec: number;
  sampleRate: number;
  onReplaySlice: (channels: Float32Array[], sliceEndSec: number) => Promise<void>;
  onReplayed?: (info: { emittedFrames: number; resumeFromSec: number }) => void;
}): Promise<import("../localCheckpoint.ts").LocalCheckpointWriter | null> {
  const {
    useCheckpoint,
    resumeCheckpoint,
    pcmOpfsFileName,
    outChannels,
    emittedFrames,
    resumeFromSec,
    sampleRate,
    onReplaySlice,
    onReplayed,
  } = params;
  const { createLocalCheckpointWriter, replayCheckpointPcmToSource } = await import(
    "../localCheckpoint.ts"
  );
  if (resumeCheckpoint && emittedFrames > 0) {
    await replayCheckpointPcmToSource(
      resumeCheckpoint.pcmOpfsFileName,
      outChannels,
      emittedFrames,
      sampleRate,
      onReplaySlice
    );
    onReplayed?.({ emittedFrames, resumeFromSec });
  }
  if (!useCheckpoint) return null;
  return createLocalCheckpointWriter(pcmOpfsFileName, outChannels, emittedFrames);
}

/**
 * Compute initial checkpoint paths, resume offsets, and lazy OPFS original-file staging callback.
 */
export function prepareStreamCheckpointContext(params: {
  file: File;
  model: OfflineModelId;
  durationSec: number;
  enableCheckpoint: boolean;
  resumeCheckpoint?: LocalCheckpoint;
  runId: string;
}) {
  const { file, model, durationSec, enableCheckpoint, resumeCheckpoint, runId } = params;
  const useCheckpoint = Boolean(
    (enableCheckpoint || resumeCheckpoint) && durationSec > LOCAL_CKPT_MIN_DURATION_SEC
  );
  const ckptId =
    resumeCheckpoint?.id ?? `lc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const pcmOpfsFileName =
    resumeCheckpoint?.pcmOpfsFileName ?? `ytclean_ckpt_${ckptId}.pcm`;
  let origOpfsFileName: string | null = resumeCheckpoint?.origOpfsFileName ?? null;
  const skipLargeOrigStage =
    !resumeCheckpoint &&
    (model === "spleeter" || model === "mdx") &&
    file.size > 80 * 1024 * 1024;
  let origStageStarted = Boolean(origOpfsFileName) || !useCheckpoint || skipLargeOrigStage;
  let origStagePromise: Promise<string | null> = Promise.resolve(origOpfsFileName);
  const ensureOrigStagingStarted = () => {
    if (origStageStarted) return;
    origStageStarted = true;
    import("../pendingCloudJob.ts")
      .then(({ stageOriginalFileInOpfs }) => {
        origStagePromise = stageOriginalFileInOpfs(file, runId)
          .then((name) => {
            if (name) origOpfsFileName = name;
            return name;
          })
          .catch(() => null);
      })
      .catch(() => {});
  };
  if (useCheckpoint && resumeCheckpoint && !origOpfsFileName) {
    ensureOrigStagingStarted();
  }
  return {
    useCheckpoint,
    ckptId,
    pcmOpfsFileName,
    getOrigOpfsFileName: () => origOpfsFileName,
    getOrigStagePromise: () => origStagePromise,
    ensureOrigStagingStarted,
  };
}

/**
 * Persist incremental local checkpoint metadata during long streaming runs.
 */
export function persistStreamCheckpointMeta(
  ckpt: Omit<LocalCheckpoint, "sampleRate" | "createdAt">
): void {
  saveLocalCheckpoint({
    ...ckpt,
    sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
    createdAt: Date.now(),
  });
}

/**
 * Track time spent with the page hidden (`document.visibilityState === "hidden"`)
 * so background suspension gaps are excluded from active inference and RTF timing.
 */
export function createVisibilityPauseTracker(): {
  getHiddenMs: () => number;
  dispose: () => void;
} {
  if (typeof document === "undefined" || typeof document.addEventListener !== "function") {
    return { getHiddenMs: () => 0, dispose: () => {} };
  }
  let hiddenAccMs = 0;
  let hiddenStart: number | null =
    document.visibilityState === "hidden" ? performance.now() : null;
  let disposed = false;

  const onVisibilityChange = () => {
    if (disposed) return;
    const now = performance.now();
    if (document.visibilityState === "hidden") {
      if (hiddenStart === null) hiddenStart = now;
    } else if (hiddenStart !== null) {
      hiddenAccMs += Math.max(0, now - hiddenStart);
      hiddenStart = null;
    }
  };

  document.addEventListener("visibilitychange", onVisibilityChange);
  return {
    getHiddenMs: () =>
      hiddenAccMs + (hiddenStart !== null ? Math.max(0, performance.now() - hiddenStart) : 0),
    dispose: () => {
      if (disposed) return;
      if (hiddenStart !== null) {
        hiddenAccMs += Math.max(0, performance.now() - hiddenStart);
        hiddenStart = null;
      }
      disposed = true;
      document.removeEventListener("visibilitychange", onVisibilityChange);
    },
  };
}
