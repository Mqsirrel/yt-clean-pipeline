import {
  ALL_FORMATS,
  AudioBufferSink,
  BlobSource,
  BufferTarget,
  Input,
  type InputAudioTrack,
  Mp4OutputFormat,
  Output,
  StreamTarget,
  canEncodeAudio,
} from "mediabunny";
import {
  applyStreamingGainInPlace,
  spliceCrossfadeChunk,
  type StreamingGainState,
} from "../audioMath.ts";
import { createDiagRunId, logDiag } from "../diagnostics.ts";
import {
  clearLocalCheckpoint,
  createLocalCheckpointWriter,
  LOCAL_CKPT_MIN_DURATION_SEC,
  replayCheckpointPcmToSource,
  type LocalCheckpointWriter,
} from "../localCheckpoint.ts";
import { offlineClient } from "../offlineClient.ts";
import { stageOriginalFileInOpfs } from "../pendingCloudJob.ts";
import { isMobileOrIos } from "../platform.ts";
import { inspectMediaFile } from "./inspect.ts";
import { runFullDecodeFallback } from "./remux.ts";
import {
  appendDecodedBufferToPending,
  cloneChannelTail,
  createStreamWriteQueue,
  getStreamModelUsedLabel,
  isSilentAudioWindow,
  persistStreamCheckpointMeta,
  prependOverlapTail,
  resolveStreamWindowConfig,
  setupStreamOutputTracks,
  takePendingFrames,
} from "./streamHelpers.ts";
import {
  createLowRamMp4Target,
  feedPcmInSlices,
  type InterleavedPacketPumper,
} from "./target.ts";
import {
  computeMp4FastStartConfig,
  FAST_MONO_THRESHOLD_SEC,
  LONG_MONO_THRESHOLD_SEC,
  TARGET_SEPARATION_SAMPLE_RATE,
  type StreamSeparateRemuxParams,
  type StreamSeparateRemuxResult,
} from "./types.ts";

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * True low-RAM streaming separation & MP4 remux pipeline:
 * decodes audio slices -> separates via persistent worker ONNX session ->
 * crossfades overlap tail -> encodes AAC & interleaves video packets on the fly ->
 * writes incrementally to OPFS StreamTarget.
 */
export async function streamSeparateAndRemux(
  params: StreamSeparateRemuxParams
): Promise<StreamSeparateRemuxResult> {
  const {
    file,
    baseName,
    model,
    preset,
    sfxGain,
    loudnorm,
    vadGate = true,
    dualTrack = false,
    denoiseTta = false,
    cascadeSpleeter = false,
    safeLowRam = false,
    enableCheckpoint = false,
    resumeCheckpoint,
    onProgress,
    signal,
  } = params;

  if (signal?.aborted) throw new Error("Cancelled");

  const info = await inspectMediaFile(file);
  if (!info.hasAudio) {
    throw new Error("This file has no audio track.");
  }

  let chosenCodec: "aac" | "opus" | null = null;
  if (await canEncodeAudio("aac").catch(() => false)) {
    chosenCodec = "aac";
  } else if (await canEncodeAudio("opus").catch(() => false)) {
    chosenCodec = "opus";
  }

  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });

  let canStreamMediabunny = Boolean(chosenCodec);
  let audioTrack: InputAudioTrack | null = null;

  try {
    audioTrack = await input.getPrimaryAudioTrack();
    if (!audioTrack || !(await audioTrack.canDecode())) {
      canStreamMediabunny = false;
    }
  } catch {
    canStreamMediabunny = false;
  }

  const runId = params.runId ?? createDiagRunId();
  const tStream0 = performance.now();
  const isMobile = isMobileOrIos();
  const effectiveLowRam = Boolean(safeLowRam || isMobile);

  logDiag("stream_init", {
    runId,
    hasVideo: info.hasVideo,
    durationSec: Number(info.durationSec.toFixed(1)),
    canStreamMediabunny,
    chosenCodec,
    safeLowRam,
    isMobile,
  });

  if (!canStreamMediabunny || !audioTrack || !chosenCodec) {
    input.dispose();
    if (info.hasVideo && !chosenCodec) {
      logDiag("webcodecs_missing", { runId, hasVideo: true });
      throw new Error("Browser WebCodecs audio encoder (AAC/Opus) is required to mux MP4 video.");
    }
    return runFullDecodeFallback({
      file,
      info,
      baseName,
      model,
      preset,
      sfxGain,
      loudnorm,
      vadGate,
      dualTrack,
      denoiseTta,
      cascadeSpleeter,
      effectiveLowRam,
      runId,
      tStream0,
      reason: !chosenCodec ? "no_audio_encoder" : "audio_track_decode_unsupported",
      onProgress,
      signal,
    });
  }

  onProgress?.(10, "Reading audio…");
  const lowRamTarget = await createLowRamMp4Target(runId);
  logDiag("target_ready", { runId, mode: lowRamTarget.mode });
  let output: Output<Mp4OutputFormat, BufferTarget | StreamTarget> | null = null;
  let vPumper: InterleavedPacketPumper | null = null;
  let origAPumper: InterleavedPacketPumper | null = null;
  let finalBackendUsed: "webgpu" | "wasm" = "wasm";

  try {
    const sourceChannels = await audioTrack.getNumberOfChannels();
    const monoThreshold = model === "mrx" ? FAST_MONO_THRESHOLD_SEC : LONG_MONO_THRESHOLD_SEC;
    const isStereoConvModel = model === "spleeter" || model === "mdx" || model === "kim";
    const downmixMono = isStereoConvModel
      ? sourceChannels > 1 && safeLowRam
      : sourceChannels > 1 && (safeLowRam || info.durationSec > monoThreshold);
    const outChannels = resumeCheckpoint
      ? Math.max(1, resumeCheckpoint.outChannels)
      : downmixMono
        ? 1
        : Math.max(1, Math.min(2, sourceChannels));

    const fsCfg = computeMp4FastStartConfig(info.durationSec);
    const setup = await setupStreamOutputTracks({
      input,
      info,
      chosenCodec,
      audioTrack,
      dualTrack,
      fsCfg,
      target: lowRamTarget.target,
    });
    output = setup.output;
    vPumper = setup.vPumper;
    origAPumper = setup.origAPumper;
    const { cleanAudioSource, hasVideoTrack } = setup;

    const winCfg = resolveStreamWindowConfig(model, safeLowRam, effectiveLowRam, isMobile);
    const forceSingleThread = Boolean(safeLowRam);
    const windowFrames = Math.round(winCfg.winSec * TARGET_SEPARATION_SAMPLE_RATE);
    const overlapFrames = Math.round(winCfg.ovSec * TARGET_SEPARATION_SAMPLE_RATE);
    const stepFrames = Math.max(1, windowFrames - overlapFrames);
    const totalExpectedFrames =
      info.durationSec > 0
        ? Math.max(1, Math.round(info.durationSec * TARGET_SEPARATION_SAMPLE_RATE))
        : 0;
    const isShortClip =
      !resumeCheckpoint &&
      totalExpectedFrames > 0 &&
      totalExpectedFrames <= windowFrames + overlapFrames;

    const useCheckpoint = Boolean(
      (enableCheckpoint || resumeCheckpoint) &&
        info.durationSec > LOCAL_CKPT_MIN_DURATION_SEC
    );
    const ckptId =
      resumeCheckpoint?.id ??
      `lc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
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
      origStagePromise = stageOriginalFileInOpfs(file, runId)
        .then((name) => {
          if (name) origOpfsFileName = name;
          return name;
        })
        .catch(() => null);
    };
    if (useCheckpoint && resumeCheckpoint && !origOpfsFileName) {
      ensureOrigStagingStarted();
    }

    let ckptWriter: LocalCheckpointWriter | null = null;
    const sink = new AudioBufferSink(audioTrack);
    const pendingChunks: Float32Array[][] = Array.from({ length: outChannels }, () => []);
    let pendingFrames = 0;
    let processedInputFrames = 0;
    let emittedFrames = resumeCheckpoint?.emittedFrames ?? 0;
    let resumeFromSec = resumeCheckpoint?.resumeFromSec ?? 0;
    let chunkCount = 0;
    const tailState: { raw: Float32Array[] | null; clean: Float32Array[] | null } = {
      raw: null,
      clean: null,
    };
    const gainState: StreamingGainState = { currentGain: 1 };

    if (resumeCheckpoint && emittedFrames > 0) {
      onProgress?.(11, "Reading audio…");
      await replayCheckpointPcmToSource(
        resumeCheckpoint.pcmOpfsFileName,
        outChannels,
        emittedFrames,
        TARGET_SEPARATION_SAMPLE_RATE,
        async (channels, sliceEndSec) => {
          applyStreamingGainInPlace(channels, gainState, loudnorm, TARGET_SEPARATION_SAMPLE_RATE);
          await feedPcmInSlices(cleanAudioSource, channels, TARGET_SEPARATION_SAMPLE_RATE);
          await Promise.all([
            vPumper?.pumpUpTo(sliceEndSec + 2),
            origAPumper?.pumpUpTo(sliceEndSec + 2),
          ]);
        }
      );
      processedInputFrames = Math.round(resumeFromSec * TARGET_SEPARATION_SAMPLE_RATE);
      logDiag("ckpt_replayed", {
        runId,
        emittedFrames,
        resumeFromSec: Number(resumeFromSec.toFixed(1)),
      });
    }

    if (useCheckpoint) {
      ckptWriter = await createLocalCheckpointWriter(pcmOpfsFileName, outChannels, emittedFrames);
    }

    let decodeMs = 0;
    let totalChunkMs = 0;
    let modelLoadMs = 0;
    let silentSkippedChunks = 0;
    let lastModelVariant: string | undefined;
    const writeQueue = createStreamWriteQueue();

    const persistCkptMeta = () => {
      if (!ckptWriter) return;
      persistStreamCheckpointMeta({
        id: ckptId,
        title: baseName,
        filename: file.name,
        mimeType: file.type || (info.hasVideo ? "video/mp4" : "audio/mp4"),
        hasVideo: info.hasVideo,
        durationSec: info.durationSec,
        outChannels,
        preset,
        sfxGain,
        loudnorm,
        dualTrack,
        origOpfsFileName,
        pcmOpfsFileName,
        emittedFrames,
        resumeFromSec,
      });
    };

    const takeFrontFrames = (count: number) => {
      const out = takePendingFrames(pendingChunks, outChannels, count);
      pendingFrames -= count;
      return out;
    };

    const processWindow = async (freshInput: Float32Array[], isLast: boolean) => {
      if (signal?.aborted) throw new Error("Cancelled");
      const freshLen = freshInput[0]?.length ?? 0;
      if (freshLen === 0 && !isLast) return;

      const sliceData = prependOverlapTail(tailState.raw, freshInput, outChannels);
      tailState.raw = !isLast && freshLen > 0 ? cloneChannelTail(sliceData, overlapFrames) : null;

      const thisChunkIdx = chunkCount;
      if (thisChunkIdx === 0) {
        onProgress?.(13, "Loading AI engine…");
        logDiag("first_chunk_start", {
          runId,
          winSec: winCfg.winSec,
          channels: outChannels,
          effectiveLowRam,
          forceSingleThread,
          resumed: Boolean(resumeCheckpoint),
        });
      }

      const silentWin = isSilentAudioWindow(sliceData);
      if (silentWin) silentSkippedChunks += 1;

      const tChunk0 = performance.now();
      const sepRes = silentWin
        ? {
            channelData: sliceData.map((arr) => new Float32Array(arr.length)),
            sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
            backendUsed: finalBackendUsed,
          }
        : await offlineClient.separateChunk({
            channelData: sliceData,
            sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
            model,
            preset,
            sfxGain,
            loudnorm: isShortClip && isLast && !tailState.clean ? loudnorm : false,
            postCleanup: true,
            vadGate,
            denoiseTta,
            cascadeSpleeter,
            lowRam: effectiveLowRam,
            forceSingleThread,
            onStage: (st) => {
              if (st.stage === "model_load_done" && typeof st.loadMs === "number") {
                modelLoadMs += st.loadMs;
                if (st.modelVariant) lastModelVariant = st.modelVariant;
              }
              logDiag(st.stage, {
                runId,
                backend: st.backend,
                threads: st.threads,
                loadMs: st.loadMs,
                modelVariant: st.modelVariant,
                from: st.fallbackFrom,
                to: st.fallbackTo,
                reason: st.reason,
              });
              if (st.stage === "model_load_done") onProgress?.(16, "Removing music…");
            },
            signal,
          });
      chunkCount += 1;
      if (chunkCount >= 2 && !isLast) ensureOrigStagingStarted();
      const rawChunkMs = performance.now() - tChunk0;
      totalChunkMs += rawChunkMs;
      const chunkMs = Math.round(rawChunkMs);
      if (thisChunkIdx === 0) {
        logDiag("first_chunk_done", {
          runId,
          ms: chunkMs,
          backend: sepRes.backendUsed,
          model,
          silentSkipped: silentSkippedChunks,
        });
      } else if (chunkCount % 5 === 0) {
        logDiag("chunk_progress", {
          runId,
          chunks: chunkCount,
          lastMs: chunkMs,
          silentSkipped: silentSkippedChunks,
        });
      }
      finalBackendUsed = sepRes.backendUsed;

      processedInputFrames += freshLen;
      const snapshotProcessedFrames = processedInputFrames;
      const snapshotChunkNum = chunkCount;
      const frac =
        totalExpectedFrames > 0
          ? Math.min(1, processedInputFrames / totalExpectedFrames)
          : 0.5;
      onProgress?.(Math.min(88, Math.max(18, Math.round(18 + frac * 70))), "Removing music…");

      await writeQueue.enqueue(async () => {
        const { emit, nextTail } = spliceCrossfadeChunk(
          tailState.clean,
          sepRes.channelData,
          overlapFrames,
          isLast
        );
        tailState.clean = nextTail;

        const emitLen = emit[0]?.length ?? 0;
        if (emitLen > 0) {
          if (ckptWriter && !isLast) {
            await ckptWriter.appendPlanar(emit);
          }
          if (!(isShortClip && isLast && emittedFrames === 0)) {
            applyStreamingGainInPlace(emit, gainState, loudnorm, TARGET_SEPARATION_SAMPLE_RATE);
          }
          await feedPcmInSlices(cleanAudioSource, emit, TARGET_SEPARATION_SAMPLE_RATE);
          emittedFrames += emitLen;
          resumeFromSec = snapshotProcessedFrames / TARGET_SEPARATION_SAMPLE_RATE;
          const emittedSec = emittedFrames / TARGET_SEPARATION_SAMPLE_RATE;
          await Promise.all([
            vPumper?.pumpUpTo(emittedSec + 2),
            origAPumper?.pumpUpTo(emittedSec + 2),
          ]);
          if (ckptWriter && !isLast && snapshotChunkNum % 3 === 0) {
            persistCkptMeta();
          }
        }
      });

      if (!isLast && winCfg.yieldMs > 0) await sleep(winCfg.yieldMs);
    };

    let inflightSep: Promise<void> = Promise.resolve();
    let sepError: unknown = null;

    try {
      const sinkIter = resumeFromSec > 0 ? sink.buffers(resumeFromSec) : sink.buffers();
      const iter = sinkIter[Symbol.asyncIterator]();
      while (true) {
        const tDec0 = performance.now();
        const step = await iter.next();
        if (step.done) {
          decodeMs += performance.now() - tDec0;
          break;
        }
        const wrapped = step.value;
        if (signal?.aborted) throw new Error("Cancelled");
        const buf = wrapped.buffer;

        let skipSamples = 0;
        if (resumeFromSec > 0) {
          if (wrapped.timestamp + buf.duration <= resumeFromSec + 1e-5) {
            decodeMs += performance.now() - tDec0;
            continue;
          }
          if (wrapped.timestamp < resumeFromSec) {
            skipSamples = Math.min(
              buf.length,
              Math.max(0, Math.round((resumeFromSec - wrapped.timestamp) * buf.sampleRate))
            );
          }
          if (skipSamples >= buf.length) {
            decodeMs += performance.now() - tDec0;
            continue;
          }
        }

        pendingFrames += appendDecodedBufferToPending(
          buf,
          skipSamples,
          downmixMono,
          outChannels,
          pendingChunks
        );
        decodeMs += performance.now() - tDec0;

        while (!isShortClip) {
          const neededFresh = tailState.raw === null ? windowFrames : stepFrames;
          if (pendingFrames < neededFresh + overlapFrames) break;
          await inflightSep;
          if (sepError) throw sepError;
          const batch = takeFrontFrames(tailState.raw === null ? windowFrames : stepFrames);
          inflightSep = processWindow(batch, false).catch((err) => {
            sepError = err;
          });
        }
      }

      await inflightSep;
      if (sepError) throw sepError;
      if (pendingFrames > 0) {
        await processWindow(takeFrontFrames(pendingFrames), true);
      }
      await writeQueue.flush();

      const tFinalMux0 = performance.now();
      if (tailState.clean && (tailState.clean[0]?.length ?? 0) > 0) {
        applyStreamingGainInPlace(tailState.clean, gainState, loudnorm, TARGET_SEPARATION_SAMPLE_RATE);
        await feedPcmInSlices(cleanAudioSource, tailState.clean, TARGET_SEPARATION_SAMPLE_RATE);
        emittedFrames += tailState.clean[0].length;
        tailState.clean = null;
      }

      cleanAudioSource.close();
      onProgress?.(92, "Saving video…");
      await Promise.all([vPumper?.flushAndClose(), origAPumper?.flushAndClose()]);
      onProgress?.(97, "Saving video…");
      await output.finalize();
      writeQueue.addMuxMs(performance.now() - tFinalMux0);
      const { muxMs, muxWaitMs } = writeQueue.getStats();

      const totalMs = Math.round(performance.now() - tStream0);
      const audioDur = info.durationSec || emittedFrames / TARGET_SEPARATION_SAMPLE_RATE;
      logDiag("stream_done", {
        runId,
        model,
        modelVariant: lastModelVariant,
        backend: finalBackendUsed,
        channels: outChannels,
        chunks: chunkCount,
        silentSkipped: silentSkippedChunks,
        mode: lowRamTarget.mode,
        totalMs,
        modelLoadMs: Math.round(modelLoadMs),
        decodeMs: Math.round(decodeMs),
        inferMs: Math.max(0, Math.round(totalChunkMs - modelLoadMs)),
        muxMs: Math.round(muxMs),
        muxWaitMs: Math.round(muxWaitMs),
        realTimeFactor: audioDur > 0 ? Number((totalMs / 1000 / audioDur).toFixed(2)) : null,
      });

      await ckptWriter?.close();
      if (useCheckpoint) {
        await clearLocalCheckpoint({
          pcmOpfsFileName,
          origOpfsFileName: origOpfsFileName ?? (await origStagePromise),
        });
      }

      const isVideo = hasVideoTrack;
      const mimeType = isVideo ? "video/mp4" : "audio/mp4";
      const blob = await lowRamTarget.toBlob(mimeType);

      return {
        blob,
        filename: isVideo ? `${baseName} [clean].mp4` : `${baseName} [clean].m4a`,
        mimeType,
        hasVideo: isVideo,
        durationSec: info.durationSec || emittedFrames / TARGET_SEPARATION_SAMPLE_RATE,
        opfsTempFileName: lowRamTarget.opfsTempFileName,
        cleanupTemp: lowRamTarget.cleanup,
        backendUsed: finalBackendUsed,
        modelUsed: getStreamModelUsedLabel(model, cascadeSpleeter),
      };
    } catch (innerErr) {
      await inflightSep.catch(() => {});
      await writeQueue.flush().catch(() => {});
      if (innerErr instanceof Error && innerErr.message === "Cancelled") {
        await ckptWriter?.abort();
        if (useCheckpoint) {
          await clearLocalCheckpoint({
            pcmOpfsFileName,
            origOpfsFileName: origOpfsFileName ?? (await origStagePromise),
          });
        }
      } else {
        await ckptWriter?.close().catch(() => {});
        if (useCheckpoint && emittedFrames > 0) {
          persistCkptMeta();
        }
      }
      throw innerErr;
    }
  } catch (err) {
    await vPumper?.cleanup();
    await origAPumper?.cleanup();
    if (output && output.state === "started") {
      await output.cancel().catch(() => {});
    }
    await lowRamTarget.cleanup();
    throw err;
  } finally {
    input.dispose();
    await offlineClient.releaseSession().catch(() => {});
  }
}
