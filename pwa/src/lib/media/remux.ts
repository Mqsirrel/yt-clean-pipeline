import {
  ALL_FORMATS,
  AudioBufferSource,
  BlobSource,
  EncodedAudioPacketSource,
  EncodedPacketSink,
  EncodedVideoPacketSource,
  Input,
  type InputAudioTrack,
  type InputVideoTrack,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  canEncodeAudio,
} from "mediabunny";
import { encodeWavBlob } from "../audioMath.ts";
import { logDiag } from "../diagnostics.ts";
import { offlineClient } from "../offlineClient.ts";
import { decodeAudioToPcm, inspectMediaFile } from "./inspect.ts";
import {
  createLowRamMp4Target,
  feedPcmInSlices,
  prepareDualOriginalAudioTrack,
} from "./target.ts";
import {
  computeMp4FastStartConfig,
  type MediaInspection,
  type RemuxResult,
  type StreamSeparateRemuxParams,
  type StreamSeparateRemuxResult,
} from "./types.ts";

async function pumpEncodedPackets(
  track: InputVideoTrack | InputAudioTrack,
  source: EncodedVideoPacketSource | EncodedAudioPacketSource,
  decoderConfig: VideoDecoderConfig | AudioDecoderConfig | null
): Promise<void> {
  const sink = new EncodedPacketSink(track);
  let first = true;
  for await (const pkt of sink.packets()) {
    await source.add(
      pkt as never,
      (first && decoderConfig ? { decoderConfig } : undefined) as never
    );
    first = false;
  }
  source.close();
}

/**
 * Fallback path when Mediabunny streaming decode or WebCodecs encode is unavailable.
 */
export async function runFullDecodeFallback(params: {
  file: File;
  info: MediaInspection;
  baseName: string;
  model: StreamSeparateRemuxParams["model"];
  preset: StreamSeparateRemuxParams["preset"];
  sfxGain: number;
  loudnorm: boolean;
  vadGate?: boolean;
  dualTrack: boolean;
  denoiseTta: boolean;
  cascadeSpleeter: boolean;
  effectiveLowRam: boolean;
  runId: string;
  tStream0: number;
  reason: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<StreamSeparateRemuxResult> {
  const { runId, info } = params;
  logDiag("fallback", {
    runId,
    from: "mediabunny-stream",
    to: "full-decode",
    reason: params.reason,
  });

  const tDec0 = performance.now();
  const decoded = await decodeAudioToPcm(params.file, params.onProgress);
  const decodeMs = Math.round(performance.now() - tDec0);
  if (params.signal?.aborted) throw new Error("Cancelled");
  params.onProgress?.(22, "Removing music…");
  let modelLoadMs = 0;
  const tInf0 = performance.now();
  const sepRes = await offlineClient.separate({
    channelData: decoded.channelData,
    sampleRate: decoded.sampleRate,
    model: params.model,
    preset: params.preset,
    sfxGain: params.sfxGain,
    loudnorm: params.loudnorm,
    vadGate: params.vadGate,
    denoiseTta: params.denoiseTta,
    cascadeSpleeter: params.cascadeSpleeter,
    lowRam: params.effectiveLowRam,
    onStage: (st) => {
      if (st.stage === "model_load_done" && typeof st.loadMs === "number") {
        modelLoadMs += st.loadMs;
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
    },
    onProgress: params.onProgress,
    signal: params.signal,
  });
  const totalSepMs = performance.now() - tInf0;
  const tMux0 = performance.now();
  const remuxed = await remuxWithCleanPcm(
    params.file,
    sepRes.channelData,
    sepRes.sampleRate,
    params.baseName,
    params.onProgress,
    { dualTrack: params.dualTrack, runId }
  );
  const muxMs = Math.round(performance.now() - tMux0);
  const totalMs = Math.round(performance.now() - params.tStream0);
  const audioDur = info.durationSec || decoded.durationSec;
  logDiag("stream_done", {
    runId,
    mode: "full-decode",
    totalMs,
    modelLoadMs: Math.round(modelLoadMs),
    decodeMs,
    inferMs: Math.max(0, Math.round(totalSepMs - modelLoadMs)),
    muxMs,
    realTimeFactor: audioDur > 0 ? Number((totalMs / 1000 / audioDur).toFixed(2)) : null,
  });
  return {
    ...remuxed,
    backendUsed: sepRes.backendUsed,
    modelUsed: sepRes.modelUsed,
  };
}

/**
 * Swap cleaned .m4a audio track onto the original video with ZERO video re-encoding,
 * streaming through OPFS when supported and optionally embedding Original as Track 2.
 */
export async function remuxWithCleanM4a(
  originalFile: File,
  cleanM4aBlob: Blob,
  baseName: string,
  onProgress?: (pct: number, detail: string) => void,
  options?: { dualTrack?: boolean; runId?: string }
): Promise<RemuxResult> {
  const info = await inspectMediaFile(originalFile);
  if (!info.hasVideo) {
    return {
      blob: cleanM4aBlob,
      filename: `${baseName} [clean].m4a`,
      mimeType: "audio/mp4",
      hasVideo: false,
      durationSec: info.durationSec,
    };
  }

  onProgress?.(90, "Saving video…");
  const tRemux0 = performance.now();
  const origInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) });
  const cleanInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(cleanM4aBlob) });
  const lowRamTarget = await createLowRamMp4Target(options?.runId);

  try {
    const [videoTrack, cleanAudioTrack, origAudioTrack] = await Promise.all([
      origInput.getPrimaryVideoTrack(),
      cleanInput.getPrimaryAudioTrack(),
      origInput.getPrimaryAudioTrack(),
    ]);
    if (!videoTrack || !cleanAudioTrack) {
      throw new Error("Missing video or clean audio track for remux.");
    }

    const vCodec = await videoTrack.getCodec();
    const aCodec = await cleanAudioTrack.getCodec();
    if (!vCodec || !aCodec) {
      throw new Error("Unsupported codec during MP4 remux.");
    }

    const [vConfig, aConfig, rotation, vLang, aLang] = await Promise.all([
      videoTrack.getDecoderConfig(),
      cleanAudioTrack.getDecoderConfig(),
      videoTrack.getRotation(),
      videoTrack.getLanguageCode(),
      cleanAudioTrack.getLanguageCode(),
    ]);

    const dualMeta = await prepareDualOriginalAudioTrack(origAudioTrack, options?.dualTrack);

    const fsCfg = computeMp4FastStartConfig(info.durationSec);
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: fsCfg.fastStart }),
      target: lowRamTarget.target,
    });

    const videoSource = new EncodedVideoPacketSource(vCodec);
    const cleanAudioSource = new EncodedAudioPacketSource(aCodec);

    output.addVideoTrack(videoSource, {
      rotation,
      languageCode: vLang,
      decoderConfig: vConfig ?? undefined,
      maximumPacketCount: fsCfg.maxVideoPackets,
    });
    output.addAudioTrack(cleanAudioSource, {
      name: dualMeta ? "Clean" : undefined,
      languageCode: dualMeta?.lang || aLang,
      disposition: { default: true },
      decoderConfig: aConfig ?? undefined,
      maximumPacketCount: fsCfg.maxAudioPackets,
    });

    let origAudioSource: EncodedAudioPacketSource | null = null;
    if (dualMeta) {
      origAudioSource = new EncodedAudioPacketSource(dualMeta.codec);
      output.addAudioTrack(origAudioSource, {
        name: "Original",
        languageCode: dualMeta.lang,
        disposition: { default: false },
        decoderConfig: dualMeta.config ?? undefined,
        maximumPacketCount: fsCfg.maxAudioPackets,
      });
    }

    await output.start();

    await Promise.all([
      pumpEncodedPackets(videoTrack, videoSource, vConfig),
      pumpEncodedPackets(cleanAudioTrack, cleanAudioSource, aConfig),
      dualMeta && origAudioSource
        ? pumpEncodedPackets(dualMeta.track, origAudioSource, dualMeta.config)
        : Promise.resolve(),
    ]);

    onProgress?.(97, "Saving video…");
    await output.finalize();
    logDiag("remux_m4a_done", {
      runId: options?.runId,
      mode: lowRamTarget.mode,
      dualTrack: Boolean(dualMeta),
      muxMs: Math.round(performance.now() - tRemux0),
    });

    const blob = await lowRamTarget.toBlob("video/mp4");
    return {
      blob,
      filename: `${baseName} [clean].mp4`,
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: info.durationSec,
      opfsTempFileName: lowRamTarget.opfsTempFileName,
      cleanupTemp: lowRamTarget.cleanup,
    };
  } catch (err) {
    await lowRamTarget.cleanup();
    throw err;
  } finally {
    origInput.dispose();
    cleanInput.dispose();
  }
}

/**
 * Encode cleaned Float32 PCM audio and swap it onto the original video with ZERO video re-encoding,
 * streaming through OPFS when supported and optionally embedding Original as Track 2.
 */
export async function remuxWithCleanPcm(
  originalFile: File,
  channelData: Float32Array[],
  sampleRate: number,
  baseName: string,
  onProgress?: (pct: number, detail: string) => void,
  options?: { dualTrack?: boolean; runId?: string }
): Promise<RemuxResult> {
  const info = await inspectMediaFile(originalFile);
  const totalFrames = channelData[0]?.length ?? 0;

  let chosenCodec: "aac" | "opus" | null = null;
  if (await canEncodeAudio("aac").catch(() => false)) {
    chosenCodec = "aac";
  } else if (await canEncodeAudio("opus").catch(() => false)) {
    chosenCodec = "opus";
  }

  if (!info.hasVideo && !chosenCodec) {
    const wavBlob = encodeWavBlob(channelData, sampleRate);
    return {
      blob: wavBlob,
      filename: `${baseName} [clean].wav`,
      mimeType: "audio/wav",
      hasVideo: false,
      durationSec: info.durationSec || totalFrames / sampleRate,
    };
  }

  if (!chosenCodec) {
    throw new Error("Browser WebCodecs audio encoder (AAC/Opus) is required to mux MP4 video.");
  }

  onProgress?.(90, "Saving video…");
  const tRemux0 = performance.now();
  const origInput = info.hasVideo
    ? new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) })
    : null;
  const lowRamTarget = await createLowRamMp4Target(options?.runId);

  try {
    const origAudioTrack = origInput ? await origInput.getPrimaryAudioTrack() : null;
    const origLang = origAudioTrack ? await origAudioTrack.getLanguageCode() : "und";

    const fsCfg = computeMp4FastStartConfig(info.durationSec || totalFrames / sampleRate);
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: fsCfg.fastStart }),
      target: lowRamTarget.target,
    });

    const audioSource = new AudioBufferSource({
      codec: chosenCodec,
      bitrate: QUALITY_HIGH,
    });

    let videoTrack: InputVideoTrack | null = null;
    let videoSource: EncodedVideoPacketSource | null = null;
    let vConfig: VideoDecoderConfig | null = null;

    if (origInput) {
      videoTrack = await origInput.getPrimaryVideoTrack();
      if (videoTrack) {
        const vCodec = await videoTrack.getCodec();
        if (vCodec) {
          vConfig = await videoTrack.getDecoderConfig();
          const [rotation, vLang] = await Promise.all([
            videoTrack.getRotation(),
            videoTrack.getLanguageCode(),
          ]);
          videoSource = new EncodedVideoPacketSource(vCodec);
          output.addVideoTrack(videoSource, {
            rotation,
            languageCode: vLang,
            decoderConfig: vConfig ?? undefined,
            maximumPacketCount: fsCfg.maxVideoPackets,
          });
        }
      }
    }

    const dualMeta = videoSource
      ? await prepareDualOriginalAudioTrack(origAudioTrack, options?.dualTrack)
      : null;

    output.addAudioTrack(audioSource, {
      name: dualMeta ? "Clean" : undefined,
      languageCode: origLang,
      disposition: { default: true },
      maximumPacketCount: fsCfg.maxAudioPackets,
    });

    let origAudioSource: EncodedAudioPacketSource | null = null;
    if (dualMeta) {
      origAudioSource = new EncodedAudioPacketSource(dualMeta.codec);
      output.addAudioTrack(origAudioSource, {
        name: "Original",
        languageCode: dualMeta.lang,
        disposition: { default: false },
        decoderConfig: dualMeta.config ?? undefined,
        maximumPacketCount: fsCfg.maxAudioPackets,
      });
    }

    await output.start();

    const feedAudio = async () => {
      await feedPcmInSlices(audioSource, channelData, sampleRate);
      audioSource.close();
    };

    await Promise.all([
      feedAudio(),
      videoTrack && videoSource
        ? pumpEncodedPackets(videoTrack, videoSource, vConfig)
        : Promise.resolve(),
      dualMeta && origAudioSource
        ? pumpEncodedPackets(dualMeta.track, origAudioSource, dualMeta.config)
        : Promise.resolve(),
    ]);

    onProgress?.(97, "Saving video…");
    await output.finalize();
    logDiag("remux_pcm_done", {
      runId: options?.runId,
      mode: lowRamTarget.mode,
      dualTrack: Boolean(dualMeta),
      muxMs: Math.round(performance.now() - tRemux0),
    });

    const isVideo = Boolean(videoSource);
    const mimeType = isVideo ? "video/mp4" : "audio/mp4";
    const blob = await lowRamTarget.toBlob(mimeType);

    return {
      blob,
      filename: isVideo ? `${baseName} [clean].mp4` : `${baseName} [clean].m4a`,
      mimeType,
      hasVideo: isVideo,
      durationSec: info.durationSec || totalFrames / sampleRate,
      opfsTempFileName: lowRamTarget.opfsTempFileName,
      cleanupTemp: lowRamTarget.cleanup,
    };
  } catch (err) {
    await lowRamTarget.cleanup();
    throw err;
  } finally {
    origInput?.dispose();
  }
}
