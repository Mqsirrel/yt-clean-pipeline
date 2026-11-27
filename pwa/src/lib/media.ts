import {
  ALL_FORMATS,
  AudioBufferSink,
  AudioBufferSource,
  BlobSource,
  BufferTarget,
  Conversion,
  EncodedAudioPacketSource,
  EncodedPacketSink,
  EncodedVideoPacketSource,
  Input,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  StreamTarget,
  type StreamTargetChunk,
  canEncodeAudio,
} from "mediabunny";
import { encodeWavBlob, resampleLinear } from "./audioMath.ts";

export const TARGET_SEPARATION_SAMPLE_RATE = 44100;
export const LONG_MONO_THRESHOLD_SEC = 90;

export interface MediaInspection {
  hasVideo: boolean;
  hasAudio: boolean;
  durationSec: number;
  videoCodec: string | null;
  audioCodec: string | null;
}

export interface RemuxResult {
  blob: Blob;
  filename: string;
  mimeType: string;
  hasVideo: boolean;
  durationSec: number;
  cleanupTemp?: () => Promise<void>;
}

interface LowRamMp4Target {
  target: BufferTarget | StreamTarget;
  toBlob: (mimeType: string) => Promise<Blob>;
  cleanup: () => Promise<void>;
}

/**
 * Use Origin Private File System (OPFS) with StreamTarget when available so
 * long HD/4K MP4 remuxes stream to disk instead of holding hundreds of MB in RAM.
 */
async function createLowRamMp4Target(): Promise<LowRamMp4Target> {
  try {
    if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const tempName = `ytclean_tmp_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.mp4`;
      const handle = await root.getFileHandle(tempName, { create: true });
      if (typeof handle.createWritable === "function") {
        const writable = (await handle.createWritable()) as unknown as WritableStream<StreamTargetChunk>;
        const target = new StreamTarget(writable, {
          chunked: true,
          chunkSize: 4 * 1024 * 1024,
        });
        return {
          target,
          toBlob: async (mimeType: string) => {
            const diskFile = await handle.getFile();
            return new Blob([diskFile], { type: mimeType });
          },
          cleanup: async () => {
            await root.removeEntry(tempName).catch(() => {});
          },
        };
      }
      await root.removeEntry(tempName).catch(() => {});
    }
  } catch {
    // Fall back silently to BufferTarget if OPFS or createWritable is restricted
  }

  const bufferTarget = new BufferTarget();
  return {
    target: bufferTarget,
    toBlob: async (mimeType: string) => {
      if (!bufferTarget.buffer) {
        throw new Error("Finalized MP4 buffer was empty.");
      }
      return new Blob([bufferTarget.buffer], { type: mimeType });
    },
    cleanup: async () => {},
  };
}

export async function inspectMediaFile(file: File): Promise<MediaInspection> {
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });
  try {
    const [videoTrack, audioTrack, durationSec] = await Promise.all([
      input.getPrimaryVideoTrack(),
      input.getPrimaryAudioTrack(),
      input.computeDuration().catch(() => 0),
    ]);
    const videoCodec = videoTrack ? await videoTrack.getCodec() : null;
    const audioCodec = audioTrack ? await audioTrack.getCodec() : null;
    return {
      hasVideo: Boolean(videoTrack && videoCodec),
      hasAudio: Boolean(audioTrack && audioCodec),
      durationSec,
      videoCodec,
      audioCodec,
    };
  } finally {
    input.dispose();
  }
}

/**
 * Extract audio-only MP4/M4A without touching video frames so cloud upload
 * sends e.g. ~5-15 MB instead of a 200+ MB video file.
 */
export async function extractCompressedAudio(
  file: File,
  onProgress?: (pct: number, detail: string) => void
): Promise<{ audioBlob: Blob; filename: string; hasVideo: boolean; durationSec: number }> {
  const info = await inspectMediaFile(file);
  if (!info.hasAudio) {
    throw new Error("This file has no audio track.");
  }
  if (!info.hasVideo) {
    return {
      audioBlob: file,
      filename: file.name,
      hasVideo: false,
      durationSec: info.durationSec,
    };
  }

  onProgress?.(8, "Extracting audio track locally (no video upload)...");
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });
  const target = new BufferTarget();
  const output = new Output({
    format: new Mp4OutputFormat({ fastStart: false }),
    target,
  });

  try {
    const conversion = await Conversion.init({
      input,
      output,
      tracks: "primary",
      video: { discard: true },
      showWarnings: false,
    });
    if (!conversion.isValid) {
      return {
        audioBlob: file,
        filename: file.name,
        hasVideo: true,
        durationSec: info.durationSec,
      };
    }
    conversion.onProgress = (p) => {
      onProgress?.(8 + p * 12, "Extracting audio track locally...");
    };
    await conversion.execute();
    if (!target.buffer) {
      throw new Error("Audio extraction produced empty buffer.");
    }
    const audioBlob = new Blob([target.buffer], { type: "audio/mp4" });
    return {
      audioBlob,
      filename: "extracted_audio.m4a",
      hasVideo: true,
      durationSec: info.durationSec,
    };
  } finally {
    input.dispose();
  }
}

/**
 * Decode primary audio track (or an optional [startSec, endSec] range for fast 10s previews)
 * directly to 44.1 kHz planar Float32Array[] with streaming chunk resampling & low RAM footprint.
 */
export async function decodeAudioToPcm(
  file: File,
  onProgress?: (pct: number, detail: string) => void,
  range?: { startSec: number; endSec: number }
): Promise<{ channelData: Float32Array[]; sampleRate: number; durationSec: number; hasVideo: boolean }> {
  const info = await inspectMediaFile(file);
  if (!info.hasAudio) {
    throw new Error("This file has no audio track.");
  }

  onProgress?.(8, "Reading audio…");
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });

  try {
    const audioTrack = await input.getPrimaryAudioTrack();
    if (!audioTrack) {
      throw new Error("No primary audio track found.");
    }

    const canDecode = await audioTrack.canDecode();
    if (canDecode) {
      const sink = new AudioBufferSink(audioTrack);
      const chunksPerChannel: Float32Array[][] = [];
      let totalFrames = 0;
      let sourceChannels = await audioTrack.getNumberOfChannels();
      const targetDur = range
        ? Math.max(0.1, range.endSec - range.startSec)
        : info.durationSec;
      const downmixMono =
        sourceChannels > 1 &&
        (Boolean(range) || info.durationSec > LONG_MONO_THRESHOLD_SEC);
      const outChannels = downmixMono ? 1 : sourceChannels;
      for (let ch = 0; ch < outChannels; ch++) chunksPerChannel.push([]);

      const iter = range
        ? sink.buffers(range.startSec, range.endSec)
        : sink.buffers();

      for await (const wrapped of iter) {
        const buf = wrapped.buffer;
        const srcRate = buf.sampleRate;
        const bufCh = buf.numberOfChannels;
        sourceChannels = bufCh;

        if (downmixMono) {
          const mono = new Float32Array(buf.length);
          const scale = 1 / bufCh;
          for (let ch = 0; ch < bufCh; ch++) {
            const src = buf.getChannelData(ch);
            for (let i = 0; i < buf.length; i++) {
              mono[i] += src[i] * scale;
            }
          }
          const resampled = resampleLinear(mono, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
          chunksPerChannel[0].push(resampled);
          totalFrames += resampled.length;
        } else {
          let addedFrames = 0;
          for (let ch = 0; ch < outChannels; ch++) {
            const copy = new Float32Array(buf.getChannelData(Math.min(ch, bufCh - 1)));
            const resampled = resampleLinear(copy, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
            chunksPerChannel[ch].push(resampled);
            if (ch === 0) addedFrames = resampled.length;
          }
          totalFrames += addedFrames;
        }

        if (targetDur > 0) {
          const relTime = range ? wrapped.timestamp - range.startSec : wrapped.timestamp;
          const pct = Math.min(20, Math.max(8, 8 + (relTime / targetDur) * 12));
          onProgress?.(pct, "Reading audio…");
        }
      }

      if (totalFrames > 0) {
        const channelData = Array.from(
          { length: outChannels },
          () => new Float32Array(totalFrames)
        );
        for (let ch = 0; ch < outChannels; ch++) {
          let offset = 0;
          const chChunks = chunksPerChannel[ch];
          for (let idx = 0; idx < chChunks.length; idx++) {
            const piece = chChunks[idx];
            channelData[ch].set(piece, offset);
            offset += piece.length;
            (chChunks as (Float32Array | null)[])[idx] = null;
          }
          chChunks.length = 0;
        }
        return {
          channelData,
          sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
          durationSec: info.durationSec || totalFrames / TARGET_SEPARATION_SAMPLE_RATE,
          hasVideo: info.hasVideo,
        };
      }
    }
  } catch (err) {
    console.warn("Mediabunny AudioBufferSink fallback to AudioContext:", err);
  } finally {
    input.dispose();
  }

  // Fallback: browser AudioContext.decodeAudioData
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    const startSample = range
      ? Math.max(0, Math.floor(range.startSec * decoded.sampleRate))
      : 0;
    const endSample = range
      ? Math.min(decoded.length, Math.ceil(range.endSec * decoded.sampleRate))
      : decoded.length;
    const sliceLen = Math.max(1, endSample - startSample);
    const durSec = info.durationSec || decoded.duration;
    const downmixMono =
      decoded.numberOfChannels > 1 &&
      (Boolean(range) || durSec > LONG_MONO_THRESHOLD_SEC);

    const channelData: Float32Array[] = [];
    if (downmixMono) {
      const mono = new Float32Array(sliceLen);
      const scale = 1 / decoded.numberOfChannels;
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const src = decoded.getChannelData(ch);
        for (let i = 0; i < sliceLen; i++) {
          mono[i] += src[startSample + i] * scale;
        }
      }
      channelData.push(resampleLinear(mono, decoded.sampleRate, TARGET_SEPARATION_SAMPLE_RATE));
    } else {
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const sliced = new Float32Array(
          decoded.getChannelData(ch).subarray(startSample, startSample + sliceLen)
        );
        channelData.push(resampleLinear(sliced, decoded.sampleRate, TARGET_SEPARATION_SAMPLE_RATE));
      }
    }
    return {
      channelData,
      sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
      durationSec: durSec,
      hasVideo: info.hasVideo,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

/**
 * Swap cleaned .m4a audio track onto the original video with ZERO video re-encoding,
 * streaming through OPFS when supported.
 */
export async function remuxWithCleanM4a(
  originalFile: File,
  cleanM4aBlob: Blob,
  baseName: string,
  onProgress?: (pct: number, detail: string) => void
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
  const origInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) });
  const cleanInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(cleanM4aBlob) });
  const lowRamTarget = await createLowRamMp4Target();

  try {
    const videoTrack = await origInput.getPrimaryVideoTrack();
    const cleanAudioTrack = await cleanInput.getPrimaryAudioTrack();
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

    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: false }),
      target: lowRamTarget.target,
    });

    const videoSource = new EncodedVideoPacketSource(vCodec);
    const audioSource = new EncodedAudioPacketSource(aCodec);

    output.addVideoTrack(videoSource, {
      rotation,
      languageCode: vLang,
      decoderConfig: vConfig ?? undefined,
    });
    output.addAudioTrack(audioSource, {
      languageCode: aLang,
      decoderConfig: aConfig ?? undefined,
    });

    await output.start();

    const vSink = new EncodedPacketSink(videoTrack);
    const aSink = new EncodedPacketSink(cleanAudioTrack);

    let firstV = true;
    for await (const pkt of vSink.packets()) {
      await videoSource.add(pkt, firstV && vConfig ? { decoderConfig: vConfig } : undefined);
      firstV = false;
    }

    let firstA = true;
    for await (const pkt of aSink.packets()) {
      await audioSource.add(pkt, firstA && aConfig ? { decoderConfig: aConfig } : undefined);
      firstA = false;
    }

    onProgress?.(97, "Saving video…");
    await output.finalize();

    const blob = await lowRamTarget.toBlob("video/mp4");
    return {
      blob,
      filename: `${baseName} [clean].mp4`,
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: info.durationSec,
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
 * streaming through OPFS when supported to avoid crashing iPhone tabs on long videos.
 */
export async function remuxWithCleanPcm(
  originalFile: File,
  channelData: Float32Array[],
  sampleRate: number,
  baseName: string,
  onProgress?: (pct: number, detail: string) => void
): Promise<RemuxResult> {
  const info = await inspectMediaFile(originalFile);
  const numChannels = Math.max(1, channelData.length);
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
  const origInput = info.hasVideo
    ? new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) })
    : null;
  const lowRamTarget = await createLowRamMp4Target();

  try {
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: false }),
      target: lowRamTarget.target,
    });

    const audioSource = new AudioBufferSource({
      codec: chosenCodec,
      bitrate: QUALITY_HIGH,
    });
    output.addAudioTrack(audioSource);

    let videoTrack = null;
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
          });
        }
      }
    }

    await output.start();

    const feedAudio = async () => {
      const chunkFrames = Math.max(1024, sampleRate * 4);
      for (let start = 0; start < totalFrames; start += chunkFrames) {
        const len = Math.min(chunkFrames, totalFrames - start);
        const ab = new AudioBuffer({
          numberOfChannels: numChannels,
          length: len,
          sampleRate,
        });
        for (let ch = 0; ch < numChannels; ch++) {
          ab.copyToChannel(
            new Float32Array(channelData[ch].subarray(start, start + len)),
            ch
          );
        }
        await audioSource.add(ab);
      }
      audioSource.close();
    };

    const feedVideo = async () => {
      if (!videoTrack || !videoSource) return;
      const vSink = new EncodedPacketSink(videoTrack);
      let firstV = true;
      for await (const pkt of vSink.packets()) {
        await videoSource.add(pkt, firstV && vConfig ? { decoderConfig: vConfig } : undefined);
        firstV = false;
      }
      videoSource.close();
    };

    await Promise.all([feedAudio(), feedVideo()]);
    onProgress?.(97, "Saving video…");
    await output.finalize();

    const isVideo = Boolean(videoSource);
    const mimeType = isVideo ? "video/mp4" : "audio/mp4";
    const blob = await lowRamTarget.toBlob(mimeType);

    return {
      blob,
      filename: isVideo ? `${baseName} [clean].mp4` : `${baseName} [clean].m4a`,
      mimeType,
      hasVideo: isVideo,
      durationSec: info.durationSec || totalFrames / sampleRate,
      cleanupTemp: lowRamTarget.cleanup,
    };
  } catch (err) {
    await lowRamTarget.cleanup();
    throw err;
  } finally {
    origInput?.dispose();
  }
}
