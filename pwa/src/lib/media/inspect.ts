import {
  ALL_FORMATS,
  AudioBufferSink,
  BlobSource,
  BufferTarget,
  Conversion,
  EncodedAudioPacketSource,
  EncodedPacketSink,
  Input,
  Mp4OutputFormat,
  Output,
  QUALITY_MEDIUM,
} from "mediabunny";
import { resamplePolyphase } from "../resampler.ts";
import {
  LONG_MONO_THRESHOLD_SEC,
  MAX_CLOUD_AUDIO_UPLOAD_BYTES,
  MP4_COPY_AUDIO_CODECS,
  TARGET_SEPARATION_SAMPLE_RATE,
  type MediaInspection,
} from "./types.ts";

function detectMediaContainer(file: File): string | null {
  const dotIdx = file.name.lastIndexOf(".");
  if (dotIdx >= 0 && dotIdx < file.name.length - 1) {
    const ext = file.name
      .slice(dotIdx + 1)
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]/g, "");
    if (ext.length >= 2 && ext.length <= 8) {
      return ext;
    }
  }
  const mime = (file.type || "").toLowerCase();
  if (mime.includes("quicktime")) return "mov";
  if (mime.includes("matroska")) return "mkv";
  if (mime.includes("mpeg")) return "mp3";
  if (mime.includes("mp4")) return mime.startsWith("audio/") ? "m4a" : "mp4";
  if (mime.includes("webm")) return "webm";
  if (mime.includes("wav")) return "wav";
  if (mime.includes("ogg")) return "ogg";
  if (mime.includes("flac")) return "flac";
  if (mime.includes("aac")) return "aac";
  return null;
}

/**
 * Inspect primary video/audio tracks, container, and duration without decoding frames.
 */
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
    const [
      videoCodec,
      audioCodec,
      videoWidth,
      videoHeight,
      audioChannels,
      audioSampleRate,
    ] = await Promise.all([
      videoTrack ? videoTrack.getCodec() : Promise.resolve(null),
      audioTrack ? audioTrack.getCodec() : Promise.resolve(null),
      videoTrack ? videoTrack.getCodedWidth().catch(() => null) : Promise.resolve(null),
      videoTrack ? videoTrack.getCodedHeight().catch(() => null) : Promise.resolve(null),
      audioTrack ? audioTrack.getNumberOfChannels().catch(() => null) : Promise.resolve(null),
      audioTrack ? audioTrack.getSampleRate().catch(() => null) : Promise.resolve(null),
    ]);
    return {
      hasVideo: Boolean(videoTrack && videoCodec),
      hasAudio: Boolean(audioTrack && audioCodec),
      durationSec,
      videoCodec,
      audioCodec,
      videoWidth: typeof videoWidth === "number" && videoWidth > 0 ? videoWidth : null,
      videoHeight: typeof videoHeight === "number" && videoHeight > 0 ? videoHeight : null,
      audioChannels: typeof audioChannels === "number" && audioChannels > 0 ? audioChannels : null,
      audioSampleRate:
        typeof audioSampleRate === "number" && audioSampleRate > 0 ? audioSampleRate : null,
      container: detectMediaContainer(file),
    };
  } finally {
    input.dispose();
  }
}

/**
 * Extract audio-only MP4/M4A without touching video frames so cloud upload
 * (and fallback decoding) handles ~5-15 MB instead of a 200+ MB video file.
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

  try {
    // Fast path: zero-transcode packet-copy audio demux (~0.2-0.5s for multi-minute MP4)
    try {
      const audioTrack = await input.getPrimaryAudioTrack();
      const codec = audioTrack ? await audioTrack.getCodec() : null;
      if (audioTrack && codec && MP4_COPY_AUDIO_CODECS.has(codec)) {
        const [aConfig, aLang] = await Promise.all([
          audioTrack.getDecoderConfig(),
          audioTrack.getLanguageCode(),
        ]);
        const target = new BufferTarget();
        const output = new Output({
          format: new Mp4OutputFormat({ fastStart: false }),
          target,
        });
        const audioSource = new EncodedAudioPacketSource(
          codec as "aac" | "mp3" | "opus" | "flac"
        );
        output.addAudioTrack(audioSource, {
          languageCode: aLang,
          decoderConfig: aConfig ?? undefined,
        });
        await output.start();
        const sink = new EncodedPacketSink(audioTrack);
        let first = true;
        let packets = 0;
        for await (const pkt of sink.packets()) {
          await audioSource.add(
            pkt,
            first && aConfig ? { decoderConfig: aConfig } : undefined
          );
          first = false;
          packets++;
        }
        audioSource.close();
        await output.finalize();
        if (packets > 0 && target.buffer && target.buffer.byteLength > 0) {
          onProgress?.(20, "Audio track ready (zero-copy)");
          return {
            audioBlob: new Blob([target.buffer], { type: "audio/mp4" }),
            filename: "extracted_audio.m4a",
            hasVideo: true,
            durationSec: info.durationSec,
          };
        }
      }
    } catch {
      // Fall through cleanly to Conversion transcoding path
    }

    const target = new BufferTarget();
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: false }),
      target,
    });
    const conversion = await Conversion.init({
      input,
      output,
      tracks: "primary",
      video: { discard: true },
      audio: { quality: QUALITY_MEDIUM },
      showWarnings: false,
    });
    if (!conversion.isValid) {
      if (file.size <= MAX_CLOUD_AUDIO_UPLOAD_BYTES) {
        return {
          audioBlob: file,
          filename: file.name,
          hasVideo: true,
          durationSec: info.durationSec,
        };
      }
      throw new Error(
        "AUDIO_EXTRACT_UNSUPPORTED: Could not extract compact audio track from this video."
      );
    }
    conversion.onProgress = (p) => {
      onProgress?.(8 + p * 12, "Extracting audio track locally...");
    };
    await conversion.execute();
    if (!target.buffer) {
      throw new Error("Audio extraction produced empty buffer.");
    }
    const audioBlob = new Blob([target.buffer], { type: "audio/mp4" });
    if (audioBlob.size > MAX_CLOUD_AUDIO_UPLOAD_BYTES) {
      throw new Error(
        "AUDIO_EXTRACT_UNSUPPORTED: Extracted audio track exceeds cloud upload size limit."
      );
    }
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
 * Compress large uncompressed audio files (> 15 MB WAV/FLAC) into compact 128 kbps AAC
 * prior to Cloud GPU upload, cutting upload time by 4x-8x with graceful original fallback.
 */
export async function compactAudioForCloudUpload(
  file: File,
  onProgress?: (pct: number, message: string) => void
): Promise<{ audioBlob: Blob; filename: string }> {
  if (file.size <= 15 * 1024 * 1024) {
    return { audioBlob: file, filename: file.name };
  }
  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".wav") && !lower.endsWith(".flac") && !file.type.includes("wav")) {
    return { audioBlob: file, filename: file.name };
  }
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file),
  });
  try {
    const target = new BufferTarget();
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: false }),
      target,
    });
    const conversion = await Conversion.init({
      input,
      output,
      tracks: "primary",
      video: { discard: true },
      audio: { quality: QUALITY_MEDIUM },
      showWarnings: false,
    });
    if (!conversion.isValid) {
      return { audioBlob: file, filename: file.name };
    }
    conversion.onProgress = (p) => {
      onProgress?.(6 + Math.round(p * 12), "Compressing audio for fast cloud upload…");
    };
    await conversion.execute();
    if (target.buffer && target.buffer.byteLength > 0 && target.buffer.byteLength < file.size) {
      return {
        audioBlob: new Blob([target.buffer], { type: "audio/mp4" }),
        filename: "compact_upload.m4a",
      };
    }
    return { audioBlob: file, filename: file.name };
  } catch {
    return { audioBlob: file, filename: file.name };
  } finally {
    input.dispose();
  }
}

/**
 * Decode primary audio track (or an optional [startSec, endSec] range for 10s previews)
 * directly to 44.1 kHz planar Float32Array[] with streaming chunk resampling & low RAM footprint.
 */
export async function decodeAudioToPcm(
  file: File,
  onProgress?: (pct: number, detail: string) => void,
  range?: { startSec: number; endSec: number },
  monoThresholdSec: number = LONG_MONO_THRESHOLD_SEC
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
        (Boolean(range) || info.durationSec > monoThresholdSec);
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
          const resampled = resamplePolyphase(mono, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
          chunksPerChannel[0].push(resampled);
          totalFrames += resampled.length;
        } else {
          let addedFrames = 0;
          for (let ch = 0; ch < outChannels; ch++) {
            const copy = new Float32Array(buf.getChannelData(Math.min(ch, bufCh - 1)));
            const resampled = resamplePolyphase(copy, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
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

  // Extract lightweight audio-only M4A before AudioContext fallback so Safari never loads a full video file into RAM.
  let audioSourceBlob: Blob = file;
  if (info.hasVideo) {
    try {
      const extracted = await extractCompressedAudio(file, onProgress);
      audioSourceBlob = extracted.audioBlob;
    } catch {
      audioSourceBlob = file;
    }
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(await audioSourceBlob.arrayBuffer());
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
      channelData.push(resamplePolyphase(mono, decoded.sampleRate, TARGET_SEPARATION_SAMPLE_RATE));
    } else {
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const sliced = new Float32Array(
          decoded.getChannelData(ch).subarray(startSample, startSample + sliceLen)
        );
        channelData.push(resamplePolyphase(sliced, decoded.sampleRate, TARGET_SEPARATION_SAMPLE_RATE));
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
