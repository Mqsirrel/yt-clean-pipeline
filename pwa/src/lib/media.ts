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
  canEncodeAudio,
} from "mediabunny";
import { encodeWavBlob } from "./audioMath.ts";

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
 * Decode primary audio track into planar Float32Array[] at native sample rate.
 */
export async function decodeAudioToPcm(
  file: File,
  onProgress?: (pct: number, detail: string) => void
): Promise<{ channelData: Float32Array[]; sampleRate: number; durationSec: number; hasVideo: boolean }> {
  const info = await inspectMediaFile(file);
  if (!info.hasAudio) {
    throw new Error("This file has no audio track.");
  }

  onProgress?.(8, "Decoding audio on device...");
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
      const chunks: AudioBuffer[] = [];
      let totalFrames = 0;
      let sampleRate = await audioTrack.getSampleRate();
      let channels = await audioTrack.getNumberOfChannels();

      for await (const wrapped of sink.buffers()) {
        const buf = wrapped.buffer;
        sampleRate = buf.sampleRate;
        channels = buf.numberOfChannels;
        totalFrames += buf.length;
        chunks.push(buf);
        if (info.durationSec > 0) {
          const pct = Math.min(20, 8 + (wrapped.timestamp / info.durationSec) * 12);
          onProgress?.(pct, "Decoding audio on device...");
        }
      }

      if (totalFrames > 0) {
        const durSec = info.durationSec || totalFrames / sampleRate;
        const downmixMono = durSec > 180 && channels > 1;
        const outChannels = downmixMono ? 1 : channels;
        const channelData = Array.from(
          { length: outChannels },
          () => new Float32Array(totalFrames)
        );
        let offset = 0;
        for (let idx = 0; idx < chunks.length; idx++) {
          const buf = chunks[idx];
          if (downmixMono) {
            const dst = channelData[0];
            dst.fill(0, offset, offset + buf.length);
            const scale = 1 / channels;
            for (let ch = 0; ch < channels; ch++) {
              const src = buf.getChannelData(ch);
              for (let i = 0; i < buf.length; i++) {
                dst[offset + i] += src[i] * scale;
              }
            }
          } else {
            for (let ch = 0; ch < channels; ch++) {
              channelData[ch].set(buf.getChannelData(ch), offset);
            }
          }
          offset += buf.length;
          // Release AudioBuffer reference immediately to keep iPhone Safari memory low
          (chunks as (AudioBuffer | null)[])[idx] = null;
        }
        chunks.length = 0;
        return {
          channelData,
          sampleRate,
          durationSec: durSec,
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
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    const durSec = info.durationSec || decoded.duration;
    const downmixMono = durSec > 180 && decoded.numberOfChannels > 1;
    const channelData: Float32Array[] = [];
    if (downmixMono) {
      const mono = new Float32Array(decoded.length);
      const scale = 1 / decoded.numberOfChannels;
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const src = decoded.getChannelData(ch);
        for (let i = 0; i < decoded.length; i++) {
          mono[i] += src[i] * scale;
        }
      }
      channelData.push(mono);
    } else {
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        channelData.push(new Float32Array(decoded.getChannelData(ch)));
      }
    }
    return {
      channelData,
      sampleRate: decoded.sampleRate,
      durationSec: durSec,
      hasVideo: info.hasVideo,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

/**
 * Swap cleaned .m4a audio track onto the original video with ZERO video re-encoding.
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

  onProgress?.(90, "Swapping MP4 audio track (no video re-encode)...");
  const origInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) });
  const cleanInput = new Input({ formats: ALL_FORMATS, source: new BlobSource(cleanM4aBlob) });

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

    const target = new BufferTarget();
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: "in-memory" }),
      target,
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

    onProgress?.(97, "Finalizing MP4 container...");
    await output.finalize();

    if (!target.buffer) {
      throw new Error("Finalized MP4 buffer was empty.");
    }
    return {
      blob: new Blob([target.buffer], { type: "video/mp4" }),
      filename: `${baseName} [clean].mp4`,
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: info.durationSec,
    };
  } finally {
    origInput.dispose();
    cleanInput.dispose();
  }
}

/**
 * Encode cleaned Float32 PCM audio and swap it onto the original video with ZERO video re-encoding.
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

  onProgress?.(90, "Encoding clean audio & copying video stream...");
  const origInput = info.hasVideo
    ? new Input({ formats: ALL_FORMATS, source: new BlobSource(originalFile) })
    : null;

  try {
    const target = new BufferTarget();
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: "in-memory" }),
      target,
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
    onProgress?.(97, "Finalizing MP4 container...");
    await output.finalize();

    if (!target.buffer) {
      throw new Error("Finalized MP4 buffer was empty.");
    }

    const isVideo = Boolean(videoSource);
    return {
      blob: new Blob([target.buffer], { type: isVideo ? "video/mp4" : "audio/mp4" }),
      filename: isVideo ? `${baseName} [clean].mp4` : `${baseName} [clean].m4a`,
      mimeType: isVideo ? "video/mp4" : "audio/mp4",
      hasVideo: isVideo,
      durationSec: info.durationSec || totalFrames / sampleRate,
    };
  } finally {
    origInput?.dispose();
  }
}
