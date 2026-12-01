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
  type InputAudioTrack,
  Mp4OutputFormat,
  Output,
  QUALITY_HIGH,
  StreamTarget,
  type StreamTargetChunk,
  type EncodedPacket,
  canEncodeAudio,
} from "mediabunny";
import {
  applyStreamingGainInPlace,
  encodeWavBlob,
  resampleLinear,
  spliceCrossfadeChunk,
  type StreamingGainState,
} from "./audioMath.ts";
import { createDiagRunId, logDiag } from "./diagnostics.ts";
import {
  clearLocalCheckpoint,
  createLocalCheckpointWriter,
  LOCAL_CKPT_MIN_DURATION_SEC,
  replayCheckpointPcmToSource,
  saveLocalCheckpoint,
  type LocalCheckpoint,
  type LocalCheckpointWriter,
} from "./localCheckpoint.ts";
import { offlineClient } from "./offlineClient.ts";
import { stageOriginalFileInOpfs } from "./pendingCloudJob.ts";
import type { OfflineModelId } from "../workers/separator.worker.ts";

export function isMobileOrIos(): boolean {
  const nav = globalThis.navigator as
    | (Navigator & { maxTouchPoints?: number })
    | undefined;
  if (!nav?.userAgent) return false;
  if (/iPad|iPhone|iPod|Android/i.test(nav.userAgent)) return true;
  if (/Macintosh/i.test(nav.userAgent) && (nav.maxTouchPoints ?? 0) > 1) return true;
  return false;
}

export const TARGET_SEPARATION_SAMPLE_RATE = 44100;
export const FAST_MONO_THRESHOLD_SEC = 20;
export const LONG_MONO_THRESHOLD_SEC = 90;
export const STREAM_WINDOW_SEC = 4.0;
export const STREAM_OVERLAP_SEC = 0.4;

const MP4_COPY_AUDIO_CODECS = new Set(["aac", "mp3", "opus", "flac"]);
export const MAX_CLOUD_AUDIO_UPLOAD_BYTES = 40 * 1024 * 1024;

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

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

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
  cleanupTemp?: () => Promise<void>;
}

export interface StreamSeparateRemuxParams {
  file: File;
  baseName: string;
  model: OfflineModelId;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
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

interface LowRamMp4Target {
  mode: "opfs-sync-worker" | "opfs-writable" | "buffer";
  target: BufferTarget | StreamTarget;
  toBlob: (mimeType: string) => Promise<Blob>;
  cleanup: () => Promise<void>;
}

async function createOpfsWorkerTarget(
  root: FileSystemDirectoryHandle,
  tempName: string
): Promise<LowRamMp4Target | null> {
  if (typeof Worker === "undefined") return null;

  let worker: Worker | null = null;
  try {
    worker = new Worker(
      new URL("../workers/opfsWriter.worker.ts", import.meta.url),
      { type: "module" }
    );
  } catch {
    return null;
  }

  let msgId = 0;
  const pending = new Map<
    string,
    { resolve: () => void; reject: (err: Error) => void }
  >();

  worker.onmessage = (ev: MessageEvent) => {
    const d = ev.data;
    if (d?.type !== "ack" || typeof d.id !== "string") return;
    const entry = pending.get(d.id);
    if (!entry) return;
    pending.delete(d.id);
    if (d.ok) {
      entry.resolve();
    } else {
      entry.reject(new Error(d.error || "OPFS worker write error"));
    }
  };

  worker.onerror = (err) => {
    for (const entry of pending.values()) {
      entry.reject(new Error(err.message || "OPFS worker crashed"));
    }
    pending.clear();
  };

  const rpc = (
    payload: Record<string, unknown>,
    transfers: Transferable[] = [],
    timeoutMs = 15000
  ) =>
    new Promise<void>((resolve, reject) => {
      if (!worker) {
        reject(new Error("OPFS worker terminated"));
        return;
      }
      const id = `opfs_${++msgId}`;
      const timer = window.setTimeout(() => {
        pending.delete(id);
        reject(new Error("OPFS worker timed out"));
      }, timeoutMs);
      pending.set(id, {
        resolve: () => {
          window.clearTimeout(timer);
          resolve();
        },
        reject: (err) => {
          window.clearTimeout(timer);
          reject(err);
        },
      });
      worker.postMessage({ ...payload, id }, transfers);
    });

  try {
    await rpc({ type: "open", fileName: tempName }, [], 2500);
  } catch {
    worker.terminate();
    worker = null;
    await root.removeEntry(tempName).catch(() => {});
    return null;
  }

  const cleanup = async () => {
    if (worker) {
      await rpc({ type: "abort", fileName: tempName }, [], 1500).catch(() => {});
      worker.terminate();
      worker = null;
    }
    await root.removeEntry(tempName).catch(() => {});
  };

  const writable = new WritableStream<StreamTargetChunk>({
    async write(chunk) {
      const owned = chunk.data.slice();
      await rpc(
        { type: "write", position: chunk.position, buffer: owned.buffer },
        [owned.buffer]
      );
    },
    async close() {
      await rpc({ type: "close" }, [], 5000);
      worker?.terminate();
      worker = null;
    },
    async abort() {
      await cleanup();
    },
  });

  const target = new StreamTarget(writable, {
    chunked: true,
    chunkSize: 4 * 1024 * 1024,
  });

  return {
    mode: "opfs-sync-worker",
    target,
    toBlob: async (mimeType: string) => {
      const diskHandle = await root.getFileHandle(tempName);
      const diskFile = await diskHandle.getFile();
      return new Blob([diskFile], { type: mimeType });
    },
    cleanup,
  };
}

/**
 * Use Origin Private File System (OPFS) via Dedicated Sync Worker (works on iOS Safari 15.2+)
 * or main-thread createWritable, falling back cleanly to BufferTarget in Private Browsing.
 */
async function createLowRamMp4Target(runId?: string): Promise<LowRamMp4Target> {
  let fallbackReason: string | undefined;
  try {
    if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const tempName = `ytclean_tmp_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.mp4`;

      const workerTarget = await createOpfsWorkerTarget(root, tempName);
      if (workerTarget) {
        return workerTarget;
      }

      const handle = await root.getFileHandle(tempName, { create: true });
      if (typeof handle.createWritable === "function") {
        const writable = (await handle.createWritable()) as unknown;
        if (writable instanceof WritableStream) {
          logDiag("fallback", {
            runId,
            from: "opfs-sync-worker",
            to: "opfs-writable",
            reason: "sync_worker_unavailable",
          });
          const target = new StreamTarget(writable as WritableStream<StreamTargetChunk>, {
            chunked: true,
            chunkSize: 4 * 1024 * 1024,
          });
          return {
            mode: "opfs-writable",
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
        // Close unused non-WritableStream if any
        await (writable as { close?: () => Promise<void> })?.close?.().catch(() => {});
        fallbackReason = "opfs_writable_not_stream";
      } else {
        fallbackReason = "opfs_writable_unsupported";
      }
      await root.removeEntry(tempName).catch(() => {});
    } else {
      fallbackReason = "opfs_api_missing";
    }
  } catch (err) {
    // Fall back silently to BufferTarget if OPFS is restricted
    fallbackReason = err instanceof Error ? err.message : String(err);
  }

  logDiag("fallback", {
    runId,
    from: "opfs",
    to: "buffer",
    reason: fallbackReason ?? "opfs_restricted",
  });

  const bufferTarget = new BufferTarget();
  return {
    mode: "buffer",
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

class InterleavedPacketPumper {
  private iter: AsyncIterator<EncodedPacket>;
  private pending: EncodedPacket | null = null;
  private done = false;
  private sentConfig = false;
  private closed = false;
  private source: EncodedVideoPacketSource | EncodedAudioPacketSource;
  private initialConfig: VideoDecoderConfig | AudioDecoderConfig | null;

  constructor(
    sink: EncodedPacketSink,
    source: EncodedVideoPacketSource | EncodedAudioPacketSource,
    initialConfig: VideoDecoderConfig | AudioDecoderConfig | null
  ) {
    this.iter = sink.packets()[Symbol.asyncIterator]();
    this.source = source;
    this.initialConfig = initialConfig;
  }

  private async emitPacket(pkt: EncodedPacket): Promise<void> {
    if (!this.sentConfig && this.initialConfig) {
      await this.source.add(pkt as never, { decoderConfig: this.initialConfig } as never);
    } else {
      await this.source.add(pkt as never);
    }
    this.sentConfig = true;
  }

  async pumpUpTo(targetSec: number): Promise<void> {
    if (this.done) return;
    if (this.pending) {
      if (this.pending.timestamp > targetSec) return;
      const pkt = this.pending;
      this.pending = null;
      await this.emitPacket(pkt);
    }

    while (!this.done) {
      const step = await this.iter.next();
      if (step.done || !step.value) {
        this.done = true;
        break;
      }
      if (step.value.timestamp <= targetSec) {
        await this.emitPacket(step.value);
      } else {
        this.pending = step.value;
        break;
      }
    }
  }

  async flushAndClose(): Promise<void> {
    if (this.pending) {
      const pkt = this.pending;
      this.pending = null;
      await this.emitPacket(pkt);
    }
    while (!this.done) {
      const step = await this.iter.next();
      if (step.done || !step.value) {
        this.done = true;
        break;
      }
      await this.emitPacket(step.value);
    }
    if (!this.closed) {
      this.source.close();
      this.closed = true;
    }
  }

  async cleanup(): Promise<void> {
    if (!this.closed) {
      try {
        this.source.close();
      } catch {
        // Ignore
      }
      this.closed = true;
    }
    await this.iter.return?.().catch(() => {});
  }
}

async function prepareDualOriginalAudioTrack(
  origAudioTrack: InputAudioTrack | null,
  dualTrack: boolean | undefined
): Promise<{
  track: InputAudioTrack;
  codec: "aac" | "mp3" | "opus" | "flac";
  config: AudioDecoderConfig | null;
  lang: string;
} | null> {
  if (!dualTrack || !origAudioTrack) return null;
  const codec = await origAudioTrack.getCodec();
  if (!codec || !MP4_COPY_AUDIO_CODECS.has(codec)) return null;
  const [config, lang] = await Promise.all([
    origAudioTrack.getDecoderConfig(),
    origAudioTrack.getLanguageCode(),
  ]);
  return {
    track: origAudioTrack,
    codec: codec as "aac" | "mp3" | "opus" | "flac",
    config,
    lang,
  };
}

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

async function feedPcmInSlices(
  audioSource: AudioBufferSource,
  channelData: Float32Array[],
  sampleRate: number
): Promise<void> {
  const numChannels = Math.max(1, channelData.length);
  const totalFrames = channelData[0]?.length ?? 0;
  if (totalFrames === 0) return;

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
}

/**
 * True low-RAM streaming separation & MP4 remux pipeline:
 * decodes 20s audio slices -> separates via persistent worker ONNX session ->
 * crossfades 1s overlap tail -> encodes AAC & interleaves video packets on the fly ->
 * writes incrementally to OPFS StreamTarget (peak ~180-220 MB even on 20-60 min videos).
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
    logDiag("fallback", {
      runId,
      from: "mediabunny-stream",
      to: "full-decode",
      reason: !chosenCodec ? "no_audio_encoder" : "audio_track_decode_unsupported",
    });
    const tDec0 = performance.now();
    const decoded = await decodeAudioToPcm(file, onProgress);
    const decodeMs = Math.round(performance.now() - tDec0);
    if (signal?.aborted) throw new Error("Cancelled");
    onProgress?.(22, "Removing music…");
    let modelLoadMs = 0;
    const tInf0 = performance.now();
    const sepRes = await offlineClient.separate({
      channelData: decoded.channelData,
      sampleRate: decoded.sampleRate,
      model,
      preset,
      sfxGain,
      loudnorm,
      denoiseTta,
      cascadeSpleeter,
      lowRam: effectiveLowRam,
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
      onProgress,
      signal,
    });
    const totalSepMs = performance.now() - tInf0;
    const tMux0 = performance.now();
    const remuxed = await remuxWithCleanPcm(
      file,
      sepRes.channelData,
      sepRes.sampleRate,
      baseName,
      onProgress,
      { dualTrack, runId }
    );
    const muxMs = Math.round(performance.now() - tMux0);
    const totalMs = Math.round(performance.now() - tStream0);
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

  onProgress?.(10, "Reading audio…");
  const lowRamTarget = await createLowRamMp4Target(runId);
  logDiag("target_ready", { runId, mode: lowRamTarget.mode });
  let output: Output<Mp4OutputFormat, BufferTarget | StreamTarget> | null = null;
  let vPumper: InterleavedPacketPumper | null = null;
  let origAPumper: InterleavedPacketPumper | null = null;
  let finalBackendUsed: "webgpu" | "wasm" = "wasm";

  try {
    const sourceChannels = await audioTrack.getNumberOfChannels();
    const origLang = await audioTrack.getLanguageCode();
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
    output = new Output({
      format: new Mp4OutputFormat({ fastStart: fsCfg.fastStart }),
      target: lowRamTarget.target,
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

    const videoTrack = info.hasVideo ? await input.getPrimaryVideoTrack() : null;
    let videoSource: EncodedVideoPacketSource | null = null;
    if (videoTrack) {
      const vCodec = await videoTrack.getCodec();
      if (vCodec) {
        const [vConfig, rotation, vLang] = await Promise.all([
          videoTrack.getDecoderConfig(),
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
        vPumper = new InterleavedPacketPumper(
          new EncodedPacketSink(videoTrack),
          videoSource,
          vConfig
        );
      }
    }

    const dualMeta = videoSource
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

    const winCfg =
      model === "spleeter"
        ? { winSec: safeLowRam ? 5.94 : 11.88, ovSec: 0.4, yieldMs: 0 }
        : model === "mdx"
          ? effectiveLowRam
            ? { winSec: 2.97, ovSec: 0.25, yieldMs: 0 }
            : { winSec: 5.94, ovSec: 0.4, yieldMs: 0 }
          : model === "kim"
            ? effectiveLowRam
              ? { winSec: 2.97, ovSec: 0.25, yieldMs: 4 }
              : { winSec: 5.94, ovSec: 0.4, yieldMs: 0 }
            : model === "mrx"
              ? safeLowRam
                ? { winSec: 2.0, ovSec: 0.25, yieldMs: 20 }
                : isMobile
                  ? { winSec: 3.0, ovSec: 0.25, yieldMs: 8 }
                  : { winSec: STREAM_WINDOW_SEC, ovSec: 0.35, yieldMs: 5 }
              : { winSec: 12.0, ovSec: 1.0, yieldMs: 25 };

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
    const tailState: {
      raw: Float32Array[] | null;
      clean: Float32Array[] | null;
    } = { raw: null, clean: null };
    const gainState: StreamingGainState = { currentGain: 1 };

    if (resumeCheckpoint && emittedFrames > 0) {
      onProgress?.(11, "Reading audio…");
      await replayCheckpointPcmToSource(
        resumeCheckpoint.pcmOpfsFileName,
        outChannels,
        emittedFrames,
        TARGET_SEPARATION_SAMPLE_RATE,
        async (channels, sliceEndSec) => {
          applyStreamingGainInPlace(
            channels,
            gainState,
            loudnorm,
            TARGET_SEPARATION_SAMPLE_RATE
          );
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
      ckptWriter = await createLocalCheckpointWriter(
        pcmOpfsFileName,
        outChannels,
        emittedFrames
      );
    }

    let decodeMs = 0;
    let totalChunkMs = 0;
    let modelLoadMs = 0;
    let muxMs = 0;
    let muxWaitMs = 0;
    let silentSkippedChunks = 0;
    let lastModelVariant: string | undefined;

    let prevWrite: Promise<void> = Promise.resolve();
    let writeError: unknown = null;
    const enqueueWrite = async (fn: () => Promise<void>) => {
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
    const flushWrites = async () => {
      const tWait0 = performance.now();
      await prevWrite;
      muxWaitMs += performance.now() - tWait0;
      if (writeError) throw writeError;
    };

    const persistCkptMeta = () => {
      if (!ckptWriter) return;
      saveLocalCheckpoint({
        id: ckptId,
        title: baseName,
        filename: file.name,
        mimeType: file.type || (info.hasVideo ? "video/mp4" : "audio/mp4"),
        hasVideo: info.hasVideo,
        durationSec: info.durationSec,
        sampleRate: TARGET_SEPARATION_SAMPLE_RATE,
        outChannels,
        preset,
        sfxGain,
        loudnorm,
        dualTrack,
        origOpfsFileName,
        pcmOpfsFileName,
        emittedFrames,
        resumeFromSec,
        createdAt: Date.now(),
      });
    };

    const takeFrontFrames = (count: number): Float32Array[] => {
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
      pendingFrames -= count;
      return out;
    };

    const cloneTailFromChannels = (
      arrs: Float32Array[],
      tailCount: number
    ): Float32Array[] => {
      const len = arrs[0]?.length ?? 0;
      const take = Math.min(len, tailCount);
      const offset = len - take;
      return arrs.map((ch) => new Float32Array(ch.subarray(offset, len)));
    };

    const processWindow = async (freshInput: Float32Array[], isLast: boolean) => {
      if (signal?.aborted) throw new Error("Cancelled");
      const freshLen = freshInput[0]?.length ?? 0;
      if (freshLen === 0 && !isLast) return;

      let sliceData = freshInput;
      const prependFrames = tailState.raw?.[0]?.length ?? 0;
      if (tailState.raw && prependFrames > 0) {
        sliceData = Array.from({ length: outChannels }, (_, ch) => {
          const combined = new Float32Array(prependFrames + freshLen);
          combined.set(tailState.raw![ch], 0);
          combined.set(freshInput[ch], prependFrames);
          return combined;
        });
      }

      if (!isLast && freshLen > 0) {
        tailState.raw = cloneTailFromChannels(sliceData, overlapFrames);
      } else {
        tailState.raw = null;
      }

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

      // Silence-window fast-skip: windows below -55 dBFS RMS and -42 dBFS peak need zero neural inference.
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
      const isSilentWindow = rms < 0.0018 && peakAbs < 0.008;
      if (isSilentWindow) {
        silentSkippedChunks += 1;
      }

      const tChunk0 = performance.now();
      const sepRes = isSilentWindow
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
              if (st.stage === "model_load_done") {
                onProgress?.(16, "Removing music…");
              }
            },
            signal,
          });
      chunkCount += 1;
      if (chunkCount >= 2 && !isLast) {
        ensureOrigStagingStarted();
      }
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
      const pct = Math.min(88, Math.max(18, Math.round(18 + frac * 70)));
      onProgress?.(pct, "Removing music…");

      await enqueueWrite(async () => {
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

      if (!isLast && winCfg.yieldMs > 0) {
        await sleep(winCfg.yieldMs);
      }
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
        const srcRate = buf.sampleRate;
        const bufCh = buf.numberOfChannels;

        let skipSamples = 0;
        if (resumeFromSec > 0) {
          const bufEndSec = wrapped.timestamp + buf.duration;
          if (bufEndSec <= resumeFromSec + 1e-5) {
            decodeMs += performance.now() - tDec0;
            continue;
          }
          if (wrapped.timestamp < resumeFromSec) {
            skipSamples = Math.min(
              buf.length,
              Math.max(0, Math.round((resumeFromSec - wrapped.timestamp) * srcRate))
            );
          }
          if (skipSamples >= buf.length) {
            decodeMs += performance.now() - tDec0;
            continue;
          }
        }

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
          const resampled = resampleLinear(mono, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
          pendingChunks[0].push(resampled);
          pendingFrames += resampled.length;
        } else {
          let addedFrames = 0;
          for (let ch = 0; ch < outChannels; ch++) {
            const rawCh = buf.getChannelData(Math.min(ch, bufCh - 1));
            const copy = new Float32Array(
              skipSamples > 0 ? rawCh.subarray(skipSamples) : rawCh
            );
            const resampled = resampleLinear(copy, srcRate, TARGET_SEPARATION_SAMPLE_RATE);
            pendingChunks[ch].push(resampled);
            if (ch === 0) addedFrames = resampled.length;
          }
          pendingFrames += addedFrames;
        }
        decodeMs += performance.now() - tDec0;

        // First window takes full windowFrames, subsequent windows advance by stepFrames + prepend overlapFrames.
        // Double-buffer: overlap decoding/resampling of chunk N+1 with Worker/WebGPU inference of chunk N.
        while (!isShortClip) {
          const neededFresh = tailState.raw === null ? windowFrames : stepFrames;
          if (pendingFrames < neededFresh + overlapFrames) break;
          await inflightSep;
          if (sepError) throw sepError;
          const batch = takeFrontFrames(
            tailState.raw === null ? windowFrames : stepFrames
          );
          inflightSep = processWindow(batch, false).catch((err) => {
            sepError = err;
          });
        }
      }

      await inflightSep;
      if (sepError) throw sepError;

      if (pendingFrames > 0) {
        const remaining = takeFrontFrames(pendingFrames);
        await processWindow(remaining, true);
      }

      await flushWrites();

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
      muxMs += performance.now() - tFinalMux0;

      const totalMs = Math.round(performance.now() - tStream0);
      const audioDur = info.durationSec || emittedFrames / TARGET_SEPARATION_SAMPLE_RATE;
      const realTimeFactor =
        audioDur > 0 ? Number((totalMs / 1000 / audioDur).toFixed(2)) : null;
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
        realTimeFactor,
      });

      await ckptWriter?.close();
      if (useCheckpoint) {
        await clearLocalCheckpoint({
          pcmOpfsFileName,
          origOpfsFileName: origOpfsFileName ?? (await origStagePromise),
        });
      }

      const isVideo = Boolean(videoSource);
      const mimeType = isVideo ? "video/mp4" : "audio/mp4";
      const blob = await lowRamTarget.toBlob(mimeType);

      return {
        blob,
        filename: isVideo ? `${baseName} [clean].mp4` : `${baseName} [clean].m4a`,
        mimeType,
        hasVideo: isVideo,
        durationSec: info.durationSec || emittedFrames / TARGET_SEPARATION_SAMPLE_RATE,
        cleanupTemp: lowRamTarget.cleanup,
        backendUsed: finalBackendUsed,
        modelUsed:
          model === "spleeter"
            ? "Spleeter-Wiener (FP16)"
            : model === "kim"
              ? cascadeSpleeter
                ? "Kim Vocal 2 + Spleeter (FP16)"
                : "Kim Vocal 2 MDX (FP16)"
              : model === "mdx"
                ? "UVR MDX-Net 9703 (FP16)"
                : model === "tiger"
                  ? "TIGER-DnR (INT8)"
                  : "MRX-DnR (INT8)",
      };
    } catch (innerErr) {
      await inflightSep.catch(() => {});
      await flushWrites().catch(() => {});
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

    const feedVideo = async () => {
      const vSink = new EncodedPacketSink(videoTrack);
      let firstV = true;
      for await (const pkt of vSink.packets()) {
        await videoSource.add(pkt, firstV && vConfig ? { decoderConfig: vConfig } : undefined);
        firstV = false;
      }
      videoSource.close();
    };

    const feedCleanAudio = async () => {
      const aSink = new EncodedPacketSink(cleanAudioTrack);
      let firstA = true;
      for await (const pkt of aSink.packets()) {
        await cleanAudioSource.add(
          pkt,
          firstA && aConfig ? { decoderConfig: aConfig } : undefined
        );
        firstA = false;
      }
      cleanAudioSource.close();
    };

    const feedOrigAudio = async () => {
      if (!dualMeta || !origAudioSource) return;
      const oSink = new EncodedPacketSink(dualMeta.track);
      let firstO = true;
      for await (const pkt of oSink.packets()) {
        await origAudioSource.add(
          pkt,
          firstO && dualMeta.config ? { decoderConfig: dualMeta.config } : undefined
        );
        firstO = false;
      }
      origAudioSource.close();
    };

    await Promise.all([feedVideo(), feedCleanAudio(), feedOrigAudio()]);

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

    const feedOrigAudio = async () => {
      if (!dualMeta || !origAudioSource) return;
      const oSink = new EncodedPacketSink(dualMeta.track);
      let firstO = true;
      for await (const pkt of oSink.packets()) {
        await origAudioSource.add(
          pkt,
          firstO && dualMeta.config ? { decoderConfig: dualMeta.config } : undefined
        );
        firstO = false;
      }
      origAudioSource.close();
    };

    await Promise.all([feedAudio(), feedVideo(), feedOrigAudio()]);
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
      cleanupTemp: lowRamTarget.cleanup,
    };
  } catch (err) {
    await lowRamTarget.cleanup();
    throw err;
  } finally {
    origInput?.dispose();
  }
}
