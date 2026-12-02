import {
  AudioBufferSource,
  BufferTarget,
  EncodedAudioPacketSource,
  EncodedPacketSink,
  EncodedVideoPacketSource,
  type InputAudioTrack,
  StreamTarget,
  type StreamTargetChunk,
  type EncodedPacket,
} from "mediabunny";
import { logDiag } from "../diagnostics.ts";
import { openOpfsSyncWriter } from "../opfsClient.ts";
import { MP4_COPY_AUDIO_CODECS } from "./types.ts";

export interface LowRamMp4Target {
  mode: "opfs-sync-worker" | "opfs-writable" | "buffer";
  target: BufferTarget | StreamTarget;
  opfsTempFileName?: string;
  toBlob: (mimeType: string) => Promise<Blob>;
  cleanup: () => Promise<void>;
}

async function createOpfsWorkerTarget(tempName: string): Promise<LowRamMp4Target | null> {
  const writer = await openOpfsSyncWriter(tempName, { prefix: "opfs" });
  if (!writer) return null;

  const writable = new WritableStream<StreamTargetChunk>({
    async write(chunk) {
      const owned = chunk.data.slice();
      await writer.writeAt(chunk.position, owned.buffer);
    },
    async close() {
      await writer.close();
    },
    async abort() {
      await writer.abort();
    },
  });

  const target = new StreamTarget(writable, {
    chunked: true,
    chunkSize: 4 * 1024 * 1024,
  });

  return {
    mode: "opfs-sync-worker",
    target,
    opfsTempFileName: tempName,
    toBlob: async (mimeType: string) => {
      const diskFile = await writer.getFile();
      return new Blob([diskFile], { type: mimeType });
    },
    cleanup: () => writer.abort(),
  };
}

/**
 * Use Origin Private File System (OPFS) via Dedicated Sync Worker (works on iOS Safari 15.2+)
 * or main-thread createWritable, falling back cleanly to BufferTarget in Private Browsing.
 */
export async function createLowRamMp4Target(runId?: string): Promise<LowRamMp4Target> {
  let fallbackReason: string | undefined;
  try {
    if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const tempName = `ytclean_tmp_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.mp4`;

      const workerTarget = await createOpfsWorkerTarget(tempName);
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
            opfsTempFileName: tempName,
            toBlob: async (mimeType: string) => {
              const diskFile = await handle.getFile();
              return new Blob([diskFile], { type: mimeType });
            },
            cleanup: async () => {
              await root.removeEntry(tempName).catch(() => {});
            },
          };
        }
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

/**
 * Incrementally pump encoded video or original-audio packets up to a target timestamp
 * so MP4 muxing keeps video/audio interleaved with bounded memory.
 */
export class InterleavedPacketPumper {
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

export async function prepareDualOriginalAudioTrack(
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

export async function feedPcmInSlices(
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
