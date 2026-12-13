import { ALL_FORMATS, AudioBufferSink, BlobSource, Input } from "mediabunny";
import {
  applyStreamingGainInPlace,
  spliceCrossfadeChunk,
  type StreamingGainState,
} from "./audioMath.ts";
import { resamplePolyphase } from "./resampler.ts";
import { createDiagRunId, logDiag } from "./diagnostics.ts";
import { isMobileOrIos } from "./media.ts";
import { offlineClient } from "./offlineClient.ts";
import type { OfflineModelId } from "../workers/separator.worker.ts";

export type LiveCleanStatus = "idle" | "buffering" | "playing" | "paused" | "error";

interface LiveChunk {
  id: number;
  startSec: number;
  endSec: number;
  buffer: AudioBuffer;
}

export interface LiveCleanEngineOptions {
  file: File;
  mediaEl: HTMLMediaElement;
  durationSec: number;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  onStatusChange?: (status: LiveCleanStatus, errMsg?: string) => void;
}

const LIVE_SAMPLE_RATE = 44100;
const LIVE_SPLEETER_WIN_SEC = 2.97; // Exact 128 frames @ hop=1024 -> minimal latency
const LIVE_SPLEETER_OVERLAP_SEC = 0.35;
const LIVE_SPLEETER_LOOKAHEAD_SEC = 6.0;
const LIVE_MDX_WIN_SEC = 2.97; // Exact single 128-frame WebGPU tile @ hop=1024
const LIVE_MDX_OVERLAP_SEC = 0.25;
const LIVE_MDX_LOOKAHEAD_SEC = 8.0;
const LIVE_MRX_WIN_SEC = 4.5;
const LIVE_MRX_OVERLAP_SEC = 0.5;
const LIVE_MRX_LOOKAHEAD_SEC = 9.0;

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Coordinates real-time lookahead music removal for <video>/<audio> playback using a muted
 * media clock + persistent on-device MRX worker + scheduled Web Audio AudioBuffers.
 */
export class LiveCleanEngine {
  private readonly file: File;
  private readonly mediaEl: HTMLMediaElement;
  private readonly preset: "speech_sfx" | "speech_only";
  private readonly sfxGain: number;
  private readonly loudnorm: boolean;
  private readonly durationSec: number;
  private readonly onStatusChange?: (status: LiveCleanStatus, errMsg?: string) => void;
  private readonly diagRunId: string = createDiagRunId();

  private audioCtx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private input: Input | null = null;

  private mode: "clean" | "original" = "clean";
  private status: LiveCleanStatus = "idle";
  private disposed = false;
  private startedDiag = false;
  private seekGen = 0;
  private nextChunkId = 1;
  private pumpCursorSec = 0;
  private reachedEof = false;
  private userWantsPlay = false;
  private autoPausedForBuffer = false;

  private chunks: LiveChunk[] = [];
  private activeSources = new Map<number, AudioBufferSourceNode>();
  private syncTimer: number | null = null;
  private currentAbort: AbortController | null = null;

  constructor(opts: LiveCleanEngineOptions) {
    this.file = opts.file;
    this.mediaEl = opts.mediaEl;
    this.preset = opts.preset;
    this.sfxGain = opts.sfxGain;
    this.loudnorm = opts.loudnorm;
    this.durationSec = opts.durationSec;
    this.onStatusChange = opts.onStatusChange;

    this.mediaEl.muted = true;
    this.attachMediaListeners();
    this.syncTimer = window.setInterval(() => this.tickSync(), 140);
  }

  private setStatus(next: LiveCleanStatus, errMsg?: string) {
    if (this.disposed) return;
    if (this.status === next && !errMsg) return;
    this.status = next;
    this.onStatusChange?.(next, errMsg);
  }

  /** Must be called inside a user interaction gesture on iOS Safari. */
  unlockAudio(): void {
    if (this.disposed) return;
    if (!this.audioCtx) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      try {
        this.audioCtx = new Ctx({ sampleRate: LIVE_SAMPLE_RATE });
      } catch {
        this.audioCtx = new Ctx();
      }
      this.gainNode = this.audioCtx.createGain();
      this.gainNode.gain.value = this.mode === "clean" ? 1 : 0;
      this.gainNode.connect(this.audioCtx.destination);
    }
    if (this.audioCtx.state === "suspended") {
      void this.audioCtx.resume().catch(() => {});
    }
  }

  start(): void {
    this.unlockAudio();
    this.userWantsPlay = true;
    const liveModel: OfflineModelId = this.preset === "speech_only" ? "spleeter" : "mrx";
    logDiag("live_watch_start", {
      runId: this.diagRunId,
      target: "device",
      model: liveModel,
      preset: this.preset,
      durationSec: Number((this.durationSec || 0).toFixed(1)),
    });
    this.startedDiag = true;
    this.restartPipeline(Math.max(0, this.mediaEl.currentTime || 0));
  }

  setMode(next: "clean" | "original"): void {
    if (this.disposed || next === this.mode) return;
    this.mode = next;
    if (next === "original") {
      this.stopAllScheduledSources();
      if (this.gainNode) this.gainNode.gain.value = 0;
      this.mediaEl.muted = false;
      if (this.autoPausedForBuffer && this.userWantsPlay) {
        this.autoPausedForBuffer = false;
        void this.mediaEl.play().catch(() => {});
      }
      this.setStatus(this.mediaEl.paused ? "paused" : "playing");
    } else {
      this.unlockAudio();
      this.mediaEl.muted = true;
      if (this.gainNode) this.gainNode.gain.value = 1;
      this.tickSync();
    }
  }

  private onPlay = () => {
    this.unlockAudio();
    this.userWantsPlay = true;
    this.autoPausedForBuffer = false;
    this.tickSync();
  };

  private onPause = () => {
    if (!this.autoPausedForBuffer) {
      this.userWantsPlay = false;
      this.setStatus("paused");
    }
    this.stopAllScheduledSources();
  };

  private onSeeking = () => {
    this.stopAllScheduledSources();
    const t = Math.max(0, this.mediaEl.currentTime || 0);
    this.restartPipeline(t);
  };

  private onRateChange = () => {
    this.stopAllScheduledSources();
    this.tickSync();
  };

  private attachMediaListeners(): void {
    this.mediaEl.addEventListener("play", this.onPlay);
    this.mediaEl.addEventListener("pause", this.onPause);
    this.mediaEl.addEventListener("seeking", this.onSeeking);
    this.mediaEl.addEventListener("ratechange", this.onRateChange);
  }

  private detachMediaListeners(): void {
    this.mediaEl.removeEventListener("play", this.onPlay);
    this.mediaEl.removeEventListener("pause", this.onPause);
    this.mediaEl.removeEventListener("seeking", this.onSeeking);
    this.mediaEl.removeEventListener("ratechange", this.onRateChange);
  }

  private stopAllScheduledSources(): void {
    for (const src of this.activeSources.values()) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // Ignore already-stopped nodes
      }
    }
    this.activeSources.clear();
  }

  private restartPipeline(fromSec: number): void {
    this.seekGen += 1;
    const gen = this.seekGen;
    this.currentAbort?.abort();
    this.stopAllScheduledSources();
    this.chunks = [];
    this.reachedEof = false;
    this.pumpCursorSec = Math.max(0, fromSec);

    if (this.mode === "clean" && this.userWantsPlay) {
      this.setStatus("buffering");
    }
    void this.pumpLoop(gen, Math.max(0, fromSec));
  }

  private hasCoverageAt(tSec: number): boolean {
    return this.chunks.some((c) => tSec >= c.startSec - 0.05 && tSec < c.endSec - 0.05);
  }

  private evictOldChunks(nowSec: number): void {
    const cutoff = nowSec - 2.0;
    this.chunks = this.chunks.filter((c) => c.endSec >= cutoff);
  }

  private scheduleReadyChunks(): void {
    if (!this.audioCtx || !this.gainNode || this.mode !== "clean" || this.mediaEl.paused) {
      return;
    }

    const nowMedia = this.mediaEl.currentTime;
    const rate = this.mediaEl.playbackRate || 1;
    const nowCtx = this.audioCtx.currentTime;

    for (const chunk of this.chunks) {
      if (this.activeSources.has(chunk.id)) continue;
      if (chunk.endSec <= nowMedia + 0.02) continue;

      const deltaMedia = chunk.startSec - nowMedia;
      let whenCtx = nowCtx;
      let offsetSec = 0;

      if (deltaMedia >= 0) {
        whenCtx = nowCtx + deltaMedia / rate;
      } else {
        offsetSec = -deltaMedia;
      }

      if (offsetSec >= chunk.buffer.duration - 0.01) continue;

      const src = this.audioCtx.createBufferSource();
      src.buffer = chunk.buffer;
      src.playbackRate.value = rate;
      src.connect(this.gainNode);
      src.onended = () => {
        if (this.activeSources.get(chunk.id) === src) {
          this.activeSources.delete(chunk.id);
        }
        try {
          src.disconnect();
        } catch {
          // Ignore
        }
      };
      try {
        src.start(whenCtx, offsetSec);
        this.activeSources.set(chunk.id, src);
      } catch {
        // Ignore timing race if element just paused
      }
    }
  }

  private tickSync(): void {
    if (this.disposed) return;
    const nowMedia = this.mediaEl.currentTime || 0;
    this.evictOldChunks(nowMedia);

    if (this.mode === "original") {
      return;
    }

    if (this.autoPausedForBuffer && this.userWantsPlay) {
      if (this.hasCoverageAt(nowMedia + 0.08) || this.reachedEof) {
        this.autoPausedForBuffer = false;
        this.setStatus("playing");
        void this.mediaEl.play().catch(() => {});
      }
      return;
    }

    if (this.mediaEl.paused) return;

    const covered = this.hasCoverageAt(nowMedia + 0.08);
    if (!covered && !this.reachedEof && !this.mediaEl.ended) {
      this.autoPausedForBuffer = true;
      this.stopAllScheduledSources();
      this.mediaEl.pause();
      this.setStatus("buffering");
      return;
    }

    this.setStatus("playing");
    this.scheduleReadyChunks();
  }

  private async pumpLoop(gen: number, seekSec: number): Promise<void> {
    const abort = new AbortController();
    this.currentAbort = abort;

    const input = new Input({
      formats: ALL_FORMATS,
      source: new BlobSource(this.file),
    });
    this.input = input;

    try {
      const audioTrack = await input.getPrimaryAudioTrack();
      if (!audioTrack || !(await audioTrack.canDecode())) {
        throw new Error("Live audio decoding is unsupported for this file.");
      }

      const mobile = isMobileOrIos();
      let hasWebGpu = false;
      if (!mobile && this.preset === "speech_only") {
        try {
          const cacheInfo = await offlineClient.checkCache();
          hasWebGpu = Boolean(cacheInfo.webgpu);
        } catch {
          hasWebGpu = false;
        }
      }
      const liveModel: OfflineModelId =
        this.preset === "speech_only" ? (hasWebGpu ? "mdx" : "spleeter") : "mrx";
      const preserveStereo = liveModel === "mdx";
      const winSec =
        liveModel === "mdx"
          ? LIVE_MDX_WIN_SEC
          : liveModel === "spleeter"
            ? LIVE_SPLEETER_WIN_SEC
            : LIVE_MRX_WIN_SEC;
      const ovSec =
        liveModel === "mdx"
          ? LIVE_MDX_OVERLAP_SEC
          : liveModel === "spleeter"
            ? LIVE_SPLEETER_OVERLAP_SEC
            : LIVE_MRX_OVERLAP_SEC;
      const lookaheadSec =
        liveModel === "mdx"
          ? LIVE_MDX_LOOKAHEAD_SEC
          : liveModel === "spleeter"
            ? LIVE_SPLEETER_LOOKAHEAD_SEC
            : LIVE_MRX_LOOKAHEAD_SEC;

      const sink = new AudioBufferSink(audioTrack);
      const sourceCh = preserveStereo
        ? Math.max(1, Math.min(2, await audioTrack.getNumberOfChannels()))
        : 1;
      const windowFrames = Math.round(winSec * LIVE_SAMPLE_RATE);
      const overlapFrames = Math.round(ovSec * LIVE_SAMPLE_RATE);
      const stepFrames = Math.max(1, windowFrames - overlapFrames);

      const pendingCh: Float32Array[][] = Array.from({ length: sourceCh }, () => []);
      let pendingFrames = 0;
      const tailState: {
        raw: Float32Array[] | null;
        clean: Float32Array[] | null;
      } = { raw: null, clean: null };
      let emitStartSec: number | null = null;
      let prevHadMusic = false;
      const gainState: StreamingGainState = { currentGain: 1 };

      const takeFrames = (count: number): Float32Array[] => {
        const res: Float32Array[] = [];
        for (let ch = 0; ch < sourceCh; ch++) {
          const out = new Float32Array(count);
          const q = pendingCh[ch];
          let written = 0;
          while (written < count && q.length > 0) {
            const head = q[0];
            const take = Math.min(count - written, head.length);
            out.set(head.subarray(0, take), written);
            written += take;
            if (take < head.length) {
              q[0] = head.subarray(take);
            } else {
              q.shift();
            }
          }
          res.push(out);
        }
        pendingFrames -= count;
        return res;
      };

      const pushAudioBufferChunk = (pcmCh: Float32Array[]) => {
        if (!pcmCh.length || !pcmCh[0].length || !this.audioCtx || gen !== this.seekGen || this.disposed) {
          return;
        }
        const ab = this.audioCtx.createBuffer(pcmCh.length, pcmCh[0].length, LIVE_SAMPLE_RATE);
        for (let ch = 0; ch < pcmCh.length; ch++) {
          ab.copyToChannel(new Float32Array(pcmCh[ch]), ch);
        }
        const startSec = emitStartSec ?? seekSec;
        const durSec = pcmCh[0].length / LIVE_SAMPLE_RATE;
        const endSec = startSec + durSec;
        emitStartSec = endSec;
        this.pumpCursorSec = endSec;

        this.chunks.push({
          id: this.nextChunkId++,
          startSec,
          endSec,
          buffer: ab,
        });
        this.tickSync();
      };

      const processLiveSlice = async (freshCh: Float32Array[], isLast: boolean) => {
        while (
          !this.disposed &&
          gen === this.seekGen &&
          this.pumpCursorSec - (this.mediaEl.currentTime || 0) > lookaheadSec
        ) {
          await sleep(200);
        }
        if (this.disposed || gen !== this.seekGen || abort.signal.aborted) return;

        const sliceCh: Float32Array[] = freshCh.map((arr, ch) => {
          const tail = tailState.raw?.[ch];
          if (tail && tail.length > 0) {
            const combined = new Float32Array(tail.length + arr.length);
            combined.set(tail, 0);
            combined.set(arr, tail.length);
            return combined;
          }
          return arr;
        });

        const sliceLen = sliceCh[0]?.length ?? 0;
        if (!isLast && sliceLen > 0) {
          const take = Math.min(sliceLen, overlapFrames);
          tailState.raw = sliceCh.map((c) => new Float32Array(c.subarray(c.length - take)));
        } else {
          tailState.raw = null;
        }

        const sep = await offlineClient.separateChunk({
          channelData: sliceCh,
          sampleRate: LIVE_SAMPLE_RATE,
          model: liveModel,
          preset: this.preset,
          sfxGain: this.sfxGain,
          loudnorm: false,
          postCleanup: true,
          smartBypass: true,
          prevHadMusic,
          lowRam: mobile,
          signal: abort.signal,
        });
        prevHadMusic = sep.chunkAction !== "passthrough";

        if (this.disposed || gen !== this.seekGen) return;

        const { emit, nextTail } = spliceCrossfadeChunk(
          tailState.clean,
          sep.channelData,
          overlapFrames,
          isLast
        );
        tailState.clean = nextTail;

        if ((emit[0]?.length ?? 0) > 0) {
          applyStreamingGainInPlace(emit, gainState, this.loudnorm, LIVE_SAMPLE_RATE);
          pushAudioBufferChunk(emit);
        }
      };

      for await (const wrapped of sink.buffers(seekSec)) {
        if (this.disposed || gen !== this.seekGen || abort.signal.aborted) break;

        const buf = wrapped.buffer;
        if (emitStartSec === null) {
          emitStartSec = Math.max(0, wrapped.timestamp);
          this.pumpCursorSec = emitStartSec;
        }

        const bufCh = buf.numberOfChannels;
        let appendedLen = 0;
        if (preserveStereo) {
          for (let ch = 0; ch < sourceCh; ch++) {
            const raw = buf.getChannelData(Math.min(ch, bufCh - 1));
            const resampled = resamplePolyphase(raw, buf.sampleRate, LIVE_SAMPLE_RATE);
            pendingCh[ch].push(resampled);
            if (ch === 0) appendedLen = resampled.length;
          }
        } else {
          const mono = new Float32Array(buf.length);
          const scale = 1 / bufCh;
          for (let ch = 0; ch < bufCh; ch++) {
            const src = buf.getChannelData(ch);
            for (let i = 0; i < buf.length; i++) {
              mono[i] += src[i] * scale;
            }
          }
          const resampled = resamplePolyphase(mono, buf.sampleRate, LIVE_SAMPLE_RATE);
          pendingCh[0].push(resampled);
          appendedLen = resampled.length;
        }
        pendingFrames += appendedLen;

        const neededFresh = tailState.raw === null ? windowFrames : stepFrames;
        while (pendingFrames >= neededFresh + overlapFrames) {
          const batch = takeFrames(tailState.raw === null ? windowFrames : stepFrames);
          await processLiveSlice(batch, false);
          if (this.disposed || gen !== this.seekGen) break;
        }
      }

      if (!this.disposed && gen === this.seekGen && !abort.signal.aborted) {
        if (pendingFrames > 0) {
          const rest = takeFrames(pendingFrames);
          await processLiveSlice(rest, true);
        } else if (tailState.clean && (tailState.clean[0]?.length ?? 0) > 0) {
          applyStreamingGainInPlace(
            tailState.clean,
            gainState,
            this.loudnorm,
            LIVE_SAMPLE_RATE
          );
          pushAudioBufferChunk(tailState.clean);
          tailState.clean = null;
        }
        this.reachedEof = true;
        this.tickSync();
      }
    } catch (err) {
      if (abort.signal.aborted || this.disposed || gen !== this.seekGen) return;
      if (err instanceof Error && err.message === "Cancelled") return;
      const msg = err instanceof Error ? err.message : String(err);
      logDiag("live_watch_error", { runId: this.diagRunId, msg });
      this.setStatus("error", msg);
    } finally {
      if (this.input === input) {
        this.input = null;
      }
      input.dispose();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.startedDiag) {
      logDiag("live_watch_stop", { runId: this.diagRunId });
      this.startedDiag = false;
    }
    this.seekGen += 1;
    this.currentAbort?.abort();
    if (this.syncTimer !== null) {
      window.clearInterval(this.syncTimer);
      this.syncTimer = null;
    }
    this.detachMediaListeners();
    this.stopAllScheduledSources();
    this.chunks = [];
    this.input?.dispose();
    this.input = null;
    void this.audioCtx?.close().catch(() => {});
    this.audioCtx = null;
    this.gainNode = null;
    void offlineClient.releaseSession().catch(() => {});
  }
}
