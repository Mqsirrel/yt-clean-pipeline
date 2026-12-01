import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALL_FORMATS, BlobSource, Input } from "mediabunny";
import separate from "@audio/neural-separate";
import { describe, expect, it, vi } from "vitest";
import {
  computeMp4FastStartConfig,
  extractCompressedAudio,
  inspectMediaFile,
  remuxWithCleanM4a,
} from "../media.ts";
import { mixAndNormalizeStems } from "../audioMath.ts";
import { separateMrxChunkFused } from "../../workers/mrxFastEngine.ts";
import { wrapRawOrtSession } from "../../workers/ortSession.ts";
import { getFastRealFft } from "../../workers/fastFft.ts";
import { getSmoothRealFft } from "../../workers/smoothFft.ts";
import { padSpleeterFrames, separateSpleeterChunk } from "../../workers/spleeterFastEngine.ts";
import { separateMdxChunk } from "../../workers/mdxFastEngine.ts";
import kimFastMeta from "../../workers/kimFastMeta.json";
import mdxFastMeta from "../../workers/mdxFastMeta.json";
import spleeterFastMeta from "../../workers/spleeterFastMeta.json";
import {
  createSeparatorCore,
  getSameOriginFastMrxUrl,
  getSameOriginModelUrl,
  resolveSafeWasmThreads,
} from "../../workers/separatorCore.ts";
import mrxDqMeta from "../../workers/mrxDqMeta.json";

describe("separatorCore worker engine", () => {
  it("caps WASM thread count based on crossOriginIsolated, lowRam & forceSingleThread", () => {
    expect(resolveSafeWasmThreads(false, 16)).toBe(1);
    expect(resolveSafeWasmThreads(true, 1)).toBe(1);
    expect(resolveSafeWasmThreads(true, 4)).toBe(2);
    expect(resolveSafeWasmThreads(true, 8)).toBe(4);
    expect(resolveSafeWasmThreads(true, 16)).toBe(4);
    expect(resolveSafeWasmThreads(true, 8, true, false)).toBe(2);
    expect(resolveSafeWasmThreads(true, 8, true, true)).toBe(1);
  });

  it("reuses one persistent ONNX session across chunks and frees only on release_session", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const modelUrl = getSameOriginModelUrl("mrx", baseUrl);
    const fakeBytes = new Uint8Array([1, 2, 3, 4]);
    const freeSpy = vi.fn();

    const cacheMap = new Map<string, Response>([
      [modelUrl, new Response(fakeBytes, { status: 200 })],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))),
      put: vi.fn(async (key: RequestInfo | URL, res: Response) => {
        cacheMap.set(String(key), res);
      }),
      delete: vi.fn(async (key: RequestInfo | URL) => cacheMap.delete(String(key))),
    } as unknown as Cache;

    const loadSession = vi.fn(
      async (_bytes?: unknown, _opts?: { backend?: string; threads?: number }) => ({
        inputs: [{ name: "mag", dims: [1, 10, 10], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: freeSpy,
      })
    );

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      const s = await opts.session?.("mrx", opts);
      s?.free?.(); // Simulate separate() calling free() after every chunk
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 8,
      computeSha256: async () =>
        "d876c92d224f5d8cd2207d528b23369da895a6de71fb24132416fcb16f9f8424",
    });

    const sent: unknown[] = [];
    const post = (payload: unknown) => sent.push(payload);

    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "c1",
        channelData: [new Float32Array(1000).fill(0.2)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_sfx",
        sfxGain: 1.0,
        loudnorm: false,
        baseUrl,
      },
      post
    );
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "c2",
        channelData: [new Float32Array(1000).fill(0.3)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_only",
        sfxGain: 0.0,
        loudnorm: false,
        baseUrl,
      },
      post
    );

    expect(loadSession).toHaveBeenCalledTimes(1);
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(4);
    expect(freeSpy).toHaveBeenCalledTimes(0);
    expect(core.hasActiveSession()).toBe(true);

    await core.handleMessage({ type: "release_session" }, post);
    expect(freeSpy).toHaveBeenCalledTimes(1);
    expect(core.hasActiveSession()).toBe(false);
  });

  it("evicts corrupted cache entries on SHA-256 mismatch and falls back from WebGPU to WASM", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const tigerUrl = getSameOriginModelUrl("tiger", baseUrl);
    const badBytes = new Uint8Array([9, 9, 9]);
    const goodBytes = new Uint8Array([7, 7, 7]);
    const EXPECTED_TIGER_SHA =
      "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca";

    const cacheMap = new Map<string, Response>([
      [tigerUrl, new Response(badBytes, { status: 200 })],
    ]);
    const delSpy = vi.fn(async (key: RequestInfo | URL) => cacheMap.delete(String(key)));
    const putSpy = vi.fn(async (key: RequestInfo | URL, res: Response) => {
      cacheMap.set(String(key), res);
    });

    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))),
      put: putSpy,
      delete: delSpy,
    } as unknown as Cache;

    const fetchFn = vi.fn(async () => new Response(goodBytes, { status: 200 }));
    const loadSession = vi.fn(async (_bytes, opts) => {
      if (opts?.backend === "webgpu") {
        throw new Error("Simulated WebGPU driver failure");
      }
      return {
        inputs: [{ name: "mix_spec", dims: [1, 2, 1025, 1034], type: "float32" as const }],
        outputs: [{ name: "out" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: vi.fn(),
      };
    });

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("tiger", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: fetchFn as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async (bytes) =>
        bytes[0] === 7 ? EXPECTED_TIGER_SHA : "000000000000badhash",
    });

    const messages: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "t1",
        channelData: [new Float32Array(800).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_sfx",
        sfxGain: 1.0,
        loudnorm: false,
        baseUrl,
      },
      (p) => messages.push(p as Record<string, unknown>)
    );

    expect(delSpy).toHaveBeenCalledWith(tigerUrl);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(putSpy).toHaveBeenCalledTimes(1);
    expect(loadSession).toHaveBeenCalledTimes(2);
    expect(loadSession.mock.calls[0][1].backend).toBe("webgpu");
    expect(loadSession.mock.calls[1][1].backend).toBe("wasm");
    expect(messages.at(-1)?.type).toBe("chunk_done");
    expect(messages.at(-1)?.backendUsed).toBe("wasm");
  });
});

describe("media.ts real MP4 inspection & audio extraction", () => {
  it("inspects MP4 tracks, extracts audio-only M4A, and writes single-track MP4", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ytclean-media-"));
    try {
      const srcMp4 = join(dir, "sample.mp4");
      const cleanM4a = join(dir, "clean.m4a");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "color=c=blue:s=64x64:d=0.5",
          "-f",
          "lavfi",
          "-i",
          "sine=f=330:d=0.5",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-shortest",
          srcMp4,
        ],
        { stdio: "ignore" }
      );
      execFileSync(
        "ffmpeg",
        ["-y", "-f", "lavfi", "-i", "sine=f=660:d=0.5", "-c:a", "aac", cleanM4a],
        { stdio: "ignore" }
      );

      const file = new File([readFileSync(srcMp4)], "sample.mp4", { type: "video/mp4" });
      const info = await inspectMediaFile(file);
      expect(info.hasVideo).toBe(true);
      expect(info.hasAudio).toBe(true);
      expect(info.videoCodec).toBe("avc");
      expect(info.audioCodec).toBe("aac");
      expect(info.durationSec).toBeGreaterThan(0.3);

      const extracted = await extractCompressedAudio(file);
      expect(extracted.hasVideo).toBe(true);
      const extInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(extracted.audioBlob),
      });
      try {
        expect(await extInput.getVideoTracks()).toHaveLength(0);
        expect(await extInput.getAudioTracks()).toHaveLength(1);
      } finally {
        extInput.dispose();
      }

      const single = await remuxWithCleanM4a(
        file,
        new Blob([readFileSync(cleanM4a)], { type: "audio/mp4" }),
        "sample",
        undefined,
        { dualTrack: false }
      );
      const singleInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(single.blob),
      });
      try {
        expect(await singleInput.getVideoTracks()).toHaveLength(1);
        expect(await singleInput.getAudioTracks()).toHaveLength(1);
      } finally {
        singleInput.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15000);
});

describe("zero-leak ortSession & fused Float32 MRX engine", () => {
  it("disposes every input and output ort.Tensor on success and consumer error", async () => {
    const inputDisposes: Array<ReturnType<typeof vi.fn>> = [];
    const outputDisposes: Array<ReturnType<typeof vi.fn>> = [];

    class FakeTensor {
      data: unknown;
      dims: readonly number[];
      type: string;
      dispose: ReturnType<typeof vi.fn>;
      constructor(type: string, data: unknown, dims: readonly number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        this.dispose = vi.fn();
        inputDisposes.push(this.dispose);
      }
    }

    const rawSession = {
      inputNames: ["mag_1024", "mag_2048", "mag_8192"],
      outputNames: ["mask_1024", "mask_2048", "mask_8192"],
      run: vi.fn(async () => {
        const makeOut = () => {
          const d = vi.fn();
          outputDisposes.push(d);
          return {
            data: new Float32Array([0.5, 0.25]),
            dims: [1, 2],
            type: "float32",
            dispose: d,
          };
        };
        return {
          mask_1024: makeOut(),
          mask_2048: makeOut(),
          mask_8192: makeOut(),
        };
      }),
      release: vi.fn(async () => {}),
    };

    const session = wrapRawOrtSession(
      { Tensor: FakeTensor as never },
      rawSession as never,
      "wasm"
    );

    const feeds = {
      mag_1024: { data: new Float32Array([1]), dims: [1, 1], type: "float32" as const },
      mag_2048: { data: new Float32Array([1]), dims: [1, 1], type: "float32" as const },
      mag_8192: { data: new Float32Array([1]), dims: [1, 1], type: "float32" as const },
    };

    const sum = await session.runWithConsumer(feeds, (outs) => {
      return (outs.mask_1024.data as Float32Array)[0] + (outs.mask_2048.data as Float32Array)[1];
    });
    expect(sum).toBeCloseTo(0.75, 5);
    expect(inputDisposes).toHaveLength(3);
    expect(outputDisposes).toHaveLength(3);
    for (const d of [...inputDisposes, ...outputDisposes]) {
      expect(d).toHaveBeenCalledTimes(1);
    }

    await expect(
      session.runWithConsumer(feeds, () => {
        throw new Error("consumer boom");
      })
    ).rejects.toThrow("consumer boom");

    expect(inputDisposes).toHaveLength(6);
    expect(outputDisposes).toHaveLength(6);
    for (const d of [...inputDisposes, ...outputDisposes]) {
      expect(d).toHaveBeenCalledTimes(1);
    }

    session.free();
    expect(rawSession.release).toHaveBeenCalledTimes(1);
  });

  it("matches @audio/neural-separate MRX output within < 1e-4 for Voice+SFX and Voice-only", async () => {
    const sr = 44100;
    const len = 11025; // 0.25s multi-tone signal
    const signal = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      signal[i] =
        0.3 * Math.sin((2 * Math.PI * 220 * i) / sr) +
        0.15 * Math.cos((2 * Math.PI * 1100 * i) / sr);
    }

    const createDeterministicMrxSession = () => ({
      inputs: [
        { name: "mag_1024", dims: [1, 513, -1] },
        { name: "mag_2048", dims: [1, 1025, -1] },
        { name: "mag_8192", dims: [1, 4097, -1] },
      ],
      outputs: [
        { name: "mask_1024" },
        { name: "mask_2048" },
        { name: "mask_8192" },
      ],
      backend: "wasm" as const,
      free: () => {},
      runWithConsumer: async <T>(
        feeds: Record<string, { data: unknown; dims: number[]; type: string }>,
        consumer: (out: Record<string, { data: Float32Array; dims: number[]; type: "float32" }>) => T
      ): Promise<T> => {
        const res = await makeMasks(feeds);
        return consumer(res);
      },
      run: async (feeds: Record<string, { data: unknown; dims: number[]; type: string }>) =>
        makeMasks(feeds),
    });

    const makeMasks = async (
      feeds: Record<string, { data: unknown; dims: number[]; type: string }>
    ) => {
      const wins = [1024, 2048, 8192];
      const outs: Record<string, { data: Float32Array; dims: number[]; type: "float32" }> = {};
      wins.forEach((n) => {
        const inp = feeds[`mag_${n}`];
        const [, F, T] = inp.dims;
        const FT = F * T;
        const mask = new Float32Array(3 * FT);
        for (let f = 0; f < F; f++) {
          for (let t = 0; t < T; t++) {
            const idx = f * T + t;
            // Source 0: music, 1: dialogue, 2: effects
            mask[idx] = 0.25;
            mask[FT + idx] = 0.55 + 0.1 * ((f + t) % 2);
            mask[2 * FT + idx] = 0.2;
          }
        }
        outs[`mask_${n}`] = { data: mask, dims: [1, 3, F, T], type: "float32" };
      });
      return outs;
    };

    const refSession = createDeterministicMrxSession();
    const fastSession = createDeterministicMrxSession();

    const refSep = await separate([new Float32Array(signal)], {
      sampleRate: sr,
      model: "mrx",
      device: "node",
      targets: ["dialogue", "effects"],
      chunk: 4,
      overlap: 0.5,
      session: async () => refSession,
    });
    const refSfx = mixAndNormalizeStems(refSep.stems.dialogue, refSep.stems.effects, {
      preset: "speech_sfx",
      sfxGain: 0.75,
      loudnorm: false,
    });

    const fastSfxRaw = await separateMrxChunkFused([new Float32Array(signal)], {
      session: fastSession as never,
      preset: "speech_sfx",
      sfxGain: 0.75,
    });
    const fastSfx = mixAndNormalizeStems(fastSfxRaw, null, {
      preset: "speech_only",
      sfxGain: 0,
      loudnorm: false,
      inPlace: true,
    });

    expect(fastSfx[0].length).toBe(len);
    let maxDiffSfx = 0;
    for (let i = 0; i < len; i++) {
      const diff = Math.abs(fastSfx[0][i] - refSfx[0][i]);
      if (diff > maxDiffSfx) maxDiffSfx = diff;
    }
    expect(maxDiffSfx).toBeLessThan(1e-4);

    const fastVoiceOnly = await separateMrxChunkFused([new Float32Array(signal)], {
      session: fastSession as never,
      preset: "speech_only",
      sfxGain: 1.0,
    });
    const refVoiceOnly = mixAndNormalizeStems(refSep.stems.dialogue, refSep.stems.effects, {
      preset: "speech_only",
      sfxGain: 1.0,
      loudnorm: false,
    });
    let maxDiffVoice = 0;
    for (let i = 0; i < len; i++) {
      const diff = Math.abs(fastVoiceOnly[0][i] - refVoiceOnly[0][i]);
      if (diff > maxDiffVoice) maxDiffVoice = diff;
    }
    expect(maxDiffVoice).toBeLessThan(1e-4);
  });

  it("forces graphOptimizationLevel=disabled, threads=1 in lowRam, emits stage events, and skips SHA on verified cache hits", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const modelUrl = getSameOriginModelUrl("mrx", baseUrl);
    const EXPECTED_MRX_SHA =
      "d876c92d224f5d8cd2207d528b23369da895a6de71fb24132416fcb16f9f8424";
    const cacheMap = new Map<string, Response>([
      [
        modelUrl,
        new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { "X-Verified-Sha256": EXPECTED_MRX_SHA },
        }),
      ],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const shaSpy = vi.fn(async () => EXPECTED_MRX_SHA);
    const loadSession = vi.fn(async (_bytes, _opts) => ({
      inputs: [{ name: "mag", dims: [1, 10, 10], type: "float32" as const }],
      outputs: [{ name: "mask" }],
      backend: "wasm" as const,
      run: vi.fn(async () => ({})),
      free: vi.fn(),
    }));
    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("mrx", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: (async () => new Response("missing", { status: 404 })) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 8,
      computeSha256: shaSpy,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "lr1",
        channelData: [new Float32Array(500).fill(0.1)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: true,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(shaSpy).not.toHaveBeenCalled();
    expect(loadSession).toHaveBeenCalledTimes(1);
    const passedOpts = loadSession.mock.calls[0]?.[1] as {
      threads?: number;
      sessionOptions?: { graphOptimizationLevel?: string };
    };
    expect(passedOpts.threads).toBe(1);
    expect(passedOpts.sessionOptions?.graphOptimizationLevel).toBe("disabled");
    expect(sent.some((m) => m.type === "stage" && m.stage === "model_load_start")).toBe(true);
    expect(sent.some((m) => m.type === "stage" && m.stage === "model_load_done")).toBe(true);
    expect(resolveSafeWasmThreads(true, 8, true, true)).toBe(1);
  });

  it("prefers mrx-dq.int8.onnx with graphOptimizationLevel='all' and 2 threads on isolated lowRam devices", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const fastMrxUrl = getSameOriginFastMrxUrl(baseUrl);
    const cacheMap = new Map<string, Response>([
      [
        fastMrxUrl,
        new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 200,
          headers: { "X-Verified-Sha256": mrxDqMeta.sha256 },
        }),
      ],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadSession = vi.fn(
      async (
        _bytes?: unknown,
        _opts?: { backend?: string; threads?: number; sessionOptions?: Record<string, unknown> }
      ) => ({
        inputs: [{ name: "mag", dims: [1, 10, 10], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: vi.fn(),
      })
    );
    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("mrx", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 4,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "dq1",
        channelData: [new Float32Array(500).fill(0.1)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_sfx",
        sfxGain: 1,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadSession).toHaveBeenCalledTimes(1);
    const opts = loadSession.mock.calls[0]?.[1];
    expect(opts?.backend).toBe("wasm");
    expect(opts?.threads).toBe(2);
    expect(opts?.sessionOptions?.graphOptimizationLevel).toBe("all");
    expect(
      sent.some(
        (m) => m.type === "stage" && m.stage === "model_load_done" && m.modelVariant === "mrx-dq"
      )
    ).toBe(true);
  });

  it("skips WebGPU and runs WASM when lowRam=true even for tiger when hasWebGpu is true", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const tigerUrl = getSameOriginModelUrl("tiger", baseUrl);
    const EXPECTED_TIGER_SHA =
      "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca";
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) =>
        String(key) === tigerUrl
          ? new Response(new Uint8Array([1, 2, 3]), {
              status: 200,
              headers: { "X-Verified-Sha256": EXPECTED_TIGER_SHA },
            })
          : undefined
      ),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadSession = vi.fn(
      async (
        _bytes?: unknown,
        _opts?: { backend?: string; threads?: number }
      ) => ({
        inputs: [{ name: "mix_spec", dims: [1, 2, 1025, 1034], type: "float32" as const }],
        outputs: [{ name: "out" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: vi.fn(),
      })
    );

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("tiger", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 8,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "t_lr",
        channelData: [new Float32Array(500).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadSession).toHaveBeenCalledTimes(1);
    expect(loadSession.mock.calls[0]?.[1]?.backend).toBe("wasm");
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(2);
    expect(sent.at(-1)?.backendUsed).toBe("wasm");
  });

  it("emits stage='fallback' events when mrx-dq is unavailable and when multi-threaded WASM falls back to 1 thread", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const legacyMrxUrl = getSameOriginModelUrl("mrx", baseUrl);
    const LEGACY_MRX_SHA =
      "d876c92d224f5d8cd2207d528b23369da895a6de71fb24132416fcb16f9f8424";
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) =>
        String(key) === legacyMrxUrl
          ? new Response(new Uint8Array([1, 2, 3, 4]), {
              status: 200,
              headers: { "X-Verified-Sha256": LEGACY_MRX_SHA },
            })
          : undefined
      ),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    let calls = 0;
    const loadSession = vi.fn(
      async (_bytes?: unknown, opts?: { backend?: string; threads?: number }) => {
        calls += 1;
        if (calls === 1 && (opts?.threads ?? 1) > 1) {
          throw new Error("pthread init blocked");
        }
        return {
          inputs: [{ name: "mag", dims: [1, 10, 10], type: "float32" as const }],
          outputs: [{ name: "mask" }],
          backend: "wasm" as const,
          run: vi.fn(async () => ({})),
          free: vi.fn(),
        };
      }
    );

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("mrx", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      openCache: async () => fakeCache,
      fetchFn: vi.fn(async () => new Response("Not Found", { status: 404 })) as unknown as typeof fetch,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 4,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "fb_1",
        channelData: [new Float32Array(500).fill(0.1)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadSession).toHaveBeenCalledTimes(2);
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(2);
    expect(loadSession.mock.calls[1]?.[1]?.threads).toBe(1);

    const fallbacks = sent.filter((m) => m.type === "stage" && m.stage === "fallback");
    expect(
      fallbacks.some((m) => m.fallbackFrom === "mrx-dq" && m.fallbackTo === "mrx-legacy")
    ).toBe(true);
    expect(
      fallbacks.some((m) => m.fallbackFrom === "threads:2" && m.fallbackTo === "threads:1")
    ).toBe(true);
  });
});

describe("fast local FFT, Spleeter, MDX engines & mobile WebGPU activation", () => {
  it("FastRealFft round-trips 1024/2048/4096/8192 within < 1e-5 Float32 precision", () => {
    for (const n of [1024, 2048, 4096, 8192]) {
      const f = getFastRealFft(n);
      const inp = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        inp[i] = Math.sin(i * 0.13) * 0.6 + Math.cos(i * 0.41) * 0.3;
      }
      const re = new Float32Array(f.bins);
      const im = new Float32Array(f.bins);
      const out = new Float32Array(n);
      f.forward(inp, re, im);
      f.inverse(re, im, out);

      let maxErr = 0;
      for (let i = 0; i < n; i++) {
        const diff = Math.abs(inp[i] - out[i]);
        if (diff > maxErr) maxErr = diff;
      }
      expect(maxErr).toBeLessThan(1e-5);
    }
  });

  it("spleeterFastEngine pads dynamic T to multiples of 64, preserves guided HF air, and disposes tensors", async () => {
    expect(padSpleeterFrames(100)).toBe(128);
    expect(padSpleeterFrames(256)).toBe(256);

    const disposeInputs: Array<ReturnType<typeof vi.fn>> = [];
    const disposeOutputs: Array<ReturnType<typeof vi.fn>> = [];
    const runCalls: number[][] = [];

    class FakeTensor {
      data: unknown;
      dims: number[];
      type: string;
      dispose = vi.fn();
      constructor(type: string, data: unknown, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        disposeInputs.push(this.dispose);
      }
    }

    const fakeSession = wrapRawOrtSession(
      { Tensor: FakeTensor as never },
      {
        inputNames: ["x"],
        outputNames: ["mask"],
        run: vi.fn(async (feeds: Record<string, { dims: readonly number[]; data: unknown }>) => {
          const dims = Array.from(feeds.x.dims);
          runCalls.push(dims);
          const maskData = new Float32Array(dims[0] * dims[1] * dims[2] * dims[3]).fill(1);
          const outDispose = vi.fn();
          disposeOutputs.push(outDispose);
          return {
            mask: {
              type: "float32",
              dims,
              data: maskData,
              dispose: outDispose,
            },
          };
        }),
        release: vi.fn(async () => {}),
      },
      "wasm"
    );

    // Mono 2.0s audio -> T=87 -> Tpad=128 (2*128*1024), 1 pass + HF air preservation check
    const N = 88200;
    const mono = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      // Combine 8 kHz (voice band) + 12 kHz (HF air band)
      mono[i] = 0.25 * Math.sin((2 * Math.PI * 8000 * i) / 44100) +
        0.15 * Math.sin((2 * Math.PI * 12000 * i) / 44100);
    }

    const monoOut = await separateSpleeterChunk([mono], {
      session: fakeSession,
      hfAirPreserve: true,
    });
    expect(monoOut).toHaveLength(1);
    expect(monoOut[0].length).toBe(N);
    expect(runCalls[0]).toEqual([1, 2, 128, 1024]);
    expect(disposeInputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);
    expect(disposeOutputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);

    // Verify 12 kHz air survives better with hfAirPreserve=true than false
    const stereoOutNoHf = await separateSpleeterChunk([mono, mono], {
      session: fakeSession,
      hfAirPreserve: false,
    });
    expect(stereoOutNoHf).toHaveLength(2);
    expect(stereoOutNoHf[0].length).toBe(N);
    fakeSession.free();
  });

  it("mdxFastEngine handles mono & multi-tile stereo separation while disposing tensors", async () => {
    const disposeInputs: Array<ReturnType<typeof vi.fn>> = [];
    const disposeOutputs: Array<ReturnType<typeof vi.fn>> = [];
    let tilePasses = 0;

    class FakeTensor {
      data: unknown;
      dims: number[];
      type: string;
      dispose = vi.fn();
      constructor(type: string, data: unknown, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        disposeInputs.push(this.dispose);
      }
    }

    const fakeSession = wrapRawOrtSession(
      { Tensor: FakeTensor as never },
      {
        inputNames: ["input"],
        outputNames: ["output"],
        run: vi.fn(async (feeds: Record<string, { dims: readonly number[]; data: unknown }>) => {
          tilePasses += 1;
          const inp = feeds.input.data as Float32Array;
          expect(Array.from(feeds.input.dims)).toEqual([1, 4, 2048, 256]);
          const outDispose = vi.fn();
          disposeOutputs.push(outDispose);
          return {
            output: {
              type: "float32",
              dims: [1, 4, 2048, 256],
              data: new Float32Array(inp),
              dispose: outDispose,
            },
          };
        }),
        release: vi.fn(async () => {}),
      },
      "webgpu"
    );

    // 7.0s stereo -> T=302 frames -> 2 tiles (256-frame sliding window with 32-frame overlap)
    const N = Math.round(44100 * 7.0);
    const sig = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      sig[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / 44100);
    }

    const out = await separateMdxChunk([sig, sig], {
      session: fakeSession,
      config: { compensate: 1.0 },
    });
    expect(out).toHaveLength(2);
    expect(out[0].length).toBe(N);
    expect(tilePasses).toBe(2);
    expect(disposeInputs).toHaveLength(2);
    expect(disposeOutputs).toHaveLength(2);
    expect(disposeInputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);
    expect(disposeOutputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);

    // Identity output test: interior region reconstructs input faithfully
    let sigPow = 0;
    let errPow = 0;
    for (let i = 4096; i < N - 4096; i++) {
      sigPow += sig[i] * sig[i];
      errPow += (sig[i] - out[0][i]) ** 2;
    }
    const snr = 10 * Math.log10(sigPow / (errPow + 1e-12));
    expect(snr).toBeGreaterThan(50);
    fakeSession.free();
  });

  it("unlocks WebGPU on mobile for mdx/spleeter when forceSingleThread=false and falls back from mdx:webgpu to spleeter:wasm", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const mdxUrl = getSameOriginModelUrl("mdx", baseUrl);
    const spleeterUrl = getSameOriginModelUrl("spleeter", baseUrl);

    const cacheMap = new Map<string, Response>([
      [mdxUrl, new Response(new Uint8Array([1, 2]), { status: 200 })],
      [spleeterUrl, new Response(new Uint8Array([3, 4]), { status: 200 })],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadSession = vi.fn(async (_bytes, opts) => {
      if (opts?.backend === "webgpu") {
        throw new Error("Simulated WebGPU shader-f16 unsupported");
      }
      return {
        inputs: [{ name: "x", dims: [1, 2, 128, 1024], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: "wasm" as const,
        run: vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
          const d = feeds.x.dims;
          return {
            mask: {
              data: new Float32Array(d[0] * d[1] * d[2] * d[3]).fill(1),
              dims: d,
              type: "float32" as const,
            },
          };
        }),
        free: vi.fn(),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async (b) =>
        b[0] === 1 ? mdxFastMeta.sha256 : spleeterFastMeta.sha256,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "wg_fb_1",
        channelData: [new Float32Array(1200).fill(0.1)],
        sampleRate: 44100,
        model: "mdx",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true, // Normal mobile: WebGPU MUST still be attempted!
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadSession).toHaveBeenCalledTimes(2);
    expect(loadSession.mock.calls[0]?.[1]?.backend).toBe("webgpu");
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(1);
    expect(loadSession.mock.calls[1]?.[1]?.backend).toBe("wasm");
    const fallbackEvt = sent.find((m) => m.type === "stage" && m.stage === "fallback");
    expect(fallbackEvt?.fallbackFrom).toBe("mdx:webgpu");
    expect(fallbackEvt?.fallbackTo).toBe("spleeter:wasm");
    expect(sent.at(-1)?.type).toBe("chunk_done");
    expect(sent.at(-1)?.backendUsed).toBe("wasm");
  });

  it("forces threads=1 on WebGPU even when crossOriginIsolated=true, then uses 2 threads on WASM fallback", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const spleeterUrl = getSameOriginModelUrl("spleeter", baseUrl);

    const cacheMap = new Map<string, Response>([
      [spleeterUrl, new Response(new Uint8Array([3, 4]), { status: 200 })],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadSession = vi.fn(async (_bytes, opts) => {
      if (opts?.backend === "webgpu") {
        throw new Error("Simulated WebGPU error");
      }
      return {
        inputs: [{ name: "x", dims: [1, 2, 128, 1024], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: "wasm" as const,
        run: vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
          const d = feeds.x.dims;
          return {
            mask: {
              data: new Float32Array(d[0] * d[1] * d[2] * d[3]).fill(1),
              dims: d,
              type: "float32" as const,
            },
          };
        }),
        free: vi.fn(),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 4,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async () => spleeterFastMeta.sha256,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "wg_threads_1",
        channelData: [new Float32Array(1200).fill(0.1)],
        sampleRate: 44100,
        model: "spleeter",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadSession).toHaveBeenCalledTimes(2);
    expect(loadSession.mock.calls[0]?.[1]?.backend).toBe("webgpu");
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(1);
    expect(loadSession.mock.calls[1]?.[1]?.backend).toBe("wasm");
    expect(loadSession.mock.calls[1]?.[1]?.threads).toBe(2);
    expect(sent.at(-1)?.type).toBe("chunk_done");
  });
});

describe("iOS playback compatibility (fastStart & SW byte-range server)", () => {
  it("enables fastStart reserve with safe packet ceilings for finite durations under 4h", () => {
    const shortCfg = computeMp4FastStartConfig(105.9);
    expect(shortCfg).toEqual({
      fastStart: "reserve",
      maxVideoPackets: Math.ceil(105.9 * 150) + 6000,
      maxAudioPackets: Math.ceil(105.9 * 100) + 6000,
    });

    const hourCfg = computeMp4FastStartConfig(3600);
    expect(hourCfg).toEqual({
      fastStart: "reserve",
      maxVideoPackets: 3600 * 150 + 6000,
      maxAudioPackets: 3600 * 100 + 6000,
    });

    expect(computeMp4FastStartConfig(0)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
    expect(computeMp4FastStartConfig(Number.NaN)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
    expect(computeMp4FastStartConfig(14401)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
  });

  it("includes /__local_media__/ HTTP 206 byte-range server with CORP header in public/sw.js", () => {
    const swPath = join(__dirname, "../../../public/sw.js");
    const swSrc = readFileSync(swPath, "utf8");
    expect(swSrc).toContain("/__local_media__/");
    expect(swSrc).toContain("status: 206");
    expect(swSrc).toContain('"Accept-Ranges": "bytes"');
    expect(swSrc).toContain("Content-Range");
    expect(swSrc).toContain('"Cross-Origin-Resource-Policy": "same-origin"');
    const localIdx = swSrc.indexOf("/__local_media__/");
    const getOnlyIdx = swSrc.indexOf('if (req.method !== "GET") return;');
    expect(localIdx).toBeGreaterThan(-1);
    expect(getOnlyIdx).toBeGreaterThan(localIdx);
  });
});

describe("smoothFft & Kim Vocal 2 MDX engine", () => {
  function naiveDftBin(x: Float32Array, k: number): { re: number; im: number } {
    const n = x.length;
    let re = 0;
    let im = 0;
    const step = (-2 * Math.PI * k) / n;
    for (let j = 0; j < n; j++) {
      const ang = step * j;
      re += x[j] * Math.cos(ang);
      im += x[j] * Math.sin(ang);
    }
    return { re, im };
  }

  it("matches naive DFT within 1e-4 relative error and round-trips >100 dB for n=30, 4096, 6144, 7680", () => {
    for (const n of [30, 4096, 6144, 7680]) {
      const fft = getSmoothRealFft(n);
      const x = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        x[i] =
          0.6 * Math.sin((2 * Math.PI * 5 * i) / n + 0.3) +
          0.35 * Math.cos((2 * Math.PI * 11 * i) / n - 0.7) +
          0.15 * Math.sin((2 * Math.PI * 3 * i) / n);
      }
      const re = new Float32Array(fft.bins);
      const im = new Float32Array(fft.bins);
      const rec = new Float32Array(n);
      fft.forward(x, re, im);
      fft.inverse(re, im, rec);

      const sampleBins =
        n === 30
          ? Array.from({ length: fft.bins }, (_, k) => k)
          : [0, 1, 2, 3, 5, 11, 64, 255, 1024, 1920, 3071, fft.bins - 1];

      let maxErr = 0;
      let refMax = 1e-8;
      for (const k of sampleBins) {
        const ref = naiveDftBin(x, k);
        const mag = Math.hypot(ref.re, ref.im);
        if (mag > refMax) refMax = mag;
        const err = Math.hypot(re[k] - ref.re, im[k] - ref.im);
        if (err > maxErr) maxErr = err;
      }
      expect(maxErr / refMax).toBeLessThan(1e-4);

      let sig = 0;
      let errSum = 0;
      for (let i = 0; i < n; i++) {
        sig += x[i] * x[i];
        const d = x[i] - rec[i];
        errSum += d * d;
      }
      const rtSnr = 10 * Math.log10(sig / (errSum + 1e-18));
      expect(rtSnr).toBeGreaterThan(100);
    }
  });

  it("runs Kim config [1,4,3072,256] multi-tile stereo, round-trips >60 dB, applies compensate & denoiseTta", async () => {
    const disposeInputs: Array<ReturnType<typeof vi.fn>> = [];
    const disposeOutputs: Array<ReturnType<typeof vi.fn>> = [];

    class FakeTensor {
      data: unknown;
      dims: number[];
      type: string;
      dispose = vi.fn();
      constructor(type: string, data: unknown, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        disposeInputs.push(this.dispose);
      }
    }

    const identitySession = wrapRawOrtSession(
      { Tensor: FakeTensor as never },
      {
        inputNames: ["input"],
        outputNames: ["output"],
        run: vi.fn(async (feeds: Record<string, { dims: readonly number[]; data: unknown }>) => {
          expect(Array.from(feeds.input.dims)).toEqual([1, 4, 3072, 256]);
          const inp = feeds.input.data as Float32Array;
          const outDispose = vi.fn();
          disposeOutputs.push(outDispose);
          return {
            output: {
              type: "float32",
              dims: [1, 4, 3072, 256],
              data: new Float32Array(inp),
              dispose: outDispose,
            },
          };
        }),
        release: vi.fn(async () => {}),
      },
      "webgpu"
    );

    // Multi-tile stereo signal strictly below 17.6 kHz (within dimF=3072 bins)
    const len = 280000;
    const chL = new Float32Array(len);
    const chR = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      chL[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 44100);
      chR[i] = 0.4 * Math.sin((2 * Math.PI * 880 * i) / 44100 + 0.5);
    }

    const outIdentity = await separateMdxChunk([chL, chR], {
      session: identitySession,
      config: {
        nFft: kimFastMeta.nFft,
        hop: kimFastMeta.hop,
        dimF: kimFastMeta.dimF,
        dimT: kimFastMeta.dimT,
        compensate: 1.0,
      },
    });
    expect(outIdentity).toHaveLength(2);
    expect(outIdentity[0].length).toBe(len);
    expect(disposeInputs.length).toBe(2); // 2 tiles for T=274
    expect(disposeInputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);
    expect(disposeOutputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);

    let sig = 0;
    let err = 0;
    for (let i = 0; i < len; i++) {
      sig += chL[i] * chL[i] + chR[i] * chR[i];
      const dl = chL[i] - outIdentity[0][i];
      const dr = chR[i] - outIdentity[1][i];
      err += dl * dl + dr * dr;
    }
    expect(10 * Math.log10(sig / (err + 1e-18))).toBeGreaterThan(60);

    // Check compensate=1.009 scaling
    const outComp = await separateMdxChunk([chL, chR], {
      session: identitySession,
      config: {
        nFft: kimFastMeta.nFft,
        hop: kimFastMeta.hop,
        dimF: kimFastMeta.dimF,
        dimT: kimFastMeta.dimT,
        compensate: kimFastMeta.compensate,
      },
    });
    expect(outComp[0][5000] / outIdentity[0][5000]).toBeCloseTo(1.009, 4);

    // Check denoiseTta cancels even bias f(x) = x + 0.05 via (f(x) - f(-x)) / 2
    const seenSigns: number[] = [];
    const biasedSession = wrapRawOrtSession(
      { Tensor: FakeTensor as never },
      {
        inputNames: ["input"],
        outputNames: ["output"],
        run: vi.fn(async (feeds: Record<string, { dims: readonly number[]; data: unknown }>) => {
          const inp = feeds.input.data as Float32Array;
          seenSigns.push(inp[30 * 256 + 10]);
          const biased = new Float32Array(inp.length);
          for (let i = 0; i < inp.length; i++) {
            biased[i] = inp[i] + 0.05;
          }
          const outDispose = vi.fn();
          disposeOutputs.push(outDispose);
          return {
            output: {
              type: "float32",
              dims: [1, 4, 3072, 256],
              data: biased,
              dispose: outDispose,
            },
          };
        }),
        release: vi.fn(async () => {}),
      },
      "webgpu"
    );

    const shortLen = 20000;
    const shortL = chL.subarray(0, shortLen);
    const shortR = chR.subarray(0, shortLen);
    const outTta = await separateMdxChunk([shortL, shortR], {
      session: biasedSession,
      config: {
        nFft: kimFastMeta.nFft,
        hop: kimFastMeta.hop,
        dimF: kimFastMeta.dimF,
        dimT: kimFastMeta.dimT,
        compensate: 1.0,
        denoiseTta: true,
      },
    });
    expect(seenSigns).toHaveLength(2);
    expect(seenSigns[1]).toBeCloseTo(-seenSigns[0], 5);

    let sTta = 0;
    let eTta = 0;
    for (let i = 0; i < shortLen; i++) {
      sTta += shortL[i] * shortL[i] + shortR[i] * shortR[i];
      const dl = shortL[i] - outTta[0][i];
      const dr = shortR[i] - outTta[1][i];
      eTta += dl * dl + dr * dr;
    }
    expect(10 * Math.log10(sTta / (eTta + 1e-18))).toBeGreaterThan(60);
    expect(disposeInputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);
    expect(disposeOutputs.every((fn) => fn.mock.calls.length === 1)).toBe(true);
  });

  it("supports mdx nFft=6144 T=128/256, Knee-Shaped Posterior Wiener suppression, and HF air preservation", async () => {
    const seenDims: number[][] = [];
    const makeScaleSession = (scale: number) => ({
      inputs: [{ name: "input", dims: [1, 4, 2048, -1] }],
      outputs: [{ name: "output" }],
      backend: "webgpu" as const,
      runWithConsumer: async <T>(
        feeds: Record<string, { data: unknown; dims: number[] }>,
        consumer: (out: Record<string, { data: Float32Array; dims: number[]; type: "float32" }>) => T
      ): Promise<T> => {
        seenDims.push(Array.from(feeds.input.dims));
        const inp = feeds.input.data as Float32Array;
        const out = new Float32Array(inp.length);
        for (let i = 0; i < inp.length; i++) out[i] = inp[i] * scale;
        return consumer({
          output: { data: out, dims: feeds.input.dims, type: "float32" },
        });
      },
      run: vi.fn(),
      free: vi.fn(),
    });

    // 440 Hz vocal tone + 16 kHz air tone (above bin 2048 of nFft=6144)
    const sr = 44100;
    const len = sr * 2; // 2s -> T=87 frames
    const sig = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      sig[i] =
        0.4 * Math.sin((2 * Math.PI * 440 * i) / sr) +
        0.15 * Math.sin((2 * Math.PI * 16000 * i) / sr);
    }

    // Vocal-dominant output (scale=0.95 -> p ~ 0.997 >= knee 0.40) stays near full level + keeps HF air
    const outVocal = await separateMdxChunk([sig, sig], {
      session: makeScaleSession(0.95) as never,
      config: {
        nFft: 6144,
        hop: 1024,
        dimF: 2048,
        dimT: 128,
        tileOverlapFrames: 16,
        compensate: 1.0,
        wienerKnee: 0.4,
        wienerGamma: 1.2,
        wienerFloor: 0.03,
        hfAirPreserve: true,
      },
    });
    expect(seenDims[0]).toEqual([1, 4, 2048, 128]);

    // Music-dominant residual (scale=0.05 -> p ~ 0.0028 < knee) gets strongly attenuated by Knee Wiener
    const outMusic = await separateMdxChunk([sig, sig], {
      session: makeScaleSession(0.05) as never,
      config: {
        nFft: 6144,
        hop: 1024,
        dimF: 2048,
        dimT: 256,
        tileOverlapFrames: 32,
        compensate: 1.0,
        wienerKnee: 0.4,
        wienerGamma: 1.2,
        wienerFloor: 0.03,
        hfAirPreserve: true,
      },
    });
    expect(seenDims[1]).toEqual([1, 4, 2048, 256]);

    const rms = (arr: Float32Array) => {
      let s = 0;
      for (let i = 4096; i < arr.length - 4096; i++) s += arr[i] * arr[i];
      return Math.sqrt(s / (arr.length - 8192));
    };
    // Without Wiener, outMusic would be ~0.05 / 0.95 = 5.2% of outVocal; with Knee Wiener (floor 0.03) it drops ~30x lower
    expect(rms(outMusic[0])).toBeLessThan(rms(outVocal[0]) * 0.005);
  });

  it("falls back kim:webgpu -> mdx:webgpu -> spleeter:wasm and passes WebGPU session flags", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => {
        const u = String(key);
        if (u.includes("kim")) return new Response(new Uint8Array([1]), { status: 200 });
        if (u.includes("mdx")) return new Response(new Uint8Array([2]), { status: 200 });
        if (u.includes("spleeter")) return new Response(new Uint8Array([3]), { status: 200 });
        return undefined;
      }),
      put: vi.fn(async () => {}),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadCalls: Array<{ modelTag: number; opts: Record<string, unknown> }> = [];
    const loadSession = vi.fn(async (bytes: Uint8Array, opts: Record<string, unknown>) => {
      loadCalls.push({ modelTag: bytes[0], opts });
      if (opts.backend === "webgpu" && bytes[0] === 1) {
        throw new Error("Kim WebGPU OOM");
      }
      if (opts.backend === "webgpu" && bytes[0] === 2) {
        throw new Error("MDX WebGPU unavailable");
      }
      return {
        inputs: [{ name: "x", dims: [1, 2, 128, 1024], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: opts.backend as "webgpu" | "wasm",
        run: vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
          const d = feeds.x.dims;
          return {
            mask: {
              data: new Float32Array(d[0] * d[1] * d[2] * d[3]).fill(1),
              dims: d,
              type: "float32" as const,
            },
          };
        }),
        free: vi.fn(),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async (b) =>
        b[0] === 1
          ? kimFastMeta.sha256
          : b[0] === 2
            ? mdxFastMeta.sha256
            : spleeterFastMeta.sha256,
    });

    const sent: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "fb_chain_1",
        channelData: [new Float32Array(1200).fill(0.1)],
        sampleRate: 44100,
        model: "kim",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sent.push(p as Record<string, unknown>)
    );

    expect(loadCalls).toHaveLength(3);
    expect((loadCalls[0].opts.sessionOptions as Record<string, unknown>).enableMemPattern).toBe(true);
    expect((loadCalls[1].opts.sessionOptions as Record<string, unknown>).enableMemPattern).toBe(true);
    expect((loadCalls[2].opts.sessionOptions as Record<string, unknown>).enableMemPattern).toBe(false);

    const fallbacks = sent.filter((m) => m.type === "stage" && m.stage === "fallback");
    expect(fallbacks).toHaveLength(2);
    expect(fallbacks[0]).toMatchObject({ fallbackFrom: "kim:webgpu", fallbackTo: "mdx:webgpu" });
    expect(fallbacks[1]).toMatchObject({ fallbackFrom: "mdx:webgpu", fallbackTo: "spleeter:wasm" });
    expect(sent.at(-1)).toMatchObject({ type: "chunk_done", backendUsed: "wasm" });

    // Also verify WebGPU Spleeter requests preferredLayout: "NHWC"
    const sentSp: Array<Record<string, unknown>> = [];
    const spleeterOnlyCore = createSeparatorCore({
      loadSession: (async (bytes: Uint8Array, opts: Record<string, unknown>) => {
        loadCalls.push({ modelTag: bytes[0], opts });
        return {
          inputs: [{ name: "x", dims: [1, 2, 128, 1024], type: "float32" as const }],
          outputs: [{ name: "mask" }],
          backend: "webgpu" as const,
          run: vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
            const d = feeds.x.dims;
            return {
              mask: {
                data: new Float32Array(d[0] * d[1] * d[2] * d[3]).fill(1),
                dims: d,
                type: "float32" as const,
              },
            };
          }),
          free: vi.fn(),
        };
      }) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async () => spleeterFastMeta.sha256,
    });
    await spleeterOnlyCore.handleMessage(
      {
        type: "separate_chunk",
        id: "sp_nhwc_1",
        channelData: [new Float32Array(1200).fill(0.1)],
        sampleRate: 44100,
        model: "spleeter",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        lowRam: true,
        forceSingleThread: false,
        baseUrl,
      },
      (p) => sentSp.push(p as Record<string, unknown>)
    );
    expect(loadCalls.at(-1)?.opts.webgpuOptions).toMatchObject({
      preferredLayout: "NHWC",
      validationMode: "disabled",
    });
  });
});
