import { describe, expect, it, vi } from "vitest";
import { MODELS_MANIFEST } from "../modelsManifest.ts";
import {
  createSeparatorCore,
  getSameOriginFastMrxUrl,
  getSameOriginModelUrl,
  resolveSafeWasmThreads,
} from "../../workers/separatorCore.ts";

const mrxDqMeta = MODELS_MANIFEST.models.mrx.fastVariant!;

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

describe("separatorCore session flags, mrx-dq & tiger WebGPU gating", () => {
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

    // Passing vadGate: false skips Silero VAD fetch/session load even with speech_only + postCleanup
    const fetchSpy = vi.fn(async () => new Response("Not Found", { status: 404 }));
    const noVadCore = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: fetchSpy as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => false,
      getHardwareConcurrency: () => 4,
    });
    await noVadCore.handleMessage(
      {
        type: "separate_chunk",
        id: "t_novad",
        channelData: [new Float32Array(500).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        postCleanup: true,
        vadGate: false,
        baseUrl,
      },
      () => {}
    );
    expect(fetchSpy).not.toHaveBeenCalled();
  });

});
