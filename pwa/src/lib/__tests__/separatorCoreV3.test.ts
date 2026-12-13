import { models } from "@audio/neural-separate";
import { describe, expect, it, vi } from "vitest";
import { getModelEntry } from "../modelsManifest.ts";
import { createSeparatorCore, getSameOriginModelUrl } from "../../workers/separatorCore.ts";

describe("separatorCore v3 dispatch & voicePolish", () => {
  it("dispatches vocft, dual_prior, and scnet engines via separatorCore", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const modelIds = ["vocft", "insthq5", "scnet"] as const;
    const shaByTag = new Map<number, string>();
    const cacheMap = new Map<string, Response>();
    modelIds.forEach((model, idx) => {
      const tag = idx + 1;
      shaByTag.set(tag, getModelEntry(model).sha256 ?? "");
      const buf = new Uint8Array([tag, 8, 7, 6]);
      cacheMap.set(getSameOriginModelUrl(model, baseUrl), new Response(buf.buffer as ArrayBuffer, { status: 200 }));
    });
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async (key: RequestInfo | URL, res: Response) => {
        cacheMap.set(String(key), res);
      }),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const loadSession = vi.fn(async (bytes: Uint8Array) => {
      const isScnet = bytes[0] === 3;
      const run = vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
        const inp = Object.values(feeds)[0];
        if (isScnet) {
          const [b, , t, f, c] = inp.dims;
          return { y: { data: new Float32Array(b * 4 * t * f * c), dims: [b, 4, t, f, c], type: "float32" } };
        }
        const [b, ch, f, t] = inp.dims;
        return { output: { data: new Float32Array(b * ch * f * t), dims: [b, ch, f, t], type: "float32" } };
      });
      return {
        inputs: [
          isScnet
            ? { name: "x", dims: [1, 2, 476, 2049, 2], type: "float32" as const }
            : { name: "input", dims: [1, 4, 2048, 256], type: "float32" as const },
        ],
        outputs: [{ name: isScnet ? "y" : "output" }],
        backend: "wasm" as const,
        run,
        runWithConsumer: async (feeds: Record<string, { dims: number[] }>, fn: (out: unknown) => unknown) =>
          fn(await run(feeds)),
        free: vi.fn(),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: vi.fn() as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 8,
      resolveWebGpuWasm: async () => ({ mjs: "blob:mjs", wasm: "blob:wasm", revoke: () => {} }),
      computeSha256: async (bytes) => shaByTag.get(bytes[0]) || "",
    });

    for (const model of ["vocft", "dual_prior", "scnet"] as const) {
      const sent: Array<Record<string, unknown>> = [];
      await core.handleMessage(
        {
          type: "separate_chunk",
          id: `v3_${model}`,
          channelData: [new Float32Array(2048).fill(0.05), new Float32Array(2048).fill(0.05)],
          sampleRate: 44100,
          model,
          preset: "speech_only",
          sfxGain: 0,
          loudnorm: false,
          postCleanup: false,
          vadGate: false,
          smartBypass: false,
          baseUrl,
        },
        (p) => sent.push(p as Record<string, unknown>)
      );
      const done = sent.find((m) => m.type === "chunk_done");
      expect(sent.find((m) => m.type === "error") ?? done).toEqual(done);
      expect(done).toBeTruthy();
      expect((done?.channelData as Float32Array[] | undefined)?.length).toBe(2);
    }
    expect(loadSession).toHaveBeenCalledTimes(3);
  });

  it("runs GTCRN voicePolish before Silero VAD in speech_only only when enabled", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const modelUrl = getSameOriginModelUrl("tiger", baseUrl);
    const tigerSha = models.tiger.sha256;
    const tigerBytes = new Uint8Array([1, 2, 3, 4]);
    const cacheMap = new Map<string, Response>([
      [modelUrl, new Response(tigerBytes.buffer as ArrayBuffer, { status: 200 })],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))?.clone()),
      put: vi.fn(async (key: RequestInfo | URL, res: Response) => {
        cacheMap.set(String(key), res);
      }),
      delete: vi.fn(async () => true),
    } as unknown as Cache;

    const callOrder: string[] = [];
    const loadGtcrnSession = vi.fn(async () => {
      const run = vi.fn(async (feeds: Record<string, { dims: number[] }>) => {
        callOrder.push("gtcrn");
        const [, F, T, C] = feeds.mix.dims;
        return {
          enh: { data: new Float32Array(F * T * C), dims: [1, F, T, C], type: "float32" },
          conv_cache_out: { data: new Float32Array(2 * 16 * 16 * 33), dims: [2, 1, 16, 16, 33], type: "float32" },
          tra_cache_out: { data: new Float32Array(2 * 3 * 1 * 16), dims: [2, 3, 1, 16], type: "float32" },
          inter_cache_out: { data: new Float32Array(2 * 33 * 16), dims: [2, 1, 33, 16], type: "float32" },
        };
      });
      return {
        inputs: [{ name: "mix" }, { name: "conv_cache" }, { name: "tra_cache" }, { name: "inter_cache" }],
        outputs: [{ name: "enh" }, { name: "conv_cache_out" }, { name: "tra_cache_out" }, { name: "inter_cache_out" }],
        backend: "wasm" as const,
        run,
        runWithConsumer: async (feeds: Record<string, { dims: number[] }>, fn: (out: unknown) => unknown) =>
          fn(await run(feeds)),
        free: vi.fn(),
      };
    });
    const loadVadSession = vi.fn(async () => {
      const run = vi.fn(async (_feeds?: Record<string, unknown>) => {
        callOrder.push("vad");
        return {
          output: { data: new Float32Array([0.9]), dims: [1, 1], type: "float32" },
          stateN: { data: new Float32Array(2 * 128), dims: [2, 1, 128], type: "float32" },
        };
      });
      return {
        inputs: [{ name: "input" }, { name: "state" }, { name: "sr" }],
        outputs: [{ name: "output" }, { name: "stateN" }],
        backend: "wasm" as const,
        run,
        runWithConsumer: async (feeds: Record<string, { dims: number[] }>, fn: (out: unknown) => unknown) =>
          fn(await run(feeds)),
        free: vi.fn(),
      };
    });

    const core = createSeparatorCore({
      loadSession: (async () => ({
        inputs: [{ name: "x" }],
        outputs: [{ name: "y" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: vi.fn(),
      })) as never,
      separateFn: (async (audio: Float32Array[]) => ({
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      })) as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      openCache: async () => fakeCache,
      loadGtcrnSession: loadGtcrnSession as never,
      loadVadSession: loadVadSession as never,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => false,
      computeSha256: async () => tigerSha ?? "",
    });

    const sent2: unknown[] = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "vp_on",
        channelData: [new Float32Array(2048).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        postCleanup: true,
        vadGate: true,
        voicePolish: true,
        smartBypass: false,
        baseUrl,
      },
      (p) => sent2.push(p)
    );
    expect(sent2.find((m) => (m as { type?: string }).type === "error")).toBeUndefined();
    expect(callOrder[0]).toBe("gtcrn");
    expect(callOrder).toContain("vad");

    callOrder.length = 0;
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "vp_off",
        channelData: [new Float32Array(2048).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        postCleanup: true,
        vadGate: true,
        voicePolish: false,
        smartBypass: false,
        baseUrl,
      },
      () => {}
    );
    expect(callOrder).not.toContain("gtcrn");
    expect(callOrder).toContain("vad");
  });
});
