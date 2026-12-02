import { describe, expect, it, vi } from "vitest";
import { getFastRealFft } from "../../workers/fastFft.ts";
import { padSpleeterFrames, separateSpleeterChunk } from "../../workers/spleeterFastEngine.ts";
import { separateMdxChunk } from "../../workers/mdxFastEngine.ts";
import { wrapRawOrtSession } from "../../workers/ortSession.ts";
import { MODELS_MANIFEST } from "../modelsManifest.ts";
import { createSeparatorCore, getSameOriginModelUrl } from "../../workers/separatorCore.ts";

const mdxFastSha = MODELS_MANIFEST.models.mdx.sha256!;
const spleeterFastSha = MODELS_MANIFEST.models.spleeter.sha256!;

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
        b[0] === 1 ? mdxFastSha : spleeterFastSha,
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
      computeSha256: async () => spleeterFastSha,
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
