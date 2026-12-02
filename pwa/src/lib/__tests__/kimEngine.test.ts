import { describe, expect, it, vi } from "vitest";
import { getSmoothRealFft } from "../../workers/smoothFft.ts";
import { separateMdxChunk } from "../../workers/mdxFastEngine.ts";
import { wrapRawOrtSession } from "../../workers/ortSession.ts";
import { MODELS_MANIFEST } from "../modelsManifest.ts";
import { createSeparatorCore } from "../../workers/separatorCore.ts";

const { kim: { mdx: _km, sha256: _ks }, mdx: { sha256: _ms }, spleeter: { sha256: _ss } } = MODELS_MANIFEST.models;
const [kimFastMeta, kimFastSha, mdxFastSha, spleeterFastSha] = [_km!, _ks!, _ms!, _ss!];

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
          ? kimFastSha
          : b[0] === 2
            ? mdxFastSha
            : spleeterFastSha,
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
      computeSha256: async () => spleeterFastSha,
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
