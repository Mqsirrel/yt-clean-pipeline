import separate from "@audio/neural-separate";
import { describe, expect, it, vi } from "vitest";
import { mixAndNormalizeStems } from "../audioMath.ts";
import { separateMrxChunkFused } from "../../workers/mrxFastEngine.ts";
import { wrapRawOrtSession } from "../../workers/ortSession.ts";
import { createSeparatorCore, getSameOriginModelUrl } from "../../workers/separatorCore.ts";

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

describe("separatorCore mrx-dq fallback & WASM thread fallback", () => {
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
});
