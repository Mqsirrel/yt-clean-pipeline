import { afterEach, describe, expect, it, vi } from "vitest";
import { encodeWavBlob, mixAndNormalizeStems, sanitizeStem } from "../audioMath.ts";
import { normalizeSpaceUrl, separateOnHFSpace } from "../hfSpace.ts";
import {
  SFX_GAIN_MAP,
  formatEngineDisplay,
  formatPresetDisplay,
  formatRelativeTime,
  humanizeErrorMessage,
  humanizeStageDetail,
  pickRecommendedOfflineModel,
  resolveProcessingPlan,
} from "../smartRouter.ts";
import {
  downloadResponseToBlob,
  getSameOriginModelUrl,
  putCleanResponseInCache,
} from "../offlineCache.ts";

describe("audioMath", () => {
  it("mixes speech + sfx with gain and applies peak limiting", () => {
    const speech = [new Float32Array([0.8, -0.8, 0.4, -0.4])];
    const effects = [new Float32Array([0.6, -0.6, 0.2, -0.2])];
    const out = mixAndNormalizeStems(speech, effects, {
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: false,
    });
    expect(out).toHaveLength(1);
    for (const v of out[0]) {
      expect(Math.abs(v)).toBeLessThanOrEqual(0.98);
    }
  });

  it("drops sfx in speech_only mode and applies bounded loudnorm", () => {
    const speech = [new Float32Array(4000).fill(0.01)];
    const effects = [new Float32Array(4000).fill(0.5)];
    const out = mixAndNormalizeStems(speech, effects, {
      preset: "speech_only",
      sfxGain: 1.0,
      loudnorm: true,
    });
    // 0.01 = -40 dBFS, clamped to +12 dB -> ~0.0398
    expect(out[0][0]).toBeGreaterThan(0.035);
    expect(out[0][0]).toBeLessThan(0.045);
  });

  it("encodes valid RIFF WAV header and sanitizes filename stems", () => {
    const blob = encodeWavBlob([new Float32Array([0, 0.5, -0.5, 0])], 44100);
    expect(blob.type).toBe("audio/wav");
    expect(blob.size).toBe(44 + 4 * 2);
    expect(sanitizeStem('My: "Cool"/Video?.mov')).toBe("My_ _Cool_Video_");
  });
});

describe("hfSpace client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("normalizes Space shorthands and URLs", () => {
    expect(normalizeSpaceUrl("Mqsirrel/yt_clean")).toBe("https://mqsirrel-yt-clean.hf.space");
    expect(normalizeSpaceUrl("https://huggingface.co/spaces/Alice/Demo-Space/")).toBe(
      "https://alice-demo-space.hf.space"
    );
    expect(normalizeSpaceUrl("https://alice-demo.hf.space/")).toBe(
      "https://alice-demo.hf.space"
    );
  });

  it("runs upload -> call -> SSE stream -> download flow", async () => {
    const encoder = new TextEncoder();
    const ssePayload = [
      'event: generating\ndata: ["running"]\n\n',
      `event: complete\ndata: ${JSON.stringify([
        { url: "/gradio_api/file=/tmp/out/clean.m4a" },
        JSON.stringify({
          model_used: "model_bandit_plus_dnr_sdr_11.47.chpt",
          gpu_name: "NVIDIA H200",
          elapsed_sec: 3.4,
        }),
      ])}\n\n`,
    ].join("");

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(["/tmp/gradio/audio.m4a"]), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ event_id: "evt_123" }), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(encoder.encode(ssePayload));
              controller.close();
            },
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 }));

    vi.stubGlobal("fetch", fetchMock);

    const res = await separateOnHFSpace({
      spaceUrl: "alice/yt-clean",
      audioBlob: new Blob([new Uint8Array([9, 8, 7])], { type: "audio/mp4" }),
      filename: "clip.m4a",
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: true,
    });

    expect(res.gpuName).toBe("NVIDIA H200");
    expect(res.modelUsed).toBe("model_bandit_plus_dnr_sdr_11.47.chpt");
    expect(res.elapsedSec).toBe(3.4);
    expect(res.cleanBlob.size).toBe(4);
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("throws descriptive error when Gradio emits error event", async () => {
    const encoder = new TextEncoder();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify(["/tmp/in.m4a"]), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ event_id: "evt_err" }), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(encoder.encode('event: error\ndata: "ZeroGPU quota exceeded"\n\n'));
              controller.close();
            },
          }),
          { status: 200 }
        )
      );

    vi.stubGlobal("fetch", fetchMock);

    await expect(
      separateOnHFSpace({
        spaceUrl: "https://alice-yt.hf.space",
        audioBlob: new Blob([new Uint8Array([1])]),
        filename: "clip.m4a",
        preset: "speech_sfx",
        sfxGain: 1.0,
        loudnorm: true,
      })
    ).rejects.toThrow("ZeroGPU quota exceeded");
  });
});

describe("smartRouter", () => {
  it("forces on-device even if mode is cloud when no HF token/space is saved", () => {
    const planFast = resolveProcessingPlan({
      mode: "cloud",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { mrx: false, tiger: true, webgpu: true },
    });
    expect(planFast.target).toBe("device");
    expect(planFast.offlineModel).toBe("mrx");
    expect(planFast.blockedOffline).toBe(false);

    const planBest = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
    });
    expect(planBest.target).toBe("device");
    expect(planBest.offlineModel).toBe("tiger");
    expect(planBest.needsFirstTimeDownload).toBe(true);
  });

  it("prefers cached model while offline and flags when nothing is cached", () => {
    expect(
      pickRecommendedOfflineModel({ mrx: true, tiger: false, webgpu: true }, "high", false)
    ).toBe("mrx");

    const blocked = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_only",
      durationSec: 30,
      isOnline: false,
      hasCloudSpace: true,
      cacheStatus: { mrx: false, tiger: false, webgpu: false },
    });
    expect(blocked.target).toBe("device");
    expect(blocked.blockedOffline).toBe(true);
  });

  it("routes long clips or high quality to Cloud Boost when online and connected", () => {
    const shortBalanced = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 60,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
    });
    expect(shortBalanced.target).toBe("device");

    const longClip = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 240,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
    });
    expect(longClip.target).toBe("cloud");
    expect(longClip.hfPreset).toBe("speech_sfx_turbo");

    const highQuality = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 30,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: true, webgpu: true },
    });
    expect(highQuality.target).toBe("cloud");
    expect(highQuality.hfPreset).toBe("speech_sfx");

    const voiceOnly = resolveProcessingPlan({
      mode: "cloud",
      quality: "high",
      preset: "speech_only",
      durationSec: 30,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
    });
    expect(voiceOnly.hfPreset).toBe("speech_only");
  });

  it("maps SFX levels, progress steps, and legacy badges cleanly", () => {
    expect(SFX_GAIN_MAP).toEqual({ subtle: 0.6, natural: 1.0, louder: 1.25 });
    expect(humanizeStageDetail("Inspecting iPhone media file...", 5).step).toBe(1);
    expect(humanizeStageDetail("Separating chunk 2/5 (MRX · WASM)", 50).step).toBe(2);
    expect(humanizeStageDetail("Swapping MP4 audio track...", 92).step).toBe(3);
    expect(formatEngineDisplay("Offline MRX-DnR (INT8) (WASM)")).toBe("On device");
    expect(formatEngineDisplay("HF ZeroGPU · NVIDIA H200")).toBe("Cloud");
    expect(formatPresetDisplay("Speech + SFX")).toBe("Voice + SFX");
    expect(formatPresetDisplay("Speech Only")).toBe("Voice only");
  });

  it("localizes plans, progress stages, library badges, timestamps, and errors to Arabic without word films", () => {
    const arPlan = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 200,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
      lang: "ar",
    });
    expect(arPlan.humanEngineLabel).toBe("سحابي");
    expect(arPlan.summaryNote).toBe("التسريع السحابي");

    expect(humanizeStageDetail("Inspecting...", 5, "ar").label).toContain("قراءة");
    expect(humanizeStageDetail("Separating...", 50, "ar").label).toContain("إزالة");
    expect(humanizeStageDetail("Swapping...", 92, "ar").label).toContain("حفظ");

    expect(formatEngineDisplay("Offline MRX-DnR", "ar")).toBe("على الجهاز");
    expect(formatEngineDisplay("Cloud boost", "ar")).toBe("سحابي");
    expect(formatPresetDisplay("Speech + SFX", "ar")).toBe("صوت + مؤثرات");
    expect(formatPresetDisplay("Speech Only", "ar")).toBe("صوت فقط");
    expect(formatRelativeTime("2026-11-27T00:00:00Z", Date.parse("2026-11-27T00:00:10Z"), "ar")).toBe("الآن");
    expect(humanizeErrorMessage(new Error("This file has no audio track."), "ar")).toContain("لا يوجد صوت");
  });
});

describe("offlineCache WebKit-safe helpers", () => {
  it("streams response body to typed Blob and falls back to res.blob()", async () => {
    const streamRes = new Response(
      new ReadableStream({
        start(c) {
          c.enqueue(new Uint8Array([1, 2]));
          c.enqueue(new Uint8Array([3, 4, 5]));
          c.close();
        },
      }),
      { headers: { "Content-Length": "5" } }
    );
    const seen: number[] = [];
    const blobA = await downloadResponseToBlob(streamRes, "application/octet-stream", (loaded) =>
      seen.push(loaded)
    );
    expect(blobA.size).toBe(5);
    expect(seen).toEqual([2, 5]);

    const fallbackRes = new Response(new Uint8Array([9, 8, 7]));
    Object.defineProperty(fallbackRes, "body", { value: null });
    const blobB = await downloadResponseToBlob(fallbackRes, "application/wasm");
    expect(blobB.size).toBe(3);
    expect(blobB.type).toBe("application/wasm");
  });

  it("writes a fresh non-redirected Response into Cache API", async () => {
    const put = vi.fn().mockResolvedValue(undefined);
    const fakeStore = { put } as unknown as Cache;
    const blob = new Blob([new Uint8Array([10, 20, 30, 40])], {
      type: "application/octet-stream",
    });

    await putCleanResponseInCache(
      fakeStore,
      "https://huggingface.co/audiojs/mrx/resolve/x/mrx.int8.onnx",
      blob,
      "application/octet-stream"
    );

    expect(put).toHaveBeenCalledTimes(1);
    const [, cachedResp] = put.mock.calls[0] as [string, Response];
    expect(cachedResp.status).toBe(200);
    expect(cachedResp.redirected).toBe(false);
    expect(cachedResp.headers.get("Content-Type")).toBe("application/octet-stream");
    expect(cachedResp.headers.get("Content-Length")).toBe("4");
  });

  it("builds same-origin model paths matching @audio/neural-separate weights layout", () => {
    expect(getSameOriginModelUrl("mrx", "https://yt-clean.mqrin.workers.dev/")).toBe(
      "https://yt-clean.mqrin.workers.dev/models/mrx/mrx.int8.onnx"
    );
    expect(getSameOriginModelUrl("tiger", "https://yt-clean.mqrin.workers.dev")).toBe(
      "https://yt-clean.mqrin.workers.dev/models/tiger/tiger.int8.onnx"
    );
  });
});
