import { afterEach, describe, expect, it, vi } from "vitest";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALL_FORMATS, BlobSource, Input } from "mediabunny";
import {
  applySoftBleedGateInPlace,
  applyStreamingGainInPlace,
  applySubBassHighPassInPlace,
  crossfadeWindowInto,
  encodeWavBlob,
  mixAndNormalizeStems,
  resampleLinear,
  sanitizeStem,
  spliceCrossfadeChunk,
} from "../audioMath.ts";
import { MAX_CLOUD_AUDIO_UPLOAD_BYTES, remuxWithCleanM4a } from "../media.ts";
import {
  normalizeControllerUrl,
  resetColabWakeCacheForTests,
  resumeColabJob,
  submitAndAwaitColabJob,
  wakeColab,
} from "../colabClient.ts";
import {
  clearDiagLogs,
  collectAsyncEnvironmentExtras,
  createDiagRunId,
  formatAgentDiagnosticReportAsync,
  formatDiagnosticReport,
  formatDiagnosticReportAsync,
  getDiagEntries,
  getDiagRuns,
  logDiag,
  resetCachedDiagEnvForTests,
  saveDiagnosticReportTxt,
} from "../diagnostics.ts";
import {
  isQuotaError,
  isTerminalCloudError,
  normalizeSpaceUrl,
  resumeHFSpaceJob,
  separateOnHFSpace,
} from "../hfSpace.ts";
import {
  computeQuotaCapacity,
  estimateCloudQuotaSec,
  fetchPoolQuota,
  parseHfTokens,
  parseSpaceUrls,
  recordLocalQuotaUsage,
} from "../hfQuota.ts";
import {
  clearPendingCloudJob,
  loadPendingCloudJob,
  savePendingCloudJob,
} from "../pendingCloudJob.ts";
import {
  clearLocalCheckpoint,
  loadLocalCheckpoint,
  saveLocalCheckpoint,
} from "../localCheckpoint.ts";
import {
  LS_INFLIGHT_SEP,
  LS_SAFE_LOW_RAM,
  LS_SAFE_LOW_RAM_VER,
  SFX_GAIN_MAP,
  formatEngineDisplay,
  formatPresetDisplay,
  formatRelativeTime,
  humanizeErrorMessage,
  humanizeStageDetail,
  pickRecommendedOfflineModel,
  resolveProcessingPlan,
  resolveSafeLowRamBootState,
} from "../smartRouter.ts";
import {
  b64uEncode,
  encryptWebPushPayload,
  isAllowedPushEndpoint,
  sealPushSubscription,
  signVapidJwt,
  unsealPushSubscription,
} from "../webPushCrypto.ts";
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

  it("supports inPlace mixing, 75 Hz sub-bass high-pass, and soft bleed gate", () => {
    const speech = [new Float32Array([0.5, -0.5, 0.25])];
    const effects = [new Float32Array([0.1, -0.1, 0.05])];
    const out = mixAndNormalizeStems(speech, effects, {
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: false,
      inPlace: true,
    });
    expect(out[0]).toBe(speech[0]);
    expect(out[0][0]).toBeCloseTo(0.6, 5);

    const sr = 44100;
    const subBass = new Float32Array(sr);
    const voiceBand = new Float32Array(sr);
    for (let i = 0; i < sr; i++) {
      subBass[i] = 0.5 * Math.sin((2 * Math.PI * 30 * i) / sr);
      voiceBand[i] = 0.5 * Math.sin((2 * Math.PI * 400 * i) / sr);
    }
    applySubBassHighPassInPlace(subBass, sr, 75);
    applySubBassHighPassInPlace(voiceBand, sr, 75);
    const tailRms = (arr: Float32Array) => {
      let s = 0;
      for (let i = arr.length >> 1; i < arr.length; i++) s += arr[i] * arr[i];
      return Math.sqrt(s / (arr.length >> 1));
    };
    expect(tailRms(subBass)).toBeLessThan(0.07);
    expect(tailRms(voiceBand)).toBeGreaterThan(0.32);

    const quietTail = new Float32Array(sr).fill(0.002); // ~ -54 dBFS bleed
    applySoftBleedGateInPlace(quietTail, sr);
    expect(Math.abs(quietTail[quietTail.length - 1])).toBeCloseTo(0.0005, 4);
  });

  it("resamples 48 kHz to 44.1 kHz and crossfades overlapping windows with unity gain", () => {
    const src48k = new Float32Array(4800).fill(0.42);
    const dst44k = resampleLinear(src48k, 48000, 44100);
    expect(dst44k.length).toBe(4410);
    expect(dst44k[1000]).toBeCloseTo(0.42, 5);

    const dest = [new Float32Array(1000)];
    const winA = [new Float32Array(600).fill(1.0)];
    const winB = [new Float32Array(600).fill(1.0)];
    crossfadeWindowInto(dest, winA, 0, 0, 200);
    crossfadeWindowInto(dest, winB, 400, 200, 0);
    for (let i = 0; i < 1000; i++) {
      expect(dest[0][i]).toBeCloseTo(1.0, 5);
    }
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
      cacheStatus: { mrx: false, tiger: false, webgpu: false },
    });
    expect(planBest.target).toBe("device");
    expect(planBest.offlineModel).toBe("mrx");
    expect(planBest.needsFirstTimeDownload).toBe(true);

    // speech_only routes to MDX-9703 (balanced) or Kim Vocal 2 (high) when WebGPU + !safeLowRam,
    // or Spleeter when no-WebGPU / safeLowRam / offline-without-mdx
    const planSpeechOnlyBalanced = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { spleeter: true, mdx: true, kim: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlyBalanced.offlineModel).toBe("mdx");
    expect(planSpeechOnlyBalanced.cascadeSpleeter).toBe(false);

    const planSpeechOnlyGpu = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      isMobile: true,
      cacheStatus: { spleeter: true, mdx: true, kim: false, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlyGpu.offlineModel).toBe("kim");
    expect(planSpeechOnlyGpu.cascadeSpleeter).toBe(false);

    const planSpeechOnlyOfflineSpleeterOnly = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: false,
      hasCloudSpace: false,
      cacheStatus: { spleeter: true, mdx: false, kim: false, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlyOfflineSpleeterOnly.offlineModel).toBe("spleeter");
    expect(planSpeechOnlyOfflineSpleeterOnly.cascadeSpleeter).toBe(false);

    const planSpeechOnlyNoGpu = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { spleeter: true, mdx: true, kim: true, mrx: false, tiger: false, webgpu: false },
    });
    expect(planSpeechOnlyNoGpu.offlineModel).toBe("spleeter");
    expect(planSpeechOnlyNoGpu.cascadeSpleeter).toBe(false);

    const planSpeechOnlySafeRam = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      safeLowRam: true,
      cacheStatus: { spleeter: true, mdx: true, kim: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlySafeRam.offlineModel).toBe("spleeter");
    expect(planSpeechOnlySafeRam.cascadeSpleeter).toBe(false);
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

describe("streaming audioMath & dual-track / HF upgrades", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("splices streaming crossfade chunks with exact unity gain and final flush", () => {
    const chunkA = [new Float32Array(500).fill(1.0)];
    const chunkB = [new Float32Array(500).fill(1.0)];
    const r1 = spliceCrossfadeChunk(null, chunkA, 100, false);
    expect(r1.emit[0].length).toBe(400);
    expect(r1.nextTail?.[0].length).toBe(100);

    const r2 = spliceCrossfadeChunk(r1.nextTail, chunkB, 100, true);
    expect(r2.nextTail).toBeNull();
    expect(r2.emit[0].length).toBe(500);

    for (let i = 0; i < r1.emit[0].length; i++) {
      expect(r1.emit[0][i]).toBeCloseTo(1.0, 5);
    }
    for (let i = 0; i < r2.emit[0].length; i++) {
      expect(r2.emit[0][i]).toBeCloseTo(1.0, 5);
    }
  });

  it("levels quiet streaming windows smoothly with peak protection", () => {
    const quiet = [new Float32Array(8000).fill(0.01)];
    const state = { currentGain: 1 };
    applyStreamingGainInPlace(quiet, state, true, 44100);
    expect(state.currentGain).toBeGreaterThan(2.5);
    expect(quiet[0][quiet[0].length - 1]).toBeGreaterThan(0.025);
    expect(quiet[0][quiet[0].length - 1]).toBeLessThanOrEqual(0.96);

    const hot = [new Float32Array(2000).fill(0.95)];
    applyStreamingGainInPlace(hot, { currentGain: 4 }, true, 44100);
    for (const v of hot[0]) {
      expect(Math.abs(v)).toBeLessThanOrEqual(0.96);
    }
  });

  it("forwards restoreVoice to HF Space and falls back cleanly on 422", async () => {
    const encoder = new TextEncoder();
    const ssePayload = `event: complete\ndata: ${JSON.stringify([
      { url: "/gradio_api/file=/tmp/clean.m4a" },
      JSON.stringify({
        model_used: "model_bandit_plus_dnr_sdr_11.47.chpt",
        gpu_name: "NVIDIA H200",
        voice_restored: true,
        elapsed_sec: 2.1,
      }),
    ])}\n\n`;

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify(["/tmp/in.m4a"]), { status: 200 }))
      // First 5-arg call rejected with 422 (simulating older HF Space), retries with 4-arg call
      .mockResolvedValueOnce(new Response("Extra input", { status: 422 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ event_id: "evt_rv" }), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(ssePayload));
              c.close();
            },
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));

    vi.stubGlobal("fetch", fetchMock);

    const res = await separateOnHFSpace({
      spaceUrl: "alice/yt-clean",
      audioBlob: new Blob([new Uint8Array([5])], { type: "audio/mp4" }),
      filename: "clip.m4a",
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: true,
      restoreVoice: true,
    });

    expect(res.voiceRestored).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(5);
    const firstCallBody = JSON.parse(String(fetchMock.mock.calls[1][1]?.body));
    const retryCallBody = JSON.parse(String(fetchMock.mock.calls[2][1]?.body));
    expect(firstCallBody.data).toHaveLength(5);
    expect(firstCallBody.data[4]).toBe(true);
    expect(retryCallBody.data).toHaveLength(4);
  });

  it("muxes Dual-Track MP4 with Track 1 Clean (default) and Track 2 Original", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ytclean-dual-"));
    try {
      const origMp4 = join(dir, "orig.mp4");
      const cleanM4a = join(dir, "clean.m4a");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "color=c=black:s=64x64:d=0.4",
          "-f",
          "lavfi",
          "-i",
          "sine=f=440:d=0.4",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-shortest",
          origMp4,
        ],
        { stdio: "ignore" }
      );
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "sine=f=880:d=0.4",
          "-c:a",
          "aac",
          cleanM4a,
        ],
        { stdio: "ignore" }
      );

      const origFile = new File([readFileSync(origMp4)], "orig.mp4", { type: "video/mp4" });
      const cleanBlob = new Blob([readFileSync(cleanM4a)], { type: "audio/mp4" });

      const dual = await remuxWithCleanM4a(origFile, cleanBlob, "demo", undefined, {
        dualTrack: true,
      });

      const inspectInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(dual.blob),
      });
      try {
        const audioTracks = await inspectInput.getAudioTracks();
        const videoTracks = await inspectInput.getVideoTracks();
        expect(videoTracks).toHaveLength(1);
        expect(audioTracks).toHaveLength(2);
        expect(audioTracks[0].name).toBe("Clean");
        expect(audioTracks[1].name).toBe("Original");
        expect(audioTracks[0].disposition.default).toBe(true);
        expect(audioTracks[1].disposition.default).toBe(false);
      } finally {
        inspectInput.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15000);
});

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (k: string) => store.get(k) ?? null,
    key: (i: number) => Array.from(store.keys())[i] ?? null,
    removeItem: (k: string) => {
      store.delete(k);
    },
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
  };
}

describe("diagnostics, pendingCloudJob & resumable HF Space", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    resetCachedDiagEnvForTests();
    delete (globalThis as { localStorage?: Storage }).localStorage;
  });

  it("caps diagnostic logs, strips filename/token keys, and redacts inline hf tokens", () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    clearDiagLogs();

    const runId = createDiagRunId();
    expect(runId.startsWith("r_")).toBe(true);

    for (let i = 0; i < 140; i++) {
      logDiag("chunk_progress", {
        idx: i,
        runId,
        fileName: "secret_video.mp4",
        hfToken: "hf_secret_abc",
        note: "Bearer hf_inline_token_123456 ok",
      });
    }

    const entries = getDiagEntries();
    expect(entries.length).toBeLessThanOrEqual(120);
    expect(entries.at(-1)?.data?.idx).toBe(139);
    expect(entries.at(-1)?.data?.runId).toBe(runId);
    expect(entries.at(-1)?.data?.fileName).toBeUndefined();
    expect(entries.at(-1)?.data?.hfToken).toBeUndefined();

    const report = formatDiagnosticReport({ lastError: "Failed with hf_leakedToken99" });
    expect(report).not.toContain("secret_video.mp4");
    expect(report).not.toContain("hf_secret_abc");
    expect(report).not.toContain("hf_inline_token_123456");
    expect(report).not.toContain("hf_leakedToken99");
    expect(report).toContain("hf_[REDACTED]");
  });

  it("captures active swCache and storage quota via collectAsyncEnvironmentExtras and formatDiagnosticReportAsync", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    resetCachedDiagEnvForTests();

    vi.stubGlobal("caches", {
      keys: vi.fn(async () => ["audio-neural", "ytclean-pwa-wasm", "ytclean-pwa-abc12345"]),
    });
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0",
      onLine: true,
      serviceWorker: { controller: {} },
      storage: {
        getDirectory: vi.fn(),
        estimate: vi.fn(async () => ({
          usage: 45.5 * 1024 * 1024,
          quota: 1024 * 1024 * 1024,
        })),
      },
    });

    const extras = await collectAsyncEnvironmentExtras(500);
    expect(extras.swCache).toBe("ytclean-pwa-abc12345");
    expect(extras.storageUsageMb).toBe(45.5);
    expect(extras.storageQuotaMb).toBe(1024);

    const parsed = JSON.parse(await formatDiagnosticReportAsync());
    expect(parsed.env.swControlled).toBe(true);
    expect(parsed.env.swCache).toBe("ytclean-pwa-abc12345");
    expect(parsed.env.storageUsageMb).toBe(45.5);
    expect(parsed.env.storageQuotaMb).toBe(1024);

    resetCachedDiagEnvForTests();
    vi.stubGlobal("caches", { keys: vi.fn(async () => Promise.reject(new Error("blocked"))) });
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0",
      onLine: true,
      storage: {
        estimate: vi.fn(async () => Promise.reject(new Error("denied"))),
      },
    });
    const fallbackExtras = await collectAsyncEnvironmentExtras(500);
    expect(fallbackExtras).toEqual({
      swCache: null,
      storageUsageMb: null,
      storageQuotaMb: null,
    });
  });

  it("shares .txt diagnostic file on touch devices and falls back to anchor download on desktop", async () => {
    const shareSpy = vi.fn(async () => {});
    const canShareSpy = vi.fn(() => true);
    vi.stubGlobal("navigator", {
      userAgent: "iPhone",
      maxTouchPoints: 5,
      canShare: canShareSpy,
      share: shareSpy,
    });

    const touchRes = await saveDiagnosticReportTxt('{"ok":true}');
    expect(touchRes).toBe("shared");
    expect(canShareSpy).toHaveBeenCalledTimes(1);
    expect(shareSpy).toHaveBeenCalledTimes(1);
    const sharedArg = (shareSpy.mock.calls[0] as unknown[] | undefined)?.[0] as
      | { files?: File[] }
      | undefined;
    expect(sharedArg?.files?.[0]?.name).toMatch(/^yt-clean-diagnostics-\d{8}-\d{6}\.txt$/);

    // Desktop fallback via anchor download
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0 (X11; Linux x86_64)",
      maxTouchPoints: 0,
    });
    const clickSpy = vi.fn();
    const appendSpy = vi.fn();
    const removeSpy = vi.fn();
    vi.stubGlobal("document", {
      body: { appendChild: appendSpy, removeChild: removeSpy },
      createElement: vi.fn(() => ({
        href: "",
        download: "",
        style: {},
        click: clickSpy,
      })),
    });
    const createObjSpy = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:diag-1");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

    const desktopRes = await saveDiagnosticReportTxt('{"ok":true}');
    expect(desktopRes).toBe("downloaded");
    expect(createObjSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
  });

  it("compacts repetitive chunk_progress, builds per-run summaries, redacts tokens cleanly, and emits compact agent report", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    clearDiagLogs();
    resetCachedDiagEnvForTests();

    vi.stubGlobal("caches", {
      keys: vi.fn(async () => ["ytclean-pwa-9d4907d9"]),
    });
    vi.stubGlobal("navigator", {
      userAgent: "iPhone OS 18_7",
      onLine: true,
      hardwareConcurrency: 6,
      serviceWorker: { controller: {} },
      storage: {
        getDirectory: vi.fn(),
        estimate: vi.fn(async () => ({ usage: 100 * 1048576, quota: 1000 * 1048576 })),
      },
    });

    const rid = "r_agent_1";
    logDiag("file_inspected", { durationSec: 120, sizeMb: 14.2 });
    logDiag("job_start", {
      runId: rid,
      target: "device",
      model: "spleeter",
      preset: "speech_only",
    });
    logDiag("model_load_done", {
      runId: rid,
      backend: "webgpu",
      threads: 2,
      modelVariant: "spleeter-wiener",
      loadMs: 145,
      gpuName: "Apple GPU",
    });
    for (let c = 5; c <= 50; c += 5) {
      logDiag("chunk_progress", { runId: rid, chunks: c, lastMs: 120, silentSkipped: 1 });
    }
    // Slow spike should be preserved separately with spike: true
    logDiag("chunk_progress", { runId: rid, chunks: 55, lastMs: 4200, silentSkipped: 2 });
    logDiag("fallback", {
      runId: rid,
      from: "mdx:webgpu",
      to: "spleeter:wasm",
      reason: "x-session-token: secret999 https://host/j?token=abc123",
    });
    logDiag("stream_done", {
      runId: rid,
      model: "spleeter",
      modelVariant: "spleeter-wiener",
      backend: "wasm",
      decodeMs: 210,
      loadMs: 145,
      inferMs: 1850,
      muxMs: 320,
      totalMs: 2525,
      silentSkipped: 2,
      realTimeFactor: 0.02,
    });
    logDiag("job_done", { runId: rid, elapsedSec: 2.53 });

    // 10 steady chunk_progress rows folded to 1 + 1 spike row + 6 lifecycle rows = 8 total entries!
    const entries = getDiagEntries();
    expect(entries.length).toBeLessThan(12);
    expect(entries.some((e) => e.evt === "chunk_progress" && e.data?.spike === true)).toBe(true);

    const runs = getDiagRuns();
    expect(runs).toHaveLength(1);
    expect(runs[0]).toMatchObject({
      runId: rid,
      status: "done",
      model: "spleeter",
      variant: "spleeter-wiener",
      backend: "wasm",
      gpuName: "Apple GPU",
      durSec: 120,
      sizeMb: 14.2,
      loadMs: 145,
      decodeMs: 210,
      inferMs: 1850,
      muxMs: 320,
      silentSkipped: 2,
      rtf: 0.02,
    });

    const agentText = await formatAgentDiagnosticReportAsync({
      cacheStatus: { spleeter: true, mdx: true },
    });
    expect(agentText).toContain("# YT Clean Diagnostics (Agent Report v2)");
    expect(agentText).toContain("swCache=ytclean-pwa-9d4907d9");
    expect(agentText).toContain("## Runs (1)");
    expect(agentText).toContain("## Timeline");
    expect(agentText).toContain("[r_agent_1]");
    expect(agentText).not.toContain("secret999");
    expect(agentText).not.toContain("abc123");
    expect(agentText).toContain("[REDACTED]");

    clearDiagLogs();
    expect(getDiagRuns()).toEqual([]);
    expect(getDiagEntries()).toEqual([]);
  });

  it("saves, expires, and clears pendingCloudJob in localStorage", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;

    savePendingCloudJob({
      eventId: "ev_123",
      spaceUrl: "https://user-space.hf.space",
      title: "clip",
      filename: "clip.mp4",
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: 42,
      preset: "speech_sfx",
      dualTrack: false,
      opfsFileName: null,
      createdAt: 1000,
    });

    expect(loadPendingCloudJob(2000)?.eventId).toBe("ev_123");
    expect(loadPendingCloudJob(1000 + 61 * 60 * 1000)).toBeNull();

    savePendingCloudJob({
      eventId: "ev_456",
      spaceUrl: "https://user-space.hf.space",
      title: "clip2",
      filename: "clip2.mp4",
      mimeType: "video/mp4",
      hasVideo: false,
      durationSec: 12,
      preset: "speech_only",
      dualTrack: false,
      opfsFileName: null,
      createdAt: Date.now(),
    });
    await clearPendingCloudJob();
    expect(loadPendingCloudJob()).toBeNull();
  });

  it("emits onEventId during separateOnHFSpace and resumes cleanly via resumeHFSpaceJob", async () => {
    const encoder = new TextEncoder();
    const ssePayload = `event: complete\ndata: ${JSON.stringify([
      { url: "/gradio_api/file=/tmp/resumed/clean.m4a" },
      JSON.stringify({ model_used: "BandIt Plus", gpu_name: "NVIDIA H200", elapsed_sec: 1.9 }),
    ])}\n\n`;

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify(["/tmp/in.m4a"]), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ event_id: "ev_resume_1" }), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(ssePayload));
              c.close();
            },
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(new Uint8Array([9, 8, 7]), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(ssePayload));
              c.close();
            },
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(new Uint8Array([5, 4, 3]), { status: 200 }));

    let capturedEventId = "";
    const res1 = await separateOnHFSpace({
      spaceUrl: "user/space",
      hfToken: "hf_tok",
      audioBlob: new Blob([new Uint8Array([1])]),
      filename: "a.m4a",
      preset: "speech_sfx",
      sfxGain: 1,
      loudnorm: true,
      onEventId: (id) => {
        capturedEventId = id;
      },
    });
    expect(capturedEventId).toBe("ev_resume_1");
    expect(res1.cleanBlob.size).toBe(3);

    const res2 = await resumeHFSpaceJob({
      spaceUrl: "https://user-space.hf.space",
      hfToken: "hf_tok",
      eventId: capturedEventId,
    });
    expect(fetchMock).toHaveBeenCalledTimes(6);
    expect(res2.modelUsed).toBe("BandIt Plus");
    expect(await res2.cleanBlob.arrayBuffer()).toEqual(new Uint8Array([5, 4, 3]).buffer);
  });

  it("forces safe MRX on mobile/safeLowRam even when quality='high', while preserving BandIt Plus in Cloud Boost", () => {
    const mobilePlan = resolveProcessingPlan({
      mode: "device",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 600,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { mrx: true, tiger: true, webgpu: true },
      isMobile: true,
      safeLowRam: true,
    });
    expect(mobilePlan.target).toBe("device");
    expect(mobilePlan.offlineModel).toBe("mrx");
    expect(mobilePlan.fallbackOfflineModel).toBe("mrx");

    // Desktop on high quality with Cloud configured -> routes to Cloud
    const desktopHigh = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 40,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: true, webgpu: true },
      isMobile: false,
    });
    expect(desktopHigh.target).toBe("cloud");

    // Mobile/iPhone in Auto mode conserves ZeroGPU quota for >90s clips even on high quality
    const shortMobileHigh = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 40,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: true, webgpu: true },
      isMobile: true,
    });
    expect(shortMobileHigh.target).toBe("device");
    expect(shortMobileHigh.offlineModel).toBe("mrx");

    const cloudPlan = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_sfx",
      durationSec: 600,
      isOnline: true,
      hasCloudSpace: true,
      cacheStatus: { mrx: true, tiger: true, webgpu: true },
      isMobile: true,
    });
    expect(cloudPlan.target).toBe("cloud");
    expect(cloudPlan.hfPreset).toBe("speech_sfx");
    expect(cloudPlan.fallbackOfflineModel).toBe("mrx");
  });

  it("parses multi-token/Space pools, predicts video & minute capacity, and aggregates live + fallback HF quota", async () => {
    expect(parseHfTokens("hf_a, hf_b\nhf_a  hf_c")).toEqual(["hf_a", "hf_b", "hf_c"]);
    expect(parseSpaceUrls("user/sp1\nhttps://huggingface.co/spaces/user/sp2")).toEqual([
      "https://user-sp1.hf.space",
      "https://user-sp2.hf.space",
    ]);

    expect(estimateCloudQuotaSec(600, "speech_sfx_turbo", false, true)).toBe(30);
    const cap = computeQuotaCapacity(300, "speech_sfx_turbo", 600, false);
    expect(cap.estVideos5Min).toBe(16);
    expect(cap.estVideos10Min).toBe(10);
    expect(cap.totalVideoMin).toBe(100);
    expect(cap.currentClipCostSec).toBe(30);
    expect(cap.estCurrentClipRuns).toBe(10);

    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    recordLocalQuotaUsage("hf_tok_2", 50);

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ current: 210, base: 300, resetsAt: "2026-11-28T10:00:00Z" }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ isPro: false }), { status: 200 }));

    const pool = await fetchPoolQuota("hf_tok_1\nhf_tok_2");
    expect(fetchSpy).toHaveBeenCalledTimes(3);
    expect(pool).not.toBeNull();
    expect(pool!.accountsCount).toBe(2);
    expect(pool!.activeAccounts).toBe(2);
    // 210 live + (300 - 50) ledger fallback = 460
    expect(pool!.remainingSec).toBe(460);
    expect(pool!.totalBaseSec).toBe(600);
    expect(pool!.source).toBe("estimated");
  });

  it("rotates to backup HF token on ZeroGPU quota errors and classifies terminal errors cleanly", async () => {
    expect(isQuotaError(new Error("ZeroGPU quota exceeded (30s requested vs 0s left)"))).toBe(true);
    expect(isTerminalCloudError(new Error("HF ZeroGPU error: null"))).toBe(true);
    expect(isTerminalCloudError(new Error("HF Space stream stalled — job may have expired."))).toBe(
      true
    );

    const encoder = new TextEncoder();
    const quotaErrSse = `event: error\ndata: ZeroGPU quota exceeded\n\n`;
    const okSse = `event: complete\ndata: ${JSON.stringify([
      { url: "/gradio_api/file=/tmp/rotated/clean.m4a" },
      JSON.stringify({
        model_used: "DBS-TIGER-DnR",
        gpu_name: "NVIDIA H200",
        elapsed_sec: 4.1,
        reserved_gpu_sec: 22,
      }),
    ])}\n\n`;

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      // Attempt 1: upload + call + SSE(quota error)
      .mockResolvedValueOnce(new Response(JSON.stringify(["/tmp/uploaded.m4a"]), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ event_id: "ev_1" }), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(quotaErrSse));
              c.close();
            },
          }),
          { status: 200 }
        )
      )
      // Attempt 2 (reuses uploaded path on same Space, uses token #2): call + SSE(complete) + file download
      .mockResolvedValueOnce(new Response(JSON.stringify({ event_id: "ev_2" }), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(okSse));
              c.close();
            },
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 }));

    const rotated: Array<[number, number]> = [];
    const res = await separateOnHFSpace({
      spaceUrl: "mqsirrel/yt-clean-gpu",
      hfToken: "hf_tok_primary\nhf_tok_backup",
      audioBlob: new Blob([new Uint8Array([9])]),
      filename: "clip.m4a",
      preset: "speech_sfx_turbo",
      sfxGain: 1,
      loudnorm: true,
      durationSec: 300,
      onTokenRotate: (next, total) => rotated.push([next, total]),
    });

    expect(rotated).toEqual([[1, 2]]);
    expect(fetchSpy).toHaveBeenCalledTimes(6);
    expect(res.tokenIndexUsed).toBe(1);
    expect(res.reservedGpuSec).toBe(22);
    expect(res.cleanBlob.size).toBe(4);
  });

  it("shows RAM recovery banner ONLY on a real inflight crash boot and never on normal reloads", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
      removeItem: (k: string) => {
        store.delete(k);
      },
    };

    // Fresh boot -> off
    expect(resolveSafeLowRamBootState(fakeStorage)).toEqual({
      safeLowRam: false,
      showNotice: false,
    });

    // Crash occurred while LS_INFLIGHT_SEP="1" -> promotes LS_SAFE_LOW_RAM and shows notice once
    store.set(LS_INFLIGHT_SEP, "1");
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0")).toEqual({
      safeLowRam: true,
      showNotice: true,
    });
    expect(store.get(LS_INFLIGHT_SEP)).toBeUndefined();
    expect(store.get(LS_SAFE_LOW_RAM)).toBe("1");
    expect(store.get(LS_SAFE_LOW_RAM_VER)).toBe("2.1.0");

    // Subsequent reload on same version -> safeLowRam stays active silently, notice does NOT stick
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0")).toEqual({
      safeLowRam: true,
      showNotice: false,
    });

    // Upgrading to a new app version auto-clears stale safeLowRam recovery mode
    expect(resolveSafeLowRamBootState(fakeStorage, "2.2.0")).toEqual({
      safeLowRam: false,
      showNotice: false,
    });
    expect(store.get(LS_SAFE_LOW_RAM)).toBeUndefined();
    expect(store.get(LS_SAFE_LOW_RAM_VER)).toBeUndefined();
  });

  it("persists, validates TTL, and clears local OPFS checkpoint metadata", async () => {
    const store = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
      removeItem: (k: string) => {
        store.delete(k);
      },
    });

    saveLocalCheckpoint({
      id: "lc_1",
      title: "lecture",
      filename: "lecture.mp4",
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: 600,
      sampleRate: 44100,
      outChannels: 1,
      preset: "speech_sfx",
      sfxGain: 1,
      loudnorm: true,
      dualTrack: false,
      origOpfsFileName: "ytclean_src_1.bin",
      pcmOpfsFileName: "ytclean_ckpt_lc_1.pcm",
      emittedFrames: 44100 * 120,
      resumeFromSec: 120,
      createdAt: 5000,
    });

    expect(loadLocalCheckpoint(6000)?.resumeFromSec).toBe(120);
    expect(loadLocalCheckpoint(5000 + 61 * 60 * 1000)).toBeNull();

    await clearLocalCheckpoint();
    expect(loadLocalCheckpoint()).toBeNull();
  });

  it("seals/unseals push subscriptions, enforces endpoint allowlist, signs VAPID JWT, and encrypts RFC 8291 payloads", async () => {
    expect(isAllowedPushEndpoint("https://web.push.apple.com/QABCD123")).toBe(true);
    expect(isAllowedPushEndpoint("https://fcm.googleapis.com/fcm/send/abc")).toBe(true);
    expect(isAllowedPushEndpoint("http://web.push.apple.com/insecure")).toBe(false);
    expect(isAllowedPushEndpoint("https://evil.example.com/hook")).toBe(false);

    const subKeys = (await crypto.subtle.generateKey(
      { name: "ECDH", namedCurve: "P-256" },
      true,
      ["deriveBits"]
    )) as CryptoKeyPair;
    const uaPubRaw = new Uint8Array(await crypto.subtle.exportKey("raw", subKeys.publicKey));
    const authSecret = crypto.getRandomValues(new Uint8Array(16));

    const secret = "test-worker-signing-secret-32-bytes!!";
    const sub = {
      endpoint: "https://web.push.apple.com/test-sub-id",
      keys: {
        p256dh: b64uEncode(uaPubRaw),
        auth: b64uEncode(authSecret),
      },
    };

    const token = await sealPushSubscription(sub, secret, { lang: "ar" }, 300);
    expect(token.startsWith("v1.")).toBe(true);

    const unsealed = await unsealPushSubscription(token, secret, Date.now() + 1000);
    expect(unsealed.endpoint).toBe(sub.endpoint);
    expect(unsealed.lang).toBe("ar");

    await expect(
      unsealPushSubscription(token, secret, Date.now() + 400_000)
    ).rejects.toThrow("expired");

    const vapidPair = (await crypto.subtle.generateKey(
      { name: "ECDSA", namedCurve: "P-256" },
      true,
      ["sign", "verify"]
    )) as CryptoKeyPair;
    const vapidJwk = await crypto.subtle.exportKey("jwk", vapidPair.privateKey);
    const authHeader = await signVapidJwt(
      "https://web.push.apple.com",
      "mailto:admin@example.com",
      JSON.stringify(vapidJwk),
      1700000000
    );
    expect(authHeader.startsWith("vapid t=")).toBe(true);
    const jwtPart = authHeader.split(",")[0].slice("vapid t=".length);
    expect(jwtPart.split(".")).toHaveLength(3);

    const encrypted = await encryptWebPushPayload(
      new TextEncoder().encode(JSON.stringify({ title: "Done", body: "Ready" })),
      sub.keys.p256dh,
      sub.keys.auth
    );
    // aes128gcm header = salt(16) + rs(4=4096) + idlen(1=65) + serverPubKey(65) + ciphertext(>16)
    expect(encrypted.length).toBeGreaterThan(21 + 65 + 16);
    expect(encrypted[20]).toBe(65);
    expect(encrypted[21]).toBe(0x04);
  });
});

describe("colabClient & Direct Colab Routing", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    resetColabWakeCacheForTests();
    if ("localStorage" in globalThis && typeof globalThis.localStorage?.clear === "function") {
      globalThis.localStorage.clear();
    }
  });

  it("normalizes controller URL and deduplicates concurrent wakeColab calls", async () => {
    expect(normalizeControllerUrl("ytclean-wake.azurecontainerapps.io/")).toBe(
      "https://ytclean-wake.azurecontainerapps.io"
    );

    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ready",
          tunnelUrl: "https://l4-demo.trycloudflare.com",
          sessionToken: "tok-1",
          gpuTier: "L4",
          gpuName: "NVIDIA L4",
          modelReady: true,
          activeJobs: 0,
          queueDepth: 0,
          idleTimeoutSec: 720,
          usageSummary: "200 units",
          coldStart: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    const [a, b, c] = await Promise.all([
      wakeColab("ytclean-wake.azurecontainerapps.io", "pass-123"),
      wakeColab("https://ytclean-wake.azurecontainerapps.io/", "pass-123"),
      wakeColab("https://ytclean-wake.azurecontainerapps.io", "pass-123"),
    ]);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(a.tunnelUrl).toBe("https://l4-demo.trycloudflare.com");
    expect(b.sessionToken).toBe("tok-1");
    expect(c.coldStart).toBe(true);
  });

  it("routes all online clips to Colab GPU when configured, falling back cleanly when offline", () => {
    const colabWarmPlan = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      hasColabController: true,
      colabWarm: true,
      cacheStatus: { mrx: true, tiger: true, webgpu: false },
      isMobile: true,
    });
    expect(colabWarmPlan.target).toBe("cloud");
    expect(colabWarmPlan.cloudProvider).toBe("colab");
    expect(colabWarmPlan.estimatedSec).toBeLessThanOrEqual(8);
    expect(formatEngineDisplay("Colab GPU", "en")).toBe("Colab GPU");
    expect(formatEngineDisplay("Colab GPU", "ar")).toBe("كولاب GPU");

    const offlineFallback = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_sfx",
      durationSec: 45,
      isOnline: false,
      hasCloudSpace: false,
      hasColabController: true,
      colabWarm: false,
      cacheStatus: { mrx: true, tiger: false, webgpu: false },
      isMobile: true,
    });
    expect(offlineFallback.target).toBe("device");
    expect(offlineFallback.cloudProvider).toBeNull();
    expect(MAX_CLOUD_AUDIO_UPLOAD_BYTES).toBe(40 * 1024 * 1024);
  });

  it("submits Colab job with auto-rewake on 502, persists pendingCloudJob, and resumes cleanly", async () => {
    const storeMap = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => storeMap.get(k) ?? null,
      setItem: (k: string, v: string) => {
        storeMap.set(k, v);
      },
      removeItem: (k: string) => {
        storeMap.delete(k);
      },
      clear: () => storeMap.clear(),
    });

    let wakeCount = 0;
    let postCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/wake")) {
        wakeCount++;
        return new Response(
          JSON.stringify({
            status: "ready",
            tunnelUrl: `https://tunnel-${wakeCount}.trycloudflare.com`,
            sessionToken: `tok-${wakeCount}`,
            gpuTier: "L4",
            gpuName: "NVIDIA L4",
            modelReady: true,
            activeJobs: 0,
            queueDepth: 0,
            idleTimeoutSec: 720,
            usageSummary: "",
            coldStart: true,
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/jobs")) {
        postCount++;
        if (postCount === 1) {
          return new Response("Bad Gateway", { status: 502 });
        }
        return new Response(JSON.stringify({ jobId: "job-777", queuePosition: 0 }), {
          status: 202,
        });
      }
      if (url.endsWith("/jobs/job-777/events")) {
        const sse = `event: done\ndata: ${JSON.stringify({
          jobId: "job-777",
          status: "done",
          pct: 100,
          detail: "Done",
          queuePosition: 0,
          elapsedSec: 4.2,
          modelUsed: "JusperLee/DBS-TIGER-DnR",
          gpuName: "NVIDIA L4",
        })}\n\n`;
        return new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }
      if (url.endsWith("/jobs/job-777/result.m4a")) {
        return new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 200,
          headers: {
            "X-Model-Used": "JusperLee/DBS-TIGER-DnR",
            "X-Gpu-Name": "NVIDIA L4",
            "X-Elapsed-Sec": "4.2",
          },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    const result = await submitAndAwaitColabJob({
      controllerUrl: "https://wake.azurecontainerapps.io",
      accessKey: "pass-1",
      wakeInfo: { tunnelUrl: "https://stale.trycloudflare.com", sessionToken: "old" },
      audioBlob: new Blob([new Uint8Array(64)], { type: "audio/mp4" }),
      filename: "clip.m4a",
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: true,
      quality: "fast",
      onJobCreated: (meta) => {
        savePendingCloudJob({
          provider: "colab",
          eventId: meta.jobId,
          spaceUrl: "https://wake.azurecontainerapps.io",
          jobId: meta.jobId,
          tunnelUrl: meta.tunnelUrl,
          sessionToken: meta.sessionToken,
          title: "Clip",
          filename: "clip.mp4",
          mimeType: "video/mp4",
          hasVideo: true,
          durationSec: 120,
          preset: "speech_sfx",
          dualTrack: false,
          opfsFileName: null,
          createdAt: Date.now(),
        });
      },
    });

    expect(wakeCount).toBe(1);
    expect(postCount).toBe(2);
    expect(result.cleanBlob.size).toBe(4);
    expect(result.elapsedSec).toBe(4.2);

    const loaded = loadPendingCloudJob();
    expect(loaded?.provider).toBe("colab");
    expect(loaded?.jobId).toBe("job-777");

    const resumed = await resumeColabJob({
      jobId: loaded!.jobId!,
      tunnelUrl: loaded!.tunnelUrl!,
      sessionToken: loaded!.sessionToken!,
    });
    expect(resumed.modelUsed).toBe("JusperLee/DBS-TIGER-DnR");

    await clearPendingCloudJob();
    expect(loadPendingCloudJob()).toBeNull();
  });
});
