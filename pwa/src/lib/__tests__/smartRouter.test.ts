import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LS_INFLIGHT_SEP,
  LS_SAFE_LOW_RAM,
  LS_SAFE_LOW_RAM_AT,
  LS_SAFE_LOW_RAM_VER,
  SAFE_LOW_RAM_TTL_MS,
  SFX_GAIN_MAP,
  clearSafeLowRamState,
  formatEngineDisplay,
  formatPresetDisplay,
  formatRelativeTime,
  humanizeErrorMessage,
  humanizeStageDetail,
  markSeparationGracefulExit,
  pickRecommendedOfflineModel,
  resolveProcessingPlan,
  resolveSafeLowRamBootState,
} from "../smartRouter.ts";
import {
  downloadResponseToBlob,
  getSameOriginModelUrl,
  putCleanResponseInCache,
} from "../offlineCache.ts";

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

    // speech_only v3 routing: Voc_FT (balanced WebGPU), Dual-Prior (high WebGPU),
    // Desktop RoFormer (opt-in non-mobile WebGPU), SCNet (WASM CPU), Spleeter (safeLowRam WASM / offline)
    const planSpeechOnlyBalanced = resolveProcessingPlan({
      mode: "auto",
      quality: "balanced",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      cacheStatus: { spleeter: true, mdx: true, kim: true, vocft: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlyBalanced.offlineModel).toBe("vocft");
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
    expect(planSpeechOnlyGpu.offlineModel).toBe("mdx");
    expect(planSpeechOnlyGpu.cascadeSpleeter).toBe(false);

    const planDesktopHighGpu = resolveProcessingPlan({
      mode: "device",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      isMobile: false,
      cacheStatus: { spleeter: true, mdx: true, vocft: true, insthq5: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planDesktopHighGpu.offlineModel).toBe("dual_prior");

    const planDesktopRoformer = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      isMobile: false,
      desktopRoformer: true,
      cacheStatus: { spleeter: true, mdx: true, vocft: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planDesktopRoformer.offlineModel).toBe("roformer");

    // Mobile strictly ignores desktopRoformer opt-in and avoids Jetsam-heavy vocft/dual_prior
    const planMobileIgnoresRoformer = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      isMobile: true,
      desktopRoformer: true,
      cacheStatus: { spleeter: true, mdx: true, vocft: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planMobileIgnoresRoformer.offlineModel).toBe("mdx");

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
    expect(planSpeechOnlyNoGpu.offlineModel).toBe("scnet");
    expect(planSpeechOnlyNoGpu.cascadeSpleeter).toBe(false);

    const planSpeechOnlySafeRamWebGpu = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      safeLowRam: true,
      cacheStatus: { spleeter: true, mdx: true, kim: true, mrx: false, tiger: false, webgpu: true },
    });
    expect(planSpeechOnlySafeRamWebGpu.offlineModel).toBe("mdx");
    expect(planSpeechOnlySafeRamWebGpu.cascadeSpleeter).toBe(false);

    const planSpeechOnlySafeRamCpu = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 45,
      isOnline: true,
      hasCloudSpace: false,
      safeLowRam: true,
      cacheStatus: { spleeter: true, mdx: true, kim: true, mrx: false, tiger: false, webgpu: false },
    });
    expect(planSpeechOnlySafeRamCpu.offlineModel).toBe("spleeter");
    expect(planSpeechOnlySafeRamCpu.cascadeSpleeter).toBe(false);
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

describe("smartRouter mobile safe mode & crash-boot recovery", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    delete (globalThis as { localStorage?: Storage }).localStorage;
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
    const t0 = 1_700_000_000_000;
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0", t0)).toEqual({
      safeLowRam: true,
      showNotice: true,
    });
    expect(store.get(LS_INFLIGHT_SEP)).toBeUndefined();
    expect(store.get(LS_SAFE_LOW_RAM)).toBe("1");
    expect(store.get(LS_SAFE_LOW_RAM_VER)).toBe("2.1.0");
    expect(store.get(LS_SAFE_LOW_RAM_AT)).toBe(String(t0));

    // Subsequent reload on same version within 24h -> safeLowRam stays active silently
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0", t0 + 1000)).toEqual({
      safeLowRam: true,
      showNotice: false,
    });

    // After 24h TTL -> auto-clears stale safeLowRam so iPhone isn't trapped on low-RAM forever
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0", t0 + SAFE_LOW_RAM_TTL_MS + 1000)).toEqual({
      safeLowRam: false,
      showNotice: false,
    });
    expect(store.get(LS_SAFE_LOW_RAM)).toBeUndefined();

    // Graceful pagehide clears LS_INFLIGHT_SEP so intentional reload does not trip safeLowRam
    store.set(LS_INFLIGHT_SEP, "1");
    markSeparationGracefulExit(fakeStorage);
    expect(resolveSafeLowRamBootState(fakeStorage, "2.1.0", t0)).toEqual({
      safeLowRam: false,
      showNotice: false,
    });

    // Upgrading to a new app version auto-clears stale safeLowRam recovery mode
    store.set(LS_INFLIGHT_SEP, "1");
    resolveSafeLowRamBootState(fakeStorage, "2.1.0", t0);
    expect(resolveSafeLowRamBootState(fakeStorage, "2.2.0", t0 + 500)).toEqual({
      safeLowRam: false,
      showNotice: false,
    });
    expect(store.get(LS_SAFE_LOW_RAM)).toBeUndefined();
    expect(store.get(LS_SAFE_LOW_RAM_VER)).toBeUndefined();

    // Direct clear helper removes all recovery flags
    store.set(LS_SAFE_LOW_RAM, "1");
    clearSafeLowRamState(fakeStorage);
    expect(store.get(LS_SAFE_LOW_RAM)).toBeUndefined();
  });

  it("routes direct Colab tunnel connections identically to Colab GPU", () => {
    const plan = resolveProcessingPlan({
      mode: "auto",
      quality: "high",
      preset: "speech_only",
      durationSec: 120,
      isOnline: true,
      hasCloudSpace: false,
      hasColabDirect: true,
      colabWarm: true,
      cacheStatus: { mrx: false, tiger: false, webgpu: true },
      isMobile: true,
    });
    expect(plan.target).toBe("cloud");
    expect(plan.cloudProvider).toBe("colab");
    expect(plan.estimatedSec).toBeLessThanOrEqual(8);
  });
});
