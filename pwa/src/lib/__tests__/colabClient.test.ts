import { afterEach, describe, expect, it, vi } from "vitest";
import {
  normalizeControllerUrl,
  resetColabWakeCacheForTests,
  resumeColabJob,
  submitAndAwaitColabJob,
  wakeColab,
} from "../colabClient.ts";
import {
  clearPendingCloudJob,
  loadPendingCloudJob,
  savePendingCloudJob,
} from "../pendingCloudJob.ts";
import { MAX_CLOUD_AUDIO_UPLOAD_BYTES } from "../media.ts";
import { formatEngineDisplay, resolveProcessingPlan } from "../smartRouter.ts";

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
