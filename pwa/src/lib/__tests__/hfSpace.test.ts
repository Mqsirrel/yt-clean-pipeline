import { afterEach, describe, expect, it, vi } from "vitest";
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

describe("HF Space restoreVoice, resumable jobs & quota pools", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    delete (globalThis as { localStorage?: Storage }).localStorage;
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
});
