import { afterEach, describe, expect, it, vi } from "vitest";
import {
  resetColabWakeCacheForTests,
  submitAndAwaitColabJob,
} from "../colabClient.ts";
import {
  awaitTunnelJobProgress,
  checkDirectColabHealth,
  extractColabDeepLinkFromLocation,
  isAllowedTunnelUrl,
  parseColabConnectInput,
  retryTunnelRequest,
  describeDirectColabFailure,
} from "../colabConnect.ts";
import { redactSecrets } from "../redact.ts";
import { humanizeStageDetail } from "../smartRouter.ts";

describe("colabConnect deep-links, direct auth, and redaction", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    resetColabWakeCacheForTests();
  });

  it("parses PWA deep-links, tunnel#token, query tokens, and rejects unsafe schemes", () => {
    expect(
      parseColabConnectInput(
        "https://yt-clean.mqrin.workers.dev/?colab=https%3A%2F%2Ffast-gpu.trycloudflare.com#token=sec_abc123"
      )
    ).toEqual({
      tunnelUrl: "https://fast-gpu.trycloudflare.com",
      token: "sec_abc123",
    });

    expect(parseColabConnectInput("https://fast-gpu.trycloudflare.com/#token=tok_xyz")).toEqual({
      tunnelUrl: "https://fast-gpu.trycloudflare.com",
      token: "tok_xyz",
    });

    expect(parseColabConnectInput("https://fast-gpu.trycloudflare.com?token=tok_q")).toEqual({
      tunnelUrl: "https://fast-gpu.trycloudflare.com",
      token: "tok_q",
    });

    expect(parseColabConnectInput("https://fast-gpu.trycloudflare.com tok_pair_99")).toEqual({
      tunnelUrl: "https://fast-gpu.trycloudflare.com",
      token: "tok_pair_99",
    });

    expect(isAllowedTunnelUrl("http://127.0.0.1:8787/")).toBe("http://127.0.0.1:8787");
    expect(isAllowedTunnelUrl("http://evil.example.com")).toBeNull();
    expect(parseColabConnectInput("javascript:alert(1)#token=abc")).toBeNull();
  });

  it("extracts ?colab=...#token=... from window.location and strips secrets cleanly", () => {
    const extracted = extractColabDeepLinkFromLocation({
      pathname: "/",
      search: "?foo=bar&colab=https%3A%2F%2Fdemo-t4.trycloudflare.com",
      hash: "#token=super_secret_token",
    });
    expect(extracted).toEqual({
      tunnelUrl: "https://demo-t4.trycloudflare.com",
      token: "super_secret_token",
      cleanedUrl: "/?foo=bar",
    });

    expect(
      extractColabDeepLinkFromLocation({ pathname: "/", search: "?resumeCloud=1", hash: "" })
    ).toBeNull();
  });

  it("redacts #token= fragments and ?colab= URLs in diagnostic output", () => {
    const raw =
      "Failed connecting to https://yt-clean.mqrin.workers.dev/?colab=https://abc.trycloudflare.com#token=mySecret999 with Bearer topSecretToken";
    const safe = redactSecrets(raw, 400);
    expect(safe).not.toContain("mySecret999");
    expect(safe).not.toContain("topSecretToken");
    expect(safe).not.toContain("abc.trycloudflare.com");
    expect(safe).toContain("#token=[REDACTED]");
    expect(safe).toContain("Bearer [REDACTED]");
  });

  it("verifies /auth with Bearer token and submits direct Colab jobs without /wake", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const headers = (init?.headers || {}) as Record<string, string>;
      if (url === "https://t4.trycloudflare.com/auth") {
        expect(headers.Authorization).toBe("Bearer sec-direct-1");
        return new Response(
          JSON.stringify({ ok: true, gpuName: "Tesla T4", modelReady: true, activeJobs: 0, queueDepth: 0 }),
          { status: 200 }
        );
      }
      if (url === "https://t4.trycloudflare.com/jobs") {
        expect(headers.Authorization).toBe("Bearer sec-direct-1");
        const form = init?.body as FormData;
        expect(form.get("vad_gate")).toBe("false");
        return new Response(JSON.stringify({ jobId: "j-direct", queuePosition: 0 }), { status: 202 });
      }
      if (url === "https://t4.trycloudflare.com/jobs/j-direct/events") {
        const sse = `event: done\ndata: ${JSON.stringify({
          jobId: "j-direct",
          status: "done",
          pct: 100,
          detail: "Done",
          queuePosition: 0,
          elapsedSec: 3.1,
          modelUsed: "vocals_mel_band_roformer.ckpt",
          gpuName: "Tesla T4",
        })}\n\n`;
        return new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }
      if (url === "https://t4.trycloudflare.com/jobs/j-direct/result.m4a") {
        return new Response(new Uint8Array([9, 8, 7, 6]), {
          status: 200,
          headers: {
            "X-Model-Used": "vocals_mel_band_roformer.ckpt",
            "X-Gpu-Name": "Tesla T4",
            "X-Elapsed-Sec": "3.1",
          },
        });
      }
      return new Response("Unexpected", { status: 404 });
    });

    const health = await checkDirectColabHealth("https://t4.trycloudflare.com", "sec-direct-1");
    expect(health.status).toBe("ready");
    expect(health.gpuTier).toBe("T4");

    const res = await submitAndAwaitColabJob({
      controllerUrl: "",
      accessKey: "",
      directMode: true,
      wakeInfo: { tunnelUrl: "https://t4.trycloudflare.com", sessionToken: "sec-direct-1" },
      audioBlob: new Blob([new Uint8Array(16)], { type: "audio/mp4" }),
      filename: "talk.m4a",
      preset: "speech_only",
      sfxGain: 0,
      loudnorm: true,
      vadGate: false,
      quality: "studio",
    });

    expect(res.modelUsed).toBe("vocals_mel_band_roformer.ckpt");
    expect(res.cleanBlob.size).toBe(4);
    expect(fetchMock.mock.calls.some(([u]) => String(u).includes("/wake"))).toBe(false);
  });

  it("retries transient tunnel 502/530 and network blips but never retries 401", async () => {
    let n = 0;
    const res = await retryTunnelRequest(
      async () => {
        n++;
        if (n === 1) throw new TypeError("Load failed");
        if (n === 2) return new Response("bad gateway", { status: 502 });
        return new Response("ok", { status: 202 });
      },
      { baseDelayMs: 1 }
    );
    expect(res.status).toBe(202);
    expect(n).toBe(3);

    let m = 0;
    const unauth = await retryTunnelRequest(
      async () => {
        m++;
        return new Response("no", { status: 401 });
      },
      { baseDelayMs: 1 }
    );
    expect(unauth.status).toBe(401);
    expect(m).toBe(1);

    expect(describeDirectColabFailure(401)).toContain("expired");
    expect(describeDirectColabFailure(530)).toContain("HTTP 530");
  });

  it("cancels stalled SSE stream after idle timeout and falls back to JSON polling past 30%", async () => {
    let canceled = false;
    let pollCount = 0;
    const stalledStream = new ReadableStream<Uint8Array>({
      cancel() {
        canceled = true;
      },
    });
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "https://t4.trycloudflare.com/jobs/j-stall/events") {
        return new Response(stalledStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      if (url === "https://t4.trycloudflare.com/jobs/j-stall") {
        pollCount++;
        const done = pollCount >= 2;
        return new Response(
          JSON.stringify({
            jobId: "j-stall",
            status: done ? "done" : "running",
            pct: done ? 100 : 42,
            detail: done ? "Done" : "Separating vocals...",
            queuePosition: 0,
            elapsedSec: 4.5,
            modelUsed: "vocals_mel_band_roformer.ckpt",
            gpuName: "Tesla T4",
          }),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const pcts: number[] = [];
    const finalSnap = await awaitTunnelJobProgress({
      base: "https://t4.trycloudflare.com",
      jobId: "j-stall",
      authHeaders: { Authorization: "Bearer sec" },
      isTerminalError: () => false,
      sseIdleTimeoutMs: 25,
      onProgress: (pct) => pcts.push(pct),
    });
    expect(canceled).toBe(true);
    expect(pollCount).toBe(2);
    expect(pcts[0]).toBeGreaterThan(30);
    expect(finalSnap.status).toBe("done");
  });

  it("humanizes Colab queue/loading stages and sends DELETE /jobs/{id} on abort", async () => {
    expect(humanizeStageDetail("Queued (#2 on Colab GPU)...", 33, "en").label).toContain("queue");
    expect(humanizeStageDetail("Queued (#2 on Colab GPU)...", 33, "ar").label).toContain("طابور");
    expect(humanizeStageDetail("Loading Mel-Band RoFormer on Colab GPU (12s)", 48, "en").label).toContain("Loading Colab");
    expect(humanizeStageDetail("Loading Mel-Band RoFormer on Colab GPU (12s)", 48, "ar").label).toContain("تحميل نموذج كولاب");

    const deletedUrls: string[] = [];
    const ctrl = new AbortController();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === "https://t4.trycloudflare.com/jobs/j-abort/events") {
        ctrl.abort();
        throw new DOMException("Aborted", "AbortError");
      }
      if (url === "https://t4.trycloudflare.com/jobs/j-abort" && init?.method === "DELETE") {
        deletedUrls.push(url);
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    await expect(
      awaitTunnelJobProgress({
        base: "https://t4.trycloudflare.com",
        jobId: "j-abort",
        authHeaders: { Authorization: "Bearer sec" },
        isTerminalError: () => false,
        signal: ctrl.signal,
      })
    ).rejects.toThrow("Aborted");
    expect(deletedUrls).toEqual(["https://t4.trycloudflare.com/jobs/j-abort"]);
  });
});
