import { afterEach, describe, expect, it, vi } from "vitest";
import {
  resetColabWakeCacheForTests,
  submitAndAwaitColabJob,
} from "../colabClient.ts";
import {
  checkDirectColabHealth,
  extractColabDeepLinkFromLocation,
  isAllowedTunnelUrl,
  parseColabConnectInput,
} from "../colabConnect.ts";
import { redactSecrets } from "../redact.ts";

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
      quality: "studio",
    });

    expect(res.modelUsed).toBe("vocals_mel_band_roformer.ckpt");
    expect(res.cleanBlob.size).toBe(4);
    expect(fetchMock.mock.calls.some(([u]) => String(u).includes("/wake"))).toBe(false);
  });
});
