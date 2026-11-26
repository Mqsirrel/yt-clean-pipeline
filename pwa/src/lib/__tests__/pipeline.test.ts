import { afterEach, describe, expect, it, vi } from "vitest";
import { encodeWavBlob, mixAndNormalizeStems, sanitizeStem } from "../audioMath.ts";
import { normalizeSpaceUrl, separateOnHFSpace } from "../hfSpace.ts";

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
