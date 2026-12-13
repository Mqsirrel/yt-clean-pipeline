import { describe, expect, it, vi } from "vitest";
import type { OrtSession } from "../../workers/ortSession.ts";
import { createSeparatorCore } from "../../workers/separatorCore.ts";
import {
  computeDspMusicFeatures,
  detectMusicActivity,
} from "../../workers/musicActivityDetector.ts";

function makeSpeechLikeMono(sr: number, sec: number): Float32Array {
  const n = Math.round(sr * sec);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const f0 = 155 + 55 * Math.sin(2 * Math.PI * 2.3 * t) + 20 * Math.cos(2 * Math.PI * 5.7 * t);
    phase += (2 * Math.PI * f0) / sr;
    // Irregular natural speech cadence (pauses + varying word lengths)
    const env = Math.max(0, Math.sin(2 * Math.PI * 1.7 * t + 0.4 * Math.sin(2 * Math.PI * 0.65 * t)));
    out[i] = env * (0.14 * Math.sin(phase) + 0.09 * Math.sin(2.0 * phase) + 0.05 * Math.sin(3.0 * phase));
  }
  return out;
}

function makeMockMadSession(probsRow: [number, number, number]): OrtSession {
  return {
    inputs: [{ name: "waveform", dims: [-1], type: "float32" }],
    outputs: [{ name: "probs", dims: [-1, 3], type: "float32" }],
    backend: "wasm",
    runWithConsumer: vi.fn(async (_feeds, consumer) =>
      consumer({
        probs: {
          data: new Float32Array([...probsRow, ...probsRow]),
          dims: [2, 3],
          type: "float32",
        },
      })
    ),
    run: vi.fn(),
    free: vi.fn(),
  };
}

function makeMockVadSession(prob: number): OrtSession {
  return {
    inputs: [
      { name: "input", dims: [-1, -1], type: "float32" },
      { name: "state", dims: [2, -1, 128], type: "float32" },
      { name: "sr", dims: [], type: "int64" },
    ],
    outputs: [
      { name: "output", dims: [-1, 1], type: "float32" },
      { name: "stateN", dims: [2, 1, 128], type: "float32" },
    ],
    backend: "wasm",
    runWithConsumer: vi.fn(async (_feeds, consumer) =>
      consumer({
        output: { data: new Float32Array([prob]), dims: [1, 1], type: "float32" },
        stateN: { data: new Float32Array(2 * 1 * 128), dims: [2, 1, 128], type: "float32" },
      })
    ),
    run: vi.fn(),
    free: vi.fn(),
  };
}

describe("Pre-separation Music Activity Detector (MAD)", () => {
  it("detects stereo Side spread and sub-bass rumble in Tier 1 DSP screen", () => {
    const sr = 44100;
    const speech = makeSpeechLikeMono(sr, 1.5);
    const cleanDsp = computeDspMusicFeatures([speech, speech], sr);
    expect(cleanDsp.sideMidRatio).toBeLessThan(0.01);
    expect(cleanDsp.subBassRatio).toBeLessThan(0.05);

    // Add wide-panned stereo music + 55 Hz sub-bass
    const left = new Float32Array(speech);
    const right = new Float32Array(speech);
    for (let i = 0; i < left.length; i++) {
      const t = i / sr;
      const bass = 0.08 * Math.sin(2 * Math.PI * 55 * t);
      const pad = 0.08 * Math.sin(2 * Math.PI * 440 * t);
      left[i] += bass + pad;
      right[i] += bass - pad;
    }
    const musicDsp = computeDspMusicFeatures([left, right], sr);
    expect(musicDsp.sideMidRatio).toBeGreaterThan(0.15);
    expect(musicDsp.subBassRatio).toBeGreaterThan(0.05);
  });

  it("bypasses clean music-free speech and guards boundary transitions with hangover", async () => {
    const sr = 44100;
    const speech = makeSpeechLikeMono(sr, 1.5);
    const madClean = makeMockMadSession([0.96, 0.02, 0.01]);

    const dClean = await detectMusicActivity([speech, speech], sr, {
      madSession: madClean,
      preset: "speech_only",
      prevHadMusic: false,
    });
    expect(dClean.action).toBe("passthrough");

    const dHangover = await detectMusicActivity([speech, speech], sr, {
      madSession: madClean,
      preset: "speech_only",
      prevHadMusic: true,
    });
    expect(dHangover.action).toBe("separate");
    expect(dHangover.reason).toBe("hangover_guard");
  });

  it("never bypasses quiet music beds when MAD reports >= 0.095 music probability", async () => {
    const sr = 44100;
    const speech = makeSpeechLikeMono(sr, 1.5);
    const madQuietBed = makeMockMadSession([0.94, 0.14, 0.05]);

    const d = await detectMusicActivity([speech, speech], sr, {
      madSession: madQuietBed,
      preset: "speech_only",
      prevHadMusic: false,
    });
    expect(d.action).toBe("separate");
  });

  it("mutes confirmed zero-speech instrumental intros in speech_only, but keeps them in speech_sfx", async () => {
    const sr = 44100;
    const speech = makeSpeechLikeMono(sr, 1.0);
    const madPureMusic = makeMockMadSession([0.005, 0.99, 0.1]);
    const vadSilence = makeMockVadSession(0.02);

    const dOnly = await detectMusicActivity([speech, speech], sr, {
      madSession: madPureMusic,
      vadSession: vadSilence,
      preset: "speech_only",
    });
    expect(dOnly.action).toBe("mute");

    const dSfx = await detectMusicActivity([speech, speech], sr, {
      madSession: madPureMusic,
      vadSession: vadSilence,
      preset: "speech_sfx",
    });
    expect(dSfx.action).toBe("separate");
  });

  it("skips loading heavy ONNX separation model on passthrough chunks in separatorCore", async () => {
    const sr = 44100;
    const speech = makeSpeechLikeMono(sr, 1.5);
    const loadSessionSpy = vi.fn();

    const core = createSeparatorCore({
      loadSession: loadSessionSpy as never,
      fetchFn: (async () => new Response("Not Found", { status: 404 })) as never,
      loadMadSession: async () => makeMockMadSession([0.97, 0.01, 0.01]),
      loadVadSession: async () => makeMockVadSession(0.95),
      hasWebGpu: async () => false,
    });

    const sent: Record<string, unknown>[] = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "passthru_1",
        channelData: [new Float32Array(speech), new Float32Array(speech)],
        sampleRate: sr,
        model: "mdx",
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: false,
        smartBypass: true,
        baseUrl: "https://yt-clean.mqrin.workers.dev/",
      },
      (payload) => sent.push(payload as Record<string, unknown>)
    );

    expect(loadSessionSpy).not.toHaveBeenCalled();
    const done = sent.find((m) => m.type === "chunk_done");
    expect(done?.chunkAction).toBe("passthrough");
    const out = done?.channelData as Float32Array[];
    expect(out[0][5000]).toBeCloseTo(speech[5000], 5);
  });
});
