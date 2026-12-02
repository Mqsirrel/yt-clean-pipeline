import { describe, expect, it, vi } from "vitest";
import type { OrtSession } from "../../workers/ortSession.ts";
import {
  VAD_CONTEXT_SAMPLES,
  VAD_SAMPLE_RATE,
  VAD_WINDOW_SAMPLES,
  applyVadGainEnvelopeInPlace,
  buildSpeechGainMask,
  computeVadSpeechProbs,
  downsampleTo16kMono,
  runSileroVadGateInPlace,
} from "../../workers/vadGate.ts";

describe("Silero VAD v5 post-separation speech gate", () => {
  it("downsamples stereo 44.1 kHz audio cleanly to 16 kHz mono", () => {
    const sr = 44100;
    const len = sr; // 1.0 s
    const left = new Float32Array(len).fill(0.4);
    const right = new Float32Array(len).fill(0.2);
    const mono16k = downsampleTo16kMono([left, right], sr);

    expect(mono16k.length).toBe(VAD_SAMPLE_RATE);
    expect(mono16k[100]).toBeCloseTo(0.3, 4);
    expect(mono16k[15000]).toBeCloseTo(0.3, 4);
  });

  it("preserves speech + 150-200 ms hangover at 1.0 and attenuates music gaps by -42 dB", () => {
    // 25 frames (25 * 32 ms = 800 ms): frames 4..7 are speech, rest are residual music bleed
    const probs = new Float32Array(25).fill(0.05);
    probs[4] = 0.85;
    probs[5] = 0.92;
    probs[6] = 0.78;
    probs[7] = 0.42;

    const mask = buildSpeechGainMask(probs, {
      prePadFrames: 3, // 96 ms
      hangoverFrames: 6, // 192 ms
      floorDb: -42,
    });

    // Pre-pad protects frames 1..3
    expect(mask[0]).toBeCloseTo(Math.pow(10, -42 / 20), 4);
    expect(mask[1]).toBe(1.0);
    // Speech core
    for (let f = 4; f <= 7; f++) {
      expect(mask[f]).toBe(1.0);
    }
    // Hangover protects 6 frames (192 ms) after frame 7 -> frames 8..13 stay 1.0
    for (let f = 8; f <= 13; f++) {
      expect(mask[f]).toBe(1.0);
    }
    // Deep gap after hangover is attenuated by ~ -42 dB (~0.00794)
    for (let f = 14; f < 25; f++) {
      expect(mask[f]).toBeCloseTo(Math.pow(10, -42 / 20), 4);
    }

    // Verify in-place audio envelope preserves speech amplitude & mutes non-speech bleed smoothly
    const sr = 44100;
    const totalSamples = Math.round((25 * VAD_WINDOW_SAMPLES * sr) / VAD_SAMPLE_RATE);
    const ch0 = new Float32Array(totalSamples).fill(0.2);
    const ch1 = new Float32Array(totalSamples).fill(-0.2);

    applyVadGainEnvelopeInPlace([ch0, ch1], mask, sr);

    const samplesPerFrame = (VAD_WINDOW_SAMPLES * sr) / VAD_SAMPLE_RATE;
    const speechSampleIdx = Math.round(5.5 * samplesPerFrame);
    const hangoverSampleIdx = Math.round(10 * samplesPerFrame);
    const gapTailIdx = totalSamples - 10;

    expect(ch0[speechSampleIdx]).toBeCloseTo(0.2, 2);
    expect(ch1[speechSampleIdx]).toBeCloseTo(-0.2, 2);
    expect(ch0[hangoverSampleIdx]).toBeCloseTo(0.2, 2);

    const attenuationDb = 20 * Math.log10(Math.abs(ch0[gapTailIdx]) / 0.2);
    expect(attenuationDb).toBeLessThanOrEqual(-40);
    expect(attenuationDb).toBeGreaterThanOrEqual(-45);

    // Smooth gain transition without hard clicks
    let maxStep = 0;
    for (let i = 1; i < ch0.length; i++) {
      maxStep = Math.max(maxStep, Math.abs(ch0[i] - ch0[i - 1]));
    }
    expect(maxStep).toBeLessThan(0.01);
  });

  it("feeds exact Silero VAD v5 tensor shapes and carries 64-sample context + LSTM state", async () => {
    const seenContexts: number[][] = [];
    const seenStates: number[] = [];
    const seenSrDims: number[][] = [];
    let callIdx = 0;

    const mockSession: OrtSession = {
      inputs: [
        { name: "input", dims: [-1, -1], type: "float32" },
        { name: "state", dims: [2, -1, 128], type: "float32" },
        { name: "sr", dims: [], type: "int64" },
      ],
      outputs: [
        { name: "output", dims: [-1, 1], type: "float32" },
        { name: "stateN", dims: [-1, -1, -1], type: "float32" },
      ],
      backend: "wasm",
      runWithConsumer: vi.fn(async (feeds, consumer) => {
        const inp = feeds.input;
        const st = feeds.state;
        const sr = feeds.sr;
        expect(inp.dims).toEqual([1, VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES]);
        expect(st.dims).toEqual([2, 1, 128]);
        seenSrDims.push(sr.dims);
        seenContexts.push(Array.from((inp.data as Float32Array).slice(0, 4)));
        seenStates.push((st.data as Float32Array)[0]);

        callIdx += 1;
        const nextState = new Float32Array(2 * 1 * 128).fill(callIdx);
        const prob = callIdx === 2 ? 0.9 : 0.05;
        return consumer({
          output: { data: new Float32Array([prob]), dims: [1, 1], type: "float32" },
          stateN: { data: nextState, dims: [2, 1, 128], type: "float32" },
        });
      }),
      run: vi.fn(),
      free: vi.fn(),
    };

    const mono16k = new Float32Array(VAD_WINDOW_SAMPLES * 3);
    // Mark trailing samples of frame 0 with 0.55 so frame 1 context must start with 0.55
    mono16k.fill(0.55, VAD_WINDOW_SAMPLES - VAD_CONTEXT_SAMPLES, VAD_WINDOW_SAMPLES);

    const probs = await computeVadSpeechProbs(mono16k, mockSession);
    expect(Array.from(probs)).toEqual([
      expect.closeTo(0.05, 5),
      expect.closeTo(0.9, 5),
      expect.closeTo(0.05, 5),
    ]);
    expect(seenSrDims).toEqual([[], [], []]);
    expect(seenContexts[0]).toEqual([0, 0, 0, 0]);
    expect(seenContexts[1].every((v) => Math.abs(v - 0.55) < 1e-5)).toBe(true);
    expect(seenStates).toEqual([0, 1, 2]);

    // Also test end-to-end runSileroVadGateInPlace with fresh call index
    callIdx = 0;
    const audio44k = [new Float32Array(44100).fill(0.1)];
    const stats = await runSileroVadGateInPlace(audio44k, 44100, mockSession);
    expect(stats.frames).toBeGreaterThan(20);
    expect(stats.speechRatio).toBeGreaterThan(0);
    expect(stats.speechRatio).toBeLessThan(1);
  });
});
