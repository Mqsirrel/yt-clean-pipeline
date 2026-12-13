import { describe, expect, it, vi } from "vitest";
import type { OrtSession } from "../../workers/ortSession.ts";
import {
  GTCRN_BINS,
  computeGtcrnGainMasks,
  runGtcrnRestorerInPlace,
} from "../../workers/gtcrnRestorer.ts";

function makeMockGtcrnSession(gainScale: number): OrtSession {
  return {
    inputs: [
      { name: "mix", dims: [1, GTCRN_BINS, 1, 2], type: "float32" },
      { name: "conv_cache", dims: [2, 1, 16, 16, 33], type: "float32" },
      { name: "tra_cache", dims: [2, 3, 1, 1, 16], type: "float32" },
      { name: "inter_cache", dims: [2, 1, 33, 16], type: "float32" },
    ],
    outputs: [
      { name: "enh", dims: [1, GTCRN_BINS, 1, 2], type: "float32" },
      { name: "conv_cache_out", dims: [2, 1, 16, 16, 33], type: "float32" },
      { name: "tra_cache_out", dims: [2, 3, 1, 1, 16], type: "float32" },
      { name: "inter_cache_out", dims: [2, 1, 33, 16], type: "float32" },
    ],
    backend: "wasm",
    runWithConsumer: vi.fn(async (feeds, consumer) => {
      const mix = feeds.mix.data as Float32Array;
      const enh = new Float32Array(mix.length);
      for (let i = 0; i < mix.length; i++) enh[i] = mix[i] * gainScale;
      return consumer({
        enh: { data: enh, dims: [1, GTCRN_BINS, 1, 2], type: "float32" },
        conv_cache_out: { data: new Float32Array(2 * 16 * 16 * 33), dims: [2, 1, 16, 16, 33], type: "float32" },
        tra_cache_out: { data: new Float32Array(2 * 3 * 16), dims: [2, 3, 1, 1, 16], type: "float32" },
        inter_cache_out: { data: new Float32Array(2 * 33 * 16), dims: [2, 1, 33, 16], type: "float32" },
      });
    }),
    run: vi.fn(),
    free: vi.fn(),
  };
}

describe("GTCRN micro-neural residual de-bleeder", () => {
  it("computes bounded per-frame suppression masks and preserves signal when gainScale=1", async () => {
    const mono16k = new Float32Array(8000).fill(0.05);
    const keepSess = makeMockGtcrnSession(1.0);
    const { masks, numFrames } = await computeGtcrnGainMasks(mono16k, keepSess, { wet: 0.8 });
    expect(numFrames).toBeGreaterThan(25);
    expect(masks[5 * GTCRN_BINS + 10]).toBeCloseTo(1.0, 4);

    const dropSess = makeMockGtcrnSession(0.0);
    const { masks: dropMasks } = await computeGtcrnGainMasks(mono16k, dropSess, {
      wet: 0.75,
      floorGain: 0.04,
    });
    // 1 - 0.75 * (1 - 0.04) = 0.28
    expect(dropMasks[5 * GTCRN_BINS + 10]).toBeCloseTo(0.28, 3);
  });

  it("attenuates residual bleed in-place at 44.1 kHz without NaN or phase blowup", async () => {
    const sr = 44100;
    const n = sr / 2;
    const ch0 = new Float32Array(n);
    const ch1 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      ch0[i] = 0.2 * Math.sin((2 * Math.PI * 350 * i) / sr);
      ch1[i] = -0.2 * Math.sin((2 * Math.PI * 350 * i) / sr);
    }
    const dropSess = makeMockGtcrnSession(0.05);
    await runGtcrnRestorerInPlace([ch0, ch1], sr, dropSess, { wet: 0.8, floorGain: 0.05 });

    const midVal = Math.abs(ch0[Math.floor(n / 2)]);
    expect(Number.isFinite(midVal)).toBe(true);
    expect(midVal).toBeLessThan(0.08);
  });
});
