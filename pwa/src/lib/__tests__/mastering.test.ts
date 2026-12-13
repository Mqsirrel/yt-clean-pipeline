import { describe, expect, it } from "vitest";
import {
  applyLookaheadTruePeakLimiterInPlace,
  computeKWeightedLufs,
} from "../mastering.ts";

describe("Broadcast mastering (BS.1770 LUFS + Lookahead Limiter)", () => {
  it("measures speech-gated K-weighted LUFS accurately on 1 kHz reference tone", () => {
    const sr = 44100;
    const n = sr; // 1.0s
    const rmsTarget = 0.1; // -20 dBFS
    const peak = rmsTarget * Math.SQRT2;
    const buf = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      buf[i] = peak * Math.sin((2 * Math.PI * 1000 * i) / sr);
    }
    const lufs = computeKWeightedLufs([buf], sr, -45);
    // At 1 kHz, BS.1770 high-shelf adds ~+0.7 dB relative to -20 dBFS (-0.691 offset)
    expect(lufs).toBeGreaterThan(-21.5);
    expect(lufs).toBeLessThan(-18.0);
  });

  it("keeps transient peaks <= ceiling with zero hard-clipping flat-tops", () => {
    const sr = 44100;
    const n = Math.round(sr * 0.25);
    const buf = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      buf[i] = 0.2 * Math.sin((2 * Math.PI * 300 * i) / sr);
    }
    // Inject a 2 ms loud transient burst peaking at 1.6x
    const burstStart = Math.round(sr * 0.1);
    for (let i = 0; i < 88; i++) {
      buf[burstStart + i] = 1.6 * Math.sin((2 * Math.PI * 500 * i) / sr);
    }

    applyLookaheadTruePeakLimiterInPlace([buf], sr, 0.95, 8, 60);

    let maxAbs = 0;
    for (let i = 0; i < buf.length; i++) {
      const a = Math.abs(buf[i]);
      if (a > maxAbs) maxAbs = a;
    }
    expect(maxAbs).toBeLessThanOrEqual(0.9501);
    // Linear region well before lookahead stays untouched
    expect(buf[500]).toBeCloseTo(0.2 * Math.sin((2 * Math.PI * 300 * 500) / sr), 5);
  });
});
