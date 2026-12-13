import { describe, expect, it } from "vitest";
import {
  applySoftBleedGateInPlace,
  applySoftPeakLimiterInPlace,
  applyStreamingGainInPlace,
  applySubBassHighPassInPlace,
  computeSpeechGatedRms,
  crossfadeWindowInto,
  encodeWavBlob,
  mixAndNormalizeStems,
  resampleLinear,
  sanitizeStem,
  spliceCrossfadeChunk,
} from "../audioMath.ts";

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

  it("supports inPlace mixing, 75 Hz sub-bass high-pass, and soft bleed gate", () => {
    const speech = [new Float32Array([0.5, -0.5, 0.25])];
    const effects = [new Float32Array([0.1, -0.1, 0.05])];
    const out = mixAndNormalizeStems(speech, effects, {
      preset: "speech_sfx",
      sfxGain: 1.0,
      loudnorm: false,
      inPlace: true,
    });
    expect(out[0]).toBe(speech[0]);
    expect(out[0][0]).toBeCloseTo(0.6, 5);

    const sr = 44100;
    const subBass = new Float32Array(sr);
    const voiceBand = new Float32Array(sr);
    for (let i = 0; i < sr; i++) {
      subBass[i] = 0.5 * Math.sin((2 * Math.PI * 30 * i) / sr);
      voiceBand[i] = 0.5 * Math.sin((2 * Math.PI * 400 * i) / sr);
    }
    applySubBassHighPassInPlace(subBass, sr, 75);
    applySubBassHighPassInPlace(voiceBand, sr, 75);
    const tailRms = (arr: Float32Array) => {
      let s = 0;
      for (let i = arr.length >> 1; i < arr.length; i++) s += arr[i] * arr[i];
      return Math.sqrt(s / (arr.length >> 1));
    };
    expect(tailRms(subBass)).toBeLessThan(0.07);
    expect(tailRms(voiceBand)).toBeGreaterThan(0.32);

    const quietTail = new Float32Array(sr).fill(0.002); // ~ -54 dBFS bleed
    applySoftBleedGateInPlace(quietTail, sr);
    expect(Math.abs(quietTail[quietTail.length - 1])).toBeCloseTo(0.0005, 4);
  });

  it("resamples 48 kHz to 44.1 kHz and crossfades overlapping windows with unity gain", () => {
    const src48k = new Float32Array(4800).fill(0.42);
    const dst44k = resampleLinear(src48k, 48000, 44100);
    expect(dst44k.length).toBe(4410);
    expect(dst44k[1000]).toBeCloseTo(0.42, 5);

    const dest = [new Float32Array(1000)];
    const winA = [new Float32Array(600).fill(1.0)];
    const winB = [new Float32Array(600).fill(1.0)];
    crossfadeWindowInto(dest, winA, 0, 0, 200);
    crossfadeWindowInto(dest, winB, 400, 200, 0);
    for (let i = 0; i < 1000; i++) {
      expect(dest[0][i]).toBeCloseTo(1.0, 5);
    }
  });
});

describe("streaming audioMath", () => {
  it("splices streaming crossfade chunks with exact unity gain and final flush", () => {
    const chunkA = [new Float32Array(500).fill(1.0)];
    const chunkB = [new Float32Array(500).fill(1.0)];
    const r1 = spliceCrossfadeChunk(null, chunkA, 100, false);
    expect(r1.emit[0].length).toBe(400);
    expect(r1.nextTail?.[0].length).toBe(100);

    const r2 = spliceCrossfadeChunk(r1.nextTail, chunkB, 100, true);
    expect(r2.nextTail).toBeNull();
    expect(r2.emit[0].length).toBe(500);

    for (let i = 0; i < r1.emit[0].length; i++) {
      expect(r1.emit[0][i]).toBeCloseTo(1.0, 5);
    }
    for (let i = 0; i < r2.emit[0].length; i++) {
      expect(r2.emit[0][i]).toBeCloseTo(1.0, 5);
    }
  });

  it("levels quiet streaming windows smoothly with peak protection", () => {
    const quiet = [new Float32Array(8000).fill(0.01)];
    const state = { currentGain: 1 };
    applyStreamingGainInPlace(quiet, state, true, 44100);
    expect(state.currentGain).toBeGreaterThan(2.5);
    expect(quiet[0][quiet[0].length - 1]).toBeGreaterThan(0.025);
    expect(quiet[0][quiet[0].length - 1]).toBeLessThanOrEqual(0.96);

    const hot = [new Float32Array(2000).fill(0.95)];
    applyStreamingGainInPlace(hot, { currentGain: 4 }, true, 44100);
    for (const v of hot[0]) {
      expect(Math.abs(v)).toBeLessThanOrEqual(0.96);
    }
  });

  it("avoids boosting sparse speech into clipping and keeps peaks below knee 100% linear", () => {
    const sr = 44100;
    const total = sr; // 1.0s: 75% silence + 25% speech at ~-18 dBFS RMS
    const sparse = new Float32Array(total);
    const speechStart = Math.round(sr * 0.75);
    const amp = Math.pow(10, -18 / 20) * Math.SQRT2; // sine RMS = -18 dBFS
    for (let i = speechStart; i < total; i++) {
      sparse[i] = amp * Math.sin((2 * Math.PI * 300 * i) / sr);
    }

    const gatedRms = computeSpeechGatedRms([sparse], sr, -45);
    expect(20 * Math.log10(gatedRms)).toBeCloseTo(-18, 0);

    const normed = mixAndNormalizeStems([sparse], null, {
      preset: "speech_only",
      sfxGain: 0,
      loudnorm: true,
      sampleRate: sr,
    });
    // Should stay ~0 dB gain (peak remains near ~0.18 instead of clipping)
    let peak = 0;
    for (const v of normed[0]) {
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    expect(peak).toBeLessThan(0.25);

    // Limiter keeps samples <= 0.85 exact while capping spikes > 0.96
    const sig = new Float32Array([0.4, -0.7, 0.84, 1.5, -1.5]);
    applySoftPeakLimiterInPlace([sig], 0.96, 0.85);
    expect(sig[0]).toBeCloseTo(0.4, 6);
    expect(sig[1]).toBeCloseTo(-0.7, 6);
    expect(sig[2]).toBeCloseTo(0.84, 6);
    expect(Math.abs(sig[3])).toBeLessThan(0.96);
    expect(Math.abs(sig[4])).toBeLessThan(0.96);
  });
});
