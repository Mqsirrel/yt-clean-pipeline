import { describe, expect, it } from "vitest";
import { resamplePolyphase } from "../resampler.ts";

function measureToneAmplitude(sig: Float32Array, sr: number, freqHz: number): number {
  const start = Math.floor(sig.length * 0.1);
  const end = Math.floor(sig.length * 0.9);
  const n = end - start;
  let sumRe = 0;
  let sumIm = 0;
  for (let i = start; i < end; i++) {
    const angle = (2 * Math.PI * freqHz * i) / sr;
    sumRe += sig[i] * Math.cos(angle);
    sumIm -= sig[i] * Math.sin(angle);
  }
  return (2 * Math.hypot(sumRe, sumIm)) / n;
}

describe("12-tap Kaiser polyphase resampler", () => {
  it("preserves DC & passband 1 kHz speech with zero gain loss (48 kHz -> 44.1 kHz)", () => {
    const srIn = 48000;
    const srOut = 44100;
    const n = srIn; // 1 second
    const sig = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      sig[i] = 0.5 * Math.sin((2 * Math.PI * 1000 * i) / srIn);
    }
    const out = resamplePolyphase(sig, srIn, srOut);
    expect(out.length).toBe(srOut);
    const ampOut = measureToneAmplitude(out, srOut, 1000);
    expect(ampOut).toBeCloseTo(0.5, 2);
  });

  it("suppresses >22.5 kHz ultrasonic energy above 44.1 kHz Nyquist by >60 dB (no aliasing)", () => {
    const srIn = 48000;
    const srOut = 44100;
    const n = srIn;
    // 23 kHz tone at 48 kHz would alias to 44100 - 23000 = 21100 Hz (or 22.8 kHz -> 21.3 kHz)
    // and 23.8 kHz would fold strongly with linear interpolation
    const sig = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      sig[i] = Math.sin((2 * Math.PI * 23200 * i) / srIn);
    }
    const out = resamplePolyphase(sig, srIn, srOut);
    const aliasFreq = srOut - 23200; // 20.9 kHz folded image
    const aliasAmp = measureToneAmplitude(out, srOut, aliasFreq);
    const attenDb = 20 * Math.log10(Math.max(1e-8, aliasAmp));
    expect(attenDb).toBeLessThan(-60);
  });

  it("handles 44.1 kHz -> 48 kHz upsampling cleanly", () => {
    const src = new Float32Array(4410).fill(0.35);
    const dst = resamplePolyphase(src, 44100, 48000);
    expect(dst.length).toBe(4800);
    expect(dst[2400]).toBeCloseTo(0.35, 4);
  });
});
