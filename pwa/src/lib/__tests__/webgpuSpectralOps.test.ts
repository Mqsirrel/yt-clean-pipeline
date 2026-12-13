import { describe, expect, it } from "vitest";
import { applyMultiBandWienerInPlace, createWienerBuffers } from "../../workers/spectralClean.ts";
import { WIENER_MS_WGSL, createWebGpuSpectralRunner } from "../../workers/webgpuSpectralOps.ts";

describe("webgpuSpectralOps", () => {
  it("contains valid WGSL kernels and falls back cleanly to CPU Wiener when WebGPU device is null", async () => {
    expect(WIENER_MS_WGSL).toContain("fn compute_post");
    expect(WIENER_MS_WGSL).toContain("fn apply_wiener");

    const runner = createWebGpuSpectralRunner(null);
    expect(runner.enabled).toBe(false);

    const T = 6;
    const dimF = 8;
    const n = T * dimF;
    const mixReL = new Float32Array(n).fill(1.0);
    const mixImL = new Float32Array(n).fill(0.0);
    const outReL = new Float32Array(n).fill(0.05);
    const outImL = new Float32Array(n).fill(0.0);
    const bufs = createWienerBuffers(T, dimF);

    await runner.applyWienerAndMidSide(
      mixReL,
      mixImL,
      null,
      null,
      outReL,
      outImL,
      null,
      null,
      T,
      dimF,
      true,
      bufs,
      { wienerKnee: 0.45, wienerGamma: 1.3, wienerFloor: 0.02, sampleRate: 44100, nFft: 4096, multiBandWiener: true, midSideSuppress: true }
    );

    // Low-confidence residual (0.05 vs 1.0 mixture) must be attenuated further by CPU Wiener fallback
    expect(outReL[10]).toBeLessThan(0.04);
    expect(Number.isFinite(outReL[10])).toBe(true);
    runner.dispose();
  });

  it("matches direct applyMultiBandWienerInPlace on stereo multi-tone input within 1e-6", async () => {
    const T = 8;
    const dimF = 16;
    const n = T * dimF;
    const mk = (seed: number) =>
      Float32Array.from({ length: n }, (_, i) => 0.4 * Math.sin(i * 0.37 + seed) + 0.15 * Math.cos(i * 0.11));

    const mixReL = mk(0.1);
    const mixImL = mk(0.4);
    const mixReR = mk(0.7);
    const mixImR = mk(1.1);

    const runnerOutReL = mk(0.2).map((v) => v * 0.6);
    const runnerOutImL = mk(0.5).map((v) => v * 0.6);
    const runnerOutReR = mk(0.8).map((v) => v * 0.4);
    const runnerOutImR = mk(1.2).map((v) => v * 0.4);

    const refOutReL = new Float32Array(runnerOutReL);
    const refOutImL = new Float32Array(runnerOutImL);
    const refOutReR = new Float32Array(runnerOutReR);
    const refOutImR = new Float32Array(runnerOutImR);

    const opts = {
      wienerKnee: 0.45,
      wienerGamma: 1.3,
      wienerFloor: 0.02,
      sampleRate: 44100,
      nFft: 4096,
      multiBandWiener: true,
      midSideSuppress: true,
    };

    const runner = createWebGpuSpectralRunner(null);
    await runner.applyWienerAndMidSide(
      mixReL,
      mixImL,
      mixReR,
      mixImR,
      runnerOutReL,
      runnerOutImL,
      runnerOutReR,
      runnerOutImR,
      T,
      dimF,
      false,
      createWienerBuffers(T, dimF),
      opts
    );
    runner.dispose();

    applyMultiBandWienerInPlace(
      mixReL,
      mixImL,
      mixReR,
      mixImR,
      refOutReL,
      refOutImL,
      refOutReR,
      refOutImR,
      T,
      dimF,
      false,
      createWienerBuffers(T, dimF),
      opts
    );

    for (let i = 0; i < n; i++) {
      expect(Number.isFinite(runnerOutReL[i])).toBe(true);
      expect(Math.abs(runnerOutReL[i] - refOutReL[i])).toBeLessThan(1e-6);
      expect(Math.abs(runnerOutImL[i] - refOutImL[i])).toBeLessThan(1e-6);
      expect(Math.abs(runnerOutReR[i] - refOutReR[i])).toBeLessThan(1e-6);
      expect(Math.abs(runnerOutImR[i] - refOutImR[i])).toBeLessThan(1e-6);
    }
  });
});
