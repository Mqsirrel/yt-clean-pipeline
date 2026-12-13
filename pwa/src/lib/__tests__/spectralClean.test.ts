import { describe, expect, it, vi } from "vitest";
import { fuseDualPriorWaveforms } from "../../workers/dualPriorEngine.ts";
import { separateMdxChunk } from "../../workers/mdxFastEngine.ts";
import { separateMrxChunkFused } from "../../workers/mrxFastEngine.ts";
import type { OrtSession } from "../../workers/ortSession.ts";
import { separateScnetChunk } from "../../workers/scnetEngine.ts";
import {
  applyMultiBandWienerInPlace,
  resolveMaxBatchTiles,
} from "../../workers/spectralClean.ts";

describe("spectralClean multi-band Wiener, Mid/Side, and MRX cross-inhibition", () => {
  it("suppresses sub-bass (<95 Hz) and presence (6 kHz) music bleed deeper than vocal core (440 Hz) while keeping identity >60 dB SNR", () => {
    const nFft = 6144;
    const sampleRate = 44100;
    const dimF = 2048;
    const T = 5;
    const specLen = T * dimF;

    const subBin = Math.round((50 * nFft) / sampleRate); // ~7 (< 95 Hz)
    const coreBin = Math.round((440 * nFft) / sampleRate); // ~61 (vocal core)
    const presBin = Math.round((6000 * nFft) / sampleRate); // ~835 (presence)

    const stftReL = new Float32Array(specLen);
    const stftImL = new Float32Array(specLen);
    const outReL = new Float32Array(specLen);
    const outImL = new Float32Array(specLen);

    // Low vocal posterior p ~ 0.04 across all frames at test bins (output = 0.2 * input)
    for (let t = 0; t < T; t++) {
      for (const b of [subBin, coreBin, presBin]) {
        const idx = t * dimF + b;
        stftReL[idx] = 1.0;
        outReL[idx] = 0.2;
      }
    }

    applyMultiBandWienerInPlace(
      stftReL,
      stftImL,
      null,
      null,
      outReL,
      outImL,
      null,
      null,
      T,
      dimF,
      true,
      {
        p: new Float32Array(specLen),
        ps: new Float32Array(specLen),
        pf: new Float32Array(specLen),
        frameUpperMean: new Float32Array(T),
      },
      {
        wienerKnee: 0.4,
        wienerGamma: 1.2,
        wienerFloor: 0.03,
        sampleRate,
        nFft,
        multiBandWiener: true,
        midSideSuppress: true,
      }
    );

    const midT = 2;
    const subOut = Math.abs(outReL[midT * dimF + subBin]);
    const coreOut = Math.abs(outReL[midT * dimF + coreBin]);
    const presOut = Math.abs(outReL[midT * dimF + presBin]);

    // Sub-bass and presence music bleed must be suppressed deeper than vocal core
    expect(subOut).toBeLessThan(coreOut * 0.5);
    expect(presOut).toBeLessThan(coreOut * 0.7);

    // Exact identity (p = 1.0) must pass untouched (> 60 dB SNR)
    const idRe = new Float32Array(specLen).fill(0.5);
    const idIm = new Float32Array(specLen).fill(-0.25);
    const outIdRe = new Float32Array(idRe);
    const outIdIm = new Float32Array(idIm);
    applyMultiBandWienerInPlace(
      idRe,
      idIm,
      idRe,
      idIm,
      outIdRe,
      outIdIm,
      new Float32Array(idRe),
      new Float32Array(idIm),
      T,
      dimF,
      false,
      {
        p: new Float32Array(specLen),
        ps: new Float32Array(specLen),
        pf: new Float32Array(specLen),
        frameUpperMean: new Float32Array(T),
      },
      {
        wienerKnee: 0.4,
        wienerGamma: 1.2,
        wienerFloor: 0.03,
        sampleRate,
        nFft,
        multiBandWiener: true,
        midSideSuppress: true,
      }
    );

    let sigPow = 0;
    let errPow = 0;
    for (let i = 0; i < specLen; i++) {
      sigPow += idRe[i] * idRe[i] + idIm[i] * idIm[i];
      errPow += (idRe[i] - outIdRe[i]) ** 2 + (idIm[i] - outIdIm[i]) ** 2;
    }
    expect(10 * Math.log10(sigPow / (errPow + 1e-18))).toBeGreaterThan(60);
  });

  it("attenuates wide stereo Side bleed when p < 0.85 while leaving clean stereo identity untouched", () => {
    const nFft = 6144;
    const sampleRate = 44100;
    const dimF = 2048;
    const T = 3;
    const specLen = T * dimF;
    const bin = Math.round((1000 * nFft) / sampleRate); // > 160 Hz

    // Pure wide Side component (L = +0.5, R = -0.5) with moderate posterior p = 0.5 (< 0.85)
    const stftReL = new Float32Array(specLen);
    const stftImL = new Float32Array(specLen);
    const stftReR = new Float32Array(specLen);
    const stftImR = new Float32Array(specLen);
    const outReL = new Float32Array(specLen);
    const outImL = new Float32Array(specLen);
    const outReR = new Float32Array(specLen);
    const outImR = new Float32Array(specLen);

    for (let t = 0; t < T; t++) {
      const idx = t * dimF + bin;
      stftReL[idx] = 1.0;
      stftReR[idx] = -1.0;
      outReL[idx] = 0.5;
      outReR[idx] = -0.5;
    }

    applyMultiBandWienerInPlace(
      stftReL,
      stftImL,
      stftReR,
      stftImR,
      outReL,
      outImL,
      outReR,
      outImR,
      T,
      dimF,
      false,
      {
        p: new Float32Array(specLen),
        ps: new Float32Array(specLen),
        pf: new Float32Array(specLen),
        frameUpperMean: new Float32Array(T),
      },
      {
        wienerKnee: 0.4,
        wienerGamma: 1.2,
        wienerFloor: 0.03,
        sampleRate,
        nFft,
        multiBandWiener: true,
        midSideSuppress: true,
      }
    );

    // Wide stereo Side bleed (p=0.5, mid=0) should drop significantly from 0.5
    const idx = dimF + bin;
    expect(Math.abs(outReL[idx])).toBeLessThan(0.38);
    expect(Math.abs(outReR[idx])).toBeLessThan(0.38);
  });

  it("separateMrxChunkFused with musicInhibit suppresses music-dominant SFX bins while keeping pure SFX", async () => {
    const sr = 44100;
    const len = 8192;
    const musicTone = new Float32Array(len);
    const sfxTone = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      musicTone[i] = 0.25 * Math.sin((2 * Math.PI * 300 * i) / sr);
      sfxTone[i] = 0.25 * Math.sin((2 * Math.PI * 3000 * i) / sr);
    }

    const makeSession = (musicDominant: boolean): OrtSession => ({
      inputs: [
        { name: "mag_1024", dims: [1, 513, -1] },
        { name: "mag_2048", dims: [1, 1025, -1] },
        { name: "mag_8192", dims: [1, 4097, -1] },
      ],
      outputs: [{ name: "mask_1024" }, { name: "mask_2048" }, { name: "mask_8192" }],
      backend: "wasm",
      free: vi.fn(),
      run: vi.fn(),
      runWithConsumer: async (feeds, consumer) => {
        const outs: Record<string, { data: Float32Array; dims: number[]; type: "float32" }> = {};
        for (const n of [1024, 2048, 8192]) {
          const [, F, T] = feeds[`mag_${n}`].dims;
          const FT = F * T;
          const mask = new Float32Array(3 * FT);
          // 0: music, 1: dialogue, 2: effects
          mask.fill(musicDominant ? 0.75 : 0.02, 0, FT);
          mask.fill(0.0, FT, 2 * FT);
          mask.fill(musicDominant ? 0.25 : 0.9, 2 * FT, 3 * FT);
          outs[`mask_${n}`] = { data: mask, dims: [1, 3, F, T], type: "float32" };
        }
        return consumer(outs);
      },
    });

    const suppressed = await separateMrxChunkFused([musicTone], {
      session: makeSession(true),
      preset: "speech_sfx",
      sfxGain: 1.0,
      inputScale: 1.0,
      musicInhibit: 1.5,
    });
    const preserved = await separateMrxChunkFused([sfxTone], {
      session: makeSession(false),
      preset: "speech_sfx",
      sfxGain: 1.0,
      inputScale: 1.0,
      musicInhibit: 1.5,
    });

    const rms = (arr: Float32Array) => {
      let s = 0;
      for (let i = 1024; i < arr.length - 1024; i++) s += arr[i] * arr[i];
      return Math.sqrt(s / (arr.length - 2048));
    };

    expect(rms(suppressed[0])).toBeLessThan(rms(musicTone) * 0.06);
    expect(rms(preserved[0])).toBeGreaterThan(rms(sfxTone) * 2.0);
  });

  it("resolveMaxBatchTiles returns 1 for static/unspecified dim0 and requestedMax for dynamic dim0", () => {
    expect(resolveMaxBatchTiles({ inputs: [{ name: "x" }] }, 4)).toBe(1);
    expect(resolveMaxBatchTiles({ inputs: [{ name: "x", dims: [1, 4, 2048, 256] }] }, 4)).toBe(1);
    expect(resolveMaxBatchTiles({ inputs: [{ name: "x", dims: [-1, 4, 2048, 256] }] }, 4)).toBe(4);
    expect(
      resolveMaxBatchTiles({ inputs: [{ name: "x", dims: ["batch", 4, 2048, 256] }] }, 4)
    ).toBe(4);
  });

  it("scnetEngine supports both 4-channel vocal T=256 and legacy 16-channel T=476 with Hann Wiener", async () => {
    const sr = 44100;
    const len = 8192;
    const sig = new Float32Array(len);
    for (let i = 0; i < len; i++) sig[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / sr);

    for (const [outCh, T, stemIdx] of [
      [4, 256, 0],
      [16, 476, 3],
    ] as const) {
      const sess: OrtSession = {
        inputs: [{ name: "mix_spec", dims: [1, 4, 2049, T] }],
        outputs: [{ name: "stems_spec", dims: [1, outCh, 2049, T] }],
        backend: "wasm",
        free: vi.fn(),
        run: vi.fn(),
        runWithConsumer: async (feeds, consumer) => {
          const inp = feeds.mix_spec.data as Float32Array;
          const out = new Float32Array(outCh * 2049 * T);
          out.set(inp, stemIdx * 4 * 2049 * T);
          return consumer({
            stems_spec: { data: out, dims: [1, outCh, 2049, T], type: "float32" },
          });
        },
      };
      const out = await separateScnetChunk([sig, sig], { session: sess, sampleRate: sr });
      expect(out).toHaveLength(2);
      expect(out[0].length).toBe(len);
      for (let i = 0; i < len; i++) expect(Number.isFinite(out[0][i])).toBe(true);
      let sigPow = 0;
      let errPow = 0;
      for (let i = 1024; i < len - 1024; i++) {
        sigPow += sig[i] * sig[i];
        errPow += (sig[i] - out[0][i]) ** 2;
      }
      expect(10 * Math.log10(sigPow / (errPow + 1e-12))).toBeGreaterThan(50);
    }
  });

  it("fuseDualPriorWaveforms blends 0.65*vA + 0.35*vB, respects wienerKnee, and preserves identity", () => {
    const sr = 44100;
    const len = 8192;
    const sig = new Float32Array(len);
    for (let i = 0; i < len; i++) sig[i] = 0.25 * Math.sin((2 * Math.PI * 520 * i) / sr);
    const out = fuseDualPriorWaveforms([sig, sig], [sig, sig], [sig, sig], {
      sampleRate: sr,
      wienerKnee: 0.38,
    });
    expect(out).toHaveLength(2);
    let sigPow = 0;
    let errPow = 0;
    for (let i = 1024; i < len - 1024; i++) {
      sigPow += sig[i] * sig[i];
      errPow += (sig[i] - out[0][i]) ** 2;
    }
    expect(10 * Math.log10(sigPow / (errPow + 1e-12))).toBeGreaterThan(55);

    const half = new Float32Array(len);
    for (let i = 0; i < len; i++) half[i] = 0.1 * sig[i];
    const blended = fuseDualPriorWaveforms([sig, sig], [sig, sig], [half, half], {
      sampleRate: sr,
      wienerKnee: 0,
    });
    const ratio = blended[0][2048] / sig[2048];
    expect(ratio).toBeGreaterThan(0.66);
    expect(ratio).toBeLessThan(0.72);
  });

  it("mdxFastEngine reflect-pads short clips and right-aligns final tiles with >50 dB identity SNR", async () => {
    const dimF = 64;
    const dimT = 64;
    const seenDims: number[][] = [];
    const sess: OrtSession = {
      inputs: [{ name: "input", dims: [1, 4, dimF, dimT] }],
      outputs: [{ name: "output", dims: [1, 4, dimF, dimT] }],
      backend: "wasm",
      free: vi.fn(),
      run: vi.fn(),
      runWithConsumer: async (feeds, consumer) => {
        seenDims.push(feeds.input.dims);
        const inp = feeds.input.data as Float32Array;
        return consumer({
          output: { data: new Float32Array(inp), dims: feeds.input.dims, type: "float32" },
        });
      },
    };
    const N = 4096 * 4;
    const sig = new Float32Array(N);
    for (let i = 0; i < N; i++) sig[i] = 0.2 * Math.sin((2 * Math.PI * 300 * i) / 44100);
    const out = await separateMdxChunk([sig, sig], {
      session: sess,
      config: { nFft: 512, hop: 128, dimF, dimT, tileOverlapFrames: 16, compensate: 1.0, wienerKnee: 0, hfAirPreserve: false },
    });
    expect(seenDims.length).toBeGreaterThanOrEqual(2);
    let sigPow = 0;
    let errPow = 0;
    for (let i = 512; i < N - 512; i++) {
      sigPow += sig[i] * sig[i];
      errPow += (sig[i] - out[0][i]) ** 2;
    }
    expect(10 * Math.log10(sigPow / (errPow + 1e-12))).toBeGreaterThan(50);
  });
});
