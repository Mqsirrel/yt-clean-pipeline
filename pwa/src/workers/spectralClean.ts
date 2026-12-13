import type { OrtSession } from "./ortSession.ts";

export interface MultiBandWienerOptions {
  wienerKnee: number;
  wienerGamma: number;
  wienerFloor: number;
  sampleRate: number;
  nFft: number;
  multiBandWiener: boolean;
  midSideSuppress: boolean;
}

export interface MultiBandWienerBuffers {
  p: Float32Array;
  ps: Float32Array;
  pf: Float32Array;
  frameUpperMean: Float32Array;
}

export function createWienerBuffers(T: number, dimF: number): MultiBandWienerBuffers {
  const len = T * dimF;
  return {
    p: new Float32Array(len),
    ps: new Float32Array(len),
    pf: new Float32Array(len),
    frameUpperMean: new Float32Array(T),
  };
}

interface BandTable {
  knee: Float32Array;
  gamma: Float32Array;
  oneMinusFloor: Float32Array;
  floor: Float32Array;
  hz: Float32Array;
}

const bandTableCache = new Map<string, BandTable>();

export function clearSpectralCleanCache(): void {
  bandTableCache.clear();
}

function getBandTable(
  dimF: number,
  opts: MultiBandWienerOptions
): BandTable {
  const { nFft, sampleRate, wienerKnee, wienerGamma, wienerFloor, multiBandWiener } = opts;
  const key = `${nFft}:${dimF}:${sampleRate}:${wienerKnee}:${wienerGamma}:${wienerFloor}:${multiBandWiener ? 1 : 0}`;
  let table = bandTableCache.get(key);
  if (table) return table;

  if (bandTableCache.size >= 16) {
    bandTableCache.clear();
  }

  const knee = new Float32Array(dimF);
  const gamma = new Float32Array(dimF);
  const floor = new Float32Array(dimF);
  const oneMinusFloor = new Float32Array(dimF);
  const hz = new Float32Array(dimF);

  const binHz = nFft > 0 ? sampleRate / nFft : 0;
  for (let f = 0; f < dimF; f++) {
    const freq = f * binHz;
    hz[f] = freq;
    let k = wienerKnee;
    let g = wienerGamma;
    let fl = wienerFloor;

    if (multiBandWiener && wienerKnee > 0 && binHz > 0) {
      if (freq < 95) {
        k = Math.max(wienerKnee, 0.62);
        g = Math.max(wienerGamma, 1.55);
        fl = Math.min(wienerFloor, 0.004);
      } else if (freq < 3800) {
        k = wienerKnee;
        g = wienerGamma;
        fl = Math.min(wienerFloor, 0.014);
      } else if (freq < 10000) {
        k = Math.min(0.6, wienerKnee * 1.25);
        g = wienerGamma * 1.2;
        fl = Math.min(wienerFloor, 0.007);
      } else {
        k = Math.min(0.65, wienerKnee * 1.35);
        g = wienerGamma * 1.25;
        fl = Math.min(wienerFloor, 0.005);
      }
    }

    knee[f] = k;
    gamma[f] = g;
    floor[f] = fl;
    oneMinusFloor[f] = 1 - fl;
  }

  table = { knee, gamma, floor, oneMinusFloor, hz };
  bandTableCache.set(key, table);
  return table;
}

/**
 * Compute smoothed vocal posterior probabilities and apply a 4-band formant-aware
 * Wiener suppressor + music-conditioned Mid/Side stereo suppressor in-place.
 */
export function applyMultiBandWienerInPlace(
  stftReL: Float32Array,
  stftImL: Float32Array,
  stftReR: Float32Array | null,
  stftImR: Float32Array | null,
  outReL: Float32Array,
  outImL: Float32Array,
  outReR: Float32Array | null,
  outImR: Float32Array | null,
  T: number,
  dimF: number,
  isMono: boolean,
  buffers: MultiBandWienerBuffers,
  opts: MultiBandWienerOptions
): void {
  const specLen = T * dimF;
  const { p, ps, pf, frameUpperMean } = buffers;

  if (isMono) {
    for (let idx = 0; idx < specLen; idx++) {
      const vr = outReL[idx];
      const vi = outImL[idx];
      const mr = stftReL[idx] - vr;
      const mi = stftImL[idx] - vi;
      const vp = vr * vr + vi * vi;
      const mp = mr * mr + mi * mi;
      p[idx] = vp / (vp + mp + 1e-10);
    }
  } else {
    for (let idx = 0; idx < specLen; idx++) {
      const vlr = outReL[idx];
      const vli = outImL[idx];
      const vrr = outReR![idx];
      const vri = outImR![idx];
      const mlr = stftReL[idx] - vlr;
      const mli = stftImL[idx] - vli;
      const mrr = stftReR![idx] - vrr;
      const mri = stftImR![idx] - vri;
      const vp = 0.5 * (vlr * vlr + vli * vli + vrr * vrr + vri * vri);
      const mp = 0.5 * (mlr * mlr + mli * mli + mrr * mrr + mri * mri);
      p[idx] = vp / (vp + mp + 1e-10);
    }
  }

  // 3-frame temporal smoothing [0.2, 0.6, 0.2] to avoid musical noise & protect transients
  if (T >= 3) {
    ps.set(p.subarray(0, dimF), 0);
    for (let t = 1; t < T - 1; t++) {
      const prev = (t - 1) * dimF;
      const cur = t * dimF;
      const next = (t + 1) * dimF;
      for (let f = 0; f < dimF; f++) {
        ps[cur + f] = 0.2 * p[prev + f] + 0.6 * p[cur + f] + 0.2 * p[next + f];
      }
    }
    const last = (T - 1) * dimF;
    ps.set(p.subarray(last, last + dimF), last);
  } else {
    ps.set(p.subarray(0, specLen), 0);
  }

  // 3-bin frequency smoothing [0.15, 0.7, 0.15] + 4-band Posterior Wiener + Mid/Side cleanup
  const upperStartBin = Math.floor(dimF * 0.62);
  const upperCount = Math.max(1, dimF - upperStartBin);
  const applyMask = opts.wienerKnee > 0;
  const applyMidSide = !isMono && opts.midSideSuppress && outReR !== null && outImR !== null;
  const bandTable = getBandTable(dimF, opts);
  const { knee, gamma, floor, oneMinusFloor, hz } = bandTable;

  for (let t = 0; t < T; t++) {
    const base = t * dimF;
    pf[base] = ps[base];
    if (dimF > 2) {
      for (let f = 1; f < dimF - 1; f++) {
        const idx = base + f;
        pf[idx] = 0.15 * ps[idx - 1] + 0.7 * ps[idx] + 0.15 * ps[idx + 1];
      }
    }
    if (dimF > 1) {
      pf[base + dimF - 1] = ps[base + dimF - 1];
    }

    let upperSum = 0;
    for (let f = 0; f < dimF; f++) {
      const idx = base + f;
      const val = pf[idx];
      if (f >= upperStartBin) {
        upperSum += val;
      }

      if (applyMask) {
        const bandKnee = knee[f];
        if (val < bandKnee) {
          const ratio = val <= 0 ? 0 : val / bandKnee;
          let g = floor[f] + oneMinusFloor[f] * Math.pow(ratio, gamma[f]);

          // Anisotropic 2D Harmonic-Percussive residual scrubber on low-confidence bins:
          // Targets surviving percussive transients (narrow in time) & harmonic drones (narrow in freq).
          if (val < 0.42 && t >= 1 && t < T - 1 && f >= 2 && f < dimF - 2) {
            const tAvg = 0.5 * (ps[(t - 1) * dimF + f] + ps[(t + 1) * dimF + f]);
            const fAvg = 0.25 * (ps[idx - 2] + ps[idx - 1] + ps[idx + 1] + ps[idx + 2]);
            const anisoDiff = Math.abs(tAvg - fAvg);
            if (anisoDiff > 0.08) {
              const scrub = Math.max(0.45, 1.0 - anisoDiff * 1.4);
              g *= scrub;
            }
          }

          outReL[idx] *= g;
          outImL[idx] *= g;
          if (outReR && outImR) {
            outReR[idx] *= g;
            outImR[idx] *= g;
          }
        }
      }

      if (applyMidSide && hz[f] >= 160 && val < 0.85) {
        const vlr = outReL[idx];
        const vli = outImL[idx];
        const vrr = outReR![idx];
        const vri = outImR![idx];
        const midRe = 0.5 * (vlr + vrr);
        const midIm = 0.5 * (vli + vri);
        let sideRe = 0.5 * (vlr - vrr);
        let sideIm = 0.5 * (vli - vri);
        const midPow = midRe * midRe + midIm * midIm;
        const sidePow = sideRe * sideRe + sideIm * sideIm;
        const msCoh = midPow / (midPow + sidePow + 1e-10);
        const sideGain = 1 - (1 - Math.max(0, val) / 0.85) * (1 - msCoh) * 0.72;
        sideRe *= sideGain;
        sideIm *= sideGain;
        outReL[idx] = midRe + sideRe;
        outImL[idx] = midIm + sideIm;
        outReR![idx] = midRe - sideRe;
        outImR![idx] = midIm - sideIm;
      }
    }
    frameUpperMean[t] = upperSum / upperCount;
  }
}

/**
 * Determine safe tile batch size from ONNX session batch dimension metadata.
 * Static dim0 === 1 forces single-tile dispatches for strict compatibility.
 */
export function resolveMaxBatchTiles(
  session: Pick<OrtSession, "inputs">,
  requestedMax: number
): number {
  const dim0 = session.inputs?.[0]?.dims?.[0];
  if (dim0 === -1 || typeof dim0 === "string") {
    return Math.max(1, requestedMax);
  }
  return 1;
}
