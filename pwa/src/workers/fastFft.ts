/**
 * Zero-allocation Float32 Radix-2 Real-FFT using M = N/2 complex packing.
 * Matches standard unnormalized forward DFT (X[k] = sum x[n] e^{-i2πkn/N})
 * and 1/N-scaled inverse DFT, yielding >= 120 dB SNR round-trip in pure Float32.
 */
export class FastRealFft {
  readonly n: number;
  readonly half: number;
  readonly bins: number;

  private readonly bitRev: Int32Array;
  private readonly cosHalf: Float32Array;
  private readonly sinHalf: Float32Array;
  private readonly cosFull: Float32Array;
  private readonly sinFull: Float32Array;
  private readonly workRe: Float32Array;
  private readonly workIm: Float32Array;

  constructor(n: number) {
    if (n < 16 || (n & (n - 1)) !== 0) {
      throw new Error(`FastRealFft requires power-of-two n >= 16 (got ${n})`);
    }
    this.n = n;
    const m = n >> 1;
    this.half = m;
    this.bins = m + 1;

    this.bitRev = new Int32Array(m);
    const bits = Math.round(Math.log2(m));
    for (let i = 0; i < m; i++) {
      let x = i;
      let rev = 0;
      for (let b = 0; b < bits; b++) {
        rev = (rev << 1) | (x & 1);
        x >>= 1;
      }
      this.bitRev[i] = rev;
    }

    this.cosHalf = new Float32Array(m >> 1);
    this.sinHalf = new Float32Array(m >> 1);
    const stepM = (Math.PI * 2) / m;
    for (let k = 0; k < m >> 1; k++) {
      this.cosHalf[k] = Math.cos(stepM * k);
      this.sinHalf[k] = Math.sin(stepM * k);
    }

    this.cosFull = new Float32Array(m);
    this.sinFull = new Float32Array(m);
    const stepN = (Math.PI * 2) / n;
    for (let k = 0; k < m; k++) {
      this.cosFull[k] = Math.cos(stepN * k);
      this.sinFull[k] = Math.sin(stepN * k);
    }

    this.workRe = new Float32Array(m);
    this.workIm = new Float32Array(m);
  }

  private transformHalfInPlace(inverseDir: boolean): void {
    const m = this.half;
    const re = this.workRe;
    const im = this.workIm;
    const bitRev = this.bitRev;

    // Bit-reversal swap then trivial radix-2 & radix-4 stages (no trig lookups)
    for (let i = 0; i < m; i++) {
      const j = bitRev[i];
      if (i < j) {
        const tr = re[i];
        re[i] = re[j];
        re[j] = tr;
        const ti = im[i];
        im[i] = im[j];
        im[j] = ti;
      }
    }

    // Pass size=2 (trivial twiddle = 1)
    for (let i = 0; i < m; i += 2) {
      const ar = re[i], ai = im[i];
      const br = re[i + 1], bi = im[i + 1];
      re[i] = ar + br;
      im[i] = ai + bi;
      re[i + 1] = ar - br;
      im[i + 1] = ai - bi;
    }

    // Pass size=4 (trivial twiddles: j=0 -> 1, j=1 -> -i / +i)
    const dirSign = inverseDir ? 1 : -1;
    if (m >= 4) {
      for (let i = 0; i < m; i += 4) {
        const i1 = i + 1, i2 = i + 2, i3 = i + 3;
        const t0r = re[i2], t0i = im[i2];
        re[i2] = re[i] - t0r;
        im[i2] = im[i] - t0i;
        re[i] += t0r;
        im[i] += t0i;

        // j=1: W = dirSign * i -> (or + i*oi) * (dirSign*i) = (-dirSign*oi) + i*(dirSign*or)
        const r3 = re[i3], im3 = im[i3];
        const t1r = -dirSign * im3;
        const t1i = dirSign * r3;
        re[i3] = re[i1] - t1r;
        im[i3] = im[i1] - t1i;
        re[i1] += t1r;
        im[i1] += t1i;
      }
    }

    const cosT = this.cosHalf;
    const sinT = this.sinHalf;

    for (let size = 8, halfSize = 4; size <= m; halfSize = size, size <<= 1) {
      const tableStep = m / size;
      for (let i = 0; i < m; i += size) {
        // j = 0: twiddle = 1
        {
          const evenIdx = i;
          const oddIdx = i + halfSize;
          const or = re[oddIdx], oi = im[oddIdx];
          re[oddIdx] = re[evenIdx] - or;
          im[oddIdx] = im[evenIdx] - oi;
          re[evenIdx] += or;
          im[evenIdx] += oi;
        }
        for (let j = 1, twIdx = tableStep; j < halfSize; j++, twIdx += tableStep) {
          const wr = cosT[twIdx];
          const wi = dirSign * sinT[twIdx];
          const evenIdx = i + j;
          const oddIdx = evenIdx + halfSize;
          const or = re[oddIdx];
          const oi = im[oddIdx];
          const tRe = or * wr - oi * wi;
          const tIm = or * wi + oi * wr;
          re[oddIdx] = re[evenIdx] - tRe;
          im[oddIdx] = im[evenIdx] - tIm;
          re[evenIdx] += tRe;
          im[evenIdx] += tIm;
        }
      }
    }
  }

  /**
   * Forward real FFT: writes (n/2 + 1) bins into outRe and outIm with zero heap allocations.
   */
  forward(timeFrame: Float32Array, outRe: Float32Array, outIm: Float32Array): void {
    const m = this.half;
    const wRe = this.workRe;
    const wIm = this.workIm;

    for (let k = 0; k < m; k++) {
      const idx = k << 1;
      wRe[k] = timeFrame[idx];
      wIm[k] = timeFrame[idx + 1];
    }

    this.transformHalfInPlace(false);

    const z0Re = wRe[0];
    const z0Im = wIm[0];
    outRe[0] = z0Re + z0Im;
    outIm[0] = 0;
    outRe[m] = z0Re - z0Im;
    outIm[m] = 0;

    const cosFull = this.cosFull;
    const sinFull = this.sinFull;
    const limit = m >> 1;

    for (let k = 1; k <= limit; k++) {
      const mk = m - k;
      const aRe = wRe[k];
      const aIm = wIm[k];
      const bRe = wRe[mk];
      const bIm = wIm[mk];

      const evenRe = 0.5 * (aRe + bRe);
      const evenIm = 0.5 * (aIm - bIm);
      const oddRe = 0.5 * (aIm + bIm);
      const oddIm = 0.5 * (bRe - aRe);

      const wr = cosFull[k];
      const wi = -sinFull[k];
      const twRe = oddRe * wr - oddIm * wi;
      const twIm = oddRe * wi + oddIm * wr;

      outRe[k] = evenRe + twRe;
      outIm[k] = evenIm + twIm;

      if (mk !== k) {
        outRe[mk] = evenRe - twRe;
        outIm[mk] = -evenIm + twIm;
      }
    }
  }

  /**
   * Inverse real FFT: consumes (n/2 + 1) bins and writes n real samples (1/n scaled) into outTime.
   */
  inverse(inRe: Float32Array, inIm: Float32Array, outTime: Float32Array): void {
    const m = this.half;
    const wRe = this.workRe;
    const wIm = this.workIm;

    wRe[0] = 0.5 * (inRe[0] + inRe[m]);
    wIm[0] = 0.5 * (inRe[0] - inRe[m]);

    const cosFull = this.cosFull;
    const sinFull = this.sinFull;
    const limit = m >> 1;

    for (let k = 1; k <= limit; k++) {
      const mk = m - k;
      const aRe = inRe[k];
      const aIm = inIm[k];
      const bRe = inRe[mk];
      const bIm = inIm[mk];

      // X_even = 0.5*(X[k] + conj(X[m-k])), X_odd = 0.5*exp(+i2πk/N)*(X[k] - conj(X[m-k]))
      const evenRe = 0.5 * (aRe + bRe);
      const evenIm = 0.5 * (aIm - bIm);
      const diffRe = 0.5 * (aRe - bRe);
      const diffIm = 0.5 * (aIm + bIm);

      const wr = cosFull[k];
      const wi = sinFull[k];
      const oddRe = diffRe * wr - diffIm * wi;
      const oddIm = diffRe * wi + diffIm * wr;

      // Z[k] = X_even + i * X_odd = (evenRe - oddIm) + i*(evenIm + oddRe)
      wRe[k] = evenRe - oddIm;
      wIm[k] = evenIm + oddRe;

      if (mk !== k) {
        // Conjugate-flipped at m-k:
        // diff(m-k) = -diffRe + i*diffIm, exp(+i2π(m-k)/N) = -wr + i*wi
        // Simplifies cleanly: X_even(m-k) = (evenRe - i*evenIm), i*X_odd(m-k) = (oddIm + i*oddRe)
        wRe[mk] = evenRe + oddIm;
        wIm[mk] = -evenIm + oddRe;
      }
    }

    this.transformHalfInPlace(true);

    const invM = 1 / m;
    for (let k = 0; k < m; k++) {
      const idx = k << 1;
      outTime[idx] = wRe[k] * invM;
      outTime[idx + 1] = wIm[k] * invM;
    }
  }
}

const fftInstanceCache = new Map<number, FastRealFft>();

export function getFastRealFft(n: number): FastRealFft {
  let cached = fftInstanceCache.get(n);
  if (!cached) {
    cached = new FastRealFft(n);
    fftInstanceCache.set(n, cached);
  }
  return cached;
}

export function clearFastFftCache(): void {
  fftInstanceCache.clear();
}
