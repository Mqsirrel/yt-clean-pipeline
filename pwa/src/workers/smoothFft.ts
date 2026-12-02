/**
 * Zero-allocation Float32 Mixed-Radix Real-FFT for smooth sizes n = 2^a * 3^b * 5^c (even n >= 2).
 * Packs even/odd samples into a half-length Stockham auto-sort complex FFT (size m = n / 2)
 * with precomputed twiddle tables, matching FastRealFft's unnormalized forward and 1/n-scaled inverse API.
 */

export interface RealFftLike {
  readonly n: number;
  readonly bins: number;
  forward(timeFrame: Float32Array, outRe: Float32Array, outIm: Float32Array): void;
  inverse(inRe: Float32Array, inIm: Float32Array, outTime: Float32Array): void;
}

interface StockhamStage {
  radix: 2 | 3 | 4 | 5;
  stride: number;
  rem: number;
  // Flat [s * (radix - 1) + (u - 1)] twiddle table for forward (cos, +sin; negated on inverse)
  cosTw: Float32Array;
  sinTw: Float32Array;
}

function factorSmoothRadices(m: number): Array<2 | 3 | 4 | 5> {
  if (!Number.isInteger(m) || m < 1) {
    throw new Error(`SmoothRealFft requires even n >= 2`);
  }
  const radices: Array<2 | 3 | 4 | 5> = [];
  let rem = m;
  while (rem % 4 === 0) {
    radices.push(4);
    rem /= 4;
  }
  while (rem % 2 === 0) {
    radices.push(2);
    rem /= 2;
  }
  while (rem % 3 === 0) {
    radices.push(3);
    rem /= 3;
  }
  while (rem % 5 === 0) {
    radices.push(5);
    rem /= 5;
  }
  if (rem !== 1) {
    throw new Error(`SmoothRealFft size must factor into 2^a * 3^b * 5^c (got half-size residual ${rem})`);
  }
  return radices;
}

export function isSmoothSize(n: number): boolean {
  if (!Number.isInteger(n) || n < 2 || (n & 1) !== 0) return false;
  let rem = n >> 1;
  while (rem % 2 === 0) rem /= 2;
  while (rem % 3 === 0) rem /= 3;
  while (rem % 5 === 0) rem /= 5;
  return rem === 1;
}

const COS_2PI_3 = -0.5;
const SIN_2PI_3 = Math.sqrt(3) * 0.5;
const COS_2PI_5 = Math.cos((2 * Math.PI) / 5);
const SIN_2PI_5 = Math.sin((2 * Math.PI) / 5);
const COS_4PI_5 = Math.cos((4 * Math.PI) / 5);
const SIN_4PI_5 = Math.sin((4 * Math.PI) / 5);

export class SmoothRealFft implements RealFftLike {
  readonly n: number;
  readonly half: number;
  readonly bins: number;

  private readonly stages: StockhamStage[];
  private readonly cosFull: Float32Array;
  private readonly sinFull: Float32Array;
  private readonly bufARe: Float32Array;
  private readonly bufAIm: Float32Array;
  private readonly bufBRe: Float32Array;
  private readonly bufBIm: Float32Array;

  constructor(n: number) {
    if (!Number.isInteger(n) || n < 2 || (n & 1) !== 0) {
      throw new Error(`SmoothRealFft requires even n >= 2 (got ${n})`);
    }
    const m = n >> 1;
    const radices = factorSmoothRadices(m);

    this.n = n;
    this.half = m;
    this.bins = m + 1;

    this.stages = [];
    let stride = 1;
    for (const r of radices) {
      const rem = m / (r * stride);
      const span = r * stride;
      const numTw = r - 1;
      const cosTw = new Float32Array(stride * numTw);
      const sinTw = new Float32Array(stride * numTw);
      const step = (2 * Math.PI) / span;
      for (let s = 0; s < stride; s++) {
        for (let u = 1; u < r; u++) {
          const angle = step * u * s;
          const idx = s * numTw + (u - 1);
          cosTw[idx] = Math.cos(angle);
          sinTw[idx] = Math.sin(angle);
        }
      }
      this.stages.push({ radix: r, stride, rem, cosTw, sinTw });
      stride *= r;
    }

    this.cosFull = new Float32Array(m);
    this.sinFull = new Float32Array(m);
    const stepN = (Math.PI * 2) / n;
    for (let k = 0; k < m; k++) {
      this.cosFull[k] = Math.cos(stepN * k);
      this.sinFull[k] = Math.sin(stepN * k);
    }

    this.bufARe = new Float32Array(m);
    this.bufAIm = new Float32Array(m);
    this.bufBRe = new Float32Array(m);
    this.bufBIm = new Float32Array(m);
  }

  /**
   * Executes Stockham mixed-radix complex FFT on bufARe/bufAIm; returns buffer index (0 -> A, 1 -> B)
   * holding the final result so callers can read with zero extra copy.
   */
  private runComplexHalf(inverseDir: boolean): 0 | 1 {
    const dirSign = inverseDir ? 1 : -1;
    let inRe = this.bufARe;
    let inIm = this.bufAIm;
    let outRe = this.bufBRe;
    let outIm = this.bufBIm;
    let outIsB: 0 | 1 = 0;

    for (let stIdx = 0; stIdx < this.stages.length; stIdx++) {
      const st = this.stages[stIdx];
      const { radix, stride, rem, cosTw, sinTw } = st;

      if (radix === 2) {
        for (let p = 0; p < rem; p++) {
          const inBase0 = p * stride;
          const inBase1 = (rem + p) * stride;
          const outBase0 = p * 2 * stride;
          const outBase1 = outBase0 + stride;
          // s = 0 (unit twiddle: no complex multiply)
          {
            const aRe = inRe[inBase0], aIm = inIm[inBase0];
            const bRe = inRe[inBase1], bIm = inIm[inBase1];
            outRe[outBase0] = aRe + bRe;
            outIm[outBase0] = aIm + bIm;
            outRe[outBase1] = aRe - bRe;
            outIm[outBase1] = aIm - bIm;
          }
          for (let s = 1; s < stride; s++) {
            const aRe = inRe[inBase0 + s];
            const aIm = inIm[inBase0 + s];
            const bReRaw = inRe[inBase1 + s];
            const bImRaw = inIm[inBase1 + s];
            const wr = cosTw[s];
            const wi = dirSign * sinTw[s];
            const bRe = bReRaw * wr - bImRaw * wi;
            const bIm = bReRaw * wi + bImRaw * wr;
            outRe[outBase0 + s] = aRe + bRe;
            outIm[outBase0 + s] = aIm + bIm;
            outRe[outBase1 + s] = aRe - bRe;
            outIm[outBase1 + s] = aIm - bIm;
          }
        }
      } else if (radix === 4) {
        const rem2 = rem * 2;
        const rem3 = rem * 3;
        for (let p = 0; p < rem; p++) {
          const ib0 = p * stride;
          const ib1 = (rem + p) * stride;
          const ib2 = (rem2 + p) * stride;
          const ib3 = (rem3 + p) * stride;
          const ob0 = p * 4 * stride;
          const ob1 = ob0 + stride;
          const ob2 = ob1 + stride;
          const ob3 = ob2 + stride;
          // s = 0 (unit twiddles)
          {
            const x0r = inRe[ib0], x0i = inIm[ib0];
            const x1r = inRe[ib1], x1i = inIm[ib1];
            const x2r = inRe[ib2], x2i = inIm[ib2];
            const x3r = inRe[ib3], x3i = inIm[ib3];
            const t0r = x0r + x2r, t0i = x0i + x2i;
            const t1r = x0r - x2r, t1i = x0i - x2i;
            const t2r = x1r + x3r, t2i = x1i + x3i;
            const d3r = x1r - x3r, d3i = x1i - x3i;
            const t3r = -dirSign * d3i, t3i = dirSign * d3r;
            outRe[ob0] = t0r + t2r; outIm[ob0] = t0i + t2i;
            outRe[ob1] = t1r + t3r; outIm[ob1] = t1i + t3i;
            outRe[ob2] = t0r - t2r; outIm[ob2] = t0i - t2i;
            outRe[ob3] = t1r - t3r; outIm[ob3] = t1i - t3i;
          }
          for (let s = 1; s < stride; s++) {
            const x0r = inRe[ib0 + s];
            const x0i = inIm[ib0 + s];
            const x1rRaw = inRe[ib1 + s];
            const x1iRaw = inIm[ib1 + s];
            const x2rRaw = inRe[ib2 + s];
            const x2iRaw = inIm[ib2 + s];
            const x3rRaw = inRe[ib3 + s];
            const x3iRaw = inIm[ib3 + s];
            const twBase = s * 3;
            const w1r = cosTw[twBase], w1i = dirSign * sinTw[twBase];
            const w2r = cosTw[twBase + 1], w2i = dirSign * sinTw[twBase + 1];
            const w3r = cosTw[twBase + 2], w3i = dirSign * sinTw[twBase + 2];
            const x1r = x1rRaw * w1r - x1iRaw * w1i, x1i = x1rRaw * w1i + x1iRaw * w1r;
            const x2r = x2rRaw * w2r - x2iRaw * w2i, x2i = x2rRaw * w2i + x2iRaw * w2r;
            const x3r = x3rRaw * w3r - x3iRaw * w3i, x3i = x3rRaw * w3i + x3iRaw * w3r;
            const t0r = x0r + x2r;
            const t0i = x0i + x2i;
            const t1r = x0r - x2r;
            const t1i = x0i - x2i;
            const t2r = x1r + x3r;
            const t2i = x1i + x3i;
            const d3r = x1r - x3r;
            const d3i = x1i - x3i;
            const t3r = -dirSign * d3i;
            const t3i = dirSign * d3r;

            outRe[ob0 + s] = t0r + t2r;
            outIm[ob0 + s] = t0i + t2i;
            outRe[ob1 + s] = t1r + t3r;
            outIm[ob1 + s] = t1i + t3i;
            outRe[ob2 + s] = t0r - t2r;
            outIm[ob2 + s] = t0i - t2i;
            outRe[ob3 + s] = t1r - t3r;
            outIm[ob3 + s] = t1i - t3i;
          }
        }
      } else if (radix === 3) {
        const rem2 = rem * 2;
        const s3 = dirSign * SIN_2PI_3;
        for (let p = 0; p < rem; p++) {
          const ib0 = p * stride;
          const ib1 = (rem + p) * stride;
          const ib2 = (rem2 + p) * stride;
          const ob0 = p * 3 * stride;
          const ob1 = ob0 + stride;
          const ob2 = ob1 + stride;
          // s = 0 (unit twiddles)
          {
            const x0r = inRe[ib0], x0i = inIm[ib0];
            const x1r = inRe[ib1], x1i = inIm[ib1];
            const x2r = inRe[ib2], x2i = inIm[ib2];
            const sumR = x1r + x2r, sumI = x1i + x2i;
            const difR = x1r - x2r, difI = x1i - x2i;
            const midR = x0r + COS_2PI_3 * sumR, midI = x0i + COS_2PI_3 * sumI;
            const rotR = -s3 * difI, rotI = s3 * difR;
            outRe[ob0] = x0r + sumR; outIm[ob0] = x0i + sumI;
            outRe[ob1] = midR + rotR; outIm[ob1] = midI + rotI;
            outRe[ob2] = midR - rotR; outIm[ob2] = midI - rotI;
          }
          for (let s = 1; s < stride; s++) {
            const x0r = inRe[ib0 + s];
            const x0i = inIm[ib0 + s];
            const x1rRaw = inRe[ib1 + s];
            const x1iRaw = inIm[ib1 + s];
            const x2rRaw = inRe[ib2 + s];
            const x2iRaw = inIm[ib2 + s];
            const twBase = s * 2;
            const w1r = cosTw[twBase], w1i = dirSign * sinTw[twBase];
            const w2r = cosTw[twBase + 1], w2i = dirSign * sinTw[twBase + 1];
            const x1r = x1rRaw * w1r - x1iRaw * w1i, x1i = x1rRaw * w1i + x1iRaw * w1r;
            const x2r = x2rRaw * w2r - x2iRaw * w2i, x2i = x2rRaw * w2i + x2iRaw * w2r;
            const sumR = x1r + x2r;
            const sumI = x1i + x2i;
            const difR = x1r - x2r;
            const difI = x1i - x2i;
            const midR = x0r + COS_2PI_3 * sumR;
            const midI = x0i + COS_2PI_3 * sumI;
            const rotR = -s3 * difI;
            const rotI = s3 * difR;

            outRe[ob0 + s] = x0r + sumR;
            outIm[ob0 + s] = x0i + sumI;
            outRe[ob1 + s] = midR + rotR;
            outIm[ob1 + s] = midI + rotI;
            outRe[ob2 + s] = midR - rotR;
            outIm[ob2 + s] = midI - rotI;
          }
        }
      } else {
        // radix === 5
        const rem2 = rem * 2;
        const rem3 = rem * 3;
        const rem4 = rem * 4;
        const s1 = dirSign * SIN_2PI_5;
        const s2 = dirSign * SIN_4PI_5;
        for (let p = 0; p < rem; p++) {
          const ib0 = p * stride;
          const ib1 = (rem + p) * stride;
          const ib2 = (rem2 + p) * stride;
          const ib3 = (rem3 + p) * stride;
          const ib4 = (rem4 + p) * stride;
          const ob0 = p * 5 * stride;
          const ob1 = ob0 + stride;
          const ob2 = ob1 + stride;
          const ob3 = ob2 + stride;
          const ob4 = ob3 + stride;
          // s = 0 (unit twiddles)
          {
            const x0r = inRe[ib0], x0i = inIm[ib0];
            const x1r = inRe[ib1], x1i = inIm[ib1];
            const x2r = inRe[ib2], x2i = inIm[ib2];
            const x3r = inRe[ib3], x3i = inIm[ib3];
            const x4r = inRe[ib4], x4i = inIm[ib4];
            const a1r = x1r + x4r, a1i = x1i + x4i;
            const b1r = x1r - x4r, b1i = x1i - x4i;
            const a2r = x2r + x3r, a2i = x2i + x3i;
            const b2r = x2r - x3r, b2i = x2i - x3i;
            outRe[ob0] = x0r + a1r + a2r;
            outIm[ob0] = x0i + a1i + a2i;
            const r1r = x0r + COS_2PI_5 * a1r + COS_4PI_5 * a2r;
            const r1i = x0i + COS_2PI_5 * a1i + COS_4PI_5 * a2i;
            const i1r = -(s1 * b1i + s2 * b2i), i1i = s1 * b1r + s2 * b2r;
            outRe[ob1] = r1r + i1r; outIm[ob1] = r1i + i1i;
            outRe[ob4] = r1r - i1r; outIm[ob4] = r1i - i1i;
            const r2r = x0r + COS_4PI_5 * a1r + COS_2PI_5 * a2r;
            const r2i = x0i + COS_4PI_5 * a1i + COS_2PI_5 * a2i;
            const i2r = -(s2 * b1i - s1 * b2i), i2i = s2 * b1r - s1 * b2r;
            outRe[ob2] = r2r + i2r; outIm[ob2] = r2i + i2i;
            outRe[ob3] = r2r - i2r; outIm[ob3] = r2i - i2i;
          }
          for (let s = 1; s < stride; s++) {
            const x0r = inRe[ib0 + s];
            const x0i = inIm[ib0 + s];
            const x1rRaw = inRe[ib1 + s], x1iRaw = inIm[ib1 + s];
            const x2rRaw = inRe[ib2 + s], x2iRaw = inIm[ib2 + s];
            const x3rRaw = inRe[ib3 + s], x3iRaw = inIm[ib3 + s];
            const x4rRaw = inRe[ib4 + s], x4iRaw = inIm[ib4 + s];
            const twBase = s * 4;
            const w1r = cosTw[twBase], w1i = dirSign * sinTw[twBase];
            const w2r = cosTw[twBase + 1], w2i = dirSign * sinTw[twBase + 1];
            const w3r = cosTw[twBase + 2], w3i = dirSign * sinTw[twBase + 2];
            const w4r = cosTw[twBase + 3], w4i = dirSign * sinTw[twBase + 3];
            const x1r = x1rRaw * w1r - x1iRaw * w1i, x1i = x1rRaw * w1i + x1iRaw * w1r;
            const x2r = x2rRaw * w2r - x2iRaw * w2i, x2i = x2rRaw * w2i + x2iRaw * w2r;
            const x3r = x3rRaw * w3r - x3iRaw * w3i, x3i = x3rRaw * w3i + x3iRaw * w3r;
            const x4r = x4rRaw * w4r - x4iRaw * w4i, x4i = x4rRaw * w4i + x4iRaw * w4r;
            const a1r = x1r + x4r, a1i = x1i + x4i;
            const b1r = x1r - x4r, b1i = x1i - x4i;
            const a2r = x2r + x3r, a2i = x2i + x3i;
            const b2r = x2r - x3r, b2i = x2i - x3i;

            outRe[ob0 + s] = x0r + a1r + a2r;
            outIm[ob0 + s] = x0i + a1i + a2i;

            const r1r = x0r + COS_2PI_5 * a1r + COS_4PI_5 * a2r;
            const r1i = x0i + COS_2PI_5 * a1i + COS_4PI_5 * a2i;
            const i1r = -(s1 * b1i + s2 * b2i);
            const i1i = s1 * b1r + s2 * b2r;
            outRe[ob1 + s] = r1r + i1r;
            outIm[ob1 + s] = r1i + i1i;
            outRe[ob4 + s] = r1r - i1r;
            outIm[ob4 + s] = r1i - i1i;

            const r2r = x0r + COS_4PI_5 * a1r + COS_2PI_5 * a2r;
            const r2i = x0i + COS_4PI_5 * a1i + COS_2PI_5 * a2i;
            const i2r = -(s2 * b1i - s1 * b2i);
            const i2i = s2 * b1r - s1 * b2r;
            outRe[ob2 + s] = r2r + i2r;
            outIm[ob2 + s] = r2i + i2i;
            outRe[ob3 + s] = r2r - i2r;
            outIm[ob3 + s] = r2i - i2i;
          }
        }
      }

      const tmpRe = inRe;
      const tmpIm = inIm;
      inRe = outRe;
      inIm = outIm;
      outRe = tmpRe;
      outIm = tmpIm;
      outIsB = outIsB === 0 ? 1 : 0;
    }

    return outIsB;
  }

  forward(timeFrame: Float32Array, outRe: Float32Array, outIm: Float32Array): void {
    const m = this.half;
    const inRe = this.bufARe;
    const inIm = this.bufAIm;
    for (let k = 0; k < m; k++) {
      const idx = k << 1;
      inRe[k] = timeFrame[idx];
      inIm[k] = timeFrame[idx + 1];
    }

    const resBuf = this.runComplexHalf(false);
    const wRe = resBuf === 0 ? this.bufARe : this.bufBRe;
    const wIm = resBuf === 0 ? this.bufAIm : this.bufBIm;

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

  inverse(inRe: Float32Array, inIm: Float32Array, outTime: Float32Array): void {
    const m = this.half;
    const wRe = this.bufARe;
    const wIm = this.bufAIm;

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

      const evenRe = 0.5 * (aRe + bRe);
      const evenIm = 0.5 * (aIm - bIm);
      const diffRe = 0.5 * (aRe - bRe);
      const diffIm = 0.5 * (aIm + bIm);

      const wr = cosFull[k];
      const wi = sinFull[k];
      const oddRe = diffRe * wr - diffIm * wi;
      const oddIm = diffRe * wi + diffIm * wr;

      wRe[k] = evenRe - oddIm;
      wIm[k] = evenIm + oddRe;

      if (mk !== k) {
        wRe[mk] = evenRe + oddIm;
        wIm[mk] = -evenIm + oddRe;
      }
    }

    const resBuf = this.runComplexHalf(true);
    const outRe = resBuf === 0 ? this.bufARe : this.bufBRe;
    const outIm = resBuf === 0 ? this.bufAIm : this.bufBIm;

    const invM = 1 / m;
    for (let k = 0; k < m; k++) {
      const idx = k << 1;
      outTime[idx] = outRe[k] * invM;
      outTime[idx + 1] = outIm[k] * invM;
    }
  }
}

const smoothFftCache = new Map<number, SmoothRealFft>();

export function getSmoothRealFft(n: number): SmoothRealFft {
  let cached = smoothFftCache.get(n);
  if (!cached) {
    cached = new SmoothRealFft(n);
    smoothFftCache.set(n, cached);
  }
  return cached;
}

export function clearSmoothFftCache(): void {
  smoothFftCache.clear();
}
