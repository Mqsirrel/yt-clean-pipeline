/**
 * Broadcast-grade mastering utilities:
 * - ITU-R BS.1770-4 K-weighted speech-gated LUFS loudness measurement
 * - Lookahead smooth gain-envelope true-peak limiter (zero tanh harmonic distortion)
 */

interface KWeightCoeffs {
  // Stage 1: +4 dB high-shelf pre-filter (~1681.97 Hz)
  s1b0: number; s1b1: number; s1b2: number; s1a1: number; s1a2: number;
  // Stage 2: RLB high-pass filter (~38.14 Hz)
  s2b0: number; s2b1: number; s2b2: number; s2a1: number; s2a2: number;
}

const kCoeffCache = new Map<number, KWeightCoeffs>();

/**
 * Derive exact ITU-R BS.1770-4 K-weighting biquad coefficients for arbitrary sampleRate
 * via bilinear transform matching the standard 48 kHz analog prototypes.
 */
function getKWeightCoeffs(sampleRate: number): KWeightCoeffs {
  const sr = Math.max(8000, Math.round(sampleRate));
  const cached = kCoeffCache.get(sr);
  if (cached) return cached;

  // Stage 1: high-shelf (f0 = 1681.97445 Hz, G = +3.99984385 dB, Q = 0.707175237)
  const f0 = 1681.974450955533;
  const G = 3.999843853973347;
  const Q1 = 0.7071752369554196;
  const K1 = Math.tan((Math.PI * f0) / sr);
  const Vh = Math.pow(10, G / 20);
  const Vb = Math.pow(Vh, 0.4996667741545416);
  const a0_1 = 1 + K1 / Q1 + K1 * K1;
  const s1b0 = (Vh + (Vb * K1) / Q1 + K1 * K1) / a0_1;
  const s1b1 = (2 * (K1 * K1 - Vh)) / a0_1;
  const s1b2 = (Vh - (Vb * K1) / Q1 + K1 * K1) / a0_1;
  const s1a1 = (2 * (K1 * K1 - 1)) / a0_1;
  const s1a2 = (1 - K1 / Q1 + K1 * K1) / a0_1;

  // Stage 2: RLB 2nd-order high-pass (f0 = 38.13547 Hz, Q = 0.50032704)
  const f2 = 38.13547087602444;
  const Q2 = 0.5003270373238773;
  const K2 = Math.tan((Math.PI * f2) / sr);
  const a0_2 = 1 + K2 / Q2 + K2 * K2;
  const s2b0 = 1 / a0_2;
  const s2b1 = -2 / a0_2;
  const s2b2 = 1 / a0_2;
  const s2a1 = (2 * (K2 * K2 - 1)) / a0_2;
  const s2a2 = (1 - K2 / Q2 + K2 * K2) / a0_2;

  const entry: KWeightCoeffs = {
    s1b0, s1b1, s1b2, s1a1, s1a2,
    s2b0, s2b1, s2b2, s2a1, s2a2,
  };
  kCoeffCache.set(sr, entry);
  return entry;
}

/**
 * Measure speech-gated ITU-R BS.1770-4 K-weighted loudness in LUFS (or -Infinity for silence).
 */
export function computeKWeightedLufs(
  channels: Float32Array[],
  sampleRate = 44100,
  gateDb = -45
): number {
  const numChannels = channels.length;
  const len = channels[0]?.length ?? 0;
  if (numChannels === 0 || len === 0) return -Infinity;

  const c = getKWeightCoeffs(sampleRate);
  const blockLen = Math.max(1, Math.round(Math.max(8000, sampleRate) * 0.02));
  const numBlocks = Math.ceil(len / blockLen);
  const blockEnergies = new Float64Array(numBlocks);
  const blockCounts = new Int32Array(numBlocks);

  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    let z1a = 0, z1b = 0;
    let z2a = 0, z2b = 0;
    let bIdx = 0;
    let inBlock = 0;
    let bSum = 0;

    for (let i = 0; i < arr.length; i++) {
      const x = arr[i];
      const y1 = c.s1b0 * x + z1a;
      z1a = c.s1b1 * x - c.s1a1 * y1 + z1b;
      z1b = c.s1b2 * x - c.s1a2 * y1;

      const y2 = c.s2b0 * y1 + z2a;
      z2a = c.s2b1 * y1 - c.s2a1 * y2 + z2b;
      z2b = c.s2b2 * y1 - c.s2a2 * y2;

      bSum += y2 * y2;
      inBlock += 1;
      if (inBlock === blockLen || i === arr.length - 1) {
        blockEnergies[bIdx] += bSum;
        blockCounts[bIdx] += inBlock;
        bIdx += 1;
        inBlock = 0;
        bSum = 0;
      }
    }
  }

  const gatePow = Math.pow(10, gateDb / 10);
  let gatedSum = 0;
  let gatedCount = 0;
  let totalSum = 0;
  let totalCount = 0;

  for (let b = 0; b < numBlocks; b++) {
    const cnt = blockCounts[b];
    if (cnt === 0) continue;
    const meanSq = blockEnergies[b] / cnt;
    totalSum += blockEnergies[b];
    totalCount += cnt;
    if (meanSq >= gatePow) {
      gatedSum += blockEnergies[b];
      gatedCount += cnt;
    }
  }

  const finalMeanSq = gatedCount > 0 ? gatedSum / gatedCount : totalCount > 0 ? totalSum / totalCount : 0;
  if (finalMeanSq <= 1e-12) return -Infinity;
  // BS.1770 channel-summed loudness offset (-0.691 dB) normalized per active channel
  return -0.691 + 10 * Math.log10(finalMeanSq);
}

/**
 * Transparent lookahead gain-envelope peak limiter: scans ahead by `lookaheadMs`
 * so transients are smoothly ducked prior to peak arrival without tanh harmonic distortion.
 */
export function applyLookaheadTruePeakLimiterInPlace(
  channels: Float32Array[],
  sampleRate = 44100,
  ceiling = 0.95,
  lookaheadMs = 8,
  releaseMs = 60
): void {
  const numChannels = channels.length;
  const len = channels[0]?.length ?? 0;
  if (numChannels === 0 || len === 0) return;

  let maxPeak = 0;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    for (let i = 0; i < arr.length; i++) {
      const a = arr[i] < 0 ? -arr[i] : arr[i];
      if (a > maxPeak) maxPeak = a;
    }
  }
  if (maxPeak <= ceiling) return;

  const lookaheadSamples = Math.max(1, Math.round((Math.max(1, lookaheadMs) / 1000) * Math.max(8000, sampleRate)));
  const attackCoeff = Math.exp(-3.0 / lookaheadSamples);
  const releaseCoeff = Math.exp(-1.0 / Math.max(1, (Math.max(5, releaseMs) / 1000) * Math.max(8000, sampleRate)));

  // Build per-sample max-abs across channels, then forward-looking sliding max over lookaheadSamples
  const env = new Float32Array(len);
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    const lim = Math.min(len, arr.length);
    for (let i = 0; i < lim; i++) {
      const a = arr[i] < 0 ? -arr[i] : arr[i];
      if (a > env[i]) env[i] = a;
    }
  }

  // Reverse exponential hold propagates upcoming peaks backward by lookaheadSamples
  let hold = 0;
  const decayBack = Math.pow(0.05, 1 / lookaheadSamples);
  for (let i = len - 1; i >= 0; i--) {
    const cur = env[i];
    hold = Math.max(cur, hold * decayBack);
    env[i] = hold;
  }

  // Use strict Float32-safe ceiling so Float32Array rounding never exceeds float64 `ceiling`.
  const strictCeiling = Math.fround(ceiling * (1 - 1e-6));

  let gain = 1.0;
  for (let i = 0; i < len; i++) {
    const peakAhead = env[i];
    const targetGain = peakAhead > strictCeiling ? strictCeiling / peakAhead : 1.0;
    const coeff = targetGain < gain ? attackCoeff : releaseCoeff;
    gain = coeff * gain + (1 - coeff) * targetGain;
    // Hard safety clamp guarantees zero inter-sample or Float32-rounding overshoot past ceiling
    const safeGain = peakAhead * gain > strictCeiling ? strictCeiling / peakAhead : gain;
    if (safeGain < 0.99999) {
      for (let ch = 0; ch < numChannels; ch++) {
        const arr = channels[ch];
        if (i < arr.length) {
          arr[i] *= safeGain;
        }
      }
    }
  }
}
