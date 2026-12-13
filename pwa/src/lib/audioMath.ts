import { applyLookaheadTruePeakLimiterInPlace, computeKWeightedLufs } from "./mastering.ts";

export interface MixNormalizeOptions {
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  inPlace?: boolean;
  postCleanup?: boolean;
  skipSoftBleedGate?: boolean;
  sampleRate?: number;
}

/**
 * 2nd-order Butterworth high-pass filter run completely in-place to remove
 * sub-bass music rumble (<75 Hz) while keeping voice fundamentals intact.
 */
export function applySubBassHighPassInPlace(
  samples: Float32Array,
  sampleRate: number,
  cutoffHz = 75
): void {
  if (!samples.length || sampleRate < 8000 || cutoffHz <= 0 || cutoffHz >= sampleRate * 0.45) {
    return;
  }

  const w0 = (2 * Math.PI * cutoffHz) / sampleRate;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * Math.SQRT1_2);
  const a0 = 1 + alpha;

  const b0 = (1 + cosW0) / 2 / a0;
  const b1 = -(1 + cosW0) / a0;
  const b2 = b0;
  const a1 = (-2 * cosW0) / a0;
  const a2 = (1 - alpha) / a0;

  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    samples[i] = y;
  }
}

/**
 * Fast 1-pass soft bleed gate in-place: attenuates faint residual music/noise
 * tails below -42 dBFS during pauses between words without muting breathing or speech.
 */
export function applySoftBleedGateInPlace(samples: Float32Array, sampleRate: number): void {
  if (!samples.length || sampleRate < 8000) return;

  const attackCoeff = Math.exp(-1 / (0.025 * sampleRate));
  const releaseCoeff = Math.exp(-1 / (0.12 * sampleRate));
  const lowThresh = 0.00794; // ~ -42 dBFS
  const highThresh = 0.03162; // ~ -30 dBFS
  const minGain = 0.25; // ~ -12 dB soft floor

  let env = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const abs = x < 0 ? -x : x;
    const coeff = abs > env ? attackCoeff : releaseCoeff;
    env = coeff * env + (1 - coeff) * abs;

    if (env < highThresh) {
      const t = Math.max(0, Math.min(1, (env - lowThresh) / (highThresh - lowThresh)));
      const gain = minGain + (1 - minGain) * (t * t * (3 - 2 * t));
      samples[i] = x * gain;
    }
  }
}

/**
 * Fast chunked linear resampler (primarily 48 kHz -> 44.1 kHz during streaming decode)
 * so the neural separator never needs two full-length JS sinc resamples.
 */
export function resampleLinear(
  src: Float32Array,
  fromRate: number,
  toRate: number
): Float32Array {
  if (!src.length || fromRate === toRate || fromRate <= 0 || toRate <= 0) {
    return src;
  }
  const outLength = Math.max(1, Math.round((src.length * toRate) / fromRate));
  const out = new Float32Array(outLength);
  const ratio = fromRate / toRate;
  const maxIdx = src.length - 1;

  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = src[idx <= maxIdx ? idx : maxIdx];
    const s1 = idx + 1 <= maxIdx ? src[idx + 1] : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/**
 * Overlap-add a processed window into destination channels using complementary linear ramps
 * so windows stitch with exact unity gain (1.0) across boundaries.
 */
export function crossfadeWindowInto(
  dest: Float32Array[],
  windowData: Float32Array[],
  startFrame: number,
  fadeInFrames: number,
  fadeOutFrames: number
): void {
  const numChannels = Math.min(dest.length, windowData.length);
  const winLen = windowData[0]?.length ?? 0;
  if (numChannels === 0 || winLen === 0) return;

  for (let ch = 0; ch < numChannels; ch++) {
    const dst = dest[ch];
    const src = windowData[ch];
    const maxLen = Math.min(winLen, src.length, dst.length - startFrame);

    for (let i = 0; i < maxLen; i++) {
      let w = 1;
      if (fadeInFrames > 0 && i < fadeInFrames) {
        w = Math.min(w, (i + 0.5) / fadeInFrames);
      }
      if (fadeOutFrames > 0 && i >= maxLen - fadeOutFrames) {
        w = Math.min(w, (maxLen - i - 0.5) / fadeOutFrames);
      }
      dst[startFrame + i] += src[i] * w;
    }
  }
}

/**
 * Blend the leading overlap with the previous window's tail using complementary linear ramps
 * (exact unity gain = 1.0) and emit everything except the trailing overlap tail unless isLast.
 * Keeps peak crossfade memory bounded to ~1 second of PCM between streaming windows.
 */
export function spliceCrossfadeChunk(
  prevTail: Float32Array[] | null,
  currentChunk: Float32Array[],
  overlapFrames: number,
  isLast: boolean
): { emit: Float32Array[]; nextTail: Float32Array[] | null } {
  const numChannels = currentChunk.length;
  if (numChannels === 0) {
    return { emit: [], nextTail: null };
  }

  const len = currentChunk[0].length;
  const ov = Math.max(0, Math.min(overlapFrames, prevTail?.[0]?.length ?? 0, len));

  if (prevTail && ov > 0) {
    for (let ch = 0; ch < numChannels; ch++) {
      const dst = currentChunk[ch];
      const tail = prevTail[Math.min(ch, prevTail.length - 1)];
      for (let i = 0; i < ov; i++) {
        const wCur = (i + 0.5) / ov;
        const wPrev = 1 - wCur;
        dst[i] = tail[i] * wPrev + dst[i] * wCur;
      }
    }
  }

  if (isLast) {
    return { emit: currentChunk, nextTail: null };
  }

  if (overlapFrames <= 0) {
    return { emit: currentChunk, nextTail: null };
  }

  if (len <= overlapFrames) {
    const nextTail = currentChunk.map((ch) => new Float32Array(ch));
    const emit = currentChunk.map(() => new Float32Array(0));
    return { emit, nextTail };
  }

  const emitFrames = len - overlapFrames;
  const emit = currentChunk.map((ch) => ch.subarray(0, emitFrames));
  const nextTail = currentChunk.map((ch) => new Float32Array(ch.subarray(emitFrames, len)));
  return { emit, nextTail };
}

export interface StreamingGainState {
  currentGain: number;
}

/**
 * Measure speech-gated RMS over 20 ms blocks above `gateDb` so long silences
 * never cause sparse dialogue to over-amplify into limiter clipping.
 */
export function computeSpeechGatedRms(
  channels: Float32Array[],
  sampleRate = 44100,
  gateDb = -45
): number {
  const numChannels = channels.length;
  const len = channels[0]?.length ?? 0;
  if (numChannels === 0 || len === 0) return 0;

  const blockLen = Math.max(1, Math.round(Math.max(8000, sampleRate) * 0.02));
  const gatePower = Math.pow(10, gateDb / 10);
  let gatedSumSq = 0;
  let gatedSamples = 0;
  let totalSumSq = 0;
  let totalSamples = 0;

  for (let start = 0; start < len; start += blockLen) {
    const end = Math.min(len, start + blockLen);
    let blockSumSq = 0;
    let blockSamples = 0;
    for (let ch = 0; ch < numChannels; ch++) {
      const arr = channels[ch];
      const chEnd = Math.min(end, arr.length);
      for (let i = start; i < chEnd; i++) {
        const v = arr[i];
        blockSumSq += v * v;
      }
      if (chEnd > start) {
        blockSamples += chEnd - start;
      }
    }
    if (blockSamples === 0) continue;
    totalSumSq += blockSumSq;
    totalSamples += blockSamples;
    if (blockSumSq / blockSamples >= gatePower) {
      gatedSumSq += blockSumSq;
      gatedSamples += blockSamples;
    }
  }

  if (gatedSamples > 0) return Math.sqrt(gatedSumSq / gatedSamples);
  if (totalSamples > 0) return Math.sqrt(totalSumSq / totalSamples);
  return 0;
}

/**
 * Transparent soft-knee peak limiter: leaves samples below `knee` 100% linear
 * and smoothly compresses transients above `knee` below `ceiling`.
 */
export function applySoftPeakLimiterInPlace(
  channels: Float32Array[],
  ceiling = 0.96,
  knee = 0.85
): void {
  let peak = 0;
  for (const buf of channels) {
    for (let i = 0; i < buf.length; i++) {
      const a = buf[i] < 0 ? -buf[i] : buf[i];
      if (a > peak) peak = a;
    }
  }
  if (peak <= ceiling) return;

  const k = Math.min(knee, ceiling - 1e-4);
  const headroom = Math.max(1e-6, ceiling - k);
  const invHeadroom = 1 / headroom;
  for (const buf of channels) {
    for (let i = 0; i < buf.length; i++) {
      const v = buf[i];
      const abs = v < 0 ? -v : v;
      if (abs > k) {
        const limited = k + headroom * Math.tanh((abs - k) * invHeadroom);
        buf[i] = v < 0 ? -limited : limited;
      }
    }
  }
}

/**
 * Smooth, bounded per-window loudness leveler for long streaming exports so peak RAM stays
 * flat without requiring a full-file second pass.
 */
export function applyStreamingGainInPlace(
  channels: Float32Array[],
  state: StreamingGainState,
  enabled: boolean,
  sampleRate = 44100
): void {
  const numChannels = channels.length;
  const len = channels[0]?.length ?? 0;
  if (!enabled || numChannels === 0 || len === 0) return;

  const lufs = len >= 4410 ? computeKWeightedLufs(channels, sampleRate, -45) : -Infinity;
  const rms = computeSpeechGatedRms(channels, sampleRate, -45);
  let targetGain = state.currentGain;
  const levelDb = Number.isFinite(lufs) && lufs > -60 ? lufs : rms > 1e-6 ? 20 * Math.log10(rms) : -Infinity;
  if (levelDb > -45) {
    const gainDb = Math.max(-6, Math.min(12, -18 - levelDb));
    targetGain = Math.pow(10, gainDb / 20);
  }

  const startGain = state.currentGain;
  const endGain = startGain * 0.35 + targetGain * 0.65;
  const rampFrames = Math.max(1, Math.min(len, Math.round(sampleRate * 0.2)));

  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    for (let i = 0; i < arr.length; i++) {
      const g =
        i < rampFrames
          ? startGain + (endGain - startGain) * ((i + 1) / rampFrames)
          : endGain;
      arr[i] *= g;
    }
  }

  applyLookaheadTruePeakLimiterInPlace(channels, sampleRate, 0.96, 8, 60);
  state.currentGain = endGain;
}

/**
 * Replace any non-finite (`NaN` / `±Infinity`) samples in-place with `0` so
 * corrupted model or DSP output cannot poison subsequent limiters, encoders, or OPFS blobs.
 * Returns the count of replaced non-finite samples.
 */
export function sanitizeFinitePcmInPlace(channels: Float32Array[]): number {
  let bad = 0;
  for (const buf of channels) {
    for (let i = 0; i < buf.length; i++) {
      if (!Number.isFinite(buf[i])) {
        buf[i] = 0;
        bad++;
      }
    }
  }
  return bad;
}

/** Combine dialogue and optional SFX stems with soft limiting, optional cleanup, and loudness norm. */
export function mixAndNormalizeStems(
  dialogue: Float32Array[],
  effects: Float32Array[] | null,
  opts: MixNormalizeOptions
): Float32Array[] {
  const numChannels = dialogue.length;
  if (numChannels === 0) return [];

  const gain = opts.preset === "speech_sfx" ? Math.max(0, Math.min(1.5, opts.sfxGain)) : 0;
  const sr = opts.sampleRate ?? 44100;
  const out: Float32Array[] = [];

  for (let ch = 0; ch < numChannels; ch++) {
    const sp = dialogue[ch];
    const fx = effects && effects[ch] ? effects[ch] : null;
    const len = sp.length;
    const buf = opts.inPlace ? sp : new Float32Array(len);

    if (fx && gain > 0) {
      const fxLen = fx.length;
      for (let i = 0; i < len; i++) {
        buf[i] = sp[i] + (i < fxLen ? fx[i] * gain : 0);
      }
    } else if (!opts.inPlace) {
      buf.set(sp);
    }

    if (opts.postCleanup) {
      applySubBassHighPassInPlace(buf, sr);
      if (!opts.skipSoftBleedGate) {
        applySoftBleedGateInPlace(buf, sr);
      }
    }

    out.push(buf);
  }

  sanitizeFinitePcmInPlace(out);
  applyLookaheadTruePeakLimiterInPlace(out, sr, 0.98, 8, 60);

  if (opts.loudnorm) {
    const outLen = out[0]?.length ?? 0;
    const lufs = outLen >= 4410 ? computeKWeightedLufs(out, sr, -45) : -Infinity;
    const rms = computeSpeechGatedRms(out, sr, -45);
    const meanDb =
      Number.isFinite(lufs) && lufs > -65
        ? lufs
        : rms > 1e-6
          ? 20 * Math.log10(rms)
          : -Infinity;
    if (meanDb > -70) {
      const gainDb = Math.max(-6, Math.min(12, -18 - meanDb));
      const lin = Math.pow(10, gainDb / 20);
      if (Math.abs(lin - 1) > 1e-3) {
        for (const buf of out) {
          for (let i = 0; i < buf.length; i++) {
            buf[i] *= lin;
          }
        }
        applyLookaheadTruePeakLimiterInPlace(out, sr, 0.96, 8, 60);
      }
    }
  }

  return out;
}

/** Encode multi-channel Float32 PCM into a standard 16-bit PCM WAV Blob. */
export function encodeWavBlob(channelData: Float32Array[], sampleRate: number): Blob {
  const numChannels = Math.max(1, channelData.length);
  const numFrames = channelData[0]?.length ?? 0;
  const bytesPerSample = 2;
  const dataBytes = numFrames * numChannels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const sample = Math.max(-1, Math.min(1, channelData[ch]?.[i] ?? 0));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }

  return new Blob([buffer], { type: "audio/wav" });
}

/** Create a clean filename stem without extension or unsafe characters. */
export function sanitizeStem(filename: string, fallback = "ytclean_video"): string {
  const withoutExt = (filename || "").replace(/\.[^./\\]+$/, "");
  const cleaned = withoutExt
    .replace(/[\\/:*?"<>|\x00-\x1f]+/g, "_")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[. ]+|[. ]+$/g, "");
  return cleaned.slice(0, 100) || fallback;
}
