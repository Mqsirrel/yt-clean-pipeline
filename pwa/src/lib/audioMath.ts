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

  let sumSq = 0;
  let totalSamples = 0;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      sumSq += v * v;
    }
    totalSamples += arr.length;
  }
  if (totalSamples === 0) return;

  const rms = Math.sqrt(sumSq / totalSamples);
  let targetGain = state.currentGain;
  if (rms > 1e-6) {
    const meanDb = 20 * Math.log10(rms);
    if (meanDb > -45) {
      const gainDb = Math.max(-6, Math.min(12, -18 - meanDb));
      targetGain = Math.pow(10, gainDb / 20);
    }
  }

  const startGain = state.currentGain;
  const endGain = startGain * 0.35 + targetGain * 0.65;
  const rampFrames = Math.max(1, Math.min(len, Math.round(sampleRate * 0.2)));

  let peak = 0;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    for (let i = 0; i < arr.length; i++) {
      const g =
        i < rampFrames
          ? startGain + (endGain - startGain) * ((i + 1) / rampFrames)
          : endGain;
      const v = arr[i] * g;
      arr[i] = v;
      const abs = v < 0 ? -v : v;
      if (abs > peak) peak = abs;
    }
  }

  if (peak > 0.96) {
    const limScale = 0.95 / peak;
    for (let ch = 0; ch < numChannels; ch++) {
      const arr = channels[ch];
      for (let i = 0; i < arr.length; i++) {
        arr[i] = Math.tanh(arr[i] * limScale) * 0.96;
      }
    }
  }

  state.currentGain = endGain;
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
      const sr = opts.sampleRate ?? 44100;
      applySubBassHighPassInPlace(buf, sr);
      if (!opts.skipSoftBleedGate) {
        applySoftBleedGateInPlace(buf, sr);
      }
    }

    out.push(buf);
  }

  let sumSq = 0;
  let totalSamples = 0;
  let peak = 0;
  for (const buf of out) {
    for (let i = 0; i < buf.length; i++) {
      const v = buf[i];
      const abs = v < 0 ? -v : v;
      if (abs > peak) peak = abs;
      sumSq += v * v;
    }
    totalSamples += buf.length;
  }

  if (peak > 0.98) {
    const scale = 0.95 / peak;
    sumSq = 0;
    peak = 0;
    for (const buf of out) {
      for (let i = 0; i < buf.length; i++) {
        const v = Math.tanh(buf[i] * scale) * 0.98;
        buf[i] = v;
        const abs = v < 0 ? -v : v;
        if (abs > peak) peak = abs;
        sumSq += v * v;
      }
    }
  }

  if (opts.loudnorm && totalSamples > 0) {
    const rms = Math.sqrt(sumSq / totalSamples);
    if (rms > 1e-6) {
      const meanDb = 20 * Math.log10(rms);
      if (meanDb > -70) {
        const gainDb = Math.max(-6, Math.min(12, -18 - meanDb));
        const lin = Math.pow(10, gainDb / 20);
        if (Math.abs(lin - 1) > 1e-3) {
          let newPeak = 0;
          for (const buf of out) {
            for (let i = 0; i < buf.length; i++) {
              const v = buf[i] * lin;
              buf[i] = v;
              const abs = v < 0 ? -v : v;
              if (abs > newPeak) newPeak = abs;
            }
          }
          if (newPeak > 0.96) {
            const limScale = 0.95 / newPeak;
            for (const buf of out) {
              for (let i = 0; i < buf.length; i++) {
                buf[i] = Math.tanh(buf[i] * limScale) * 0.96;
              }
            }
          }
        }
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
