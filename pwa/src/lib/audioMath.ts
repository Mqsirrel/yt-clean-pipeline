export interface MixNormalizeOptions {
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
}

/** Combine dialogue and optional SFX stems with soft limiting and bounded loudness norm. */
export function mixAndNormalizeStems(
  dialogue: Float32Array[],
  effects: Float32Array[] | null,
  opts: MixNormalizeOptions
): Float32Array[] {
  const numChannels = dialogue.length;
  if (numChannels === 0) return [];

  const gain = opts.preset === "speech_sfx" ? Math.max(0, Math.min(1.5, opts.sfxGain)) : 0;
  const out: Float32Array[] = [];
  let sumSq = 0;
  let totalSamples = 0;
  let peak = 0;

  for (let ch = 0; ch < numChannels; ch++) {
    const sp = dialogue[ch];
    const fx = effects && effects[ch] ? effects[ch] : null;
    const len = sp.length;
    const buf = new Float32Array(len);

    for (let i = 0; i < len; i++) {
      const fxSample = fx && i < fx.length ? fx[i] : 0;
      const val = sp[i] + fxSample * gain;
      buf[i] = val;
      const abs = Math.abs(val);
      if (abs > peak) peak = abs;
      sumSq += val * val;
    }
    totalSamples += len;
    out.push(buf);
  }

  if (peak > 0.98) {
    const scale = 0.95 / peak;
    sumSq = 0;
    peak = 0;
    for (const buf of out) {
      for (let i = 0; i < buf.length; i++) {
        const v = Math.tanh(buf[i] * scale) * 0.98;
        buf[i] = v;
        const abs = Math.abs(v);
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
              const abs = Math.abs(v);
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
