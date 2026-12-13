import type { OrtSession } from "./ortSession.ts";

export const VAD_SAMPLE_RATE = 16000;
export const VAD_WINDOW_SAMPLES = 512; // 32 ms at 16 kHz
export const VAD_CONTEXT_SAMPLES = 64;
export const VAD_STATE_DIMS = [2, 1, 128] as const;

export interface VadGateOptions {
  speechThreshold?: number;
  releaseThreshold?: number;
  prePadFrames?: number;
  hangoverFrames?: number;
  minSilenceFrames?: number;
  floorDb?: number;
  adaptiveFloor?: boolean;
  attackMs?: number;
  releaseMs?: number;
}

const DEFAULT_SPEECH_THRESHOLD = 0.35;
const DEFAULT_RELEASE_THRESHOLD = 0.2;
const DEFAULT_PRE_PAD_FRAMES = 3; // ~96 ms lookahead
const DEFAULT_HANGOVER_FRAMES = 6; // ~192 ms hangover/breath protection
const DEFAULT_MIN_SILENCE_FRAMES = 4; // ~128 ms micro-pause bridge
const DEFAULT_FLOOR_DB = -52; // -52 dB non-speech attenuation
const DEFAULT_ATTACK_MS = 15;
const DEFAULT_RELEASE_MS = 40;

/**
 * Mix multi-channel PCM to mono and anti-aliased downsample to 16 kHz for Silero VAD.
 */
export function downsampleTo16kMono(
  channels: Float32Array[],
  sampleRate: number
): Float32Array {
  const numChannels = channels.length;
  const srcLen = channels[0]?.length ?? 0;
  if (numChannels === 0 || srcLen === 0 || sampleRate <= 0) {
    return new Float32Array(0);
  }

  const mono = new Float32Array(srcLen);
  const invCh = 1 / numChannels;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    const len = Math.min(srcLen, arr.length);
    for (let i = 0; i < len; i++) {
      mono[i] += arr[i] * invCh;
    }
  }

  if (sampleRate === VAD_SAMPLE_RATE) {
    return mono;
  }

  const outLen = Math.max(1, Math.round((srcLen * VAD_SAMPLE_RATE) / sampleRate));
  const out = new Float32Array(outLen);
  const ratio = sampleRate / VAD_SAMPLE_RATE;

  if (ratio <= 1) {
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.min(srcLen - 1, Math.floor(pos));
      const next = Math.min(srcLen - 1, idx + 1);
      const frac = pos - idx;
      out[i] = mono[idx] + (mono[next] - mono[idx]) * frac;
    }
    return out;
  }

  // Box-averaged decimation suppresses >8 kHz musical harmonics before 16 kHz VAD
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(srcLen, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    let sum = 0;
    for (let j = start; j < end; j++) {
      sum += mono[j];
    }
    out[i] = sum / (end - start);
  }
  return out;
}

/**
 * Run Silero VAD v5 streaming ONNX inference over 16 kHz mono audio in 32 ms (512-sample) frames.
 */
export async function computeVadSpeechProbs(
  mono16k: Float32Array,
  session: OrtSession
): Promise<Float32Array> {
  if (mono16k.length === 0) {
    return new Float32Array(0);
  }

  const numFrames = Math.ceil(mono16k.length / VAD_WINDOW_SAMPLES);
  const probs = new Float32Array(numFrames);

  const inputBuf = new Float32Array(VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES);
  const stateSize = VAD_STATE_DIMS[0] * VAD_STATE_DIMS[1] * VAD_STATE_DIMS[2];
  const state = new Float32Array(stateSize);
  const srData = BigInt64Array.from([BigInt(VAD_SAMPLE_RATE)]);

  const srMeta = session.inputs.find((inp) => inp.name === "sr");
  const srDims = srMeta?.dims && srMeta.dims.length === 0 ? [] : [1];

  const inputName = session.inputs.find((inp) => inp.name === "input")?.name ?? "input";
  const stateName = session.inputs.find((inp) => inp.name === "state")?.name ?? "state";
  const srName = srMeta?.name ?? "sr";
  const probOutName = session.outputs.find((o) => o.name === "output")?.name ?? session.outputs[0]?.name ?? "output";
  const stateOutName = session.outputs.find((o) => o.name === "stateN")?.name ?? session.outputs[1]?.name ?? "stateN";

  for (let f = 0; f < numFrames; f++) {
    const frameStart = f * VAD_WINDOW_SAMPLES;
    const frameEnd = Math.min(mono16k.length, frameStart + VAD_WINDOW_SAMPLES);
    const valid = frameEnd - frameStart;

    // Prepend trailing 64 samples of previous frame (zero on frame 0)
    inputBuf.fill(0, VAD_CONTEXT_SAMPLES);
    if (valid > 0) {
      inputBuf.set(mono16k.subarray(frameStart, frameEnd), VAD_CONTEXT_SAMPLES);
    }

    const prob = await session.runWithConsumer(
      {
        [inputName]: { data: inputBuf, dims: [1, VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES], type: "float32" },
        [stateName]: { data: state, dims: [...VAD_STATE_DIMS], type: "float32" },
        [srName]: { data: srData, dims: srDims, type: "int64" },
      },
      (outputs) => {
        const outProb = outputs[probOutName] ?? outputs[Object.keys(outputs)[0]];
        const outState = outputs[stateOutName] ?? outputs[Object.keys(outputs)[1]];
        if (outState?.data instanceof Float32Array) {
          state.set(outState.data.subarray(0, stateSize));
        }
        const raw = Number((outProb?.data as Float32Array | undefined)?.[0] ?? 0);
        return Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
      }
    );

    probs[f] = prob;
    // Carry trailing 64 samples of the current 512-sample frame as context for next step
    inputBuf.copyWithin(0, VAD_WINDOW_SAMPLES, VAD_CONTEXT_SAMPLES + VAD_WINDOW_SAMPLES);
  }

  return probs;
}

/**
 * Convert raw 32 ms speech probabilities into a per-frame gain mask with hysteresis,
 * micro-gap bridging, pre-pad lookahead, and 150-200 ms hangover.
 */
export function buildSpeechGainMask(
  probs: ArrayLike<number>,
  opts: VadGateOptions = {}
): Float32Array {
  const n = probs.length;
  if (n === 0) return new Float32Array(0);

  const speechThreshold = opts.speechThreshold ?? DEFAULT_SPEECH_THRESHOLD;
  const releaseThreshold = opts.releaseThreshold ?? DEFAULT_RELEASE_THRESHOLD;
  const prePadFrames = Math.max(0, opts.prePadFrames ?? DEFAULT_PRE_PAD_FRAMES);
  const hangoverFrames = Math.max(0, opts.hangoverFrames ?? DEFAULT_HANGOVER_FRAMES);
  const minSilenceFrames = Math.max(0, opts.minSilenceFrames ?? DEFAULT_MIN_SILENCE_FRAMES);
  const floorDb = opts.floorDb ?? DEFAULT_FLOOR_DB;
  const floorGain = Math.pow(10, floorDb / 20);

  const active = new Uint8Array(n);
  let inSpeech = false;
  for (let i = 0; i < n; i++) {
    const p = probs[i];
    if (!inSpeech) {
      if (p >= speechThreshold) {
        inSpeech = true;
      }
    } else if (p < releaseThreshold) {
      inSpeech = false;
    }
    active[i] = inSpeech ? 1 : 0;
  }

  // Bridge short dips (< minSilenceFrames) inside continuous speech
  if (minSilenceFrames > 0) {
    let idx = 0;
    while (idx < n) {
      if (active[idx] === 1) {
        idx++;
        continue;
      }
      const gapStart = idx;
      while (idx < n && active[idx] === 0) idx++;
      const gapLen = idx - gapStart;
      if (gapStart > 0 && idx < n && gapLen < minSilenceFrames) {
        active.fill(1, gapStart, idx);
      }
    }
  }

  // Expand each speech segment backward (prePad) and forward (hangover)
  const padded = new Uint8Array(active);
  for (let i = 0; i < n; i++) {
    if (active[i] !== 1) continue;
    const prevOff = i === 0 || active[i - 1] === 0;
    const nextOff = i === n - 1 || active[i + 1] === 0;
    if (prevOff && prePadFrames > 0) {
      padded.fill(1, Math.max(0, i - prePadFrames), i);
    }
    if (nextOff && hangoverFrames > 0) {
      padded.fill(1, i + 1, Math.min(n, i + 1 + hangoverFrames));
    }
  }

  const gains = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    gains[i] = padded[i] === 1 ? 1.0 : floorGain;
  }
  return gains;
}

/**
 * Smoothly apply a 32 ms frame gain mask across all PCM channels in-place.
 */
export function applyVadGainEnvelopeInPlace(
  channels: Float32Array[],
  frameGains: Float32Array,
  sampleRate: number,
  opts: VadGateOptions = {}
): void {
  const numChannels = channels.length;
  const totalSamples = channels[0]?.length ?? 0;
  if (numChannels === 0 || totalSamples === 0 || frameGains.length === 0 || sampleRate <= 0) {
    return;
  }

  const attackMs = Math.max(1, opts.attackMs ?? DEFAULT_ATTACK_MS);
  const releaseMs = Math.max(1, opts.releaseMs ?? DEFAULT_RELEASE_MS);
  const attackCoeff = Math.exp(-1 / ((attackMs / 1000) * sampleRate));
  const releaseCoeff = Math.exp(-1 / ((releaseMs / 1000) * sampleRate));
  const samplesPerFrame = (VAD_WINDOW_SAMPLES * sampleRate) / VAD_SAMPLE_RATE;
  const maxFrame = frameGains.length - 1;

  let currentGain = frameGains[0];
  let start = 0;
  for (let f = 0; f <= maxFrame && start < totalSamples; f++) {
    const end =
      f === maxFrame
        ? totalSamples
        : Math.min(totalSamples, Math.ceil((f + 1) * samplesPerFrame));
    const target = frameGains[f];
    const coeff = target > currentGain ? attackCoeff : releaseCoeff;
    const oneMinusCoeff = 1 - coeff;
    for (let i = start; i < end; i++) {
      currentGain = coeff * currentGain + oneMinusCoeff * target;
      for (let ch = 0; ch < numChannels; ch++) {
        const arr = channels[ch];
        if (i < arr.length) {
          arr[i] *= currentGain;
        }
      }
    }
    start = end;
  }
}

/**
 * Detect speech with Silero VAD v5 and smoothly mute non-speech music bleed between talks.
 */
export async function runSileroVadGateInPlace(
  channels: Float32Array[],
  sampleRate: number,
  session: OrtSession,
  opts: VadGateOptions = {}
): Promise<{ speechRatio: number; frames: number }> {
  const numChannels = channels.length;
  const totalSamples = channels[0]?.length ?? 0;
  if (numChannels === 0 || totalSamples === 0 || sampleRate <= 0) {
    return { speechRatio: 0, frames: 0 };
  }

  let peakAbs = 0;
  for (let ch = 0; ch < numChannels; ch++) {
    const arr = channels[ch];
    for (let i = 0; i < arr.length; i++) {
      const a = arr[i] < 0 ? -arr[i] : arr[i];
      if (a > peakAbs) {
        peakAbs = a;
        if (peakAbs >= 0.0018) break;
      }
    }
    if (peakAbs >= 0.0018) break;
  }

  if (peakAbs < 0.0018) {
    const floorDb = opts.floorDb ?? DEFAULT_FLOOR_DB;
    const floorGain = Math.pow(10, floorDb / 20);
    for (let ch = 0; ch < numChannels; ch++) {
      const arr = channels[ch];
      for (let i = 0; i < arr.length; i++) {
        arr[i] *= floorGain;
      }
    }
    const est16kLen = Math.max(1, Math.round((totalSamples * VAD_SAMPLE_RATE) / sampleRate));
    return {
      speechRatio: 0,
      frames: Math.ceil(est16kLen / VAD_WINDOW_SAMPLES),
    };
  }

  const mono16k = downsampleTo16kMono(channels, sampleRate);
  if (mono16k.length === 0) {
    return { speechRatio: 0, frames: 0 };
  }
  const probs = await computeVadSpeechProbs(mono16k, session);
  let effectiveOpts = opts;
  if (opts.floorDb === undefined && (opts.adaptiveFloor ?? true) && probs.length > 0) {
    // Scale comfort floor smoothly between -40 dB (during continuous bleed) and -52 dB (clean pauses)
    let nonSpeechCount = 0;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] < DEFAULT_RELEASE_THRESHOLD) nonSpeechCount += 1;
    }
    const pauseFrac = nonSpeechCount / probs.length;
    const adaptedFloorDb = -42 - 10 * Math.min(1, pauseFrac);
    effectiveOpts = { ...opts, floorDb: adaptedFloorDb };
  }
  const frameGains = buildSpeechGainMask(probs, effectiveOpts);
  applyVadGainEnvelopeInPlace(channels, frameGains, sampleRate, effectiveOpts);

  let speechFrames = 0;
  for (let i = 0; i < frameGains.length; i++) {
    if (frameGains[i] >= 0.99) speechFrames++;
  }
  return {
    speechRatio: frameGains.length > 0 ? speechFrames / frameGains.length : 0,
    frames: frameGains.length,
  };
}
