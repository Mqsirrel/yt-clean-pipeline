import { getFastRealFft } from "./fastFft.ts";
import type { OrtSession } from "./ortSession.ts";
import { computeVadSpeechProbs, downsampleTo16kMono } from "./vadGate.ts";

export interface DspMusicFeatures {
  rms: number;
  subBassRatio: number;
  sideMidRatio: number;
  tonalPersistence: number;
  rhythmicFlux: number;
  dspMusicScore: number;
}

export interface MusicActivityDecision {
  action: "passthrough" | "mute" | "separate";
  pSpeech: number;
  pMusic: number;
  pMusicMean: number;
  dspMusicScore: number;
  reason: string;
}

export interface DetectMusicActivityOptions {
  madSession?: OrtSession | null;
  vadSession?: OrtSession | null;
  preset: "speech_sfx" | "speech_only";
  prevHadMusic?: boolean;
  allowDspOnlyBypass?: boolean;
}

const DSP_N_FFT = 512;
const DSP_HOP = 256; // 16 ms @ 16 kHz -> 62.5 fps
const DSP_BINS = (DSP_N_FFT >> 1) + 1;

let cachedHann512: Float32Array | null = null;
function getHann512(): Float32Array {
  if (!cachedHann512) {
    cachedHann512 = new Float32Array(DSP_N_FFT);
    const step = (Math.PI * 2) / DSP_N_FFT;
    for (let i = 0; i < DSP_N_FFT; i++) {
      cachedHann512[i] = 0.5 - 0.5 * Math.cos(step * i);
    }
  }
  return cachedHann512;
}

/**
 * Tier 1 zero-model DSP pre-screen (< 0.3 ms per 6s chunk @ 16 kHz):
 * Measures sub-bass energy, stereo Side/Mid music spread, narrowband harmonic
 * persistence (>200 ms), and rhythmic flux periodicity.
 */
export function computeDspMusicFeatures(
  channelData: Float32Array[],
  sampleRate: number,
  mono16kPrecomputed?: Float32Array
): DspMusicFeatures {
  const numCh = channelData.length;
  const srcLen = channelData[0]?.length ?? 0;
  if (numCh === 0 || srcLen === 0 || sampleRate <= 0) {
    return {
      rms: 0,
      subBassRatio: 0,
      sideMidRatio: 0,
      tonalPersistence: 0,
      rhythmicFlux: 0,
      dspMusicScore: 0,
    };
  }

  let sumSq = 0;
  let midEnergy = 0;
  let sideEnergy = 0;
  if (numCh >= 2) {
    const chL = channelData[0];
    const chR = channelData[1];
    const len = Math.min(chL.length, chR.length);
    for (let i = 0; i < len; i += 4) {
      const l = chL[i];
      const r = chR[i];
      const mid = 0.5 * (l + r);
      const side = 0.5 * (l - r);
      midEnergy += mid * mid;
      sideEnergy += side * side;
      sumSq += 0.5 * (l * l + r * r);
    }
  } else {
    const ch0 = channelData[0];
    for (let i = 0; i < ch0.length; i += 4) {
      const v = ch0[i];
      sumSq += v * v;
      midEnergy += v * v;
    }
  }
  const sampleCount = Math.max(1, Math.ceil(srcLen / 4));
  const rms = Math.sqrt(sumSq / sampleCount);
  const sideMidRatio = numCh >= 2 ? sideEnergy / (midEnergy + 1e-10) : 0;

  if (rms < 0.0018) {
    return {
      rms,
      subBassRatio: 0,
      sideMidRatio,
      tonalPersistence: 0,
      rhythmicFlux: 0,
      dspMusicScore: 0,
    };
  }

  const mono16k = mono16kPrecomputed ?? downsampleTo16kMono(channelData, sampleRate);
  const T = Math.floor((mono16k.length - DSP_N_FFT) / DSP_HOP) + 1;
  if (T < 6) {
    return {
      rms,
      subBassRatio: 0,
      sideMidRatio,
      tonalPersistence: 0,
      rhythmicFlux: 0,
      dspMusicScore: Math.min(1, sideMidRatio * 2),
    };
  }

  const fft = getFastRealFft(DSP_N_FFT);
  const win = getHann512();
  const timeFrame = new Float32Array(DSP_N_FFT);
  const re = new Float32Array(DSP_BINS);
  const im = new Float32Array(DSP_BINS);
  const prevMag = new Float32Array(DSP_BINS);
  const persistCount = new Int32Array(DSP_BINS);
  const maxPersist = new Int32Array(DSP_BINS);

  // Bin hz @ 16 kHz / 512 = 31.25 Hz/bin -> sub-bass 31..62.5 Hz = bins 1..2; speech core 156..3500 Hz = bins 5..112
  let subBassEnergy = 0;
  let speechBandEnergy = 0;
  const fluxSeries = new Float32Array(T);
  let activeFrames = 0;

  for (let t = 0; t < T; t++) {
    const off = t * DSP_HOP;
    let frameE = 0;
    for (let i = 0; i < DSP_N_FFT; i++) {
      const s = mono16k[off + i];
      frameE += s * s;
      timeFrame[i] = s * win[i];
    }
    if (frameE / DSP_N_FFT < 1e-7) {
      prevMag.fill(0);
      persistCount.fill(0);
      continue;
    }
    activeFrames += 1;
    fft.forward(timeFrame, re, im);

    let frameSub = 0;
    let frameCore = 0;
    let flux = 0;
    const magArr = new Float32Array(DSP_BINS);
    for (let f = 1; f < DSP_BINS; f++) {
      const mag = Math.sqrt(re[f] * re[f] + im[f] * im[f]);
      magArr[f] = mag;
      const pwr = mag * mag;
      if (f <= 2) frameSub += pwr;
      else if (f >= 3 && f <= 112) frameCore += pwr;
      if (t > 0) {
        const diff = mag - prevMag[f];
        if (diff > 0) flux += diff;
      }
      prevMag[f] = mag;
    }
    subBassEnergy += frameSub;
    speechBandEnergy += frameCore;
    fluxSeries[t] = flux;

    // Sustained narrowband spectral peak (>200 ms = ~13 frames) detects strings/pads/piano
    for (let f = 3; f < 140; f++) {
      const localAvg = 0.25 * (magArr[f - 2] + magArr[f - 1] + magArr[f + 1] + magArr[f + 2]);
      if (magArr[f] > localAvg * 2.4 && magArr[f] > 0.15) {
        persistCount[f] += 1;
        if (persistCount[f] > maxPersist[f]) maxPersist[f] = persistCount[f];
      } else {
        persistCount[f] = 0;
      }
    }
  }

  const subBassRatio = subBassEnergy / (speechBandEnergy + 1e-10);
  let sustainedBins = 0;
  for (let f = 3; f < 140; f++) {
    if (maxPersist[f] >= 14) sustainedBins += 1;
  }
  const tonalPersistence = sustainedBins / 137;

  // Normalized beat periodicity in 60..180 BPM range (lags 21..62 frames @ 62.5 fps)
  let rhythmicFlux = 0;
  if (activeFrames >= 24 && T > 40) {
    let meanFlux = 0;
    for (let t = 0; t < T; t++) meanFlux += fluxSeries[t];
    meanFlux /= T;
    let varFlux = 0;
    for (let t = 0; t < T; t++) {
      const d = fluxSeries[t] - meanFlux;
      varFlux += d * d;
    }
    if (varFlux > 1e-6) {
      let bestCorr = 0;
      for (let lag = 20; lag <= Math.min(62, Math.floor(T / 2)); lag++) {
        let num = 0;
        for (let t = 0; t < T - lag; t++) {
          num += (fluxSeries[t] - meanFlux) * (fluxSeries[t + lag] - meanFlux);
        }
        const corr = num / varFlux;
        if (corr > bestCorr) bestCorr = corr;
      }
      rhythmicFlux = Math.max(0, Math.min(1, bestCorr));
    }
  }

  const dspMusicScore = Math.max(
    0,
    Math.min(
      1,
      subBassRatio * 2.5 + sideMidRatio * 2.2 + tonalPersistence * 1.6 + rhythmicFlux * 0.65
    )
  );
  return {
    rms,
    subBassRatio,
    sideMidRatio,
    tonalPersistence,
    rhythmicFlux,
    dspMusicScore,
  };
}

/**
 * Run Tier-2 YAMNet INT8 Music Activity Detector on 16 kHz mono audio.
 * Returns max & mean probabilities over all 0.96s / 0.48s-hop frames.
 */
export async function runMadClassifier(
  mono16k: Float32Array,
  madSession: OrtSession
): Promise<{ pSpeechMax: number; pMusicMax: number; pMusicMean: number }> {
  if (mono16k.length === 0) {
    return { pSpeechMax: 0, pMusicMax: 0, pMusicMean: 0 };
  }
  const minSamples = 15600; // 0.975s minimum single YAMNet frame
  const wave =
    mono16k.length < minSamples
      ? (() => {
          const padded = new Float32Array(minSamples);
          padded.set(mono16k);
          return padded;
        })()
      : mono16k;

  const inputName = madSession.inputs?.[0]?.name ?? "waveform";
  const outName = madSession.outputs?.[0]?.name ?? "probs";

  return madSession.runWithConsumer(
    { [inputName]: { data: wave, dims: [wave.length], type: "float32" } },
    (outputs) => {
      const data = (outputs[outName] ?? Object.values(outputs)[0])?.data as Float32Array | undefined;
      if (!data || data.length < 3) {
        return { pSpeechMax: 0, pMusicMax: 0, pMusicMean: 0 };
      }
      const frames = Math.floor(data.length / 3);
      let pSpeechMax = 0;
      let pMusicMax = 0;
      let pMusicSum = 0;
      for (let f = 0; f < frames; f++) {
        const sp = data[f * 3];
        const mu = data[f * 3 + 1];
        if (sp > pSpeechMax) pSpeechMax = sp;
        if (mu > pMusicMax) pMusicMax = mu;
        pMusicSum += mu;
      }
      return {
        pSpeechMax,
        pMusicMax,
        pMusicMean: frames > 0 ? pMusicSum / frames : 0,
      };
    }
  );
}

/**
 * Decide whether a chunk can bypass separation cleanly ("passthrough"), comfort-mute
 * confirmed pure instrumental music in speech_only ("mute"), or run separation ("separate").
 */
export async function detectMusicActivity(
  channelData: Float32Array[],
  sampleRate: number,
  opts: DetectMusicActivityOptions
): Promise<MusicActivityDecision> {
  const mono16k = downsampleTo16kMono(channelData, sampleRate);
  const dsp = computeDspMusicFeatures(channelData, sampleRate, mono16k);

  if (dsp.rms < 0.0018) {
    return {
      action: opts.preset === "speech_only" ? "mute" : "passthrough",
      pSpeech: 0,
      pMusic: 0,
      pMusicMean: 0,
      dspMusicScore: 0,
      reason: "silence",
    };
  }

  const tier1Clean =
    dsp.subBassRatio < 0.055 &&
    dsp.sideMidRatio < 0.1 &&
    dsp.tonalPersistence < 0.22 &&
    dsp.rhythmicFlux < 0.6;

  if (!opts.madSession) {
    if (opts.allowDspOnlyBypass && !opts.prevHadMusic && tier1Clean && dsp.dspMusicScore < 0.18) {
      return {
        action: "passthrough",
        pSpeech: 0.9,
        pMusic: 0,
        pMusicMean: 0,
        dspMusicScore: dsp.dspMusicScore,
        reason: "dsp_clean_speech",
      };
    }
    return {
      action: "separate",
      pSpeech: 0.5,
      pMusic: 0.5,
      pMusicMean: 0.5,
      dspMusicScore: dsp.dspMusicScore,
      reason: "no_mad_session",
    };
  }

  const mad = await runMadClassifier(mono16k, opts.madSession);

  // Pure instrumental intro/outro detection (speech_only only)
  if (opts.preset === "speech_only" && mad.pMusicMax >= 0.45 && mad.pSpeechMax < 0.03) {
    if (opts.vadSession) {
      const vadProbs = await computeVadSpeechProbs(mono16k, opts.vadSession);
      let vadMax = 0;
      for (let i = 0; i < vadProbs.length; i++) {
        if (vadProbs[i] > vadMax) vadMax = vadProbs[i];
      }
      if (vadMax < 0.12) {
        return {
          action: "mute",
          pSpeech: mad.pSpeechMax,
          pMusic: mad.pMusicMax,
          pMusicMean: mad.pMusicMean,
          dspMusicScore: dsp.dspMusicScore,
          reason: "pure_music_muted",
        };
      }
    }
  }

  // Bit-perfect pure-speech passthrough (requires hangover clear + Tier 1 + Tier 2 agreement)
  if (
    !opts.prevHadMusic &&
    tier1Clean &&
    mad.pSpeechMax >= 0.3 &&
    mad.pMusicMax < 0.095 &&
    mad.pMusicMean < 0.045
  ) {
    return {
      action: "passthrough",
      pSpeech: mad.pSpeechMax,
      pMusic: mad.pMusicMax,
      pMusicMean: mad.pMusicMean,
      dspMusicScore: dsp.dspMusicScore,
      reason: "mad_pure_speech",
    };
  }

  return {
    action: "separate",
    pSpeech: mad.pSpeechMax,
    pMusic: mad.pMusicMax,
    pMusicMean: mad.pMusicMean,
    dspMusicScore: dsp.dspMusicScore,
    reason: opts.prevHadMusic ? "hangover_guard" : "music_detected",
  };
}
