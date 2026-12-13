import { useEffect, useState } from "react";
import type {
  AudioPreset,
  ProcessingPreference,
  QualityPreference,
  SfxLevel,
} from "./smartRouter.ts";

const LS_PRESET = "ytclean_preset";
const LS_PROC_PREF = "ytclean_proc_pref";
const LS_QUALITY_PREF = "ytclean_quality_pref";
const LS_SFX_LEVEL = "ytclean_sfx_level";
const LS_LOUDNORM = "ytclean_loudnorm";
const LS_VAD_GATE = "ytclean_vad_gate";
const LS_DUAL_TRACK = "ytclean_dual_track";
const LS_RESTORE_VOICE = "ytclean_restore_voice";
const LS_SMART_BYPASS = "ytclean_smart_bypass";
const LS_VOICE_POLISH = "ytclean_voice_polish";
const LS_DESKTOP_ROFORMER = "ytclean_desktop_roformer";

function readEnum<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v && (allowed as readonly string[]).includes(v) ? (v as T) : fallback;
  } catch {
    return fallback;
  }
}

function readBool(key: string, fallback: boolean): boolean {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : v === "true";
  } catch {
    return fallback;
  }
}

export function useCleanOptions() {
  const [preset, setPreset] = useState<AudioPreset>(() =>
    readEnum(LS_PRESET, ["speech_only", "speech_sfx"], "speech_only")
  );
  const [processingPref, setProcessingPref] = useState<ProcessingPreference>(() =>
    readEnum(LS_PROC_PREF, ["auto", "device", "cloud"], "auto")
  );
  const [qualityPref, setQualityPref] = useState<QualityPreference>(() =>
    readEnum(LS_QUALITY_PREF, ["balanced", "high"], "balanced")
  );
  const [sfxLevel, setSfxLevel] = useState<SfxLevel>(() =>
    readEnum(LS_SFX_LEVEL, ["subtle", "natural", "louder"], "natural")
  );
  const [loudnorm, setLoudnorm] = useState<boolean>(() => readBool(LS_LOUDNORM, true));
  const [vadGate, setVadGate] = useState<boolean>(() => readBool(LS_VAD_GATE, true));
  const [dualTrack, setDualTrack] = useState<boolean>(() => readBool(LS_DUAL_TRACK, false));
  const [restoreVoice, setRestoreVoice] = useState<boolean>(() => readBool(LS_RESTORE_VOICE, false));
  const [smartBypass, setSmartBypass] = useState<boolean>(() => readBool(LS_SMART_BYPASS, true));
  const [voicePolish, setVoicePolish] = useState<boolean>(() => readBool(LS_VOICE_POLISH, false));
  const [desktopRoformer, setDesktopRoformer] = useState<boolean>(() =>
    readBool(LS_DESKTOP_ROFORMER, false)
  );

  useEffect(() => {
    try {
      localStorage.setItem(LS_PRESET, preset);
      localStorage.setItem(LS_PROC_PREF, processingPref);
      localStorage.setItem(LS_QUALITY_PREF, qualityPref);
      localStorage.setItem(LS_SFX_LEVEL, sfxLevel);
      localStorage.setItem(LS_LOUDNORM, String(loudnorm));
      localStorage.setItem(LS_VAD_GATE, String(vadGate));
      localStorage.setItem(LS_DUAL_TRACK, String(dualTrack));
      localStorage.setItem(LS_RESTORE_VOICE, String(restoreVoice));
      localStorage.setItem(LS_SMART_BYPASS, String(smartBypass));
      localStorage.setItem(LS_VOICE_POLISH, String(voicePolish));
      localStorage.setItem(LS_DESKTOP_ROFORMER, String(desktopRoformer));
    } catch {
      // Ignore storage quota errors
    }
  }, [
    preset,
    processingPref,
    qualityPref,
    sfxLevel,
    loudnorm,
    vadGate,
    dualTrack,
    restoreVoice,
    smartBypass,
    voicePolish,
    desktopRoformer,
  ]);

  return {
    preset,
    setPreset,
    processingPref,
    setProcessingPref,
    qualityPref,
    setQualityPref,
    sfxLevel,
    setSfxLevel,
    loudnorm,
    setLoudnorm,
    vadGate,
    setVadGate,
    dualTrack,
    setDualTrack,
    restoreVoice,
    setRestoreVoice,
    smartBypass,
    setSmartBypass,
    voicePolish,
    setVoicePolish,
    desktopRoformer,
    setDesktopRoformer,
  };
}
