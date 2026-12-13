import { ChevronDown, SlidersHorizontal } from "lucide-react";
import type { Messages } from "../lib/i18n.ts";
import type {
  AudioPreset,
  ProcessingPreference,
  QualityPreference,
  SfxLevel,
} from "../lib/smartRouter.ts";

interface Props {
  t: Messages;
  open: boolean;
  onToggle: () => void;
  summary: string;
  hasAnyCloud: boolean;
  hasCloudBoost: boolean;
  isWebGpu: boolean;
  processingPref: ProcessingPreference;
  onChangeProcessingPref: (next: ProcessingPreference) => void;
  qualityPref: QualityPreference;
  onChangeQualityPref: (next: QualityPreference) => void;
  fastEstSec: number | null;
  bestEstSec: number | null;
  preset: AudioPreset;
  sfxLevel: SfxLevel;
  onChangeSfxLevel: (next: SfxLevel) => void;
  loudnorm: boolean;
  onChangeLoudnorm: (next: boolean) => void;
  vadGate: boolean;
  onChangeVadGate: (next: boolean) => void;
  dualTrack: boolean;
  onChangeDualTrack: (next: boolean) => void;
  restoreVoice: boolean;
  onChangeRestoreVoice: (next: boolean) => void;
  smartBypass?: boolean;
  onChangeSmartBypass?: (next: boolean) => void;
  voicePolish?: boolean;
  onChangeVoicePolish?: (next: boolean) => void;
  showDesktopRoformer?: boolean;
  desktopRoformer?: boolean;
  onChangeDesktopRoformer?: (next: boolean) => void;
}

export function OptionsDrawer({
  t,
  open,
  onToggle,
  summary,
  hasAnyCloud,
  hasCloudBoost,
  isWebGpu,
  processingPref,
  onChangeProcessingPref,
  qualityPref,
  onChangeQualityPref,
  fastEstSec,
  bestEstSec,
  preset,
  sfxLevel,
  onChangeSfxLevel,
  loudnorm,
  onChangeLoudnorm,
  vadGate,
  onChangeVadGate,
  dualTrack,
  onChangeDualTrack,
  restoreVoice,
  onChangeRestoreVoice,
  smartBypass = true,
  onChangeSmartBypass,
  voicePolish = false,
  onChangeVoicePolish,
  showDesktopRoformer = false,
  desktopRoformer = false,
  onChangeDesktopRoformer,
}: Props) {
  return (
    <div className="border-t border-[var(--border-hairline)] pt-3">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex min-h-[36px] w-full items-center justify-between gap-2 text-start text-xs transition"
      >
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink-primary)]">
          <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
          {t.options}
        </span>
        <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
          <span className="truncate">{summary}</span>
          <ChevronDown
            className={`h-4 w-4 shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
          />
        </span>
      </button>

      {open && (
        <div className="yt-well mt-3 space-y-4 rounded-2xl border border-[var(--border-hairline)] p-4">
          {hasAnyCloud && (
            <div className="space-y-2">
              <p className="text-xs font-medium text-[var(--ink-primary)]">{t.whereToProcess}</p>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {(
                  [
                    { id: "auto" as const, title: t.autoTitle, desc: t.autoDesc },
                    { id: "device" as const, title: t.deviceTitle, desc: t.deviceDesc },
                    { id: "cloud" as const, title: t.cloudTitle, desc: t.cloudDesc },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onChangeProcessingPref(opt.id)}
                    className={`rounded-xl border px-3 py-2 text-start transition ${
                      processingPref === opt.id
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <p className="text-xs font-semibold text-[var(--ink-primary)]">{opt.title}</p>
                    <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">{opt.desc}</p>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-2">
            <p className="text-xs font-medium text-[var(--ink-primary)]">{t.quality}</p>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => onChangeQualityPref("balanced")}
                className={`rounded-xl border px-3 py-2 text-start transition ${
                  qualityPref === "balanced"
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-[var(--ink-primary)]">{t.fastTitle}</span>
                  {fastEstSec !== null && (
                    <span className="tabular-nums text-[11px] font-medium text-[var(--accent)]">
                      {t.estSec(fastEstSec)}
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">{t.fastDesc}</p>
              </button>
              <button
                type="button"
                onClick={() => onChangeQualityPref("high")}
                className={`rounded-xl border px-3 py-2 text-start transition ${
                  qualityPref === "high"
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-[var(--ink-primary)]">{t.bestTitle}</span>
                  {bestEstSec !== null && (
                    <span className="tabular-nums text-[11px] font-medium text-[var(--accent)]">
                      {t.estSec(bestEstSec)}
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                  {isWebGpu ? t.bestDesc : t.bestDescCpu}
                </p>
              </button>
            </div>
          </div>

          {preset === "speech_sfx" && (
            <div className="space-y-2">
              <p className="text-xs font-medium text-[var(--ink-primary)]">{t.sfxLevel}</p>
              <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
                {(
                  [
                    { id: "subtle" as const, label: t.sfxLow },
                    { id: "natural" as const, label: t.sfxNormal },
                    { id: "louder" as const, label: t.sfxHigh },
                  ] as const
                ).map((lvl) => (
                  <button
                    key={lvl.id}
                    type="button"
                    onClick={() => onChangeSfxLevel(lvl.id)}
                    className={`min-h-[34px] rounded-lg text-xs font-medium transition ${
                      sfxLevel === lvl.id
                        ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {lvl.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <label className="flex cursor-pointer items-center justify-between gap-3 pt-1">
            <div>
              <p className="text-xs font-medium text-[var(--ink-primary)]">{t.evenVolume}</p>
              <p className="text-[11px] text-[var(--ink-secondary)]">{t.evenVolumeDesc}</p>
            </div>
            <input
              type="checkbox"
              checked={loudnorm}
              onChange={(e) => onChangeLoudnorm(e.target.checked)}
              className="h-4 w-4 accent-[var(--accent)]"
            />
          </label>

          {preset === "speech_only" && (
            <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
              <div>
                <p className="text-xs font-medium text-[var(--ink-primary)]">{t.vadGateLabel}</p>
                <p className="text-[11px] text-[var(--ink-secondary)]">{t.vadGateDesc}</p>
              </div>
              <input
                type="checkbox"
                checked={vadGate}
                onChange={(e) => onChangeVadGate(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          )}

          <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
            <div>
              <p className="text-xs font-medium text-[var(--ink-primary)]">{t.dualTrackLabel}</p>
              <p className="text-[11px] text-[var(--ink-secondary)]">{t.dualTrackDesc}</p>
            </div>
            <input
              type="checkbox"
              checked={dualTrack}
              onChange={(e) => onChangeDualTrack(e.target.checked)}
              className="h-4 w-4 accent-[var(--accent)]"
            />
          </label>

          {hasCloudBoost && (
            <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
              <div>
                <p className="text-xs font-medium text-[var(--ink-primary)]">{t.restoreVoiceLabel}</p>
                <p className="text-[11px] text-[var(--ink-secondary)]">{t.restoreVoiceDesc}</p>
              </div>
              <input
                type="checkbox"
                checked={restoreVoice}
                onChange={(e) => onChangeRestoreVoice(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          )}

          {onChangeSmartBypass && (
            <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
              <div>
                <p className="text-xs font-medium text-[var(--ink-primary)]">{t.smartBypassLabel}</p>
                <p className="text-[11px] text-[var(--ink-secondary)]">{t.smartBypassDesc}</p>
              </div>
              <input
                type="checkbox"
                checked={smartBypass}
                onChange={(e) => onChangeSmartBypass(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          )}

          {preset === "speech_only" && onChangeVoicePolish && (
            <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
              <div>
                <p className="text-xs font-medium text-[var(--ink-primary)]">{t.voicePolishLabel}</p>
                <p className="text-[11px] text-[var(--ink-secondary)]">{t.voicePolishDesc}</p>
              </div>
              <input
                type="checkbox"
                checked={voicePolish}
                onChange={(e) => onChangeVoicePolish(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          )}

          {showDesktopRoformer && preset === "speech_only" && onChangeDesktopRoformer && (
            <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
              <div>
                <p className="text-xs font-medium text-[var(--ink-primary)]">{t.desktopRoformerLabel}</p>
                <p className="text-[11px] text-[var(--ink-secondary)]">{t.desktopRoformerDesc}</p>
              </div>
              <input
                type="checkbox"
                checked={desktopRoformer}
                onChange={(e) => onChangeDesktopRoformer(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          )}
        </div>
      )}
    </div>
  );
}
