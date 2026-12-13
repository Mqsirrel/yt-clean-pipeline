import type { AudioPreset } from "../lib/smartRouter.ts";

interface StageBar {
  id: string;
  side: "in" | "out";
  inHeight: number;
  sfxHeight: number;
  voiceHeight: number;
  role: "voice" | "ambient";
  delay: string;
}

const STAGE_BARS: readonly StageBar[] = [
  { id: "in-01", side: "in", inHeight: 28, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "0ms" },
  { id: "in-02", side: "in", inHeight: 46, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "120ms" },
  { id: "in-03", side: "in", inHeight: 68, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "240ms" },
  { id: "in-04", side: "in", inHeight: 54, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "360ms" },
  { id: "in-05", side: "in", inHeight: 82, sfxHeight: 0, voiceHeight: 0, role: "voice", delay: "80ms" },
  { id: "in-06", side: "in", inHeight: 62, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "200ms" },
  { id: "in-07", side: "in", inHeight: 90, sfxHeight: 0, voiceHeight: 0, role: "voice", delay: "320ms" },
  { id: "in-08", side: "in", inHeight: 72, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "160ms" },
  { id: "in-09", side: "in", inHeight: 58, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "40ms" },
  { id: "in-10", side: "in", inHeight: 86, sfxHeight: 0, voiceHeight: 0, role: "voice", delay: "280ms" },
  { id: "in-11", side: "in", inHeight: 64, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "100ms" },
  { id: "in-12", side: "in", inHeight: 76, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "220ms" },
  { id: "in-13", side: "in", inHeight: 48, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "340ms" },
  { id: "in-14", side: "in", inHeight: 60, sfxHeight: 0, voiceHeight: 0, role: "ambient", delay: "180ms" },
  { id: "out-01", side: "out", inHeight: 0, sfxHeight: 38, voiceHeight: 14, role: "ambient", delay: "60ms" },
  { id: "out-02", side: "out", inHeight: 0, sfxHeight: 58, voiceHeight: 62, role: "voice", delay: "180ms" },
  { id: "out-03", side: "out", inHeight: 0, sfxHeight: 44, voiceHeight: 16, role: "ambient", delay: "300ms" },
  { id: "out-04", side: "out", inHeight: 0, sfxHeight: 82, voiceHeight: 88, role: "voice", delay: "100ms" },
  { id: "out-05", side: "out", inHeight: 0, sfxHeight: 50, voiceHeight: 14, role: "ambient", delay: "220ms" },
  { id: "out-06", side: "out", inHeight: 0, sfxHeight: 90, voiceHeight: 94, role: "voice", delay: "340ms" },
  { id: "out-07", side: "out", inHeight: 0, sfxHeight: 46, voiceHeight: 16, role: "ambient", delay: "140ms" },
  { id: "out-08", side: "out", inHeight: 0, sfxHeight: 74, voiceHeight: 80, role: "voice", delay: "260ms" },
  { id: "out-09", side: "out", inHeight: 0, sfxHeight: 40, voiceHeight: 12, role: "ambient", delay: "40ms" },
  { id: "out-10", side: "out", inHeight: 0, sfxHeight: 66, voiceHeight: 72, role: "voice", delay: "160ms" },
  { id: "out-11", side: "out", inHeight: 0, sfxHeight: 36, voiceHeight: 14, role: "ambient", delay: "280ms" },
  { id: "out-12", side: "out", inHeight: 0, sfxHeight: 52, voiceHeight: 56, role: "voice", delay: "80ms" },
  { id: "out-13", side: "out", inHeight: 0, sfxHeight: 30, voiceHeight: 12, role: "ambient", delay: "200ms" },
  { id: "out-14", side: "out", inHeight: 0, sfxHeight: 22, voiceHeight: 12, role: "ambient", delay: "320ms" },
];

interface Props {
  preset: AudioPreset;
  dragOver: boolean;
}

export function AcousticBars({ preset, dragOver }: Props) {
  const isVoiceOnly = preset === "speech_only";

  return (
    <div
      dir="ltr"
      aria-hidden="true"
      className={`relative flex h-14 items-center justify-center gap-[3px] transition-transform duration-300 sm:gap-1 ${
        dragOver ? "scale-[1.04]" : ""
      }`}
    >
      {STAGE_BARS.slice(0, 14).map((bar) => (
        <span
          key={bar.id}
          style={{ height: `${bar.inHeight}%`, animationDelay: bar.delay }}
          className="yt-stage-bar w-[3px] rounded-full bg-[var(--ink-muted)]/60 sm:w-1"
        />
      ))}

      <span className="mx-1.5 h-12 w-[2px] shrink-0 rounded-full bg-[var(--accent)] shadow-[0_0_10px_var(--accent)] sm:mx-2" />

      {STAGE_BARS.slice(14).map((bar) => {
        const height = isVoiceOnly ? bar.voiceHeight : bar.sfxHeight;
        const colorClass =
          bar.role === "voice"
            ? "bg-[var(--ink-primary)]"
            : isVoiceOnly
              ? "bg-[var(--border-strong)]/45"
              : "bg-[var(--sage-ink)]/90";

        return (
          <span
            key={bar.id}
            style={{ height: `${height}%`, animationDelay: bar.delay }}
            className={`yt-stage-bar w-[3px] rounded-full transition-all duration-300 sm:w-1 ${colorClass}`}
          />
        );
      })}
    </div>
  );
}
