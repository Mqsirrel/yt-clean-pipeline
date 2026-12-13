import { AudioLines, Mic } from "lucide-react";
import type { Messages } from "../lib/i18n.ts";
import type { AudioPreset } from "../lib/smartRouter.ts";

interface Props {
  t: Messages;
  preset: AudioPreset;
  onChangePreset: (next: AudioPreset) => void;
}

/**
 * Tactile studio preset selector featuring macro product artwork for Voice + SFX and Voice only.
 */
export function PresetCards({ t, preset, onChangePreset }: Props) {
  const options = [
    {
      id: "speech_sfx" as const,
      title: t.voiceAndSfx,
      desc: t.voiceAndSfxDesc,
      image: "./images/studio/preset-voice-sfx-rgba.webp",
      Icon: AudioLines,
    },
    {
      id: "speech_only" as const,
      title: t.voiceOnly,
      desc: t.voiceOnlyDesc,
      image: "./images/studio/preset-voice-only-rgba.webp",
      Icon: Mic,
    },
  ] as const;

  return (
    <div className="grid grid-cols-2 gap-2.5">
      {options.map(({ id, title, desc, image, Icon }) => {
        const active = preset === id;
        return (
          <button
            key={id}
            type="button"
            aria-pressed={active}
            onClick={() => onChangePreset(id)}
            style={active ? { boxShadow: "var(--ceramic-bevel)" } : undefined}
            className={`yt-card-tactile group relative flex flex-col items-stretch gap-2 rounded-2xl border p-2.5 text-start transition sm:flex-row sm:items-center sm:gap-3 sm:p-3 ${
              active
                ? "border-[var(--accent)] bg-[var(--accent-soft)]/60 ring-1 ring-[var(--accent)]/25"
                : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 hover:bg-[var(--bg-card)]"
            }`}
          >
            <div className="yt-object-well relative flex h-16 w-full shrink-0 items-center justify-center overflow-hidden rounded-xl border border-[var(--border-hairline)]/80 p-1 sm:h-16 sm:w-16">
              <img
                src={image}
                alt=""
                width={512}
                height={512}
                className={`yt-rgba-object h-full w-full object-contain transition-transform duration-300 ${
                  active ? "scale-105" : "opacity-95 group-hover:scale-105"
                }`}
              />
            </div>

            <div className="min-w-0 flex-1">
              <div data-qa-text className="flex items-center gap-1.5">
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${
                    active ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
                  }`}
                />
                <span className="text-xs font-semibold leading-tight text-[var(--ink-primary)] sm:text-[13px]">
                  {title}
                </span>
              </div>
              <p className="mt-1 line-clamp-2 text-xs leading-snug text-[var(--ink-secondary)]">
                {desc}
              </p>
            </div>
          </button>
        );
      })}
    </div>
  );
}
