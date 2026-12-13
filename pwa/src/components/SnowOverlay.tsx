import type { CSSProperties } from "react";

interface SnowflakeSpec {
  id: number;
  leftPct: number;
  sizePx: number;
  opacity: number;
  durationSec: number;
  delaySec: number;
  driftPx: number;
  restVh: number;
  bright?: boolean;
}

const SNOWFLAKES: readonly SnowflakeSpec[] = [
  { id: 1, leftPct: 3, sizePx: 2.5, opacity: 0.45, durationSec: 18, delaySec: -4, driftPx: 14, restVh: 14 },
  { id: 2, leftPct: 7, sizePx: 4, opacity: 0.72, durationSec: 14, delaySec: -11, driftPx: -18, restVh: 42 },
  { id: 3, leftPct: 11, sizePx: 5.5, opacity: 0.88, durationSec: 11, delaySec: -2, driftPx: 20, restVh: 68, bright: true },
  { id: 4, leftPct: 14, sizePx: 2.5, opacity: 0.4, durationSec: 21, delaySec: -15, driftPx: -10, restVh: 25 },
  { id: 5, leftPct: 18, sizePx: 3.5, opacity: 0.68, durationSec: 15, delaySec: -7, driftPx: 16, restVh: 81 },
  { id: 6, leftPct: 21, sizePx: 5, opacity: 0.85, durationSec: 12, delaySec: -9, driftPx: -22, restVh: 33, bright: true },
  { id: 7, leftPct: 25, sizePx: 3, opacity: 0.52, durationSec: 19, delaySec: -1, driftPx: 12, restVh: 56 },
  { id: 8, leftPct: 28, sizePx: 4, opacity: 0.7, durationSec: 13.5, delaySec: -10, driftPx: -15, restVh: 19 },
  { id: 9, leftPct: 32, sizePx: 2.5, opacity: 0.42, durationSec: 22, delaySec: -6, driftPx: 10, restVh: 74 },
  { id: 10, leftPct: 35, sizePx: 6, opacity: 0.9, durationSec: 10.5, delaySec: -4.5, driftPx: 24, restVh: 48, bright: true },
  { id: 11, leftPct: 39, sizePx: 3.5, opacity: 0.65, durationSec: 16, delaySec: -13, driftPx: -19, restVh: 12 },
  { id: 12, leftPct: 42, sizePx: 2.5, opacity: 0.48, durationSec: 20, delaySec: -3, driftPx: 11, restVh: 63 },
  { id: 13, leftPct: 46, sizePx: 4.5, opacity: 0.76, durationSec: 13, delaySec: -8, driftPx: -16, restVh: 36 },
  { id: 14, leftPct: 49, sizePx: 3, opacity: 0.5, durationSec: 18.5, delaySec: -14, driftPx: 15, restVh: 85 },
  { id: 15, leftPct: 53, sizePx: 5.5, opacity: 0.88, durationSec: 11.5, delaySec: -6.5, driftPx: -21, restVh: 22, bright: true },
  { id: 16, leftPct: 56, sizePx: 2.5, opacity: 0.44, durationSec: 21.5, delaySec: -9.5, driftPx: 13, restVh: 51 },
  { id: 17, leftPct: 60, sizePx: 4, opacity: 0.72, durationSec: 14.5, delaySec: -1.5, driftPx: 18, restVh: 78 },
  { id: 18, leftPct: 63, sizePx: 5, opacity: 0.84, durationSec: 12.5, delaySec: -11.5, driftPx: -24, restVh: 29, bright: true },
  { id: 19, leftPct: 67, sizePx: 3, opacity: 0.54, durationSec: 17.5, delaySec: -5.5, driftPx: 14, restVh: 60 },
  { id: 20, leftPct: 70, sizePx: 4.5, opacity: 0.74, durationSec: 13.5, delaySec: -12.5, driftPx: -14, restVh: 16 },
  { id: 21, leftPct: 74, sizePx: 2.5, opacity: 0.42, durationSec: 20.5, delaySec: -7.5, driftPx: 12, restVh: 45 },
  { id: 22, leftPct: 77, sizePx: 6, opacity: 0.92, durationSec: 10, delaySec: -3.5, driftPx: 22, restVh: 71, bright: true },
  { id: 23, leftPct: 81, sizePx: 3.5, opacity: 0.64, durationSec: 15.5, delaySec: -10.5, driftPx: -17, restVh: 38 },
  { id: 24, leftPct: 84, sizePx: 2.5, opacity: 0.46, durationSec: 19.5, delaySec: -2.5, driftPx: 11, restVh: 88 },
  { id: 25, leftPct: 88, sizePx: 4.5, opacity: 0.78, durationSec: 12.8, delaySec: -8.5, driftPx: -20, restVh: 27 },
  { id: 26, leftPct: 91, sizePx: 3, opacity: 0.52, durationSec: 17, delaySec: -14.5, driftPx: 15, restVh: 54 },
  { id: 27, leftPct: 94, sizePx: 5, opacity: 0.86, durationSec: 11.8, delaySec: -5, driftPx: -18, restVh: 18, bright: true },
  { id: 28, leftPct: 97, sizePx: 3.5, opacity: 0.62, durationSec: 16.5, delaySec: -12, driftPx: 13, restVh: 66 },
  { id: 29, leftPct: 16, sizePx: 3, opacity: 0.55, durationSec: 18.2, delaySec: -16, driftPx: -12, restVh: 90 },
  { id: 30, leftPct: 44, sizePx: 4, opacity: 0.68, durationSec: 14.8, delaySec: -13.5, driftPx: 19, restVh: 9 },
  { id: 31, leftPct: 72, sizePx: 3.5, opacity: 0.6, durationSec: 16.2, delaySec: -15.5, driftPx: -15, restVh: 82 },
  { id: 32, leftPct: 86, sizePx: 5.5, opacity: 0.84, durationSec: 11.2, delaySec: -9.2, driftPx: 21, restVh: 49, bright: true },
];

type SnowStyle = CSSProperties & {
  "--snow-duration": string;
  "--snow-delay": string;
  "--snow-drift": string;
  "--snow-rest-y": string;
};

interface Props {
  enabled: boolean;
}

/**
 * Ambient winter snowfall and top frost wash overlay. Renders nothing when disabled.
 */
export function SnowOverlay({ enabled }: Props) {
  if (!enabled) return null;

  return (
    <div
      aria-hidden="true"
      data-testid="snow-overlay"
      className="pointer-events-none fixed inset-0 z-30 overflow-hidden"
    >
      <div
        className="absolute inset-x-0 top-0 h-44"
        style={{ background: "var(--snow-frost-top)" }}
      />
      {SNOWFLAKES.map((flake) => {
        const style: SnowStyle = {
          left: `${flake.leftPct}%`,
          width: `${flake.sizePx}px`,
          height: `${flake.sizePx}px`,
          opacity: flake.opacity,
          backgroundColor: flake.bright ? "var(--snow-flake-bright)" : "var(--snow-flake)",
          boxShadow: flake.bright ? "0 0 8px var(--snow-glow)" : undefined,
          "--snow-duration": `${flake.durationSec}s`,
          "--snow-delay": `${flake.delaySec}s`,
          "--snow-drift": `${flake.driftPx}px`,
          "--snow-rest-y": `${flake.restVh}vh`,
        };
        return <span key={flake.id} className="yt-snowflake" style={style} />;
      })}
    </div>
  );
}
