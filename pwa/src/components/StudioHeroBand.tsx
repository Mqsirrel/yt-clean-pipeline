import { useEffect, useRef } from "react";

interface Props {
  headline: string;
  subtitle: string;
  resolvedTheme: "light" | "dark";
  snowEnabled: boolean;
  dragOver: boolean;
}

export function resolveStudioHeroImage(
  resolvedTheme: "light" | "dark",
  snowEnabled: boolean
): string {
  if (snowEnabled && resolvedTheme === "dark") return "./images/studio/hero-scene-snow-dark.webp";
  if (snowEnabled) return "./images/studio/hero-scene-snow-light.webp";
  if (resolvedTheme === "dark") return "./images/studio/hero-scene-dark.webp";
  return "./images/studio/hero-scene-light.webp";
}

function resolveStudioMidImage(
  resolvedTheme: "light" | "dark",
  snowEnabled: boolean
): string {
  if (snowEnabled && resolvedTheme === "dark") return "./images/studio/hero-mid-snow-dark.webp";
  if (snowEnabled) return "./images/studio/hero-mid-snow-light.webp";
  if (resolvedTheme === "dark") return "./images/studio/hero-mid-dark.webp";
  return "./images/studio/hero-mid-light.webp";
}

function resolveStudioNearImage(
  resolvedTheme: "light" | "dark",
  snowEnabled: boolean
): string {
  if (snowEnabled && resolvedTheme === "dark") return "./images/studio/hero-near-snow-dark.webp";
  if (snowEnabled) return "./images/studio/hero-near-snow-light.webp";
  if (resolvedTheme === "dark") return "./images/studio/hero-near-dark.webp";
  return "./images/studio/hero-near-light.webp";
}

/**
 * Full-bleed 3-plane 2.5D architectural studio hero with theme-native lighting,
 * Z-sandwiched headline in the calm upper pocket, grounded acoustic slats,
 * outer-flank louver reveal, and zero-rerender rAF depth parallax.
 */
export function StudioHeroBand({
  headline,
  subtitle,
  resolvedTheme,
  snowEnabled,
  dragOver,
}: Props) {
  const stageRef = useRef<HTMLElement | null>(null);
  const targetRef = useRef({ px: 0, py: 0, scrollP: 0 });
  const rafRef = useRef(0);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;

    const mqReduce = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (mqReduce?.matches) {
      el.style.setProperty("--px", "0");
      el.style.setProperty("--py", "0");
      el.style.setProperty("--scroll-p", "0");
      return;
    }

    const flush = () => {
      rafRef.current = 0;
      const cur = stageRef.current;
      if (!cur) return;
      const { px, py, scrollP } = targetRef.current;
      cur.style.setProperty("--px", px.toFixed(3));
      cur.style.setProperty("--py", py.toFixed(3));
      cur.style.setProperty("--scroll-p", scrollP.toFixed(3));
    };

    const scheduleFlush = () => {
      if (!rafRef.current) {
        rafRef.current = window.requestAnimationFrame(flush);
      }
    };

    const onScroll = () => {
      targetRef.current.scrollP = Math.min(1, Math.max(0, window.scrollY / 280));
      scheduleFlush();
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    return () => {
      window.removeEventListener("scroll", onScroll);
      if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const handlePointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== "mouse") return;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
    const ny = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
    targetRef.current.px = nx;
    targetRef.current.py = ny;
    const cur = stageRef.current;
    if (cur && !rafRef.current) {
      rafRef.current = window.requestAnimationFrame(() => {
        rafRef.current = 0;
        const c = stageRef.current;
        if (!c) return;
        c.style.setProperty("--px", targetRef.current.px.toFixed(3));
        c.style.setProperty("--py", targetRef.current.py.toFixed(3));
      });
    }
  };

  const handlePointerLeave = () => {
    targetRef.current.px = 0;
    targetRef.current.py = 0;
    const cur = stageRef.current;
    if (cur) {
      cur.style.setProperty("--px", "0");
      cur.style.setProperty("--py", "0");
    }
  };

  const sceneSrc = resolveStudioHeroImage(resolvedTheme, snowEnabled);
  const midSrc = resolveStudioMidImage(resolvedTheme, snowEnabled);
  const nearSrc = resolveStudioNearImage(resolvedTheme, snowEnabled);

  return (
    <section
      ref={stageRef}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      className={`yt-spatial-hero relative w-full overflow-hidden bg-[var(--bg-canvas)] transition-opacity duration-200 ${
        dragOver ? "ring-1 ring-[var(--accent)]/40" : ""
      }`}
    >
      {/* Plane 0: Calm Theme-Native Architectural Studio Plaster (z-scene) */}
      <img
        src={sceneSrc}
        alt=""
        width={1600}
        height={900}
        className="yt-plane-scene pointer-events-none absolute inset-0 h-full w-full object-cover object-center"
      />

      {/* Plane 1: Z-Sandwiched Typography inside the Calm Upper Copy Pocket */}
      <div className="relative z-10 mx-auto max-w-xl px-5 pt-[calc(4.4rem+env(safe-area-inset-top))] pb-16 sm:px-6 sm:pt-[calc(5.2rem+env(safe-area-inset-top))] sm:pb-24 lg:max-w-5xl lg:px-10">
        <div className="max-w-xl space-y-1.5">
          <h1 className="font-serif-editorial text-[27px] font-bold leading-tight tracking-tight text-[var(--ink-primary)] sm:text-[34px]">
            {headline}
          </h1>
          <p className="text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-[15px]">
            {subtitle}
          </p>
        </div>
      </div>

      {/* Plane 2: Grounded Architectural Slat / Louver Ledge (z-mid) */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 h-14 overflow-hidden sm:h-[78px]">
        <img
          src={midSrc}
          alt=""
          width={1600}
          height={260}
          className="yt-plane-mid h-full w-full object-cover object-top"
        />
      </div>

      {/* Plane 3: Outer-Flank Near-Lens Architectural Reveal (z-near, wide desktop flanks) */}
      <img
        src={nearSrc}
        alt=""
        width={1440}
        height={810}
        className="yt-plane-near pointer-events-none absolute inset-0 z-20 hidden h-full w-full object-cover lg:block"
      />

      {/* Atmospheric Fade Melting Smoothly into Workspace Canvas */}
      <div
        aria-hidden="true"
        className="yt-hero-fade pointer-events-none absolute inset-x-0 bottom-0 z-20 h-14 sm:h-16"
      />
    </section>
  );
}
