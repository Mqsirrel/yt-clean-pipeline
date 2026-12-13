interface Props {
  title: string;
  hint: string;
}

/**
 * Illustrated empty state for the saved offline library featuring a ceramic acoustic archive tray.
 */
export function LibraryEmptyState({ title, hint }: Props) {
  return (
    <div
      style={{ boxShadow: "var(--ceramic-bevel)" }}
      className="yt-studio-card flex items-center gap-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)]/90 p-4 text-start"
    >
      <div className="yt-object-well flex h-20 w-20 shrink-0 items-center justify-center overflow-hidden rounded-2xl border border-[var(--border-hairline)] p-1.5">
        <img
          src="./images/studio/empty-library-rgba.webp"
          alt=""
          width={512}
          height={512}
          className="yt-rgba-object h-full w-full object-contain"
        />
      </div>
      <div className="min-w-0">
        <p className="font-serif-editorial text-sm font-semibold text-[var(--ink-primary)]">
          {title}
        </p>
        <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">{hint}</p>
      </div>
    </div>
  );
}
