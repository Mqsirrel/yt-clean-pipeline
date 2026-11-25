import React, { useEffect, useRef, useState } from "react";
import { Download, Volume2, VolumeX, X } from "lucide-react";
import { JobRecord } from "../api";

interface Props {
  job: JobRecord | null;
  onClose: () => void;
}

export const ABPlayerModal: React.FC<Props> = ({ job, onClose }) => {
  const [mode, setMode] = useState<"cleaned" | "original">("cleaned");
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cleanAudioRef = useRef<HTMLAudioElement | null>(null);
  const origAudioRef = useRef<HTMLAudioElement | null>(null);

  const hasSeparateAudios = Boolean(job?.clean_audio_path && job?.source_audio_path);

  useEffect(() => {
    setMode("cleaned");
  }, [job?.id]);

  useEffect(() => {
    if (!hasSeparateAudios) return;
    if (cleanAudioRef.current) cleanAudioRef.current.muted = mode !== "cleaned";
    if (origAudioRef.current) origAudioRef.current.muted = mode !== "original";
  }, [mode, hasSeparateAudios]);

  if (!job) return null;

  const syncTracks = () => {
    const v = videoRef.current;
    if (!v || !hasSeparateAudios) return;
    for (const a of [cleanAudioRef.current, origAudioRef.current]) {
      if (!a) continue;
      if (Math.abs(a.currentTime - v.currentTime) > 0.12) {
        a.currentTime = v.currentTime;
      }
      a.playbackRate = v.playbackRate;
    }
  };

  const handlePlay = () => {
    syncTracks();
    void cleanAudioRef.current?.play().catch(() => {});
    void origAudioRef.current?.play().catch(() => {});
  };

  const handlePause = () => {
    cleanAudioRef.current?.pause();
    origAudioRef.current?.pause();
  };

  const videoSrc =
    job.resolution === "audio_only"
      ? ""
      : hasSeparateAudios || mode === "cleaned"
      ? `/api/jobs/${job.id}/media/output`
      : `/api/jobs/${job.id}/media/original`;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-3 sm:p-6">
      <div className="w-full max-w-3xl rounded-2xl border border-zinc-800 bg-[#14161b] overflow-hidden shadow-2xl">
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-800">
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-zinc-100 truncate">
              {job.title}
            </h3>
            <p className="text-[11px] text-zinc-400">
              {job.model_used} · {job.processing_sec.toFixed(1)}s
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="bg-black flex items-center justify-center">
          {job.resolution === "audio_only" ? (
            <div className="py-16 px-6 text-center text-sm text-zinc-400">
              Audio-only job — toggle Original vs Cleaned below and press Play.
              <audio
                ref={videoRef as unknown as React.RefObject<HTMLAudioElement>}
                src={`/api/jobs/${job.id}/media/output`}
                controls
                muted={hasSeparateAudios}
                onPlay={handlePlay}
                onPause={handlePause}
                onSeeked={syncTracks}
                className="mt-4 w-full max-w-md"
              />
            </div>
          ) : (
            <video
              ref={videoRef}
              src={videoSrc}
              controls
              playsInline
              muted={hasSeparateAudios}
              onPlay={handlePlay}
              onPause={handlePause}
              onSeeked={syncTracks}
              onTimeUpdate={syncTracks}
              className="w-full max-h-[60vh] bg-black"
            />
          )}
        </div>

        {hasSeparateAudios && (
          <>
            <audio
              ref={cleanAudioRef}
              src={`/api/jobs/${job.id}/media/clean_audio`}
              preload="auto"
              muted={mode !== "cleaned"}
            />
            <audio
              ref={origAudioRef}
              src={`/api/jobs/${job.id}/media/original_audio`}
              preload="auto"
              muted={mode !== "original"}
            />
          </>
        )}

        <div className="p-4 flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800">
          {/* Instant A/B switch */}
          <div className="inline-flex rounded-xl bg-[#0c0d10] p-1 border border-zinc-800">
            <button
              type="button"
              onClick={() => setMode("original")}
              className={`min-h-[38px] inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                mode === "original"
                  ? "bg-amber-500 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <Volume2 className="w-3.5 h-3.5" />
              <span>Original (With Music)</span>
            </button>
            <button
              type="button"
              onClick={() => setMode("cleaned")}
              className={`min-h-[38px] inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                mode === "cleaned"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <VolumeX className="w-3.5 h-3.5" />
              <span>Cleaned (No Music)</span>
            </button>
          </div>

          <a
            href={`/api/jobs/${job.id}/download`}
            className="min-h-[38px] inline-flex items-center gap-1.5 rounded-xl bg-zinc-100 hover:bg-white px-4 py-2 text-xs font-semibold text-zinc-950 transition"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Save File</span>
          </a>
        </div>
      </div>
    </div>
  );
};
