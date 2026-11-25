import React from "react";
import {
  Download,
  FolderOpen,
  Headphones,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import { api, formatDuration, JobRecord, PresetType } from "../api";

interface Props {
  jobs: JobRecord[];
  onPreview: (job: JobRecord) => void;
  onRefresh: () => void;
}

const PRESET_LABEL: Record<PresetType, string> = {
  speech_sfx: "Speech + SFX",
  speech_only: "Speech Only",
  fast_local: "Fast Local",
};

const ACTIVE_SET = new Set([
  "queued",
  "probing",
  "downloading",
  "extracting",
  "separating",
  "remuxing",
]);

export const JobQueue: React.FC<Props> = ({ jobs, onPreview, onRefresh }) => {
  if (jobs.length === 0) {
    return (
      <div className="rounded-2xl border border-dashed border-zinc-800/80 bg-[#111318] py-14 px-6 text-center">
        <p className="text-sm font-medium text-zinc-300">
          No videos in your queue yet
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Paste any YouTube link above — it downloads, strips music, and remuxes automatically.
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {jobs.map((job) => {
        const isActive = ACTIVE_SET.has(job.status);
        const isDone = job.status === "done";
        const isError = job.status === "error" || job.status === "cancelled";
        const altPreset: PresetType =
          job.preset === "speech_sfx" ? "speech_only" : "speech_sfx";

        return (
          <article
            key={job.id}
            className="rounded-2xl border border-zinc-800/90 bg-[#14161b] p-3.5 sm:p-4 transition hover:border-zinc-700/80"
          >
            <div className="flex flex-col sm:flex-row gap-3.5">
              {/* Thumbnail */}
              <div className="relative w-full sm:w-40 aspect-video rounded-xl overflow-hidden bg-zinc-900 shrink-0 border border-zinc-800/80">
                {job.thumbnail_url ? (
                  <img
                    src={job.thumbnail_url}
                    alt={job.title}
                    className="w-full h-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-xs text-zinc-600">
                    {job.source_type === "upload" ? "Local File" : "YouTube"}
                  </div>
                )}
                {job.duration_sec > 0 && (
                  <span className="absolute bottom-1.5 right-1.5 rounded bg-black/80 px-1.5 py-0.5 text-[11px] font-medium text-zinc-200 tabular-nums">
                    {formatDuration(job.duration_sec)}
                  </span>
                )}
              </div>

              {/* Details & Controls */}
              <div className="flex-1 min-w-0 flex flex-col justify-between gap-2.5">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-sm sm:text-base font-semibold text-zinc-100 line-clamp-2 leading-snug">
                      {job.title}
                    </h3>
                    <button
                      type="button"
                      onClick={() => void api.deleteJob(job.id).then(onRefresh)}
                      className="p-1.5 text-zinc-500 hover:text-red-400 rounded-lg hover:bg-zinc-800/70 transition cursor-pointer shrink-0"
                      title="Remove job"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>

                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="rounded-md bg-zinc-800/90 px-2 py-0.5 text-zinc-300 font-medium">
                      {PRESET_LABEL[job.preset] || job.preset}
                    </span>
                    <span className="rounded-md bg-zinc-900 border border-zinc-800 px-2 py-0.5 text-zinc-400">
                      {job.resolution === "audio_only" ? "Audio" : job.resolution}
                    </span>
                    {job.engine_used && (
                      <span
                        className={`rounded-md px-2 py-0.5 font-medium ${
                          job.engine_used === "colab"
                            ? "bg-amber-500/15 text-amber-300"
                            : job.engine_used === "hf_zerogpu"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-zinc-800 text-zinc-400"
                        }`}
                      >
                        {job.engine_used === "colab"
                          ? "Colab GPU"
                          : job.engine_used === "hf_zerogpu"
                          ? "Free HF ZeroGPU"
                          : "Local CPU"}
                      </span>
                    )}
                    {job.channel && (
                      <span className="text-zinc-500 truncate max-w-[180px]">
                        {job.channel}
                      </span>
                    )}
                  </div>
                </div>

                {/* Progress bar */}
                <div>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span
                      className={`truncate ${
                        isDone
                          ? "text-emerald-400 font-medium"
                          : isError
                          ? "text-red-400 font-medium"
                          : "text-zinc-300"
                      }`}
                    >
                      {job.stage_detail || job.status}
                    </span>
                    <span className="text-zinc-400 tabular-nums ml-2 shrink-0">
                      {Math.round(job.progress)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
                    <div
                      className={`h-full transition-all duration-300 ${
                        isDone
                          ? "bg-emerald-500"
                          : isError
                          ? "bg-red-500"
                          : "bg-emerald-400"
                      }`}
                      style={{ width: `${Math.max(2, Math.min(100, job.progress))}%` }}
                    />
                  </div>
                  {job.error_message && (
                    <p className="mt-1.5 text-xs text-red-300/90 break-words">
                      {job.error_message}
                    </p>
                  )}
                </div>

                {/* Action buttons */}
                <div className="flex flex-wrap items-center gap-2 pt-0.5">
                  {isActive && (
                    <button
                      type="button"
                      onClick={() => void api.cancelJob(job.id).then(onRefresh)}
                      className="min-h-[36px] inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800/80 hover:bg-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-200 cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                      <span>Cancel</span>
                    </button>
                  )}

                  {isError && (
                    <button
                      type="button"
                      onClick={() => void api.retryJob(job.id).then(onRefresh)}
                      className="min-h-[36px] inline-flex items-center gap-1.5 rounded-lg bg-zinc-100 hover:bg-white px-3 py-1.5 text-xs font-semibold text-zinc-950 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Retry</span>
                    </button>
                  )}

                  {isDone && (
                    <>
                      <button
                        type="button"
                        onClick={() => onPreview(job)}
                        className="min-h-[38px] inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition cursor-pointer"
                      >
                        <Headphones className="w-3.5 h-3.5" />
                        <span>A/B Preview</span>
                      </button>

                      <a
                        href={`/api/jobs/${job.id}/download`}
                        className="min-h-[38px] inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800/90 hover:bg-zinc-700 px-3.5 py-1.5 text-xs font-medium text-zinc-100 transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Save</span>
                      </a>

                      <button
                        type="button"
                        onClick={() =>
                          void api.rerunJob(job.id, altPreset).then(onRefresh)
                        }
                        className="min-h-[38px] inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 hover:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-300 transition cursor-pointer"
                        title="Re-run using cached video with the other preset"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        <span>Try {PRESET_LABEL[altPreset]}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => void api.openFolder(job.id)}
                        className="hidden sm:inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 hover:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-300 transition cursor-pointer"
                      >
                        <FolderOpen className="w-3.5 h-3.5" />
                        <span>Folder</span>
                      </button>
                    </>
                  )}
                </div>
              </div>
            </div>
          </article>
        );
      })}
    </div>
  );
};
