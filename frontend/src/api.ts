export type PresetType = "speech_sfx" | "speech_only" | "fast_local";
export type EngineType = "auto" | "colab" | "local" | "hf_zerogpu" | "modal";
export type ResolutionType = "1080p" | "best" | "720p" | "audio_only";
export type ColabTierType = "L4" | "T4" | "A100";
export type SpeechSfxModelType = "dbs_tiger" | "bandit_plus";

export interface SpeechSfxModelOption {
  id: SpeechSfxModelType;
  label: string;
}

export interface PresetMeta {
  id: PresetType;
  label: string;
  short_label: string;
  description: string;
}

export interface HealthInfo {
  status: string;
  lan_ip: string;
  port: number;
  connect_url: string;
  tailscale_url: string;
  colab_installed: boolean;
  colab_ready: boolean;
  colab_session_running: boolean;
  colab_gpu_tier: ColabTierType;
  colab_email: string;
  colab_usage_summary: string;
  colab_message: string;
  colab_idle_timeout_min: number;
  pin_required: boolean;
  auth_ok: boolean;
  cloud_mode?: boolean;
  presets: PresetMeta[];
  speech_sfx_models?: SpeechSfxModelOption[];
  speech_only_models: string[];
}

export interface AppSettings {
  output_dir: string;
  default_preset: PresetType;
  default_engine: EngineType;
  default_resolution: ResolutionType;
  loudnorm: boolean;
  keep_source_cache: boolean;
  keep_stems: boolean;
  cookies_browser: string;
  sfx_gain: number;
  pin_code: string;
  colab_gpu_tier: ColabTierType;
  colab_idle_timeout_min: number;
  colab_use_drive_cache: boolean;
  colab_session_name: string;
  modal_app_name: string;
  hf_token: string;
  hf_sam_model: string;
  hf_roformer_model: string;
  public_url: string;
  speech_sfx_model: SpeechSfxModelType;
  speech_only_model: string;
}

export interface ProbeItem {
  url: string;
  video_id: string;
  title: string;
  channel: string;
  duration_sec: number;
  thumbnail_url: string;
  is_live: boolean;
  playlist_title: string;
}

export interface JobRecord {
  id: string;
  source_type: "youtube" | "upload";
  url: string;
  video_id: string;
  title: string;
  channel: string;
  thumbnail_url: string;
  duration_sec: number;
  preset: PresetType;
  engine_requested: EngineType;
  engine_used: string;
  resolution: ResolutionType;
  status:
    | "queued"
    | "probing"
    | "downloading"
    | "extracting"
    | "separating"
    | "remuxing"
    | "done"
    | "error"
    | "cancelled";
  stage_detail: string;
  progress: number;
  error_message: string;
  source_video_path: string;
  source_audio_path: string;
  clean_audio_path: string;
  output_path: string;
  stems_dir: string;
  model_used: string;
  processing_sec: number;
  created_at: string;
  updated_at: string;
  completed_at: string;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    credentials: "include",
    ...init,
  });
  if (!resp.ok) {
    let msg = `${resp.status} ${resp.statusText}`;
    try {
      const data = await resp.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthInfo>("/api/health"),
  unlock: (pin: string) =>
    apiFetch<{ ok: boolean }>("/api/auth/unlock", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pin }),
    }),
  probe: (rawText: string) =>
    apiFetch<{ items: ProbeItem[] }>("/api/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_text: rawText }),
    }),
  createJobs: (payload: {
    raw_text?: string;
    items?: Partial<ProbeItem>[];
    preset?: PresetType;
    engine?: EngineType;
    resolution?: ResolutionType;
  }) =>
    apiFetch<{ jobs: JobRecord[] }>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  uploadFile: async (
    file: File,
    preset: PresetType,
    engine: EngineType,
    resolution: ResolutionType
  ): Promise<{ job: JobRecord }> => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("preset", preset);
    fd.append("engine", engine);
    fd.append("resolution", resolution);
    return apiFetch<{ job: JobRecord }>("/api/jobs/upload", {
      method: "POST",
      body: fd,
    });
  },
  listJobs: () => apiFetch<{ jobs: JobRecord[] }>("/api/jobs"),
  cancelJob: (id: string) =>
    apiFetch<{ job: JobRecord }>(`/api/jobs/${id}/cancel`, { method: "POST" }),
  retryJob: (id: string) =>
    apiFetch<{ job: JobRecord }>(`/api/jobs/${id}/retry`, { method: "POST" }),
  rerunJob: (id: string, preset: PresetType, engine?: EngineType) =>
    apiFetch<{ job: JobRecord }>(`/api/jobs/${id}/rerun`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset, engine }),
    }),
  deleteJob: (id: string) =>
    apiFetch<{ ok: boolean }>(`/api/jobs/${id}`, { method: "DELETE" }),
  openFolder: (id: string) =>
    apiFetch<{ ok: boolean; path: string }>(`/api/jobs/${id}/open-folder`, {
      method: "POST",
    }),
  getSettings: () => apiFetch<AppSettings>("/api/settings"),
  patchSettings: (patch: Partial<AppSettings>) =>
    apiFetch<AppSettings>("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  testColab: () =>
    apiFetch<{
      colab_installed: boolean;
      colab_ready: boolean;
      colab_session_running: boolean;
      colab_gpu_tier: ColabTierType;
      colab_email: string;
      colab_usage_summary: string;
      colab_message: string;
    }>("/api/settings/test-colab", { method: "POST" }),
  stopColab: () =>
    apiFetch<{ ok: boolean; message: string }>("/api/settings/colab-stop", {
      method: "POST",
    }),
  testHf: () =>
    apiFetch<{ hf_ready: boolean; hf_message: string }>(
      "/api/settings/test-hf",
      { method: "POST" }
    ),
  testModal: () =>
    apiFetch<{ modal_ready: boolean; modal_message: string }>(
      "/api/settings/test-modal",
      { method: "POST" }
    ),
};

export function subscribeEvents(
  onUpdate: (job: JobRecord) => void,
  onDelete: (id: string) => void
): () => void {
  const es = new EventSource("/api/events");
  es.addEventListener("job_update", (ev) => {
    try {
      const parsed = JSON.parse((ev as MessageEvent).data);
      if (parsed?.job) onUpdate(parsed.job);
    } catch {
      // ignore malformed event
    }
  });
  es.addEventListener("job_deleted", (ev) => {
    try {
      const parsed = JSON.parse((ev as MessageEvent).data);
      if (parsed?.id) onDelete(parsed.id);
    } catch {
      // ignore
    }
  });
  return () => es.close();
}

export function formatDuration(seconds: number): string {
  if (!seconds || seconds <= 0) return "";
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }
  return `${m}:${String(rem).padStart(2, "0")}`;
}
