export type HFPreset = "speech_sfx" | "speech_sfx_turbo" | "speech_only";

export interface HFSeparateParams {
  spaceUrl: string;
  hfToken?: string;
  audioBlob: Blob;
  filename: string;
  preset: HFPreset;
  sfxGain: number;
  loudnorm: boolean;
  restoreVoice?: boolean;
  pushToken?: string;
  onEventId?: (eventId: string) => void;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

export interface HFSeparateResult {
  cleanBlob: Blob;
  modelUsed: string;
  gpuName: string;
  elapsedSec: number;
  voiceRestored?: boolean;
}

/**
 * Normalize either `username/space-name`, `https://huggingface.co/spaces/user/space`,
 * or `https://user-space.hf.space` into `https://user-space.hf.space`.
 */
export function normalizeSpaceUrl(raw: string): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";

  const hfSpacesMatch = trimmed.match(
    /^https?:\/\/huggingface\.co\/spaces\/([^/]+)\/([^/?#]+)/i
  );
  if (hfSpacesMatch) {
    const owner = hfSpacesMatch[1].toLowerCase().replace(/[^a-z0-9-]/g, "-");
    const space = hfSpacesMatch[2].toLowerCase().replace(/[^a-z0-9-]/g, "-");
    return `https://${owner}-${space}.hf.space`;
  }

  if (!trimmed.includes("://") && trimmed.includes("/")) {
    const parts = trimmed.split("/").filter(Boolean);
    if (parts.length === 2) {
      const owner = parts[0].toLowerCase().replace(/[^a-z0-9-]/g, "-");
      const space = parts[1].toLowerCase().replace(/[^a-z0-9-]/g, "-");
      return `https://${owner}-${space}.hf.space`;
    }
  }

  const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
  return withProto.replace(/\/+$/, "");
}

function buildAuthHeaders(hfToken?: string): Record<string, string> {
  const token = (hfToken || "").trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function checkSpaceHealth(
  rawSpaceUrl: string,
  hfToken?: string
): Promise<{ ok: boolean; normalizedUrl: string; message: string }> {
  const normalizedUrl = normalizeSpaceUrl(rawSpaceUrl);
  if (!normalizedUrl) {
    return { ok: false, normalizedUrl: "", message: "Enter your HF Space URL first." };
  }

  try {
    const res = await fetch(`${normalizedUrl}/gradio_api/info`, {
      method: "GET",
      headers: buildAuthHeaders(hfToken),
    });
    if (!res.ok) {
      return {
        ok: false,
        normalizedUrl,
        message: `Space returned HTTP ${res.status}. Make sure it is Running.`,
      };
    }
    const data = (await res.json()) as {
      named_endpoints?: Record<string, unknown>;
    };
    const hasEndpoint = Boolean(data?.named_endpoints?.["/separate"]);
    return {
      ok: true,
      normalizedUrl,
      message: hasEndpoint
        ? "Connected — ZeroGPU /separate endpoint ready"
        : "Space reachable (Gradio API online)",
    };
  } catch (err) {
    return {
      ok: false,
      normalizedUrl,
      message: err instanceof Error ? err.message : "Could not reach HF Space.",
    };
  }
}

export interface HFResumeParams {
  spaceUrl: string;
  hfToken?: string;
  eventId: string;
  preset?: HFPreset;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

async function awaitHFSpaceEvent(params: {
  baseUrl: string;
  hfToken?: string;
  eventId: string;
  fallbackModelLabel: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<HFSeparateResult> {
  const { baseUrl, hfToken, eventId, fallbackModelLabel, onProgress, signal } = params;
  const authHeaders = buildAuthHeaders(hfToken);

  onProgress?.(45, "Separating music on ZeroGPU...");
  const sseRes = await fetch(`${baseUrl}/gradio_api/call/separate/${eventId}`, {
    method: "GET",
    headers: authHeaders,
    signal,
  });
  if (!sseRes.ok || !sseRes.body) {
    throw new Error(`HF SSE stream failed (${sseRes.status}).`);
  }

  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let completedData: unknown[] | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      let eventType = "message";
      const dataLines: string[] = [];
      for (const rawLine of block.split("\n")) {
        const line = rawLine.trim();
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      const eventData = dataLines.join("\n");
      if (eventType === "generating") {
        onProgress?.(68, "Running neural separation on ZeroGPU...");
      } else if (eventType === "complete") {
        completedData = JSON.parse(eventData) as unknown[];
      } else if (eventType === "error") {
        throw new Error(`HF ZeroGPU error: ${eventData || "Unknown Space error"}`);
      }
    }
  }

  if (!completedData || completedData.length < 1) {
    throw new Error("HF Space completed without returning an audio file.");
  }

  const audioOut = completedData[0] as
    | { url?: string; path?: string }
    | string
    | null;
  const metaRaw = typeof completedData[1] === "string" ? completedData[1] : "{}";
  let meta: {
    model_used?: string;
    gpu_name?: string;
    elapsed_sec?: number;
    voice_restored?: boolean;
  } = {};
  try {
    meta = JSON.parse(metaRaw);
  } catch {
    meta = {};
  }

  let downloadUrl = "";
  if (typeof audioOut === "string") {
    downloadUrl = audioOut.startsWith("http")
      ? audioOut
      : `${baseUrl}/gradio_api/file=${audioOut}`;
  } else if (audioOut && typeof audioOut === "object") {
    if (audioOut.url) {
      downloadUrl = audioOut.url.startsWith("http")
        ? audioOut.url
        : `${baseUrl}${audioOut.url}`;
    } else if (audioOut.path) {
      downloadUrl = `${baseUrl}/gradio_api/file=${audioOut.path}`;
    }
  }

  if (!downloadUrl) {
    throw new Error("HF Space output audio URL missing.");
  }

  onProgress?.(85, "Downloading cleaned AAC track...");
  const dlRes = await fetch(downloadUrl, {
    method: "GET",
    headers: authHeaders,
    signal,
  });
  if (!dlRes.ok) {
    throw new Error(`Failed to download cleaned audio (${dlRes.status}).`);
  }
  const cleanBlob = await dlRes.blob();

  return {
    cleanBlob,
    modelUsed: meta.model_used || fallbackModelLabel,
    gpuName: meta.gpu_name || "ZeroGPU",
    elapsedSec: Number(meta.elapsed_sec || 0),
    voiceRestored: Boolean(meta.voice_restored),
  };
}

export async function resumeHFSpaceJob(
  params: HFResumeParams
): Promise<HFSeparateResult> {
  const baseUrl = normalizeSpaceUrl(params.spaceUrl);
  if (!baseUrl) {
    throw new Error("Hugging Face Space URL is not configured in Settings.");
  }
  return awaitHFSpaceEvent({
    baseUrl,
    hfToken: params.hfToken,
    eventId: params.eventId,
    fallbackModelLabel: params.preset || "speech_sfx",
    onProgress: params.onProgress,
    signal: params.signal,
  });
}

export async function separateOnHFSpace(
  params: HFSeparateParams
): Promise<HFSeparateResult> {
  const baseUrl = normalizeSpaceUrl(params.spaceUrl);
  if (!baseUrl) {
    throw new Error("Hugging Face Space URL is not configured in Settings.");
  }

  const authHeaders = buildAuthHeaders(params.hfToken);

  // 1) Upload compact extracted audio track directly to Gradio 5
  params.onProgress?.(22, "Uploading extracted audio to HF ZeroGPU...");
  const form = new FormData();
  form.append("files", params.audioBlob, params.filename || "audio.m4a");

  const uploadRes = await fetch(`${baseUrl}/gradio_api/upload`, {
    method: "POST",
    headers: authHeaders,
    body: form,
    signal: params.signal,
  });
  if (!uploadRes.ok) {
    const errText = await uploadRes.text().catch(() => uploadRes.statusText);
    throw new Error(`HF upload failed (${uploadRes.status}): ${errText.slice(0, 200)}`);
  }
  const uploadedPaths = (await uploadRes.json()) as string[];
  const serverPath = uploadedPaths?.[0];
  if (!serverPath) {
    throw new Error("HF Space upload did not return a temporary file path.");
  }

  // 2) Enqueue ZeroGPU prediction (with progressive fallback if Space wasn't redeployed yet)
  params.onProgress?.(32, "Waking ZeroGPU (H200 / Blackwell)...");
  const submitCall = (argMode: "withPush" | "withRestore" | "base") => {
    const payload: unknown[] = [
      { path: serverPath, meta: { _type: "gradio.FileData" } },
      params.preset,
      params.sfxGain,
      params.loudnorm,
    ];
    if (argMode === "withPush") {
      payload.push(Boolean(params.restoreVoice), params.pushToken || "");
    } else if (argMode === "withRestore") {
      payload.push(Boolean(params.restoreVoice));
    }
    return fetch(`${baseUrl}/gradio_api/call/separate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders,
      },
      body: JSON.stringify({ data: payload }),
      signal: params.signal,
    });
  };

  let callRes: Response;
  if (params.pushToken) {
    callRes = await submitCall("withPush");
    if (!callRes.ok && (callRes.status === 400 || callRes.status === 422)) {
      callRes = await submitCall(params.restoreVoice ? "withRestore" : "base");
    }
  } else {
    callRes = await submitCall(params.restoreVoice ? "withRestore" : "base");
  }
  if (!callRes.ok && params.restoreVoice && (callRes.status === 400 || callRes.status === 422)) {
    callRes = await submitCall("base");
  }
  if (!callRes.ok) {
    const errText = await callRes.text().catch(() => callRes.statusText);
    throw new Error(`HF call failed (${callRes.status}): ${errText.slice(0, 200)}`);
  }
  const { event_id: eventId } = (await callRes.json()) as { event_id?: string };
  if (!eventId) {
    throw new Error("HF Space did not return an event_id.");
  }
  params.onEventId?.(eventId);

  // 3) Stream SSE updates & download output audio
  return awaitHFSpaceEvent({
    baseUrl,
    hfToken: params.hfToken,
    eventId,
    fallbackModelLabel: params.preset,
    onProgress: params.onProgress,
    signal: params.signal,
  });
}
