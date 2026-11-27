import {
  estimateCloudQuotaSec,
  parseHfTokens,
  parseSpaceUrls,
} from "./hfQuota.ts";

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
  durationSec?: number;
  onEventId?: (
    eventId: string,
    meta?: { spaceUrl: string; tokenIndex: number; sessionHash?: string }
  ) => void;
  onTokenRotate?: (nextIndex: number, totalCount: number) => void;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

export interface HFSeparateResult {
  cleanBlob: Blob;
  modelUsed: string;
  gpuName: string;
  elapsedSec: number;
  voiceRestored?: boolean;
  reservedGpuSec?: number;
  tokenIndexUsed?: number;
}

/**
 * Normalize either `username/space-name`, `https://huggingface.co/spaces/user/space`,
 * or `https://user-space.hf.space` into `https://user-space.hf.space`.
 */
export function normalizeSpaceUrl(raw: string): string {
  const first = parseSpaceUrls(raw)[0];
  return first || "";
}

function buildAuthHeaders(hfToken?: string): Record<string, string> {
  const token = (hfToken || "").trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function isQuotaError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err || "")).toLowerCase();
  return (
    msg.includes("quota") ||
    msg.includes("exceeded") ||
    msg.includes("429") ||
    msg.includes("too many requests") ||
    msg.includes("gpu limit")
  );
}

export function isTerminalCloudError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err || "")).toLowerCase();
  return (
    isQuotaError(err) ||
    msg.includes("hf zerogpu error") ||
    msg.includes("stalled") ||
    msg.includes("expired") ||
    msg.includes("hf call failed (4") ||
    msg.includes("hf upload failed (4") ||
    msg.includes("hf sse stream failed (4") ||
    msg.includes("did not return an audio file") ||
    msg.includes("output audio url missing")
  );
}

export async function checkSpaceHealth(
  rawSpaceUrl: string,
  hfToken?: string
): Promise<{ ok: boolean; normalizedUrl: string; message: string }> {
  const normalizedUrl = normalizeSpaceUrl(rawSpaceUrl);
  if (!normalizedUrl) {
    return { ok: false, normalizedUrl: "", message: "Enter your HF Space URL first." };
  }
  const primaryToken = parseHfTokens(hfToken || "")[0];

  try {
    const res = await fetch(`${normalizedUrl}/gradio_api/info`, {
      method: "GET",
      headers: buildAuthHeaders(primaryToken),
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
  tokenIndex?: number;
  sessionHash?: string;
  durationSec?: number;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

async function awaitHFSpaceEvent(params: {
  baseUrl: string;
  hfToken?: string;
  eventId: string;
  fallbackModelLabel: string;
  preset: HFPreset;
  durationSec?: number;
  isResume?: boolean;
  tokenIndex?: number;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<HFSeparateResult> {
  const {
    baseUrl,
    hfToken,
    eventId,
    fallbackModelLabel,
    preset,
    durationSec,
    isResume = false,
    tokenIndex = 0,
    onProgress,
    signal,
  } = params;
  const authHeaders = buildAuthHeaders(hfToken);

  const internalAbort = new AbortController();
  let stallTriggered = false;
  const onParentAbort = () => {
    internalAbort.abort();
  };
  if (signal) {
    if (signal.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    signal.addEventListener("abort", onParentAbort, { once: true });
  }

  let watchdogTimer: ReturnType<typeof setTimeout> | null = null;
  let progressTimer: ReturnType<typeof setInterval> | null = null;
  let completedData: unknown[] | null = null;

  const estGpuSec = Math.max(
    12,
    estimateCloudQuotaSec(durationSec ?? 60, preset, false, true)
  );
  let virtualPct = isResume ? 46 : 45;
  let isGenerating = false;

  const armWatchdog = (ms: number) => {
    if (watchdogTimer !== null) clearTimeout(watchdogTimer);
    watchdogTimer = setTimeout(() => {
      stallTriggered = true;
      internalAbort.abort();
    }, ms);
  };

  try {
    onProgress?.(45, isResume ? "Resuming cloud job…" : "Separating music on ZeroGPU...");
    armWatchdog(isResume ? 20_000 : 75_000);

    progressTimer = setInterval(() => {
      if (completedData || stallTriggered || signal?.aborted) return;
      const step = isGenerating ? 82 / (estGpuSec * 0.5) : 1.2;
      const cap = isGenerating ? 83 : 66;
      if (virtualPct < cap) {
        virtualPct = Math.min(cap, virtualPct + Math.max(0.8, Math.min(3.5, step)));
        onProgress?.(
          Math.round(virtualPct),
          isGenerating
            ? "Running neural separation on ZeroGPU..."
            : "Waiting in ZeroGPU queue..."
        );
      }
    }, 2000);

    const sseRes = await fetch(`${baseUrl}/gradio_api/call/separate/${eventId}`, {
      method: "GET",
      headers: authHeaders,
      signal: internalAbort.signal,
    });
    if (!sseRes.ok || !sseRes.body) {
      throw new Error(`HF SSE stream failed (${sseRes.status}).`);
    }

    const reader = sseRes.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      armWatchdog(90_000);
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";

      for (const block of blocks) {
        if (!block.trim() || block.trim().startsWith(":")) {
          // SSE keepalive comment line
          continue;
        }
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

        if (eventType === "heartbeat") {
          continue;
        } else if (eventType === "generating") {
          isGenerating = true;
          virtualPct = Math.max(virtualPct, 68);
          onProgress?.(Math.round(virtualPct), "Running neural separation on ZeroGPU...");
        } else if (eventType === "complete") {
          completedData = JSON.parse(eventData) as unknown[];
        } else if (eventType === "error") {
          const detail =
            eventData && eventData !== "null"
              ? eventData
              : "Space worker failed or daily ZeroGPU quota reached";
          throw new Error(`HF ZeroGPU error: ${detail}`);
        } else if (eventType === "message" && eventData.startsWith("{")) {
          // Handle Gradio queue/data JSON payloads seamlessly if ever routed here
          try {
            const msg = JSON.parse(eventData) as {
              msg?: string;
              rank?: number;
              rank_eta?: number;
              eta?: number;
              success?: boolean;
              output?: { data?: unknown[]; error?: string };
              message?: string;
            };
            if (msg.msg === "estimation" && typeof msg.rank === "number") {
              virtualPct = Math.max(virtualPct, 48);
              const etaPart =
                typeof msg.rank_eta === "number"
                  ? ` (~${Math.max(1, Math.round(msg.rank_eta))}s)`
                  : "";
              onProgress?.(
                Math.round(virtualPct),
                `In ZeroGPU queue (#${msg.rank + 1})${etaPart}…`
              );
            } else if (msg.msg === "process_starts") {
              isGenerating = true;
              virtualPct = Math.max(virtualPct, 62);
              onProgress?.(Math.round(virtualPct), "Running neural separation on ZeroGPU...");
            } else if (msg.msg === "process_completed") {
              if (msg.success === false) {
                throw new Error(
                  `HF ZeroGPU error: ${msg.output?.error || "Space processing failed"}`
                );
              }
              completedData = msg.output?.data ?? null;
            } else if (msg.msg === "unexpected_error") {
              throw new Error(`HF ZeroGPU error: ${msg.message || "Unexpected Space error"}`);
            }
          } catch (parseErr) {
            if (parseErr instanceof Error && parseErr.message.startsWith("HF ZeroGPU error")) {
              throw parseErr;
            }
          }
        }
      }
    }
  } catch (err) {
    if (stallTriggered) {
      throw new Error("HF Space stream stalled — job may have expired.");
    }
    throw err;
  } finally {
    if (watchdogTimer !== null) clearTimeout(watchdogTimer);
    if (progressTimer !== null) clearInterval(progressTimer);
    signal?.removeEventListener("abort", onParentAbort);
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
    reserved_gpu_sec?: number;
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
    reservedGpuSec:
      typeof meta.reserved_gpu_sec === "number" ? meta.reserved_gpu_sec : undefined,
    tokenIndexUsed: tokenIndex,
  };
}

export async function resumeHFSpaceJob(
  params: HFResumeParams
): Promise<HFSeparateResult> {
  const baseUrl = normalizeSpaceUrl(params.spaceUrl);
  if (!baseUrl) {
    throw new Error("Hugging Face Space URL is not configured in Settings.");
  }
  const tokens = parseHfTokens(params.hfToken || "");
  const chosenToken = tokens[params.tokenIndex ?? 0] ?? tokens[0];
  return awaitHFSpaceEvent({
    baseUrl,
    hfToken: chosenToken,
    eventId: params.eventId,
    fallbackModelLabel: params.preset || "speech_sfx",
    preset: params.preset || "speech_sfx",
    durationSec: params.durationSec,
    isResume: true,
    tokenIndex: params.tokenIndex ?? 0,
    onProgress: params.onProgress,
    signal: params.signal,
  });
}

async function runSingleCredentialAttempt(params: {
  baseUrl: string;
  token: string;
  tokenIndex: number;
  cachedPath?: string;
  audioBlob: Blob;
  filename: string;
  preset: HFPreset;
  sfxGain: number;
  loudnorm: boolean;
  restoreVoice?: boolean;
  pushToken?: string;
  durationSec?: number;
  onUploaded: (baseUrl: string, serverPath: string) => void;
  onEventId?: HFSeparateParams["onEventId"];
  onProgress?: HFSeparateParams["onProgress"];
  signal?: AbortSignal;
}): Promise<HFSeparateResult> {
  const {
    baseUrl,
    token,
    tokenIndex,
    cachedPath,
    audioBlob,
    filename,
    preset,
    sfxGain,
    loudnorm,
    restoreVoice,
    pushToken,
    durationSec,
    onUploaded,
    onEventId,
    onProgress,
    signal,
  } = params;
  const authHeaders = buildAuthHeaders(token);

  let serverPath = cachedPath;
  if (!serverPath) {
    onProgress?.(22, "Uploading extracted audio to HF ZeroGPU...");
    const form = new FormData();
    form.append("files", audioBlob, filename || "audio.m4a");

    const uploadRes = await fetch(`${baseUrl}/gradio_api/upload`, {
      method: "POST",
      headers: authHeaders,
      body: form,
      signal,
    });
    if (!uploadRes.ok) {
      const errText = await uploadRes.text().catch(() => uploadRes.statusText);
      throw new Error(`HF upload failed (${uploadRes.status}): ${errText.slice(0, 200)}`);
    }
    const uploadedPaths = (await uploadRes.json()) as string[];
    serverPath = uploadedPaths?.[0];
    if (!serverPath) {
      throw new Error("HF Space upload did not return a temporary file path.");
    }
    onUploaded(baseUrl, serverPath);
  }

  onProgress?.(32, "Waking ZeroGPU (H200 / Blackwell)...");
  const submitCall = (argMode: "withPush" | "withRestore" | "base") => {
    const payload: unknown[] = [
      { path: serverPath, meta: { _type: "gradio.FileData" } },
      preset,
      sfxGain,
      loudnorm,
    ];
    if (argMode === "withPush") {
      payload.push(Boolean(restoreVoice), pushToken || "");
    } else if (argMode === "withRestore") {
      payload.push(Boolean(restoreVoice));
    }
    return fetch(`${baseUrl}/gradio_api/call/separate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders,
      },
      body: JSON.stringify({ data: payload }),
      signal,
    });
  };

  let callRes: Response;
  if (pushToken) {
    callRes = await submitCall("withPush");
    if (!callRes.ok && (callRes.status === 400 || callRes.status === 422)) {
      callRes = await submitCall(restoreVoice ? "withRestore" : "base");
    }
  } else {
    callRes = await submitCall(restoreVoice ? "withRestore" : "base");
  }
  if (!callRes.ok && restoreVoice && (callRes.status === 400 || callRes.status === 422)) {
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
  onEventId?.(eventId, { spaceUrl: baseUrl, tokenIndex });

  return awaitHFSpaceEvent({
    baseUrl,
    hfToken: token,
    eventId,
    fallbackModelLabel: preset,
    preset,
    durationSec,
    isResume: false,
    tokenIndex,
    onProgress,
    signal,
  });
}

export async function separateOnHFSpace(
  params: HFSeparateParams
): Promise<HFSeparateResult> {
  const urls = parseSpaceUrls(params.spaceUrl);
  if (urls.length === 0) {
    throw new Error("Hugging Face Space URL is not configured in Settings.");
  }
  const tokens = parseHfTokens(params.hfToken || "");
  const totalAttempts = Math.max(urls.length, tokens.length || 1);
  const uploadedByBase = new Map<string, string>();
  let lastError: unknown;

  for (let i = 0; i < totalAttempts; i++) {
    if (params.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const baseUrl = urls[i % urls.length];
    const tokenIndex = tokens.length > 0 ? i % tokens.length : 0;
    const token = tokens[tokenIndex] ?? "";

    try {
      return await runSingleCredentialAttempt({
        baseUrl,
        token,
        tokenIndex,
        cachedPath: uploadedByBase.get(baseUrl),
        audioBlob: params.audioBlob,
        filename: params.filename,
        preset: params.preset,
        sfxGain: params.sfxGain,
        loudnorm: params.loudnorm,
        restoreVoice: params.restoreVoice,
        pushToken: params.pushToken,
        durationSec: params.durationSec,
        onUploaded: (b, p) => uploadedByBase.set(b, p),
        onEventId: params.onEventId,
        onProgress: params.onProgress,
        signal: params.signal,
      });
    } catch (err) {
      lastError = err;
      const msg = (err instanceof Error ? err.message : String(err || "")).toLowerCase();
      const canRotate =
        i + 1 < totalAttempts &&
        (isQuotaError(err) ||
          msg.includes("(401)") ||
          msg.includes("(403)") ||
          msg.includes("(429)") ||
          msg.includes("space worker failed"));
      if (!canRotate) {
        throw err;
      }
      params.onTokenRotate?.(i + 1, totalAttempts);
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Cloud Boost failed across configured HF tokens.");
}
