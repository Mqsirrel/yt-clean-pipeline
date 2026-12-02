import { describeDirectColabFailure, retryTunnelRequest } from "./colabConnect.ts";
import { logDiag } from "./diagnostics.ts";

export type ColabLifecycleStatus = "sleeping" | "waking" | "ready" | "error";

export interface ColabControllerStatus {
  status: ColabLifecycleStatus;
  tunnelUrl?: string;
  sessionToken?: string;
  gpuTier?: string;
  gpuName?: string;
  modelReady?: boolean;
  activeJobs?: number;
  queueDepth?: number;
  idleRemainingSec?: number;
  idleTimeoutSec?: number;
  usageSummary?: string;
  oauthOk?: boolean;
  oauthMessage?: string;
  lastError?: string | null;
}

export interface ColabWakeResponse {
  status: "ready";
  tunnelUrl: string;
  sessionToken: string;
  gpuTier: string;
  gpuName: string;
  modelReady: boolean;
  activeJobs: number;
  queueDepth: number;
  idleTimeoutSec: number;
  usageSummary: string;
  coldStart: boolean;
}

export interface ColabJobParams {
  controllerUrl: string;
  accessKey: string;
  directMode?: boolean;
  wakeInfo?: { tunnelUrl: string; sessionToken: string };
  audioBlob: Blob;
  filename: string;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  vadGate?: boolean;
  quality: "fast" | "studio";
  title?: string;
  pushToken?: string;
  pushOrigin?: string;
  runId?: string;
  onJobCreated?: (meta: {
    jobId: string;
    tunnelUrl: string;
    sessionToken: string;
    queuePosition: number;
  }) => void;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

export interface ColabResumeParams {
  jobId: string;
  tunnelUrl: string;
  sessionToken: string;
  runId?: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}

export interface ColabJobResult {
  cleanBlob: Blob;
  modelUsed: string;
  gpuName: string;
  elapsedSec: number;
}

const inflightWakes = new Map<string, Promise<ColabWakeResponse>>();

export function resetColabWakeCacheForTests(): void {
  inflightWakes.clear();
}

export function normalizeControllerUrl(raw: string): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
    return trimmed;
  }
  return `https://${trimmed}`;
}

function authHeaders(accessKey: string): Record<string, string> {
  const clean = (accessKey || "").trim();
  return clean ? { Authorization: `Bearer ${clean}` } : {};
}

function tunnelAuthHeaders(sessionToken: string): Record<string, string> {
  const clean = (sessionToken || "").trim();
  return clean
    ? {
        Authorization: `Bearer ${clean}`,
        "X-Session-Token": clean,
      }
    : {};
}

export function isColabTerminalError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err || "")).toLowerCase();
  return (
    msg.includes("401") ||
    msg.includes("403") ||
    msg.includes("404") ||
    msg.includes("expired") ||
    msg.includes("invalid access key") ||
    msg.includes("oauth") ||
    msg.includes("missing tunnel")
  );
}

export async function getColabStatus(
  controllerUrl: string,
  accessKey: string,
  signal?: AbortSignal
): Promise<ColabControllerStatus> {
  const base = normalizeControllerUrl(controllerUrl);
  if (!base) {
    return { status: "sleeping", oauthOk: false, oauthMessage: "Enter controller URL first." };
  }
  const res = await fetch(`${base}/status`, {
    method: "GET",
    headers: authHeaders(accessKey),
    signal,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Controller status failed (${res.status}): ${body.slice(0, 160)}`);
  }
  return (await res.json()) as ColabControllerStatus;
}

export async function wakeColab(
  controllerUrl: string,
  accessKey: string,
  opts?: { force?: boolean; signal?: AbortSignal; runId?: string }
): Promise<ColabWakeResponse> {
  const base = normalizeControllerUrl(controllerUrl);
  if (!base) {
    throw new Error("Enter Azure Wake Controller URL in Settings first.");
  }

  const dedupeKey = `${base}::${accessKey.trim()}`;
  if (!opts?.force) {
    const existing = inflightWakes.get(dedupeKey);
    if (existing) {
      return await existing;
    }
  }

  const tWake0 = performance.now();
  const reqPromise = (async () => {
    const qs = opts?.force ? "?force=1" : "";
    const res = await fetch(`${base}/wake${qs}`, {
      method: "POST",
      headers: authHeaders(accessKey),
      signal: opts?.signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      if (opts?.runId) {
        logDiag("colab_error", {
          runId: opts.runId,
          stage: "wake",
          status: res.status,
          msg: txt.slice(0, 180),
        });
      }
      throw new Error(`Colab wake failed (${res.status}): ${txt.slice(0, 200)}`);
    }
    const wk = (await res.json()) as ColabWakeResponse;
    if (opts?.runId) {
      logDiag("colab_wake_done", {
        runId: opts.runId,
        gpuTier: wk.gpuTier,
        gpuName: wk.gpuName,
        coldStart: wk.coldStart,
        modelReady: wk.modelReady,
        queueDepth: wk.queueDepth,
        wakeMs: Math.round(performance.now() - tWake0),
      });
    }
    return wk;
  })();

  if (!opts?.force) {
    inflightWakes.set(dedupeKey, reqPromise);
  }
  try {
    return await reqPromise;
  } finally {
    if (inflightWakes.get(dedupeKey) === reqPromise) {
      inflightWakes.delete(dedupeKey);
    }
  }
}

export async function sleepColab(
  controllerUrl: string,
  accessKey: string,
  force = false
): Promise<{ status: string; stopped: boolean; message: string }> {
  const base = normalizeControllerUrl(controllerUrl);
  if (!base) {
    throw new Error("Controller URL is not configured.");
  }
  const qs = force ? "?force=1" : "";
  const res = await fetch(`${base}/sleep${qs}`, {
    method: "POST",
    headers: authHeaders(accessKey),
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`Colab sleep failed (${res.status}): ${txt.slice(0, 180)}`);
  }
  return (await res.json()) as { status: string; stopped: boolean; message: string };
}

interface TunnelJobSnapshot {
  jobId: string;
  status: "queued" | "running" | "done" | "error";
  pct: number;
  detail: string;
  queuePosition: number;
  elapsedSec: number;
  modelUsed: string;
  gpuName: string;
  error?: string | null;
}

async function pollColabJobToCompletion(params: {
  tunnelUrl: string;
  sessionToken: string;
  jobId: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<TunnelJobSnapshot> {
  const { tunnelUrl, sessionToken, jobId, onProgress, signal } = params;
  const startedAt = Date.now();
  const maxWaitMs = 15 * 60 * 1000;

  while (Date.now() - startedAt < maxWaitMs) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const res = await fetch(`${tunnelUrl}/jobs/${jobId}`, {
      method: "GET",
      headers: tunnelAuthHeaders(sessionToken),
      signal,
    });
    if (res.status === 404 || res.status === 502 || res.status === 530) {
      throw new Error(`Colab job expired or tunnel unavailable (${res.status}).`);
    }
    if (!res.ok) {
      throw new Error(`Colab job status error (${res.status}).`);
    }
    const snap = (await res.json()) as TunnelJobSnapshot;
    const mappedPct = Math.min(89, Math.max(30, Math.round(30 + (snap.pct / 100) * 58)));
    const detail =
      snap.status === "queued" && snap.queuePosition > 0
        ? `Queued (#${snap.queuePosition + 1} on Colab GPU)...`
        : snap.detail || "Separating music on Colab GPU...";
    onProgress?.(mappedPct, detail);

    if (snap.status === "done") return snap;
    if (snap.status === "error") {
      throw new Error(snap.error || "Colab GPU separation failed.");
    }
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }, 1500);
      const onAbort = () => {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }

  throw new Error("Colab GPU job timed out.");
}

async function awaitColabJobAndFetchResult(params: {
  tunnelUrl: string;
  sessionToken: string;
  jobId: string;
  runId?: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<ColabJobResult> {
  const { tunnelUrl, sessionToken, jobId, runId, onProgress, signal } = params;
  const base = tunnelUrl.replace(/\/+$/, "");

  let finalSnap: TunnelJobSnapshot | null = null;
  try {
    const sseRes = await fetch(`${base}/jobs/${jobId}/events`, {
      method: "GET",
      headers: tunnelAuthHeaders(sessionToken),
      signal,
    });
    if (sseRes.status === 404 || sseRes.status === 401 || sseRes.status === 530) {
      throw new Error(`Colab job expired (${sseRes.status}).`);
    }
    if (!sseRes.ok || !sseRes.body) {
      finalSnap = await pollColabJobToCompletion({
        tunnelUrl: base,
        sessionToken,
        jobId,
        onProgress,
        signal,
      });
    } else {
      const reader = sseRes.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const blocks = buf.split("\n\n");
        buf = blocks.pop() ?? "";
        for (const block of blocks) {
          if (!block.trim() || block.trim().startsWith(":")) continue;
          const dataLine = block
            .split("\n")
            .find((ln) => ln.trim().startsWith("data:"))
            ?.trim()
            .slice(5)
            .trim();
          if (!dataLine) continue;
          try {
            const snap = JSON.parse(dataLine) as TunnelJobSnapshot;
            const mappedPct = Math.min(89, Math.max(30, Math.round(30 + (snap.pct / 100) * 58)));
            const detail =
              snap.status === "queued" && snap.queuePosition > 0
                ? `Queued (#${snap.queuePosition + 1} on Colab GPU)...`
                : snap.detail || "Separating music on Colab GPU...";
            onProgress?.(mappedPct, detail);
            if (snap.status === "done") {
              finalSnap = snap;
              break;
            }
            if (snap.status === "error") {
              throw new Error(snap.error || "Colab GPU separation failed.");
            }
          } catch (err) {
            if (err instanceof Error && !err.message.includes("JSON")) {
              throw err;
            }
          }
        }
        if (finalSnap) break;
      }

      if (!finalSnap) {
        finalSnap = await pollColabJobToCompletion({
          tunnelUrl: base,
          sessionToken,
          jobId,
          onProgress,
          signal,
        });
      }
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    if (isColabTerminalError(err)) {
      throw err;
    }
    // Transient SSE drop (e.g. mobile network blip): fall back to status polling seamlessly
    finalSnap = await pollColabJobToCompletion({
      tunnelUrl: base,
      sessionToken,
      jobId,
      onProgress,
      signal,
    });
  }

  onProgress?.(90, "Downloading cleaned audio from Colab GPU...");
  const tDl0 = performance.now();
  const resultRes = await fetch(`${base}/jobs/${jobId}/result.m4a`, {
    method: "GET",
    headers: tunnelAuthHeaders(sessionToken),
    signal,
  });
  if (!resultRes.ok) {
    if (runId) {
      logDiag("colab_error", { runId, stage: "download", status: resultRes.status });
    }
    throw new Error(`Failed downloading clean audio from Colab (${resultRes.status}).`);
  }
  const cleanBlob = await resultRes.blob();
  if (cleanBlob.size === 0) {
    throw new Error("Colab returned empty cleaned audio.");
  }

  const elapsedSec =
    Number(resultRes.headers.get("X-Elapsed-Sec")) || Number(finalSnap.elapsedSec) || 0;
  const modelUsed = resultRes.headers.get("X-Model-Used") || finalSnap.modelUsed || "DBS-TIGER-DnR";
  const gpuName = resultRes.headers.get("X-Gpu-Name") || finalSnap.gpuName || "Colab GPU";

  if (runId) {
    logDiag("colab_done", {
      runId,
      model: modelUsed,
      gpuName,
      inferMs: Math.round(elapsedSec * 1000),
      downloadMs: Math.round(performance.now() - tDl0),
      outKb: Math.round(cleanBlob.size / 1024),
    });
  }

  return {
    cleanBlob,
    modelUsed,
    gpuName,
    elapsedSec,
  };
}

export async function submitAndAwaitColabJob(
  params: ColabJobParams
): Promise<ColabJobResult> {
  const {
    controllerUrl,
    accessKey,
    wakeInfo,
    audioBlob,
    filename,
    preset,
    sfxGain,
    loudnorm,
    quality,
    title,
    pushToken,
    pushOrigin,
    runId,
    onJobCreated,
    onProgress,
    signal,
  } = params;

  const isDirect = Boolean(params.directMode || !normalizeControllerUrl(controllerUrl));
  if (isDirect && (!wakeInfo?.tunnelUrl || !wakeInfo?.sessionToken)) {
    throw new Error("Connect your Google Colab GPU link in Settings first.");
  }

  onProgress?.(22, isDirect ? "Connecting to Colab GPU..." : "Waking Colab GPU...");
  let target =
    wakeInfo?.tunnelUrl && wakeInfo?.sessionToken
      ? {
          tunnelUrl: wakeInfo.tunnelUrl.replace(/\/+$/, ""),
          sessionToken: wakeInfo.sessionToken,
        }
      : await wakeColab(controllerUrl, accessKey, { signal, runId });

  const postJob = async (tunnelUrl: string, sessionToken: string): Promise<Response> => {
    onProgress?.(27, "Uploading audio to Colab GPU...");
    const form = new FormData();
    form.append("file", audioBlob, filename || "audio.m4a");
    form.append("preset", preset);
    form.append("sfx_gain", String(sfxGain));
    form.append("loudnorm", String(loudnorm));
    form.append("vad_gate", String(params.vadGate ?? true));
    form.append("quality", quality);
    if (title) form.append("title", title);
    if (pushToken && pushOrigin) {
      form.append("push_token", pushToken);
      form.append("push_origin", pushOrigin);
    }

    return await fetch(`${tunnelUrl.replace(/\/+$/, "")}/jobs`, {
      method: "POST",
      headers: tunnelAuthHeaders(sessionToken),
      body: form,
      signal,
    });
  };

  let tUpload0 = performance.now();
  let submitRes: Response | null = null;
  let networkErr: unknown = null;
  try {
    const send = () => postJob(target.tunnelUrl, target.sessionToken);
    submitRes = isDirect ? await retryTunnelRequest(send, { signal }) : await send();
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    networkErr = err;
  }

  // If cached tunnel became stale (401/502/503/530 or unreachable), force re-wake once cleanly (controller mode)
  if (
    networkErr ||
    !submitRes ||
    submitRes.status === 401 ||
    submitRes.status === 502 ||
    submitRes.status === 503 ||
    submitRes.status === 530
  ) {
    if (isDirect) {
      throw new Error(describeDirectColabFailure(submitRes?.status ?? null, networkErr));
    }
    if (runId) {
      logDiag("fallback", {
        runId,
        from: "colab_cached_tunnel",
        to: "colab_rewake",
        reason: networkErr
          ? String(networkErr instanceof Error ? networkErr.message : networkErr)
          : `HTTP ${submitRes?.status ?? 0}`,
      });
    }
    onProgress?.(24, "Re-waking Colab GPU...");
    const freshWake = await wakeColab(controllerUrl, accessKey, { force: true, signal, runId });
    target = {
      tunnelUrl: freshWake.tunnelUrl.replace(/\/+$/, ""),
      sessionToken: freshWake.sessionToken,
    };
    tUpload0 = performance.now();
    submitRes = await postJob(target.tunnelUrl, target.sessionToken);
  }

  if (!submitRes.ok) {
    const errText = await submitRes.text().catch(() => "");
    if (runId) {
      logDiag("colab_error", {
        runId,
        stage: "submit",
        status: submitRes.status,
        msg: errText.slice(0, 180),
      });
    }
    throw new Error(`Colab job submit failed (${submitRes.status}): ${errText.slice(0, 180)}`);
  }

  if (runId) {
    logDiag("colab_upload_done", {
      runId,
      uploadMs: Math.round(performance.now() - tUpload0),
      audioMb: Number((audioBlob.size / 1048576).toFixed(2)),
      quality,
    });
  }

  const submitted = (await submitRes.json()) as {
    jobId: string;
    queuePosition?: number;
  };
  const queuePosition = Number(submitted.queuePosition ?? 0);
  onJobCreated?.({
    jobId: submitted.jobId,
    tunnelUrl: target.tunnelUrl,
    sessionToken: target.sessionToken,
    queuePosition,
  });

  onProgress?.(
    30,
    queuePosition > 0
      ? `Queued (#${queuePosition + 1} on Colab GPU)...`
      : "Separating music on Colab GPU..."
  );

  return await awaitColabJobAndFetchResult({
    tunnelUrl: target.tunnelUrl,
    sessionToken: target.sessionToken,
    jobId: submitted.jobId,
    runId,
    onProgress,
    signal,
  });
}

export async function resumeColabJob(params: ColabResumeParams): Promise<ColabJobResult> {
  return await awaitColabJobAndFetchResult({
    jobId: params.jobId,
    tunnelUrl: params.tunnelUrl,
    sessionToken: params.sessionToken,
    runId: params.runId,
    onProgress: params.onProgress,
    signal: params.signal,
  });
}
