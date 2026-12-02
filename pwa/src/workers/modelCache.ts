import {
  getModelEntry,
  getSameOriginModelRoute,
  type OfflineModelId,
} from "../lib/modelsManifest.ts";

export async function defaultComputeSha256(bytes: Uint8Array): Promise<string> {
  const buffer =
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
      ? bytes.buffer
      : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const digest = await crypto.subtle.digest("SHA-256", buffer as ArrayBuffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function readCachedVerifiedBytes(
  store: Cache,
  key: string,
  expectedSha: string | null | undefined,
  computeSha256: (bytes: Uint8Array) => Promise<string> = defaultComputeSha256
): Promise<Uint8Array | null> {
  const hit = await store.match(key);
  if (!hit) return null;
  const bytes = new Uint8Array(await hit.arrayBuffer());
  const verifiedHeader = hit.headers.get("X-Verified-Sha256");
  if (!expectedSha || verifiedHeader === expectedSha) {
    return bytes;
  }
  if ((await computeSha256(bytes)) === expectedSha) {
    const stampedBlob = new Blob([bytes.buffer as ArrayBuffer], {
      type: "application/octet-stream",
    });
    await store
      .put(
        key,
        new Response(stampedBlob, {
          status: 200,
          statusText: "OK",
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(stampedBlob.size),
            "X-Verified-Sha256": expectedSha,
          },
        })
      )
      .catch(() => {});
    return bytes;
  }
  await store.delete(key).catch(() => {});
  return null;
}

export async function readResponseToBytes(res: Response): Promise<Uint8Array> {
  // Never call res.clone() inside Worker on iOS Safari; read into Uint8Array once.
  const reader = res.body?.getReader?.();
  if (!reader) {
    return new Uint8Array(await res.arrayBuffer());
  }
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (value && value.length > 0) {
      chunks.push(value);
      loaded += value.length;
    }
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.length;
  }
  return bytes;
}

export async function storeVerifiedBytes(
  store: Cache,
  key: string,
  bytes: Uint8Array,
  sha: string | null | undefined
): Promise<void> {
  const blob = new Blob([bytes.buffer as ArrayBuffer], {
    type: "application/octet-stream",
  });
  const headers: Record<string, string> = {
    "Content-Type": "application/octet-stream",
    "Content-Length": String(blob.size),
  };
  if (sha) {
    headers["X-Verified-Sha256"] = sha;
  }
  await store
    .put(
      key,
      new Response(blob, {
        status: 200,
        statusText: "OK",
        headers,
      })
    )
    .catch(() => {});
}

export async function resolveWebGpuWasmFromCacheOrFetch(params: {
  baseUrl: string;
  matchAnyCache: (url: string) => Promise<Response | undefined>;
  fetchFn: typeof fetch;
  openCache: (name: string) => Promise<Cache | null>;
}): Promise<{ mjs: string; wasm: string; revoke: () => void }> {
  const ortBase = `${params.baseUrl}ort/`;
  const mjs = `${ortBase}ort-wasm-simd-threaded.asyncify.mjs`;
  const virtualWasmUrl = `${ortBase}ort-wasm-simd-threaded.asyncify.wasm`;

  let blob: Blob | null = null;
  const hit = await params.matchAnyCache(virtualWasmUrl);
  if (hit) {
    const cachedBlob = await hit.blob();
    blob =
      cachedBlob.type === "application/wasm"
        ? cachedBlob
        : new Blob([cachedBlob], { type: "application/wasm" });
  }

  if (!blob) {
    const [r0, r1] = await Promise.all([
      params.fetchFn(`${virtualWasmUrl}.part0`),
      params.fetchFn(`${virtualWasmUrl}.part1`),
    ]);
    if (!r0.ok || !r1.ok) {
      throw new Error("Failed to load WebGPU WASM runtime chunks.");
    }
    const [b0, b1] = await Promise.all([r0.blob(), r1.blob()]);
    blob = new Blob([b0, b1], { type: "application/wasm" });
    const store = await params.openCache("ytclean-pwa-wasm");
    if (store) {
      await store
        .put(
          virtualWasmUrl,
          new Response(blob, {
            status: 200,
            statusText: "OK",
            headers: {
              "Content-Type": "application/wasm",
              "Content-Length": String(blob.size),
            },
          })
        )
        .catch(() => {});
    }
  }

  const blobUrl = URL.createObjectURL(blob);
  return {
    mjs,
    wasm: blobUrl,
    revoke: () => URL.revokeObjectURL(blobUrl),
  };
}

export async function prefetchModelToCache(params: {
  model: OfflineModelId;
  baseUrl: string;
  hostedUrl: string;
  fetchFn: typeof fetch;
  openCache: (name: string) => Promise<Cache | null>;
  post: (payload: unknown, transfers?: Transferable[]) => void;
  id?: string;
}): Promise<void> {
  const entry = getModelEntry(params.model);
  const isSameOriginModel = entry.bundled;
  const normalizedBase = params.baseUrl.endsWith("/") ? params.baseUrl : `${params.baseUrl}/`;
  const url = isSameOriginModel
    ? `${normalizedBase}${getSameOriginModelRoute(params.model).slice(1)}`
    : params.hostedUrl;

  const store = await params.openCache("audio-neural");
  if (store) {
    const hit = await store.match(url);
    if (hit) {
      const len = Number(hit.headers.get("content-length") || 1);
      params.post({ type: "prefetch_progress", id: params.id, model: params.model, loaded: len, total: len });
      params.post({ type: "prefetch_done", id: params.id, model: params.model });
      return;
    }
  }

  const fetchOpts: RequestInit = isSameOriginModel
    ? { mode: "same-origin" }
    : { mode: "cors", credentials: "omit" };
  const res = await params.fetchFn(url, fetchOpts);
  if (!res.ok) {
    throw new Error(`Failed to download ${params.model} (${res.status})`);
  }
  const total = Number(res.headers.get("content-length")) || null;
  const reader = res.body?.getReader?.();
  let blob: Blob;
  if (reader) {
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.length > 0) {
        chunks.push(value);
        loaded += value.length;
        params.post({ type: "prefetch_progress", id: params.id, model: params.model, loaded, total });
      }
    }
    const parts: BlobPart[] = chunks.map(
      (c) => c.buffer.slice(c.byteOffset, c.byteOffset + c.byteLength) as ArrayBuffer
    );
    blob = new Blob(parts, { type: "application/octet-stream" });
  } else {
    blob = await res.blob();
    params.post({
      type: "prefetch_progress",
      id: params.id,
      model: params.model,
      loaded: blob.size,
      total: total || blob.size,
    });
  }
  if (store) {
    await store.put(
      url,
      new Response(blob, {
        status: 200,
        statusText: "OK",
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(blob.size),
        },
      })
    );
  }
  params.post({ type: "prefetch_done", id: params.id, model: params.model });
}
