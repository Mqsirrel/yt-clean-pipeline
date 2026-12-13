import {
  getModelUpstreamsMap,
  getSplitModelsMap,
} from "./src/lib/modelsManifest.ts";
import {
  handleAnalyticsRoutes,
  parseRetentionDays,
  pruneOldTelemetry,
  type AnalyticsEnv,
  type D1DatabaseLike,
} from "./src/lib/analyticsWorker.ts";
import { handleColabRendezvous } from "./src/lib/colabRendezvous.ts";
import {
  encryptWebPushPayload,
  sealPushSubscription,
  signVapidJwt,
  unsealPushSubscription,
  type PushSubscriptionShape,
} from "./src/lib/webPushCrypto.ts";

interface Env extends AnalyticsEnv {
  ASSETS: { fetch(request: Request): Promise<Response> };
  VAPID_PUBLIC_KEY?: string;
  VAPID_PRIVATE_JWK?: string;
  VAPID_SUBJECT?: string;
  PUSH_SIGNING_SECRET?: string;
  ANALYTICS_DB?: D1DatabaseLike;
  ANALYTICS_ADMIN_KEY?: string;
}

interface CfRequestInit extends RequestInit {
  cf?: {
    cacheEverything?: boolean;
    cacheTtl?: number;
  };
}

const MODEL_UPSTREAMS: Record<string, string> = getModelUpstreamsMap();

const SPLIT_MODELS: Record<string, number> = getSplitModelsMap();

function applyIsolationAndCorsHeaders(
  url: URL,
  assetResponse: Response
): Response {
  const ct = assetResponse.headers.get("content-type") || "";
  const isHtml =
    ct.includes("text/html") ||
    url.pathname === "/" ||
    url.pathname === "/index.html" ||
    url.pathname === "/showcase" ||
    url.pathname === "/showcase/" ||
    url.pathname === "/showcase.html";
  const isJsModuleOrWorker =
    (url.pathname.startsWith("/assets/") && /\.js$/i.test(url.pathname)) ||
    (url.pathname.startsWith("/ort/") && /\.(?:m?js)$/i.test(url.pathname)) ||
    url.pathname === "/sw.js";
  const isSameOriginAsset =
    url.pathname.startsWith("/ort/") ||
    url.pathname.startsWith("/assets/") ||
    url.pathname.startsWith("/models/") ||
    url.pathname.startsWith("/icons/") ||
    url.pathname.startsWith("/images/") ||
    url.pathname === "/sw.js" ||
    url.pathname === "/manifest.webmanifest" ||
    url.pathname === "/icon.svg" ||
    url.pathname === "/precache-manifest.json";
  const isShareCard = url.pathname === "/og-card.png";

  if (!isHtml && !isSameOriginAsset && !isShareCard) {
    return assetResponse;
  }

  const headers = new Headers(assetResponse.headers);
  // Safari/WebKit requires COEP: require-corp (it ignores credentialless) to enable SharedArrayBuffer.
  if (isHtml || isJsModuleOrWorker) {
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  }
  if (isSameOriginAsset) {
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
  } else if (isShareCard) {
    headers.set("Cross-Origin-Resource-Policy", "cross-origin");
  }
  return new Response(assetResponse.body, {
    status: assetResponse.status,
    statusText: assetResponse.statusText,
    headers,
  });
}

async function serveSplitModel(
  request: Request,
  url: URL,
  env: Env,
  partsCount: number
): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", { status: 405 });
  }

  const partRequests = Array.from({ length: partsCount }, (_, idx) =>
    new Request(new URL(`${url.pathname}.part${idx}`, url.origin).toString(), {
      method: request.method,
    })
  );

  const partResponses = await Promise.all(partRequests.map((req) => env.ASSETS.fetch(req)));
  if (partResponses.some((r) => !r.ok)) {
    return new Response("Fast model asset not found", { status: 404 });
  }

  const lengths = partResponses.map((r) => Number(r.headers.get("content-length") || 0));
  const headers = new Headers();
  headers.set("Content-Type", "application/octet-stream");
  headers.set("Cache-Control", "public, max-age=31536000, immutable");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  if (lengths.every((len) => len > 0)) {
    headers.set(
      "Content-Length",
      String(lengths.reduce((acc, len) => acc + len, 0))
    );
  }

  if (request.method === "HEAD") {
    return new Response(null, { status: 200, headers });
  }

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        for (const resp of partResponses) {
          if (!resp.body) continue;
          const reader = resp.body.getReader();
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            if (value) controller.enqueue(value);
          }
        }
        controller.close();
      } catch (err) {
        controller.error(err);
      }
    },
  });

  return new Response(stream, { status: 200, headers });
}

const MAX_PUSH_BODY_BYTES = 8192;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

async function readBoundedJson<T>(request: Request, maxBytes: number): Promise<T | Response> {
  const lenHeader = Number(request.headers.get("content-length") || 0);
  if (Number.isFinite(lenHeader) && lenHeader > maxBytes) {
    return jsonResponse({ error: "Payload too large." }, 413);
  }
  const raw = await request.text();
  if (raw.length > maxBytes) {
    return jsonResponse({ error: "Payload too large." }, 413);
  }
  return JSON.parse(raw) as T;
}

async function handlePushRoutes(request: Request, url: URL, env: Env): Promise<Response> {
  const pushConfigured = Boolean(
    env.VAPID_PUBLIC_KEY && env.VAPID_PRIVATE_JWK && env.PUSH_SIGNING_SECRET
  );

  if (url.pathname === "/api/push/vapid-public-key" && request.method === "GET") {
    return jsonResponse({
      enabled: pushConfigured,
      publicKey: pushConfigured ? env.VAPID_PUBLIC_KEY : null,
    });
  }

  if (!pushConfigured || !env.PUSH_SIGNING_SECRET || !env.VAPID_PRIVATE_JWK) {
    return jsonResponse({ error: "Web Push secrets are not configured on Worker." }, 503);
  }

  if (url.pathname === "/api/push/seal" && request.method === "POST") {
    try {
      const parsed = await readBoundedJson<{
        subscription?: PushSubscriptionShape;
        lang?: "en" | "ar";
      }>(request, MAX_PUSH_BODY_BYTES);
      if (parsed instanceof Response) return parsed;
      const body = parsed;
      if (!body?.subscription) {
        return jsonResponse({ error: "Missing subscription." }, 400);
      }
      const pushToken = await sealPushSubscription(
        body.subscription,
        env.PUSH_SIGNING_SECRET,
        { lang: body.lang === "ar" ? "ar" : "en" }
      );
      return jsonResponse({ pushToken });
    } catch (err) {
      return jsonResponse(
        { error: err instanceof Error ? err.message : "Failed to seal subscription." },
        400
      );
    }
  }

  if (url.pathname === "/api/push/notify" && request.method === "POST") {
    try {
      const parsed = await readBoundedJson<{
        pushToken?: string;
        title?: string;
        body?: string;
      }>(request, MAX_PUSH_BODY_BYTES);
      if (parsed instanceof Response) return parsed;
      const body = parsed;
      if (!body?.pushToken) {
        return jsonResponse({ error: "Missing pushToken." }, 400);
      }
      const sub = await unsealPushSubscription(body.pushToken, env.PUSH_SIGNING_SECRET);
      const isAr = sub.lang === "ar";
      const notifTitle =
        body.title || (isAr ? "اكتملت إزالة الموسيقى" : "YT Clean finished");
      const notifBody =
        body.body ||
        (isAr
          ? "اضغط لحفظ الفيديو النظيف في مكتبتك."
          : "Tap to finish saving your clean video.");

      const payloadBytes = new TextEncoder().encode(
        JSON.stringify({
          title: notifTitle,
          body: notifBody,
          resumeCloud: true,
        })
      );
      const encrypted = await encryptWebPushPayload(
        payloadBytes,
        sub.keys.p256dh,
        sub.keys.auth
      );
      const ep = new URL(sub.endpoint);
      const audience = `${ep.protocol}//${ep.host}`;
      const authHeader = await signVapidJwt(
        audience,
        env.VAPID_SUBJECT || "mailto:admin@yt-clean.mqrin.workers.dev",
        env.VAPID_PRIVATE_JWK
      );

      const pushRes = await fetch(sub.endpoint, {
        method: "POST",
        headers: {
          Authorization: authHeader,
          "Content-Encoding": "aes128gcm",
          "Content-Type": "application/octet-stream",
          TTL: "3600",
          Urgency: "high",
        },
        body: encrypted,
      });

      if (!pushRes.ok) {
        const errText = await pushRes.text().catch(() => pushRes.statusText);
        return jsonResponse(
          { ok: false, status: pushRes.status, error: errText.slice(0, 200) },
          502
        );
      }

      return jsonResponse({ ok: true, status: pushRes.status });
    } catch (err) {
      return jsonResponse(
        { ok: false, error: err instanceof Error ? err.message : "Push relay failed." },
        400
      );
    }
  }

  return jsonResponse({ error: "Not Found" }, 404);
}

export default {
  async fetch(
    request: Request,
    env: Env,
    ctx?: { waitUntil(promise: Promise<unknown>): void }
  ): Promise<Response> {
    const url = new URL(request.url);

    if (
      url.pathname.startsWith("/api/telemetry/") ||
      url.pathname.startsWith("/api/analytics/") ||
      url.pathname === "/analytics" ||
      url.pathname === "/analytics/"
    ) {
      return handleAnalyticsRoutes(request, url, env, ctx);
    }

    if (url.pathname.startsWith("/api/colab/")) {
      return handleColabRendezvous(request, url, env);
    }

    if (url.pathname.startsWith("/api/push/")) {
      return handlePushRoutes(request, url, env);
    }

    const splitParts = SPLIT_MODELS[url.pathname];
    if (splitParts) {
      return serveSplitModel(request, url, env, splitParts);
    }

    const upstreamUrl = MODEL_UPSTREAMS[url.pathname];
    if (!upstreamUrl) {
      const assetReq =
        url.pathname === "/showcase" || url.pathname === "/showcase/"
          ? new Request(new URL("/showcase.html", url.origin).toString(), {
              method: request.method,
              headers: request.headers,
            })
          : request;
      const assetResponse = await env.ASSETS.fetch(assetReq);
      return applyIsolationAndCorsHeaders(url, assetResponse);
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // Stream directly from upstream with Cloudflare edge caching enabled (avoids cloning 31 MB in Worker RAM).
    const init: CfRequestInit = {
      method: request.method,
      redirect: "follow",
      cf: {
        cacheEverything: true,
        cacheTtl: 31536000,
      },
    };
    const upstream = await fetch(upstreamUrl, init);
    if (!upstream.ok) {
      return new Response(`Upstream model error (${upstream.status})`, { status: 502 });
    }

    const headers = new Headers();
    headers.set("Content-Type", "application/octet-stream");
    headers.set("Cache-Control", "public, max-age=31536000, immutable");
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    const contentLength = upstream.headers.get("content-length");
    if (contentLength) headers.set("Content-Length", contentLength);
    const etag = upstream.headers.get("etag");
    if (etag) headers.set("ETag", etag);

    return new Response(request.method === "HEAD" ? null : upstream.body, {
      status: 200,
      headers,
    });
  },

  async scheduled(
    _controller: { scheduledTime?: number; cron?: string },
    env: Env,
    ctx: { waitUntil(promise: Promise<unknown>): void }
  ): Promise<void> {
    if (!env.ANALYTICS_DB) return;
    const retentionDays = parseRetentionDays(env.ANALYTICS_RETENTION_DAYS);
    ctx.waitUntil(
      pruneOldTelemetry(env.ANALYTICS_DB, { eventRetentionDays: retentionDays }).catch(() => {})
    );
  },
};
