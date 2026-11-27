interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
}

interface CfRequestInit extends RequestInit {
  cf?: {
    cacheEverything?: boolean;
    cacheTtl?: number;
  };
}

const MODEL_UPSTREAMS: Record<string, string> = {
  "/models/mrx/mrx.int8.onnx":
    "https://huggingface.co/audiojs/mrx/resolve/dedc823a0bea2ed085d19e8b7f32589d35169ee8/mrx.int8.onnx",
  "/models/tiger/tiger.int8.onnx":
    "https://huggingface.co/audiojs/tiger-dnr/resolve/1c959ab7ff8794dc5663b104ba301687ab95d2ab/tiger.int8.onnx",
};

function applyIsolationAndCorsHeaders(
  url: URL,
  assetResponse: Response
): Response {
  const ct = assetResponse.headers.get("content-type") || "";
  const isHtml =
    ct.includes("text/html") || url.pathname === "/" || url.pathname === "/index.html";
  const isRuntimeOrAsset =
    url.pathname.startsWith("/ort/") || url.pathname.startsWith("/assets/");

  if (!isHtml && !isRuntimeOrAsset) {
    return assetResponse;
  }

  const headers = new Headers(assetResponse.headers);
  if (isHtml) {
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "credentialless");
  }
  if (isRuntimeOrAsset) {
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
  }
  return new Response(assetResponse.body, {
    status: assetResponse.status,
    statusText: assetResponse.statusText,
    headers,
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const upstreamUrl = MODEL_UPSTREAMS[url.pathname];
    if (!upstreamUrl) {
      const assetResponse = await env.ASSETS.fetch(request);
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
    headers.set("Accept-Ranges", "bytes");
    const contentLength = upstream.headers.get("content-length");
    if (contentLength) headers.set("Content-Length", contentLength);
    const etag = upstream.headers.get("etag");
    if (etag) headers.set("ETag", etag);

    return new Response(request.method === "HEAD" ? null : upstream.body, {
      status: 200,
      headers,
    });
  },
};
