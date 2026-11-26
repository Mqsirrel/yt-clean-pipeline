const CACHE_NAME = "ytclean-pwa-v1";
const CORE_ASSETS = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./icon.svg",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(CORE_ASSETS))
      .catch(() => {})
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== CACHE_NAME && k !== "audio-neural")
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

async function serveSplitWasm(req) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(req);
  if (cached) return cached;

  const [r0, r1] = await Promise.all([
    fetch(`${req.url}.part0`),
    fetch(`${req.url}.part1`),
  ]);
  if (!r0.ok || !r1.ok) {
    return fetch(req);
  }
  const [b0, b1] = await Promise.all([
    r0.arrayBuffer().then((b) => new Uint8Array(b)),
    r1.arrayBuffer().then((b) => new Uint8Array(b)),
  ]);
  const combined = new Uint8Array(b0.length + b1.length);
  combined.set(b0, 0);
  combined.set(b1, b0.length);

  const response = new Response(combined, {
    headers: { "Content-Type": "application/wasm" },
  });
  await cache.put(req, response.clone()).catch(() => {});
  return response;
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.includes("/gradio_api/")) return;
  if (url.pathname.startsWith("/models/")) return;

  if (url.pathname.endsWith("/ort/ort-wasm-simd-threaded.asyncify.wasm")) {
    event.respondWith(serveSplitWasm(req));
    return;
  }

  const isHtml =
    req.mode === "navigate" ||
    (req.headers.get("accept") || "").includes("text/html");

  if (isHtml) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return res;
        })
        .catch(() =>
          caches.match(req).then((cached) => cached || caches.match("./index.html"))
        )
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return res;
      });
    })
  );
});
