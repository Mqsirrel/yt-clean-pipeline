const RAW_VERSION = "__PRECACHE_VERSION__";
const CACHE_NAME = RAW_VERSION.startsWith("__") ? "ytclean-pwa-dev" : RAW_VERSION;
const PRECACHE_ASSETS = /*__PRECACHE_ASSETS__*/ [];
const CORE_ASSETS = Array.from(
  new Set(["./", "./index.html", "./manifest.webmanifest", "./icon.svg", ...PRECACHE_ASSETS])
);

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.allSettled(
          CORE_ASSETS.map((url) => cache.add(new Request(url, { cache: "reload" })))
        )
      )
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
  const cached = await caches.match(req);
  if (cached) return cached;

  const [r0, r1] = await Promise.all([
    fetch(`${req.url}.part0`),
    fetch(`${req.url}.part1`),
  ]);
  if (!r0.ok || !r1.ok) {
    return fetch(req);
  }
  const [b0, b1] = await Promise.all([r0.blob(), r1.blob()]);
  const combined = new Blob([b0, b1], { type: "application/wasm" });
  const headers = {
    "Content-Type": "application/wasm",
    "Content-Length": String(combined.size),
    "Cross-Origin-Resource-Policy": "same-origin",
  };

  const cache = await caches.open(CACHE_NAME);
  await cache
    .put(req, new Response(combined, { status: 200, statusText: "OK", headers }))
    .catch(() => {});

  return new Response(combined, { status: 200, statusText: "OK", headers });
}

async function readLocalMediaItem(id) {
  return new Promise((resolve, reject) => {
    const openReq = indexedDB.open("ytclean-offline-v1", 1);
    openReq.onupgradeneeded = () => {
      const db = openReq.result;
      if (!db.objectStoreNames.contains("items")) {
        const store = db.createObjectStore("items", { keyPath: "id" });
        store.createIndex("createdAt", "createdAt", { unique: false });
      }
    };
    openReq.onerror = () => reject(openReq.error || new Error("IndexedDB open failed"));
    openReq.onsuccess = () => {
      const db = openReq.result;
      try {
        const tx = db.transaction("items", "readonly");
        const getReq = tx.objectStore("items").get(id);
        getReq.onsuccess = () => {
          db.close();
          resolve(getReq.result || null);
        };
        getReq.onerror = () => {
          db.close();
          reject(getReq.error || new Error("IndexedDB get failed"));
        };
      } catch (err) {
        db.close();
        reject(err);
      }
    };
  });
}

async function readOpfsLibraryFile(opfsPath) {
  if (!opfsPath || !self.navigator?.storage?.getDirectory) return null;
  try {
    const parts = String(opfsPath).split("/").filter(Boolean);
    if (parts.length === 0) return null;
    let dir = await self.navigator.storage.getDirectory();
    for (let i = 0; i < parts.length - 1; i++) {
      dir = await dir.getDirectoryHandle(parts[i], { create: false });
    }
    const fileHandle = await dir.getFileHandle(parts[parts.length - 1], { create: false });
    return await fileHandle.getFile();
  } catch {
    return null;
  }
}

async function serveLocalMedia(req, id) {
  let item = null;
  try {
    item = id ? await readLocalMediaItem(id) : null;
  } catch {
    item = null;
  }

  let sourceBlob = null;
  if (item?.opfsPath) {
    sourceBlob = await readOpfsLibraryFile(item.opfsPath);
  }
  if (!sourceBlob && item?.blob) {
    sourceBlob = item.blob;
  }

  if (!item || !sourceBlob) {
    return new Response("Not Found", {
      status: 404,
      headers: {
        "Cache-Control": "no-store",
        "Cross-Origin-Resource-Policy": "same-origin",
      },
    });
  }

  const blob = sourceBlob;
  const total = blob.size;
  const contentType = item.mimeType || blob.type || (item.hasVideo ? "video/mp4" : "audio/mp4");
  const rangeHeader = req.headers.get("range");

  const baseHeaders = {
    "Content-Type": contentType,
    "Accept-Ranges": "bytes",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
  };

  if (!rangeHeader) {
    return new Response(req.method === "HEAD" ? null : blob, {
      status: 200,
      statusText: "OK",
      headers: {
        ...baseHeaders,
        "Content-Length": String(total),
      },
    });
  }

  const match = /^bytes=(\d*)-(\d*)$/i.exec(rangeHeader.trim());
  let start = 0;
  let end = total - 1;
  let invalid = !match || (match[1] === "" && match[2] === "") || total === 0;

  if (!invalid && match) {
    if (match[1] === "") {
      const suffixLen = Number(match[2]);
      if (!Number.isFinite(suffixLen) || suffixLen <= 0) {
        invalid = true;
      } else {
        start = Math.max(0, total - suffixLen);
        end = total - 1;
      }
    } else {
      start = Number(match[1]);
      end = match[2] === "" ? total - 1 : Math.min(total - 1, Number(match[2]));
      if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= total || start > end) {
        invalid = true;
      }
    }
  }

  if (invalid) {
    return new Response(null, {
      status: 416,
      statusText: "Range Not Satisfiable",
      headers: {
        "Content-Range": `bytes */${total}`,
        "Accept-Ranges": "bytes",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Cache-Control": "no-store",
      },
    });
  }

  const slice = blob.slice(start, end + 1, contentType);
  return new Response(req.method === "HEAD" ? null : slice, {
    status: 206,
    statusText: "Partial Content",
    headers: {
      ...baseHeaders,
      "Content-Range": `bytes ${start}-${end}/${total}`,
      "Content-Length": String(end - start + 1),
    },
  });
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);
  if (url.origin === self.location.origin && url.pathname.startsWith("/__local_media__/")) {
    if (req.method === "GET" || req.method === "HEAD") {
      const id = decodeURIComponent(url.pathname.slice("/__local_media__/".length));
      event.respondWith(serveLocalMedia(req, id));
    }
    return;
  }

  if (req.method !== "GET") return;
  if (url.origin !== self.location.origin) return;
  if (
    url.pathname.startsWith("/api/") ||
    url.pathname === "/analytics" ||
    url.pathname.startsWith("/analytics/")
  ) {
    return;
  }
  if (url.pathname.includes("/gradio_api/")) return;
  if (url.pathname.startsWith("/models/")) return;

  if (url.pathname.endsWith("/ort/ort-wasm-simd-threaded.asyncify.wasm")) {
    event.respondWith(serveSplitWasm(req));
    return;
  }

  const isHtml =
    req.mode === "navigate" ||
    (req.headers.get("accept") || "").includes("text/html");

  if (isHtml || url.pathname.endsWith("/precache-manifest.json")) {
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
          caches
            .match(req)
            .then(
              (cached) =>
                cached ||
                (isHtml
                  ? caches.match(url.pathname.includes("showcase") ? "./showcase.html" : "./index.html")
                  : Response.error())
            )
        )
    );
    return;
  }

  const isImmutable =
    url.pathname.startsWith("/assets/") || url.pathname.startsWith("/ort/");

  if (isImmutable) {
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
    return;
  }

  // Unhashed app shell assets (manifest.webmanifest, icon.svg, etc.): stale-while-revalidate
  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return res;
        })
        .catch(() => cached);
      return cached || networkFetch;
    })
  );
});

self.addEventListener("push", (event) => {
  let payload = {
    title: "YT Clean finished",
    body: "Tap to finish saving your clean video.",
    resumeCloud: true,
  };
  try {
    if (event.data) {
      const parsed = event.data.json();
      if (parsed && typeof parsed === "object") {
        payload = { ...payload, ...parsed };
      }
    }
  } catch {
    try {
      const text = event.data?.text();
      if (text) payload.body = text;
    } catch {
      // Keep defaults
    }
  }

  event.waitUntil(
    self.registration.showNotification(payload.title || "YT Clean finished", {
      body: payload.body || "Tap to finish saving your clean video.",
      icon: "./icon.svg",
      badge: "./icon.svg",
      tag: "ytclean-done",
      data: { resumeCloud: Boolean(payload.resumeCloud ?? true) },
    })
  );
});

self.addEventListener("notificationclick", (event) => {
  const shouldResume = Boolean(event.notification?.data?.resumeCloud);
  event.notification.close();
  event.waitUntil(
    self.clients
      .matchAll({ type: "window", includeUncontrolled: true })
      .then((clients) => {
        for (const client of clients) {
          if ("focus" in client) {
            if (shouldResume && "postMessage" in client) {
              client.postMessage({ type: "resume_cloud_job" });
            }
            return client.focus();
          }
        }
        if (self.clients.openWindow) {
          return self.clients.openWindow(shouldResume ? "./?resumeCloud=1" : "./");
        }
        return undefined;
      })
  );
});
