import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = resolve(fileURLToPath(import.meta.url), "..");
const distDir = resolve(__dirname, "..", "dist");
const port = Number(process.env.E2E_PORT || 4173);

const MIME_MAP = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json",
  ".onnx": "application/octet-stream",
};

const server = createServer((req, res) => {
  const url = new URL(req.url || "/", `http://127.0.0.1:${port}`);
  let pathname = decodeURIComponent(url.pathname);
  if (pathname === "/") pathname = "/index.html";

  const target = resolve(distDir, "." + pathname);
  if (!target.startsWith(distDir) || !existsSync(target) || statSync(target).isDirectory()) {
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Not Found");
    return;
  }

  const ext = extname(target).toLowerCase();
  const contentType = MIME_MAP[ext] || "application/octet-stream";
  const isHtml = pathname === "/index.html" || ext === ".html";
  const isJsModuleOrWorker =
    (pathname.startsWith("/assets/") && ext === ".js") ||
    (pathname.startsWith("/ort/") && (ext === ".js" || ext === ".mjs")) ||
    pathname === "/sw.js";
  const isSameOriginAsset =
    pathname.startsWith("/ort/") ||
    pathname.startsWith("/assets/") ||
    pathname.startsWith("/models/") ||
    pathname.startsWith("/icons/") ||
    pathname.startsWith("/images/") ||
    pathname === "/sw.js" ||
    pathname === "/manifest.webmanifest" ||
    pathname === "/icon.svg" ||
    pathname === "/precache-manifest.json";

  const headers = {
    "Content-Type": contentType,
    "Cache-Control": "no-store",
  };
  if (isHtml || isJsModuleOrWorker) {
    headers["Cross-Origin-Opener-Policy"] = "same-origin";
    headers["Cross-Origin-Embedder-Policy"] = "require-corp";
  }
  if (isSameOriginAsset) {
    headers["Cross-Origin-Resource-Policy"] = "same-origin";
  }

  const data = readFileSync(target);
  headers["Content-Length"] = String(data.byteLength);
  res.writeHead(200, headers);
  if (req.method === "HEAD") {
    res.end();
  } else {
    res.end(data);
  }
});

server.listen(port, "127.0.0.1", () => {
  console.log(`[e2e-server] Serving ${distDir} at http://127.0.0.1:${port}`);
});
