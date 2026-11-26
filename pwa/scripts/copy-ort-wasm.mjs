import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const srcDir = join(root, "node_modules", "onnxruntime-web", "dist");
const outDir = join(root, "public", "ort");

if (!existsSync(srcDir)) {
  console.warn("[copy-ort-wasm] onnxruntime-web/dist not found yet; skipping.");
  process.exit(0);
}

// Clean previous assets so no oversized (>25 MiB) files linger for Cloudflare Pages
if (existsSync(outDir)) {
  for (const entry of readdirSync(outDir)) {
    rmSync(join(outDir, entry), { force: true, recursive: true });
  }
}
mkdirSync(outDir, { recursive: true });

// Keep only the runtime files needed for WASM and WebGPU backends
const directFiles = [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
];

let copied = 0;
for (const file of directFiles) {
  const src = join(srcDir, file);
  if (existsSync(src)) {
    copyFileSync(src, join(outDir, file));
    copied += 1;
  }
}

// Split >25 MiB asyncify WebGPU WASM into two <15 MiB chunks for Cloudflare Pages 25 MiB limit
const asyncifyWasm = join(srcDir, "ort-wasm-simd-threaded.asyncify.wasm");
if (existsSync(asyncifyWasm)) {
  const buf = readFileSync(asyncifyWasm);
  const mid = Math.ceil(buf.length / 2);
  writeFileSync(join(outDir, "ort-wasm-simd-threaded.asyncify.wasm.part0"), buf.subarray(0, mid));
  writeFileSync(join(outDir, "ort-wasm-simd-threaded.asyncify.wasm.part1"), buf.subarray(mid));
  copied += 2;
}

console.log(`[copy-ort-wasm] Prepared ${copied} Cloudflare-safe ONNX Runtime assets in public/ort/`);
