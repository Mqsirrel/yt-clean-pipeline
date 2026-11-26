import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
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

mkdirSync(outDir, { recursive: true });
let copied = 0;
for (const entry of readdirSync(srcDir)) {
  if (entry.endsWith(".wasm") || entry.endsWith(".mjs")) {
    copyFileSync(join(srcDir, entry), join(outDir, entry));
    copied += 1;
  }
}
console.log(`[copy-ort-wasm] Copied ${copied} ONNX Runtime Web assets into public/ort/`);
