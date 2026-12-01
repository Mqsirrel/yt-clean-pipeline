import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const distDir = join(root, "dist");
const MAX_ASSET_BYTES = 24 * 1024 * 1024; // Strict < 25 MiB Cloudflare Workers limit

function fail(msg) {
  console.error(`[verify-dist] FAILED: ${msg}`);
  process.exit(1);
}

if (!existsSync(distDir)) {
  fail("dist/ directory does not exist. Run npm run build first.");
}

const walk = (dir) => {
  const files = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const abs = join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...walk(abs));
    } else {
      files.push(abs);
    }
  }
  return files;
};

const allFiles = walk(distDir);
for (const file of allFiles) {
  const size = statSync(file).size;
  if (size > MAX_ASSET_BYTES) {
    fail(`Asset exceeds 24 MiB limit (${size} bytes): ${file}`);
  }
}

const assetsDir = join(distDir, "assets");
const assetFiles = existsSync(assetsDir) ? readdirSync(assetsDir) : [];
for (const f of assetFiles) {
  if (!/stub/i.test(f) && (/ort\.webgl/i.test(f) || /roformer/i.test(f))) {
    fail(`Unused bundle chunk leaked into dist/assets/: ${f}`);
  }
}

const manifestPath = join(distDir, "precache-manifest.json");
if (!existsSync(manifestPath)) {
  fail("dist/precache-manifest.json was not generated.");
}

const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
if (!/^ytclean-pwa-[0-9a-f]{8}$/.test(manifest.cacheName || "")) {
  fail(`Invalid cacheName in precache-manifest.json: ${manifest.cacheName}`);
}

const assets = Array.isArray(manifest.assets) ? manifest.assets : [];
const hasWorker = assets.some((a) => /separator\.worker-.*\.js$/.test(a));
const hasOpfsWorker = assets.some((a) => /opfsWriter\.worker-.*\.js$/.test(a));
const hasOrtWasm = assets.some((a) => /ort\.wasm\.bundle\.min-.*\.js$/.test(a));
if (!hasWorker || !hasOpfsWorker || !hasOrtWasm) {
  fail(
    `precache-manifest.json missing critical runtime chunks (worker=${hasWorker}, opfsWorker=${hasOpfsWorker}, ortWasm=${hasOrtWasm}).`
  );
}

const mrxPart0 = join(distDir, "models", "mrx", "mrx-dq.int8.onnx.part0");
const mrxPart1 = join(distDir, "models", "mrx", "mrx-dq.int8.onnx.part1");
if (!existsSync(mrxPart0) || !existsSync(mrxPart1)) {
  fail("dist/models/mrx/mrx-dq.int8.onnx.part0/1 missing. Run .venv/bin/python pwa/scripts/build-mrx-dq.py.");
}

for (const partIdx of [0, 1, 2]) {
  const sp = join(distDir, "models", "spleeter", `spleeter-wiener.fp16.onnx.part${partIdx}`);
  if (!existsSync(sp)) {
    fail(`dist/models/spleeter/spleeter-wiener.fp16.onnx.part${partIdx} missing. Run .venv/bin/python pwa/scripts/build-fast-models.py.`);
  }
}

const mdxPath = join(distDir, "models", "mdx", "mdx-9703.fp16.onnx");
if (!existsSync(mdxPath)) {
  fail("dist/models/mdx/mdx-9703.fp16.onnx missing. Run .venv/bin/python pwa/scripts/build-fast-models.py.");
}

const kimMeta = JSON.parse(
  readFileSync(join(root, "src", "workers", "kimFastMeta.json"), "utf8")
);
for (let partIdx = 0; partIdx < kimMeta.parts; partIdx++) {
  const kp = join(distDir, "models", "kim", `${kimMeta.file}.part${partIdx}`);
  if (!existsSync(kp)) {
    fail(`dist/models/kim/${kimMeta.file}.part${partIdx} missing. Run uv run --no-sync --with musdb python pwa/scripts/build-kim-model.py.`);
  }
}

for (const rel of assets) {
  if (rel === "./") continue;
  const target = join(distDir, rel.replace(/^\.\//, ""));
  if (!existsSync(target)) {
    fail(`Precache entry does not exist on disk: ${rel}`);
  }
}

const swPath = join(distDir, "sw.js");
if (!existsSync(swPath)) {
  fail("dist/sw.js is missing.");
}
const swContent = readFileSync(swPath, "utf8");
if (swContent.includes("__PRECACHE_VERSION__") || swContent.includes("/*__PRECACHE_ASSETS__*/")) {
  fail("dist/sw.js still contains unreplaced precache placeholders.");
}
if (!swContent.includes(manifest.cacheName)) {
  fail(`dist/sw.js does not contain cacheName ${manifest.cacheName}.`);
}

console.log(
  `[verify-dist] OK: ${allFiles.length} dist files <= 24 MiB, 0 webgl/roformer leaks, cache ${manifest.cacheName} (${assets.length} precached entries).`
);
