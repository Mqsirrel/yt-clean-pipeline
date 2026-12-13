import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const distDir = join(root, "dist");
const MAX_ASSET_BYTES = 24 * 1024 * 1024; // Strict < 25 MiB Cloudflare Workers limit
const skipModels = process.argv.includes("--skip-models");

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
const lazyRoformerChunks = [];
for (const f of assetFiles) {
  if (/^desktop-roformer-.*\.js$/i.test(f)) {
    lazyRoformerChunks.push(f);
    continue;
  }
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
if (assets.some((a) => /desktop-roformer-/i.test(a))) {
  fail("desktop-roformer chunk must remain opt-in lazy and NEVER appear in precache-manifest.json.");
}
const indexChunk = assetFiles.find((f) => /^index-.*\.js$/i.test(f));
if (indexChunk && lazyRoformerChunks.length > 0) {
  const indexSrc = readFileSync(join(assetsDir, indexChunk), "utf8");
  for (const rc of lazyRoformerChunks) {
    if (indexSrc.includes(rc)) {
      fail(`Main entry chunk ${indexChunk} statically references lazy chunk ${rc}.`);
    }
  }
}
if (!hasWorker || !hasOpfsWorker || !hasOrtWasm) {
  fail(
    `precache-manifest.json missing critical runtime chunks (worker=${hasWorker}, opfsWorker=${hasOpfsWorker}, ortWasm=${hasOrtWasm}).`
  );
}

const modelsManifest = JSON.parse(
  readFileSync(join(root, "models.manifest.json"), "utf8")
);

function verifyBundledArtifact(dir, artifact) {
  if (!artifact?.bundled) return;
  const cmdHint = artifact.buildCommand ? ` Run ${artifact.buildCommand}.` : "";
  const parts = Number(artifact.parts || 1);
  if (parts > 1) {
    for (let partIdx = 0; partIdx < parts; partIdx++) {
      const partPath = join(distDir, "models", dir, `${artifact.file}.part${partIdx}`);
      if (!existsSync(partPath)) {
        fail(`dist/models/${dir}/${artifact.file}.part${partIdx} missing.${cmdHint}`);
      }
    }
  } else {
    const filePath = join(distDir, "models", dir, artifact.file);
    if (!existsSync(filePath)) {
      fail(`dist/models/${dir}/${artifact.file} missing.${cmdHint}`);
    }
  }
}

if (!skipModels) {
  for (const entry of Object.values(modelsManifest.models || {})) {
    verifyBundledArtifact(entry.dir, entry);
    if (entry.fastVariant) {
      verifyBundledArtifact(entry.dir, entry.fastVariant);
    }
  }

  for (const entry of Object.values(modelsManifest.auxiliary || {})) {
    verifyBundledArtifact(entry.dir, entry);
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
  `[verify-dist] OK: ${allFiles.length} dist files <= 24 MiB, 0 webgl/roformer leaks, cache ${manifest.cacheName} (${assets.length} precached entries)${skipModels ? " (models skipped)" : ""}.`
);
