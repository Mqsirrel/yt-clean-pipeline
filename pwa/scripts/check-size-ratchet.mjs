import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = resolve(__dirname, "..");
const repoRoot = resolve(pwaRoot, "..");

const DEFAULT_MAX_LINES = 600;

/**
 * Ratchet ceilings for existing large TS/TSX files: they may shrink over time, never grow.
 * New files default to DEFAULT_MAX_LINES (600).
 */
const RATCHET_MAX_LINES = {
  "src/App.tsx": 2020,
  "src/workers/separatorCore.ts": 1081,
  "src/lib/diagnostics.ts": 843,
  "src/workers/mdxFastEngine.ts": 646,
};

/**
 * Ratchet ceilings for active Python modules (relative to repo root).
 */
const PYTHON_RATCHET_MAX_LINES = {
  "colab-controller/colab_tunnel_server.py": 2054,
  "hf-space/app.py": 1134,
  "colab-controller/gpu_separation_engine.py": 959,
};

function collectTsFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const abs = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectTsFiles(abs));
    } else if (/\.(ts|tsx)$/i.test(entry.name)) {
      out.push(abs);
    }
  }
  return out;
}

function collectPyFiles(dir) {
  if (!existsSync(dir)) return [];
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const abs = join(dir, entry.name);
    if (entry.isDirectory() && entry.name !== "__pycache__") {
      out.push(...collectPyFiles(abs));
    } else if (/\.py$/i.test(entry.name)) {
      out.push(abs);
    }
  }
  return out;
}

function countLines(absPath) {
  const text = readFileSync(absPath, "utf8");
  if (!text) return 0;
  const parts = text.split("\n");
  return text.endsWith("\n") ? parts.length - 1 : parts.length;
}

const files = [join(pwaRoot, "worker.ts"), ...collectTsFiles(join(pwaRoot, "src"))];
const violations = [];
const slackTips = [];

for (const abs of files) {
  const rel = relative(pwaRoot, abs).replace(/\\/g, "/");
  const lines = countLines(abs);
  const limit = RATCHET_MAX_LINES[rel] ?? DEFAULT_MAX_LINES;
  if (lines > limit) {
    violations.push({ rel, lines, limit });
  } else if (rel in RATCHET_MAX_LINES && limit - lines > 50) {
    slackTips.push({ rel, lines, limit });
  }
}

const pyFiles = [
  ...collectPyFiles(join(repoRoot, "colab-controller")),
  ...collectPyFiles(join(repoRoot, "hf-space")),
];

for (const abs of pyFiles) {
  const rel = relative(repoRoot, abs).replace(/\\/g, "/");
  const lines = countLines(abs);
  const limit = PYTHON_RATCHET_MAX_LINES[rel] ?? DEFAULT_MAX_LINES;
  if (lines > limit) {
    violations.push({ rel, lines, limit });
  } else if (rel in PYTHON_RATCHET_MAX_LINES && limit - lines > 50) {
    slackTips.push({ rel, lines, limit });
  }
}

if (violations.length > 0) {
  console.error("[check-size-ratchet] FAILED — files exceed line ceiling:");
  for (const v of violations) {
    console.error(`  - ${v.rel}: ${v.lines} lines (limit ${v.limit})`);
  }
  process.exit(1);
}

for (const tip of slackTips) {
  console.log(
    `[check-size-ratchet] TIP: ${tip.rel} shrunk to ${tip.lines} lines (ceiling ${tip.limit}); tighten ratchet!`
  );
}

console.log(
  `[check-size-ratchet] OK: ${files.length} TS/TSX + ${pyFiles.length} active Python files within ceilings (default <= ${DEFAULT_MAX_LINES} LOC).`
);
