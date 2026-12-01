import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = resolve(__dirname, "..");

const DEFAULT_MAX_LINES = 600;

/**
 * Ratchet ceilings for existing large files: they may shrink over time, never grow.
 * New files default to DEFAULT_MAX_LINES (600).
 */
const RATCHET_MAX_LINES = {
  "src/App.tsx": 2754,
  "src/lib/media.ts": 1956,
  "src/lib/__tests__/workerAndMedia.test.ts": 1627,
  "src/lib/__tests__/pipeline.test.ts": 1570,
  "src/lib/analyticsWorker.ts": 1340,
  "src/workers/separatorCore.ts": 1267,
  "src/components/SettingsModal.tsx": 977,
  "src/lib/diagnostics.ts": 843,
  "src/workers/mdxFastEngine.ts": 662,
  "src/lib/i18n.ts": 606,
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

function countLines(absPath) {
  const text = readFileSync(absPath, "utf8");
  if (!text) return 0;
  const parts = text.split("\n");
  return text.endsWith("\n") ? parts.length - 1 : parts.length;
}

const files = [join(pwaRoot, "worker.ts"), ...collectTsFiles(join(pwaRoot, "src"))];
const violations = [];

for (const abs of files) {
  const rel = relative(pwaRoot, abs).replace(/\\/g, "/");
  const lines = countLines(abs);
  const limit = RATCHET_MAX_LINES[rel] ?? DEFAULT_MAX_LINES;
  if (lines > limit) {
    violations.push({ rel, lines, limit });
  }
}

if (violations.length > 0) {
  console.error("[check-size-ratchet] FAILED — files exceed line ceiling:");
  for (const v of violations) {
    console.error(`  - ${v.rel}: ${v.lines} lines (limit ${v.limit})`);
  }
  process.exit(1);
}

console.log(
  `[check-size-ratchet] OK: ${files.length} TS/TSX files within ceilings (default <= ${DEFAULT_MAX_LINES} LOC).`
);
