import { readdirSync, readFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = resolve(__dirname, "..");

function walkTsFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const abs = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkTsFiles(abs));
    } else if (/\.(ts|tsx|mts|cts)$/i.test(entry.name)) {
      out.push(abs);
    }
  }
  return out;
}

function stripComments(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:])\/\/.*$/gm, "$1");
}

function extractImports(source) {
  const clean = stripComments(source);
  const specifiers = [];
  const staticRe = /(?:^|\n)\s*(?:import|export)\s+(?:[^"'`]*?\s+from\s+)?["']([^"']+)["']/g;
  const dynamicRe = /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
  for (const m of clean.matchAll(staticRe)) {
    specifiers.push(m[1]);
  }
  for (const m of clean.matchAll(dynamicRe)) {
    specifiers.push(m[1]);
  }
  return specifiers;
}

function resolveImportTarget(fromFile, spec) {
  if (!spec.startsWith(".")) return spec;
  const resolved = resolve(dirname(fromFile), spec);
  return relative(pwaRoot, resolved).replace(/\\/g, "/");
}

const violations = [];
const allFiles = [resolve(pwaRoot, "worker.ts"), ...walkTsFiles(resolve(pwaRoot, "src"))];

for (const abs of allFiles) {
  const rel = relative(pwaRoot, abs).replace(/\\/g, "/");
  const isWorkerFile = rel === "worker.ts";
  const isWorkersDir = rel.startsWith("src/workers/");
  const isLibDir =
    rel.startsWith("src/lib/") &&
    !rel.startsWith("src/lib/__tests__/") &&
    !/^src\/lib\/use[A-Z]/.test(rel);

  if (!isWorkerFile && !isWorkersDir && !isLibDir) continue;

  const source = readFileSync(abs, "utf8");
  const specs = extractImports(source);

  for (const spec of specs) {
    const target = resolveImportTarget(abs, spec);
    const importsReact =
      spec === "react" || spec === "react-dom" || spec.startsWith("react/") || spec.startsWith("react-dom/");
    const importsUi = target.startsWith("src/components/") || target === "src/App.tsx" || target === "src/App";

    if (isWorkersDir && (importsReact || importsUi)) {
      violations.push(`${rel}: worker module must not import UI/React (${spec})`);
    }
    if (isLibDir && (importsReact || importsUi)) {
      violations.push(`${rel}: non-hook lib module must not import UI/React (${spec})`);
    }
    if (isWorkerFile && (importsReact || importsUi || target.startsWith("src/workers/"))) {
      violations.push(`${rel}: edge worker.ts must not import UI/React/WebWorkers (${spec})`);
    }
  }
}

// WebKit Cross-Origin Isolation invariant: Safari ignores `credentialless`; require-corp is mandatory.
const isolationFiles = ["worker.ts", "vite.config.ts", "e2e/static-server.mjs"];
for (const rel of isolationFiles) {
  const abs = resolve(pwaRoot, rel);
  const clean = stripComments(readFileSync(abs, "utf8"));
  if (/["']credentialless["']/i.test(clean)) {
    violations.push(`${rel}: COEP 'credentialless' is forbidden; Safari/WebKit requires 'require-corp'.`);
  }
}

// PII redaction invariant: telemetry sanitizer and diagnostics must use redactSecrets from redact.ts.
const redactionConsumers = [
  { rel: "src/lib/analytics/sanitize.ts", importRe: /from\s+["']\.\.\/redact\.ts["']/ },
  { rel: "src/lib/diagnostics.ts", importRe: /from\s+["']\.\/redact\.ts["']/ },
];
for (const { rel, importRe } of redactionConsumers) {
  const content = readFileSync(resolve(pwaRoot, rel), "utf8");
  if (!importRe.test(content) || !/\bredactSecrets\b/.test(content)) {
    violations.push(`${rel}: must import and use redactSecrets from redact.ts.`);
  }
}

if (violations.length > 0) {
  console.error("[check-invariants] FAILED:");
  for (const v of violations) {
    console.error(`  - ${v}`);
  }
  process.exit(1);
}

console.log(
  `[check-invariants] OK: checked ${allFiles.length} TS/TSX files, ${isolationFiles.length} COEP files, ${redactionConsumers.length} PII redaction boundaries.`
);
