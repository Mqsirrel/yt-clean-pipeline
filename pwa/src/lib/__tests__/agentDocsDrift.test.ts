import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = resolve(__dirname, "../../..");
const repoRoot = resolve(pwaRoot, "..");

const GENERATED_PREFIXES = ["pwa/dist/", "pwa/public/models/", "pwa/public/ort/", "vendor/msst/"];
const REPO_PATH_RE =
  /^(?:pwa|colab-controller|hf-space|tests|scripts|benchmarks|contracts|backend|frontend|vendor)\/[A-Za-z0-9._/-]+$/;
const ROOT_FILES = new Set(["modal_worker.py", "render.yaml", "Dockerfile", "AGENTS.md"]);

function collectAgentDocFiles(): Array<{ rel: string; baseDir: string; text: string }> {
  const docs: Array<{ rel: string; baseDir: string; text: string }> = [
    { rel: "AGENTS.md", baseDir: repoRoot, text: readFileSync(resolve(repoRoot, "AGENTS.md"), "utf8") },
    { rel: "pwa/AGENTS.md", baseDir: pwaRoot, text: readFileSync(resolve(pwaRoot, "AGENTS.md"), "utf8") },
  ];

  const skillsDir = resolve(repoRoot, ".agents/skills");
  for (const entry of readdirSync(skillsDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const skillPath = resolve(skillsDir, entry.name, "SKILL.md");
    if (existsSync(skillPath)) {
      docs.push({
        rel: `.agents/skills/${entry.name}/SKILL.md`,
        baseDir: repoRoot,
        text: readFileSync(skillPath, "utf8"),
      });
    }
  }
  return docs;
}

describe("agent docs & skills drift guard", () => {
  it("verifies every referenced file path and npm script in AGENTS.md and SKILL.md files exists", () => {
    const pkg = JSON.parse(readFileSync(resolve(pwaRoot, "package.json"), "utf8")) as {
      scripts: Record<string, string>;
    };
    const validScripts = new Set(Object.keys(pkg.scripts));
    const docs = collectAgentDocFiles();
    expect(docs.length).toBeGreaterThanOrEqual(5);

    for (const doc of docs) {
      // 1) Check every backticked code span for repo/PWA paths and npm scripts
      for (const match of doc.text.matchAll(/`([^`\n]+)`/g)) {
        const token = match[1].trim();

        for (const m of token.matchAll(/\bnpm run ([A-Za-z0-9:_-]+)/g)) {
          const scriptName = m[1];
          expect(validScripts.has(scriptName), `${doc.rel}: unknown npm script "${scriptName}"`).toBe(
            true
          );
        }

        if (token.includes("*") || token.includes(" ") || token.includes("<")) continue;

        if (REPO_PATH_RE.test(token) || ROOT_FILES.has(token)) {
          const clean = token.replace(/\/+$/, "");
          if (GENERATED_PREFIXES.some((p) => token.startsWith(p))) continue;
          expect(
            existsSync(resolve(repoRoot, clean)),
            `${doc.rel}: referenced repo path missing: ${token}`
          ).toBe(true);
        } else if (
          doc.rel === "pwa/AGENTS.md" &&
          (/^(?:src|public)\/[A-Za-z0-9._/-]+$/.test(token) || token === "worker.ts")
        ) {
          expect(
            existsSync(resolve(pwaRoot, token)),
            `${doc.rel}: referenced pwa path missing: ${token}`
          ).toBe(true);
        }
      }

      // 2) Check fenced shell blocks for `npm run <script>`
      for (const m of doc.text.matchAll(/\bnpm run ([A-Za-z0-9:_-]+)/g)) {
        const scriptName = m[1];
        expect(validScripts.has(scriptName), `${doc.rel}: unknown npm script "${scriptName}"`).toBe(
          true
        );
      }
    }
  });
});
