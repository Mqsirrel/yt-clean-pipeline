import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  MODEL_IDS,
  MODELS_MANIFEST,
  estimateModelDurationSec,
  getModelEntry,
  getModelUpstreamsMap,
  getSameOriginFastMrxRoute,
  getSameOriginModelRoute,
  getSameOriginVadRoute,
  getSileroVadEntry,
  getSplitModelsMap,
} from "../modelsManifest.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const pwaRoot = join(__dirname, "../../..");

describe("models.manifest.json & modelsManifest helpers", () => {
  it("exposes all 5 models with valid SHA-256 and build commands for bundled artifacts", () => {
    expect(MODEL_IDS).toEqual(["spleeter", "mdx", "kim", "mrx", "tiger"]);
    expect(MODELS_MANIFEST.version).toBe(1);

    for (const id of MODEL_IDS) {
      const entry = getModelEntry(id);
      expect(entry.id).toBe(id);
      expect(entry.file).toMatch(/\.onnx$/);
      if (entry.bundled) {
        expect(entry.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(entry.sizeBytes).toBeGreaterThan(0);
        expect(entry.parts).toBeGreaterThanOrEqual(1);
        expect(entry.buildCommand).toBeTruthy();
      }
      if (entry.fastVariant?.bundled) {
        expect(entry.fastVariant.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(entry.fastVariant.sizeBytes).toBeGreaterThan(0);
        expect(entry.fastVariant.parts).toBeGreaterThanOrEqual(1);
        expect(entry.fastVariant.buildCommand).toBeTruthy();
      }
    }
  });

  it("builds exact SPLIT_MODELS and MODEL_UPSTREAMS maps for worker.ts", () => {
    expect(getSplitModelsMap()).toEqual({
      "/models/spleeter/spleeter-wiener.fp16.onnx": 3,
      "/models/kim/kim-vocal2.fp16.onnx": 3,
      "/models/mrx/mrx-dq.int8.onnx": 2,
    });
    expect(getModelUpstreamsMap()).toEqual({
      "/models/mrx/mrx.int8.onnx":
        "https://huggingface.co/audiojs/mrx/resolve/dedc823a0bea2ed085d19e8b7f32589d35169ee8/mrx.int8.onnx",
      "/models/tiger/tiger.int8.onnx":
        "https://huggingface.co/audiojs/tiger-dnr/resolve/1c959ab7ff8794dc5663b104ba301687ab95d2ab/tiger.int8.onnx",
    });
    expect(getSameOriginModelRoute("mdx")).toBe("/models/mdx/mdx-9703.fp16.onnx");
    expect(getSameOriginFastMrxRoute()).toBe("/models/mrx/mrx-dq.int8.onnx");
  });

  it("estimates processing duration consistently across WebGPU, WASM, and low-RAM modes", () => {
    expect(estimateModelDurationSec("spleeter", 100, true, false)).toBe(4);
    expect(estimateModelDurationSec("spleeter", 100, true, true)).toBe(8);
    expect(estimateModelDurationSec("mdx", 100, true, false)).toBe(8);
    expect(estimateModelDurationSec("kim", 100, true, false)).toBe(21);
    expect(estimateModelDurationSec("mrx", 100, false, false)).toBe(31);
    expect(estimateModelDurationSec("tiger", 10, true, false)).toBe(9);
    expect(estimateModelDurationSec("tiger", 10, false, false)).toBe(19);
  });

  it("keeps worker.ts and verify-dist.mjs wired to the single manifest", () => {
    const workerSrc = readFileSync(join(pwaRoot, "worker.ts"), "utf8");
    expect(workerSrc).toContain("getModelUpstreamsMap");
    expect(workerSrc).toContain("getSplitModelsMap");
    expect(workerSrc).not.toContain("huggingface.co/");

    const verifySrc = readFileSync(join(pwaRoot, "scripts", "verify-dist.mjs"), "utf8");
    expect(verifySrc).toContain("models.manifest.json");
    expect(verifySrc).not.toContain("kimFastMeta.json");

    const vad = getSileroVadEntry();
    expect(vad.bundled).toBe(true);
    expect(vad.parts).toBe(1);
    expect(vad.sizeBytes).toBeGreaterThan(100_000);
    expect(vad.sizeBytes).toBeLessThan(24 * 1024 * 1024);
    expect(vad.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(getSameOriginVadRoute()).toBe("/models/vad/silero_vad.onnx");
  });
});
