import manifestJson from "../../models.manifest.json";

export type OfflineModelId = "spleeter" | "mdx" | "kim" | "mrx" | "tiger";

export type ModelVariant =
  | "spleeter-wiener"
  | "mdx-9703"
  | "kim-vocal2"
  | "mrx-dq"
  | "mrx-legacy"
  | "tiger";

export interface MdxModelParams {
  nFft: number;
  hop: number;
  dimF: number;
  dimT: number;
  mobileDimT: number;
  compensate: number;
  hfAirPreserve: boolean;
}

export interface FastVariantEntry {
  variant: ModelVariant;
  file: string;
  sha256: string;
  sizeBytes: number;
  parts: number;
  bundled: boolean;
  graphOptimizationLevel: "all" | "disabled";
  buildCommand: string;
}

export interface RtfEstimateCurve {
  slope: number;
  overhead: number;
  min: number;
}

export interface ModelManifestEntry {
  id: OfflineModelId;
  variant: ModelVariant;
  displayLabel: string;
  cascadeDisplayLabel?: string;
  dir: string;
  file: string;
  sha256: string | null;
  sizeBytes: number | null;
  parts: number;
  bundled: boolean;
  upstreamUrl: string | null;
  buildCommand?: string;
  fastVariant?: FastVariantEntry;
  supportsWebGpu: boolean;
  webGpuOnly: boolean;
  graphOptimizationLevel: "all" | "disabled";
  preferredWebGpuLayout: "NHWC" | "NCHW" | null;
  enableWebGpuMemPattern: boolean;
  mdx?: MdxModelParams;
  windowSec: { standard: number; lowRam: number };
  overlapSec: { standard: number; lowRam: number };
  rtfEstimate: {
    webgpu: RtfEstimateCurve;
    wasm: RtfEstimateCurve;
  };
}

export interface AuxiliaryModelEntry {
  id: string;
  variant: string;
  displayLabel: string;
  dir: string;
  file: string;
  sha256: string | null;
  sizeBytes: number | null;
  parts: number;
  bundled: boolean;
  upstreamUrl: string | null;
  buildCommand?: string;
}

export interface ModelsManifest {
  version: number;
  models: Record<OfflineModelId, ModelManifestEntry>;
  auxiliary?: {
    sileroVad: AuxiliaryModelEntry;
  };
}

export const MODEL_IDS = ["spleeter", "mdx", "kim", "mrx", "tiger"] as const;

export const MODELS_MANIFEST: ModelsManifest = manifestJson as ModelsManifest;

/**
 * Retrieve the manifest entry for a given offline separation model.
 */
export function getModelEntry(id: OfflineModelId): ModelManifestEntry {
  return MODELS_MANIFEST.models[id];
}

/**
 * Build the Cloudflare Worker SPLIT_MODELS route-to-part-count map from the manifest.
 */
export function getSplitModelsMap(): Record<string, number> {
  const out: Record<string, number> = {};
  for (const id of MODEL_IDS) {
    const entry = MODELS_MANIFEST.models[id];
    if (entry.bundled && entry.parts > 1) {
      out[`/models/${entry.dir}/${entry.file}`] = entry.parts;
    }
    if (entry.fastVariant?.bundled && entry.fastVariant.parts > 1) {
      out[`/models/${entry.dir}/${entry.fastVariant.file}`] = entry.fastVariant.parts;
    }
  }
  return out;
}

/**
 * Build the Cloudflare Worker MODEL_UPSTREAMS route-to-URL map from the manifest.
 */
export function getModelUpstreamsMap(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const id of MODEL_IDS) {
    const entry = MODELS_MANIFEST.models[id];
    if (entry.upstreamUrl) {
      out[`/models/${entry.dir}/${entry.file}`] = entry.upstreamUrl;
    }
  }
  return out;
}

/**
 * Return the same-origin HTTP route path for a model's primary weights file.
 */
export function getSameOriginModelRoute(model: OfflineModelId): string {
  const entry = MODELS_MANIFEST.models[model];
  return `/models/${entry.dir}/${entry.file}`;
}

/**
 * Return the same-origin HTTP route path for the quantized fast MRX variant.
 */
export function getSameOriginFastMrxRoute(): string {
  const mrx = MODELS_MANIFEST.models.mrx;
  const file = mrx.fastVariant?.file ?? mrx.file;
  return `/models/${mrx.dir}/${file}`;
}

/**
 * Estimate on-device processing duration in seconds from manifest RTF curves.
 */
export function estimateModelDurationSec(
  model: OfflineModelId,
  durationSec: number,
  webgpu: boolean,
  safeLowRam: boolean
): number {
  const entry = MODELS_MANIFEST.models[model];
  const useWebGpuCurve = webgpu && (model === "tiger" || !safeLowRam);
  const cfg = useWebGpuCurve ? entry.rtfEstimate.webgpu : entry.rtfEstimate.wasm;
  return Math.max(cfg.min, Math.round(durationSec * cfg.slope + cfg.overhead));
}

/**
 * Retrieve the auxiliary Silero VAD v5 manifest entry.
 */
export function getSileroVadEntry(): AuxiliaryModelEntry {
  if (!MODELS_MANIFEST.auxiliary?.sileroVad) {
    throw new Error("Missing auxiliary.sileroVad entry in models.manifest.json");
  }
  return MODELS_MANIFEST.auxiliary.sileroVad;
}

/**
 * Return the same-origin HTTP route path for the bundled Silero VAD v5 ONNX weights.
 */
export function getSameOriginVadRoute(): string {
  const entry = getSileroVadEntry();
  return `/models/${entry.dir}/${entry.file}`;
}
