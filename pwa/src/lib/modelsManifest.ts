import manifestJson from "../../models.manifest.json";

export type ManifestModelId =
  | "spleeter"
  | "mdx"
  | "kim"
  | "mrx"
  | "tiger"
  | "vocft"
  | "insthq5"
  | "scnet"
  | "roformer";

export type OfflineModelId = ManifestModelId | "dual_prior";

export type ModelVariant =
  | "spleeter-wiener"
  | "mdx-9703"
  | "kim-vocal2"
  | "mrx-dq"
  | "mrx-legacy"
  | "tiger"
  | "voc-ft"
  | "inst-hq5"
  | "scnet-int8"
  | "mel-roformer-fp16"
  | "dual-prior";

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
  models: Record<ManifestModelId, ModelManifestEntry>;
  auxiliary?: {
    sileroVad: AuxiliaryModelEntry;
    musicDetector?: AuxiliaryModelEntry;
    gtcrnRestorer?: AuxiliaryModelEntry;
  };
}

export const MODEL_IDS = [
  "spleeter",
  "mdx",
  "kim",
  "mrx",
  "tiger",
  "vocft",
  "insthq5",
  "scnet",
  "roformer",
] as const;

/**
 * Runtime structural invariant guard for models.manifest.json so malformed or
 * incomplete manifest edits fail immediately with an explicit message.
 */
export function assertValidManifest(raw: unknown): ModelsManifest {
  if (!raw || typeof raw !== "object") {
    throw new Error("models.manifest.json must be a JSON object.");
  }
  const obj = raw as Record<string, unknown>;
  if (obj.version !== 1) {
    throw new Error(`Unsupported models.manifest.json version: ${String(obj.version)}`);
  }
  const models = obj.models as Record<string, unknown> | undefined;
  if (!models || typeof models !== "object") {
    throw new Error("models.manifest.json missing `models` map.");
  }
  for (const id of MODEL_IDS) {
    const entry = models[id] as Partial<ModelManifestEntry> | undefined;
    if (!entry || typeof entry !== "object") {
      throw new Error(`models.manifest.json missing entry for "${id}".`);
    }
    if (entry.id !== id || typeof entry.dir !== "string" || typeof entry.file !== "string") {
      throw new Error(`models.manifest.json invalid identity fields for "${id}".`);
    }
    if (
      !Number.isInteger(entry.parts) ||
      (entry.parts ?? -1) < 0 ||
      (entry.bundled && (entry.parts ?? 0) < 1)
    ) {
      throw new Error(`models.manifest.json invalid parts count for "${id}".`);
    }
    if (
      typeof entry.windowSec?.standard !== "number" ||
      typeof entry.overlapSec?.standard !== "number" ||
      typeof entry.rtfEstimate?.webgpu?.slope !== "number" ||
      typeof entry.rtfEstimate?.wasm?.slope !== "number"
    ) {
      throw new Error(`models.manifest.json invalid timing/RTF curves for "${id}".`);
    }
  }
  return raw as ModelsManifest;
}

export const MODELS_MANIFEST: ModelsManifest = assertValidManifest(manifestJson);

/**
 * Retrieve the manifest entry for a given offline separation model (including composite Dual-Prior).
 */
export function getModelEntry(id: OfflineModelId): ModelManifestEntry {
  if (id === "dual_prior") {
    const voc = MODELS_MANIFEST.models.vocft;
    const inst = MODELS_MANIFEST.models.insthq5;
    return {
      ...voc,
      id: "dual_prior",
      variant: "dual-prior",
      displayLabel: "Dual-Prior Consensus (Voc_FT + Inst_HQ_5)",
      sizeBytes: (voc.sizeBytes ?? 0) + (inst.sizeBytes ?? 0),
      parts: (voc.parts || 1) + (inst.parts || 1),
      rtfEstimate: {
        webgpu: { slope: 0.28, overhead: 3, min: 5 },
        wasm: { slope: 0.28, overhead: 3, min: 5 },
      },
    };
  }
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
  out["/models/roformer/mel-roformer.engine.json"] =
    "https://huggingface.co/audiojs/mel-roformer/resolve/c1aba02c00a0bee852d6754fe6ede8164f90a4b3/mel-roformer.engine.json";
  out["/models/roformer/mel-roformer.engine.bin"] =
    "https://huggingface.co/audiojs/mel-roformer/resolve/c1aba02c00a0bee852d6754fe6ede8164f90a4b3/mel-roformer.engine.bin";
  return out;
}

/**
 * Return the same-origin HTTP route path for a model's primary weights file.
 */
export function getSameOriginModelRoute(model: OfflineModelId): string {
  const entry = getModelEntry(model);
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
  const entry = getModelEntry(model);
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

/**
 * Retrieve the auxiliary Music Activity Detector manifest entry if registered.
 */
export function getMusicDetectorEntry(): AuxiliaryModelEntry | null {
  return MODELS_MANIFEST.auxiliary?.musicDetector ?? null;
}

/**
 * Return the same-origin HTTP route path for the bundled Music Activity Detector ONNX weights.
 */
export function getSameOriginMadRoute(): string | null {
  const entry = getMusicDetectorEntry();
  return entry ? `/models/${entry.dir}/${entry.file}` : null;
}

/**
 * Retrieve the auxiliary GTCRN residual restorer manifest entry if registered.
 */
export function getGtcrnRestorerEntry(): AuxiliaryModelEntry | null {
  return MODELS_MANIFEST.auxiliary?.gtcrnRestorer ?? null;
}

/**
 * Return the same-origin HTTP route path for the bundled GTCRN ONNX weights.
 */
export function getSameOriginGtcrnRoute(): string | null {
  const entry = getGtcrnRestorerEntry();
  return entry ? `/models/${entry.dir}/${entry.file}` : null;
}
