import { getModelEntry, type OfflineModelId } from "../lib/modelsManifest.ts";
import { separateDualPriorChunk } from "./dualPriorEngine.ts";
import { separateMdxChunk } from "./mdxFastEngine.ts";
import type { OrtSession } from "./ortSession.ts";
import { separateScnetChunk } from "./scnetEngine.ts";
import { separateSpleeterChunk } from "./spleeterFastEngine.ts";

export interface MdxFamilyRunParams {
  sliceData: Float32Array[];
  sampleRate: number;
  model: "mdx" | "kim" | "vocft" | "dual_prior" | "scnet";
  device: "webgpu" | "wasm";
  baseUrl: string;
  lowRam: boolean;
  forceSingleThread: boolean;
  denoiseTta?: boolean;
  cascadeSpleeter?: boolean;
  getOrCreateSession: (
    model: OfflineModelId,
    device: "webgpu" | "wasm",
    baseUrl: string,
    lowRam: boolean,
    forceSingleThread: boolean,
    slot?: "primary" | "cascade"
  ) => Promise<OrtSession>;
  onCascadeFallback?: (reason: string) => void;
}

/**
 * Execute MDX-family single models (`mdx`, `kim`, `vocft`) and Dual-Prior consensus
 * (`vocft` + `insthq5`) sequentially so peak GPU/RAM stays strictly bounded.
 */
export async function runMdxFamilyChunk(
  params: MdxFamilyRunParams
): Promise<Float32Array[]> {
  const tileOverlap = params.lowRam ? 16 : 32;

  if (params.model === "scnet") {
    const session = await params.getOrCreateSession(
      "scnet",
      params.device,
      params.baseUrl,
      params.lowRam,
      params.forceSingleThread,
      "primary"
    );
    return separateScnetChunk(params.sliceData, {
      session,
      sampleRate: params.sampleRate,
    });
  }

  if (params.model === "dual_prior") {
    const vocMeta = getModelEntry("vocft").mdx!;
    const instMeta = getModelEntry("insthq5").mdx!;
    const vocSess = await params.getOrCreateSession(
      "vocft",
      params.device,
      params.baseUrl,
      params.lowRam,
      params.forceSingleThread,
      "primary"
    );
    const instSess = await params.getOrCreateSession(
      "insthq5",
      params.device,
      params.baseUrl,
      params.lowRam,
      params.forceSingleThread,
      "cascade"
    );
    return separateDualPriorChunk(params.sliceData, {
      vocalSession: vocSess,
      vocalConfig: {
        nFft: vocMeta.nFft,
        hop: vocMeta.hop,
        dimF: vocMeta.dimF,
        dimT: params.lowRam ? vocMeta.mobileDimT : vocMeta.dimT,
        tileOverlapFrames: tileOverlap,
        compensate: vocMeta.compensate,
        hfAirPreserve: false,
      },
      instSession: instSess,
      instConfig: {
        nFft: instMeta.nFft,
        hop: instMeta.hop,
        dimF: instMeta.dimF,
        dimT: params.lowRam ? instMeta.mobileDimT : instMeta.dimT,
        tileOverlapFrames: tileOverlap,
        compensate: instMeta.compensate,
        hfAirPreserve: false,
      },
      sampleRate: params.sampleRate,
      denoiseTta: Boolean(params.denoiseTta),
      wienerKnee: 0.38,
      wienerGamma: 1.25,
      wienerFloor: 0.012,
    });
  }

  const session = await params.getOrCreateSession(
    params.model,
    params.device,
    params.baseUrl,
    params.lowRam,
    params.forceSingleThread,
    "primary"
  );
  const meta = getModelEntry(params.model).mdx!;
  const tileDimT = params.lowRam ? meta.mobileDimT : meta.dimT;
  let clean = await separateMdxChunk(params.sliceData, {
    session,
    config: {
      nFft: meta.nFft,
      hop: meta.hop,
      dimF: meta.dimF,
      dimT: tileDimT,
      tileOverlapFrames: tileOverlap,
      compensate: meta.compensate,
      denoiseTta: Boolean(params.denoiseTta),
      wienerKnee: 0.42,
      wienerGamma: 1.25,
      wienerFloor: 0.02,
      hfAirPreserve: meta.hfAirPreserve,
    },
  });

  if (params.model === "kim" && params.cascadeSpleeter) {
    try {
      const spleeterSession = await params.getOrCreateSession(
        "spleeter",
        params.device,
        params.baseUrl,
        params.lowRam,
        params.forceSingleThread,
        "cascade"
      );
      clean = await separateSpleeterChunk(clean, {
        session: spleeterSession,
        hfAirPreserve: true,
        maskPower: 1.15,
      });
    } catch (cascadeErr) {
      params.onCascadeFallback?.(
        cascadeErr instanceof Error ? cascadeErr.message : String(cascadeErr)
      );
    }
  }
  return clean;
}
