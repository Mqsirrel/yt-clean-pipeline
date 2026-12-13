import {
  getGtcrnRestorerEntry,
  getMusicDetectorEntry,
  getSameOriginGtcrnRoute,
  getSameOriginMadRoute,
  getSameOriginVadRoute,
  getSileroVadEntry,
  type AuxiliaryModelEntry,
} from "../lib/modelsManifest.ts";
import {
  readCachedVerifiedBytes,
  storeVerifiedBytes,
  readResponseToBytes,
} from "./modelCache.ts";
import type { OrtSession } from "./ortSession.ts";

export interface AuxSessionDeps {
  loadSession: (
    modelBytes: Uint8Array,
    opts: {
      backend: "wasm" | "webgpu";
      threads?: number;
      wasmPaths?: string | Record<string, string>;
      sessionOptions?: Record<string, unknown>;
    }
  ) => Promise<OrtSession>;
  fetchFn: typeof fetch;
  openCache: (name: string) => Promise<Cache | null>;
  computeSha256: (bytes: Uint8Array) => Promise<string>;
  hasInjectedLoadSession: boolean;
  hasCustomFetchFn: boolean;
  loadVadSessionOverride?: (baseUrl: string) => Promise<OrtSession | null>;
  loadMadSessionOverride?: (baseUrl: string) => Promise<OrtSession | null>;
  loadGtcrnSessionOverride?: (baseUrl: string) => Promise<OrtSession | null>;
}

interface AuxSlot {
  session: { key: string; real: OrtSession } | null;
  failedKey: string | null;
}

function normalizeRouteUrl(baseUrl: string, route: string): string {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${base}${route.startsWith("/") ? route.slice(1) : route}`;
}

export function createAuxSessionPool(deps: AuxSessionDeps) {
  const vadSlot: AuxSlot = { session: null, failedKey: null };
  const madSlot: AuxSlot = { session: null, failedKey: null };
  const gtcrnSlot: AuxSlot = { session: null, failedKey: null };

  async function loadAuxModel(
    slot: AuxSlot,
    baseUrl: string,
    entry: AuxiliaryModelEntry | null,
    route: string | null,
    override?: (baseUrl: string) => Promise<OrtSession | null>
  ): Promise<OrtSession | null> {
    if (slot.session?.key === baseUrl) {
      return slot.session.real;
    }
    if (slot.failedKey === baseUrl) {
      return null;
    }
    try {
      if (override) {
        const injected = await override(baseUrl);
        if (injected) {
          slot.session = { key: baseUrl, real: injected };
          return injected;
        }
        slot.failedKey = baseUrl;
        return null;
      }
      if ((deps.hasInjectedLoadSession && !deps.hasCustomFetchFn) || !entry || !route) {
        slot.failedKey = baseUrl;
        return null;
      }
      const url = normalizeRouteUrl(baseUrl, route);
      const store = await deps.openCache("audio-neural");
      let bytes = store
        ? await readCachedVerifiedBytes(store, url, entry.sha256, deps.computeSha256)
        : null;
      if (!bytes) {
        const res = await deps.fetchFn(url, { mode: "same-origin" });
        const ct = res.headers.get("content-type") || "";
        if (!res.ok || ct.includes("text/html")) {
          slot.failedKey = baseUrl;
          return null;
        }
        bytes = await readResponseToBytes(res);
        if (entry.sha256 && (await deps.computeSha256(bytes)) !== entry.sha256) {
          slot.failedKey = baseUrl;
          return null;
        }
        if (store) {
          await storeVerifiedBytes(store, url, bytes, entry.sha256);
        }
      }
      const real = await deps.loadSession(bytes, {
        backend: "wasm",
        threads: 1,
        wasmPaths: `${baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`}ort/`,
        sessionOptions: {
          enableCpuMemArena: false,
          enableMemPattern: false,
          graphOptimizationLevel: "all",
        },
      });
      slot.session = { key: baseUrl, real };
      return real;
    } catch {
      slot.failedKey = baseUrl;
      return null;
    }
  }

  function releaseSlot(slot: AuxSlot): void {
    if (slot.session) {
      try {
        slot.session.real.free();
      } catch {
        // Ignore double-free errors
      }
      slot.session = null;
    }
  }

  return {
    getOrCreateVadSession(baseUrl: string): Promise<OrtSession | null> {
      return loadAuxModel(
        vadSlot,
        baseUrl,
        getSileroVadEntry(),
        getSameOriginVadRoute(),
        deps.loadVadSessionOverride
      );
    },
    getOrCreateMadSession(baseUrl: string): Promise<OrtSession | null> {
      return loadAuxModel(
        madSlot,
        baseUrl,
        getMusicDetectorEntry(),
        getSameOriginMadRoute(),
        deps.loadMadSessionOverride
      );
    },
    getOrCreateGtcrnSession(baseUrl: string): Promise<OrtSession | null> {
      return loadAuxModel(
        gtcrnSlot,
        baseUrl,
        getGtcrnRestorerEntry(),
        getSameOriginGtcrnRoute(),
        deps.loadGtcrnSessionOverride
      );
    },
    releaseAll(): void {
      releaseSlot(vadSlot);
      releaseSlot(madSlot);
      releaseSlot(gtcrnSlot);
    },
  };
}
