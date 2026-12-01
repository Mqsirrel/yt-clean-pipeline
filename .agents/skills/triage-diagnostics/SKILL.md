---
name: triage-diagnostics
description: Guide for triaging YT Clean PWA failures from `diagnostics.ts` v2 reports or D1 `/analytics` error feeds, especially iOS Safari WebKit quirks.
---

# Triage Diagnostics & iOS WebKit Incidents

## 1. Read the Compact Run Summary First
In `diagnostics.ts` v2 reports, inspect the header (`v=`, `build=`, `coi=`, `opfs=`, `sw=`, `lowRam=`) and the run summary (`target`, `model`, `backend`, `wakeMs`, `loadMs`, `inferMs`, `muxMs`, `fallbacks`, `error`).

## 2. Common Failure Signatures
- **`video_err_code=4` / `SRC_NOT_SUPPORTED` in `PlayerModal`**:
  - Check `srcKind` (`sw` → `blob` → `memblob`) in `pwa/src/components/PlayerModal.tsx`.
  - Check `serveLocalMedia` HTTP `206 Range` handling in `pwa/public/sw.js` and `materializeBlobForStorage` in `pwa/src/lib/offlineLibrary.ts` (temp OPFS files must be materialized before IDB persistence on WebKit).
- **`coi=false` / `SharedArrayBuffer` disabled (1 WASM thread)**:
  - Check `applyIsolationAndCorsHeaders` in `pwa/worker.ts` (`COEP: require-corp`, `COOP: same-origin`) and `CORP: cross-origin` on external Colab/HF responses.
- **Unexpected `safeLowRam=1` after reload**:
  - Indicates previous run hit iOS Jetsam tab termination while `ytclean_inflight_sep=1` was set (`resolveSafeLowRamBootState` in `pwa/src/lib/smartRouter.ts`).
- **WebGPU fallback or OOM**:
  - Check `shouldUseWebGpu` and `webgpuFailedModels` fallback in `pwa/src/workers/separatorCore.ts` and `ortSession.ts` tensor disposal.

## 3. Close the Loop
After isolating the root cause, write a minimal regression test in `pwa/src/lib/__tests__/` and run `cd pwa && npm run check:quiet`.
