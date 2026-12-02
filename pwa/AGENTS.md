# PWA Architecture Map (`pwa/`)

Jump directly to the owning file — avoid exploratory directory scans:

- **Edge Worker & API**: `worker.ts` (isolation headers, `SPLIT_MODELS`, `/api/push/*`), `src/lib/analyticsWorker.ts` (`/analytics` + `/api/telemetry/event` + D1 queries)
- **Routing & Cloud Clients**: `src/lib/smartRouter.ts`, `src/lib/colabClient.ts`, `src/lib/hfSpace.ts`, `src/lib/hfQuota.ts`
- **Media & Streaming Pipeline**: `src/lib/media.ts` (inspect, MP4/M4A remux, chunked decode/mux), `src/lib/audioMath.ts`, `src/lib/liveCleanEngine.ts`
- **On-Device ONNX Inference**: `src/workers/separatorCore.ts` (session lifecycle, model fetch/SHA-256), `src/workers/ortSession.ts`, `src/workers/*FastEngine.ts`, `src/lib/offlineClient.ts`
- **Offline Storage & Resume**: `src/lib/offlineLibrary.ts`, `src/lib/localCheckpoint.ts`, `src/lib/pendingCloudJob.ts`, `src/workers/opfsWriter.worker.ts`, `public/sw.js` (`/__local_media__/` HTTP Range)
- **Observability & Shared**: `src/lib/diagnostics.ts`, `src/lib/telemetry.ts`, `src/lib/redact.ts`, `src/lib/platform.ts`, `src/lib/i18n.ts`
- **UI**: `src/App.tsx`, `src/components/PlayerModal.tsx`, `src/components/SettingsModal.tsx`, `src/components/OfflineLibrary.tsx`, `src/components/LiveWatchModal.tsx`
