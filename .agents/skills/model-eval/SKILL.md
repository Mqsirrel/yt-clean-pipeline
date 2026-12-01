---
name: model-eval
description: Procedure for exporting, quantizing, splitting, verifying, and benchmarking local ONNX separation models (`Spleeter`, `MDX-9703`, `Kim Vocal 2`, `MRX-DnR`).
---

# Local ONNX Model Export & Evaluation

## 1. Export / Quantize / Split Models
Models live in `pwa/public/models/` (gitignored) and must stay `<= 24 MiB` per part for Cloudflare Workers:
- **Spleeter + MDX-9703**: `.venv/bin/python pwa/scripts/build-fast-models.py`
- **Kim Vocal 2**: `uv run --no-sync --with musdb python pwa/scripts/build-kim-model.py`
- **MRX-DQ INT8**: `.venv/bin/python pwa/scripts/build-mrx-dq.py`

## 2. Sync Points When Model Files or Part Counts Change
Update all of the following if a filename, SHA-256, or `.partN` count changes:
1. `pwa/src/workers/*FastMeta.json` (or `mrxDqMeta.json`)
2. `SPLIT_MODELS` in `pwa/worker.ts`
3. Required model part checks in `pwa/scripts/verify-dist.mjs`
4. `pwa/src/workers/separatorCore.ts` & `pwa/src/lib/smartRouter.ts`

## 3. Verify Runtime & Quality
1. **WASM parity / runtime check**:
   ```bash
   node pwa/scripts/verify-kim-wasm.mjs
   ```
2. **Objective SDR / SIR / SAR / SI-SDR benchmark**:
   ```bash
   .venv/bin/python pwa/scripts/eval-separation.py
   ```
   Compare results against the latest `benchmarks/local_separation_*.json` baseline before updating defaults.
3. **PWA gate**:
   ```bash
   cd pwa && npm run check && npm run build && npm run verify:dist
   ```
