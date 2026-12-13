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
- **v3 Local Models (Voc_FT, Inst_HQ_5, etc.)**: `.venv/bin/python pwa/scripts/build-v3-local-models.py`

## 2. Single Source of Truth Sync Points
Update `pwa/models.manifest.json` whenever a filename, SHA-256, or `.partN` count changes; `pwa/src/lib/modelsManifest.ts` automatically feeds `SPLIT_MODELS` / `MODEL_UPSTREAMS` in `pwa/worker.ts` and `pwa/scripts/verify-dist.mjs`. Also verify routing rules in `pwa/src/lib/smartRouter.ts` and `pwa/src/workers/separatorCore.ts` if adding a new model ID.

## 3. Verify Runtime & Quality
1. **WASM parity / runtime check**:
   ```bash
   node pwa/scripts/verify-kim-wasm.mjs
   ```
2. **Objective SDR / SIR / SAR / SI-SDR benchmark + baseline regression check**:
   ```bash
   uv run --no-sync --with musdb --with fast_bss_eval --with soundfile --with datasets python pwa/scripts/eval-suite-v3.py --quick --baseline benchmarks/v3_eval_2026-12-07.json --max-sdr-drop 0.5
   ```
   (Legacy v1 benchmark: `.venv/bin/python pwa/scripts/eval-separation.py` against `benchmarks/local_separation_*.json`.)
3. **PWA gate**:
   ```bash
   cd pwa && npm run check && npm run check:knip && npm run build && npm run verify:dist
   ```
