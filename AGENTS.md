# YT Clean Pipeline — Agent Guide

## Active vs. Legacy Directories
| Status | Paths | Notes |
| --- | --- | --- |
| **Active** | `pwa/`, `colab-controller/`, `hf-space/`, `benchmarks/`, `tests/test_colab_controller.py`, `tests/test_hf_space_app.py` | Primary target for all work |
| **Legacy** | `backend/`, `frontend/`, `modal_worker.py`, `render.yaml`, `Dockerfile`, `vendor/msst/` | Do NOT edit or grep unless explicitly requested |
| **Generated** | `pwa/dist/`, `pwa/public/ort/`, `pwa/public/models/` | Never hand-edit; produced by build/model scripts |

## Fast Verification Commands
- **All active gates (PWA + Python lint + tests)**:
  `./scripts/check-all.sh`
- **PWA check (typecheck incl. `worker.ts` & `e2e/` + Biome lint + invariants + Vitest + size ratchet)**:
  `cd pwa && npm run check:quiet`
- **PWA unused code check**:
  `cd pwa && npm run check:knip`
- **PWA full build + Cloudflare dist gate**:
  `cd pwa && npm run build && npm run verify:dist`
- **Active Python lint & cloud tests** (avoid bare `pytest`):
  `.venv/bin/ruff check colab-controller hf-space tests/test_colab_controller.py tests/test_hf_space_app.py && .venv/bin/pytest -q tests/test_colab_controller.py tests/test_hf_space_app.py`

## Non-Negotiable Invariants
- Production hosts on **Cloudflare Workers** (`npx wrangler deploy`), not GitHub Pages.
- Every file in `pwa/dist/` must be `<= 24 MiB` (`SPLIT_MODELS` in `pwa/worker.ts` + `pwa/scripts/verify-dist.mjs`).
- WebKit isolation & playback: keep `COOP: same-origin` + `COEP: require-corp` (never `credentialless`), `CORP: cross-origin` on Colab/HF responses, and OPFS blob materialization before IndexedDB save.
- Keep secrets/PII redacted via `pwa/src/lib/redact.ts` and fail-closed auth on `colab-controller/` (`YTCLEAN_ALLOW_INSECURE_DEV=1` only for local dev).

## Module Size & Editing Policy
- Target **150–450 LOC** per source/test file (**600 LOC** hard cap enforced by `check:size`).
- **Ratchet rule on existing monoliths** (`App.tsx`, `separatorCore.ts`, `diagnostics.ts`, `mdxFastEngine.ts`, `colab_tunnel_server.py`, `hf-space/app.py`, `gpu_separation_engine.py`): extract focused modules/hooks instead of adding state or features inline; they must only shrink.
- Avoid `< 40 LOC` micro-files unless shared by 2+ modules (`redact.ts`, `platform.ts`). Keep bugfixes scoped.
