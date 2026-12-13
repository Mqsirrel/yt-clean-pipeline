#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1/3 PWA checks (tsc, biome, invariants, vitest, size ratchet, knip) ==="
(cd pwa && npm run check:quiet && npm run check:knip)

echo "=== 2/3 Active Python lint (ruff) ==="
.venv/bin/ruff check colab-controller hf-space tests/test_colab_controller.py tests/test_hf_space_app.py

echo "=== 3/3 Active Python tests (pytest) ==="
.venv/bin/pytest -q tests/test_colab_controller.py tests/test_hf_space_app.py

echo "[check-all] All deterministic gates passed."
