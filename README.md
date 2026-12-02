# YT Clean

Remove background music from videos and audio recordings while keeping speech clear and original video quality untouched.

## Active Architecture

- **`pwa/` — Standalone iPhone & Mobile PWA (`v2.2.0`, Cloudflare Workers + D1)**
  - Runs neural speech/SFX separation on-device via ONNX Runtime (WASM + WebGPU) across `Spleeter-Wiener`, `MDX-9703`, `Kim Vocal 2`, `MRX-DnR`, and `TIGER-DnR`.
  - **Streaming Low-RAM Pipeline**: Decodes audio batches, reuses a persistent ONNX session, interleaves zero-reencode MP4 video packets via Mediabunny, and streams output via OPFS (`opfsWriter.worker.ts`) to prevent iOS Safari tab crashes.
  - **Watch Live Clean Mode**: Lookahead on-device playback over muted `<video>` with instant Clean/Original toggling before exporting.
  - **Dual-Track MP4 Export**: Optional Track 1 (`Clean`, default) + Track 2 (`Original`, zero re-encode).
  - **Edge Worker & Observability (`pwa/worker.ts`)**: Serves split ONNX models (`<= 24 MiB` chunks for Cloudflare Workers), `COOP: same-origin` / `COEP: require-corp` headers for `SharedArrayBuffer`, encrypted Web Push relays, privacy-gated D1 telemetry, and `/analytics`.
  - **Bilingual UI**: Full Arabic (`dir="rtl"`) and English interface.

- **`colab-controller/` — Optional Colab GPU Wake Controller & Tunnel**
  - Lightweight Azure Container Apps wake controller ([`colab-controller/app.py`](colab-controller/app.py)) + direct Colab GPU FastAPI tunnel ([`colab-controller/colab_tunnel_server.py`](colab-controller/colab_tunnel_server.py)) running `DBS-TIGER-DnR` over Cloudflare Tunnel.

- **`hf-space/` — Optional Free Hugging Face ZeroGPU Cloud Boost**
  - Gradio 5 backend ([`hf-space/app.py`](hf-space/app.py)) supporting `BandIt Plus DnR`, `DBS-TIGER-DnR`, `Mel-Band RoFormer`, and optional `ClearerVoice (MossFormer2_SE_48K)` voice clarity enhancement.

## Development, Testing & Deployment

### PWA (`pwa/`)

```bash
cd pwa
npm install
npm run check          # tsc -b (incl. worker.ts) + vitest + size ratchet
npm run build
npm run verify:dist    # verifies <= 24 MiB assets, precache manifest, and zero chunk leaks
npx wrangler deploy
```

### Cloud Backends (`colab-controller/` & `hf-space/`)

```bash
.venv/bin/pytest -q tests/test_colab_controller.py tests/test_hf_space_app.py
```

## Legacy Directories

`backend/`, `frontend/`, `modal_worker.py`, `render.yaml`, `Dockerfile`, and `vendor/msst/` are preserved from the earlier self-hosted server pipeline. Active development targets `pwa/`, `colab-controller/`, and `hf-space/`.
