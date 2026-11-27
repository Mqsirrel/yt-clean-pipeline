# YT Clean

Remove background music from videos and audio recordings while keeping speech clear and original video quality untouched.

## Active Architecture

- **`pwa/` — Standalone iPhone & Mobile PWA (Cloudflare Workers)**
  - Runs neural speech/SFX separation completely offline on-device via ONNX Runtime (`MRX-DnR` / `TIGER-DnR`, WASM + WebGPU).
  - **Streaming Low-RAM Pipeline**: Decodes 20-second batches, reuses one persistent ONNX session, interleaves zero-reencode MP4 video packets via Mediabunny, and streams output to OPFS to prevent iOS Safari tab crashes on long/4K clips.
  - **Watch Live Clean Mode**: Lookahead on-device playback over muted `<video>` with instant Clean/Original toggling before exporting.
  - **Dual-Track MP4 Export**: Optional Track 1 (`Clean`, default) + Track 2 (`Original`, zero re-encode) selectable in QuickTime/VLC.
  - **1-Tap Airplane Mode**: Same-origin `/models/*` proxy ([`pwa/worker.ts`](pwa/worker.ts)) + build-versioned precache manifest (`dist/precache-manifest.json` + `dist/sw.js`).
  - **Bilingual UI**: Full Arabic (`dir="rtl"`) and English interface.

- **`hf-space/` — Optional Free Hugging Face ZeroGPU Cloud Boost**
  - Gradio 5 backend ([`hf-space/app.py`](hf-space/app.py)) supporting `BandIt Plus DnR`, `DBS-TIGER-DnR`, `Mel-Band RoFormer`, and optional `ClearerVoice (MossFormer2_SE_48K)` voice clarity enhancement applied strictly to the speech stem before SFX mixing.
  - Activated only after configuring a personal Space URL and HF token in the PWA Settings modal.

## Development, Testing & Deployment

### PWA (`pwa/`)

```bash
cd pwa
npm install
npm test
npm run build
npm run verify:dist
npx wrangler deploy
```

### Hugging Face Space (`hf-space/`)

```bash
.venv/bin/pytest tests/test_hf_space_app.py
```

## Legacy Directories

`backend/`, `frontend/`, `modal_worker.py`, `render.yaml`, and `Dockerfile` are preserved from the earlier self-hosted server pipeline. New active development targets `pwa/` and `hf-space/`.
