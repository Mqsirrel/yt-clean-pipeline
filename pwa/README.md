# YT Clean — Standalone iPhone PWA (Offline WebGPU + Free HF ZeroGPU)

Zero Render. Zero credit card. Pick any video from your iPhone Photos or Files directly in the PWA and remove background music cleanly:

1. **Offline On-Device (Works in Airplane Mode)**:
   - **MRX-DnR (`31 MB`, MIT)**: ~3× faster than realtime on CPU WASM.
   - **TIGER-DnR (`7.3 MB`, Apache-2.0)**: Uses Apple Metal WebGPU on iOS 26 / Safari 26 (with automatic WASM fallback).
   - Pure TypeScript MP4 remuxing via `mediabunny` swaps only the audio track and copies the video stream untouched (`0` video re-encoding, preserves portrait rotation).
2. **Turbo Cloud (Your Own Free Hugging Face ZeroGPU Space — H200 / Blackwell)**:
   - Extracts **only the tiny audio track** in Safari (`<1 s`, never uploads video).
   - Sends only audio to your free HF ZeroGPU Space (`hf-space/`) running **BandIt Plus DnR**, **DBS-TIGER-DnR**, or **Mel-Band RoFormer**.
   - Swaps cleaned normalized AAC back onto your iPhone video locally in `<2 s`.

## 1. Deploy the PWA (Free Forever, 0 ms Cold Start)

### Option A — GitHub Pages (Included Workflow)
1. Push this repo to GitHub.
2. In GitHub repo **Settings → Pages → Source**, pick **GitHub Actions**.
3. [.github/workflows/deploy-pwa.yml](../.github/workflows/deploy-pwa.yml) automatically builds `pwa/` and publishes it to `https://<your-username>.github.io/yt-clean-pipeline/`.

### Option B — Cloudflare Pages
```bash
cd pwa
npm ci && npm run build
npx wrangler pages deploy dist --project-name yt-clean
```

## 2. Install on iPhone
1. Open your published PWA URL in **Safari** on iPhone.
2. Tap **Share → Add to Home Screen**.
3. Open **YT Clean** from your Home Screen → tap **Download MRX/TIGER for Airplane Mode** (cached once in Safari).
4. Optional: Deploy `hf-space/` to a free Hugging Face **ZeroGPU** Space and paste its URL in **Settings** for BandIt Plus / RoFormer H200 separation.

## Local Development
```bash
cd pwa
npm install
npm run dev
```
