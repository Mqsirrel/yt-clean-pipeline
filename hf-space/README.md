---
title: YT Clean ZeroGPU
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.23.0
python_version: 3.12
app_file: app.py
suggested_hardware: zero-a10g
short_description: Remove background music from speech & SFX on free ZeroGPU
---

# YT Clean — Free Hugging Face ZeroGPU Backend

Fast cloud audio separation backend for the standalone **YT Clean iPhone PWA**.
Runs **BandIt Plus DnR**, **DBS-TIGER-DnR**, and **Mel-Band RoFormer** on Hugging Face's free ZeroGPU (`H200` / `RTX Pro 6000`) with zero credit card and zero cold-sleeping web server.

## 60-Second Setup

1. Create a free account (or sign in) at [huggingface.co](https://huggingface.co).
2. Click **New Space** → name it e.g. `yt-clean-gpu` → SDK: **Gradio** → Hardware: **ZeroGPU** (free tier allows up to 2 ZeroGPU Spaces).
3. Upload the three files from `hf-space/` (`README.md`, `requirements.txt`, `app.py`) to your new Space.
4. Wait ~2 minutes for the Space to show **Running**.
5. Open the **YT Clean PWA** on your iPhone → **Settings** → paste your Space URL (e.g. `yourname/yt-clean-gpu` or `https://yourname-yt-clean-gpu.hf.space`) and optionally your HF Read token for higher daily ZeroGPU quota.

## API Contract

Exposes Gradio 5 endpoint `/gradio_api/call/separate` (`api_name="separate"`):
- **Inputs**: `(audio_file, preset, sfx_gain, loudnorm)`
  - `preset`: `"speech_sfx"` (BandIt Plus DnR) | `"speech_sfx_turbo"` (DBS-TIGER-DnR) | `"speech_only"` (Mel-Band RoFormer)
  - `sfx_gain`: `0.0 .. 1.5` (default `1.0`)
  - `loudnorm`: `bool` (default `True`)
- **Outputs**: `(clean_m4a_path, meta_json)`
