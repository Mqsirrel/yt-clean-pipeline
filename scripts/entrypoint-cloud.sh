#!/usr/bin/env bash
set -euo pipefail

export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export YTCLEAN_CLOUD_MODE="1"
export PATH="/root/.local/bin:${PATH}"

mkdir -p /root/.config/colab-cli /root/.local/share/python_keyring
chmod 700 /root/.config/colab-cli /root/.local/share/python_keyring

# Seed google-colab-cli's file-backed keyring from COLAB_TOKEN_B64 (or COLAB_TOKEN_JSON)
if [ -n "${COLAB_TOKEN_B64:-}" ] || [ -n "${COLAB_TOKEN_JSON:-}" ]; then
  rm -f /root/.local/share/python_keyring/keyring_pass.cfg /root/.config/colab-cli/token.json
  COLAB_PY="$(head -n 1 "$(command -v colab)" | sed 's/^#!//')"
  (
    umask 077
    "${COLAB_PY}" - <<'PY'
import base64, json, os, keyring

b64 = os.environ.get("COLAB_TOKEN_B64", "").strip()
raw_json = os.environ.get("COLAB_TOKEN_JSON", "").strip()
token_str = base64.b64decode(b64).decode("utf-8") if b64 else raw_json
parsed = json.loads(token_str)
if not isinstance(parsed, dict) or not parsed.get("refresh_token"):
    raise SystemExit("COLAB_TOKEN_B64 / COLAB_TOKEN_JSON is not a valid OAuth token JSON")
keyring.set_password("google-colab-cli", "oauth_token", json.dumps(parsed))
PY
  )
fi

if [ -n "${YTDLP_COOKIES_B64:-}" ]; then
  (
    umask 077
    printf '%s' "${YTDLP_COOKIES_B64}" | base64 -d > /tmp/yt_cookies.txt
  )
  export YTDLP_COOKIES_FILE="/tmp/yt_cookies.txt"
fi

exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-8765}" --workers 1
