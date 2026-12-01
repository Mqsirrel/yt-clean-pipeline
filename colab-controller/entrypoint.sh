#!/usr/bin/env bash
set -euo pipefail

export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export PATH="/root/.local/bin:${PATH}"

mkdir -p /root/.config/colab-cli /root/.local/share/python_keyring
chmod 700 /root/.config/colab-cli /root/.local/share/python_keyring

# Seed google-colab-cli's file-backed keyring from COLAB_TOKEN_B64 / COLAB_TOKEN_JSON
if [ -n "${COLAB_TOKEN_B64:-}" ] || [ -n "${COLAB_TOKEN_JSON:-}" ]; then
  rm -f /root/.local/share/python_keyring/keyring_pass.cfg /root/.config/colab-cli/token.json
  COLAB_PY="$(head -n 1 "$(command -v colab)" | sed 's/^#!//' | awk '{print $1}')"
  (
    umask 077
    "${COLAB_PY:-python3}" - <<'PY'
import base64, binascii, json, os, re, sys, keyring
from pathlib import Path

def _decode_text(val: str) -> str:
    s = val.strip()
    if s.startswith("{"):
        return s
    compact = re.sub(r"\s+", "", s)
    compact += "=" * (-len(compact) % 4)
    for altchars in (None, b"-_"):
        try:
            return base64.b64decode(compact, altchars=altchars, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
    raise ValueError("not valid base64 JSON")

b64 = os.environ.get("COLAB_TOKEN_B64", "").strip()
raw_json = os.environ.get("COLAB_TOKEN_JSON", "").strip()
try:
    token_str = _decode_text(b64) if b64 else raw_json
    parsed = json.loads(token_str)
    if not isinstance(parsed, dict) or not parsed.get("refresh_token"):
        raise ValueError("missing refresh_token field")
    token_json = json.dumps(parsed)
    keyring.set_password("google-colab-cli", "oauth_token", token_json)
    token_cache = Path("/root/.config/colab-cli/ytclean_token.json")
    token_cache.write_text(token_json, encoding="utf-8")
    token_cache.chmod(0o600)
except Exception as exc:
    print(f"WARNING: Skipping invalid COLAB_TOKEN_B64 / COLAB_TOKEN_JSON ({type(exc).__name__})", file=sys.stderr)
PY
  )
fi

exec uvicorn app:app --host 0.0.0.0 --port "${PORT:-8080}" --workers 1
