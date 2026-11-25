#!/usr/bin/env bash
set -euo pipefail

export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export YTCLEAN_CLOUD_MODE="1"
export PATH="/root/.local/bin:${PATH}"

mkdir -p /root/.config/colab-cli /root/.local/share/python_keyring
chmod 700 /root/.config/colab-cli /root/.local/share/python_keyring

# Seed google-colab-cli's file-backed keyring from COLAB_TOKEN_B64 / COLAB_TOKEN_JSON
if [ -n "${COLAB_TOKEN_B64:-}" ] || [ -n "${COLAB_TOKEN_JSON:-}" ]; then
  rm -f /root/.local/share/python_keyring/keyring_pass.cfg /root/.config/colab-cli/token.json
  COLAB_PY="$(head -n 1 "$(command -v colab)" | sed 's/^#!//')"
  (
    umask 077
    "${COLAB_PY}" - <<'PY'
import base64, binascii, json, os, re, sys, keyring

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
    from pathlib import Path
    token_cache = Path("/root/.config/colab-cli/ytclean_token.json")
    token_cache.write_text(token_json, encoding="utf-8")
    token_cache.chmod(0o600)
except Exception as exc:
    print(f"WARNING: Skipping invalid COLAB_TOKEN_B64 / COLAB_TOKEN_JSON ({type(exc).__name__})", file=sys.stderr)
PY
  )
fi

rm -f /tmp/yt_cookies.txt
if [ -n "${YTDLP_COOKIES_B64:-}" ]; then
  (
    umask 077
    python3 - <<'PY'
import base64, binascii, os, re, sys
from pathlib import Path

raw = os.environ.get("YTDLP_COOKIES_B64", "").strip()
if not raw:
    sys.exit(0)

try:
    if raw.startswith("# Netscape") or raw.startswith("# HTTP Cookie File") or "\t" in raw:
        normalized_raw = raw.replace("\\n", "\n") if ("\\n" in raw and "\n" not in raw) else raw
        data = normalized_raw.encode("utf-8")
    else:
        compact = re.sub(r"\s+", "", raw)
        compact += "=" * (-len(compact) % 4)
        data = None
        for altchars in (None, b"-_"):
            try:
                data = base64.b64decode(compact, altchars=altchars, validate=True)
                break
            except binascii.Error:
                continue
        if data is None:
            raise ValueError("not valid base64 or Netscape cookie text")

    text = data.decode("utf-16") if data.startswith((b"\xff\xfe", b"\xfe\xff")) else data.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("contains NUL bytes")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not any(ln.startswith(("# Netscape", "# HTTP Cookie File")) or len(ln.split("\t")) >= 7 for ln in lines):
        raise ValueError("not Netscape cookies.txt format")
    Path("/tmp/yt_cookies.txt").write_text("\n".join(text.splitlines()) + "\n", encoding="utf-8")
except Exception as exc:
    print(f"WARNING: Ignoring invalid YTDLP_COOKIES_B64 ({exc})", file=sys.stderr)
PY
  )
  if [ -s /tmp/yt_cookies.txt ]; then
    export YTDLP_COOKIES_FILE="/tmp/yt_cookies.txt"
  fi
fi

exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-8765}" --workers 1
