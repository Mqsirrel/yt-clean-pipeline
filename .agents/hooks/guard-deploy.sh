#!/usr/bin/env bash
set -euo pipefail

PAYLOAD="$(cat)"

if command -v python3 >/dev/null 2>&1; then
  CMD="$(printf '%s' "$PAYLOAD" | python3 -c 'import json, sys
try:
    data = json.load(sys.stdin)
    print((data.get("toolCall") or {}).get("args", {}).get("CommandLine", ""))
except Exception:
    print("")
')"
else
  CMD="$(printf '%s' "$PAYLOAD" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{const j=JSON.parse(s);console.log(j?.toolCall?.args?.CommandLine||"")}catch{console.log("")}})')"
fi

if printf '%s' "$CMD" | grep -qiE '(^|[[:space:]/;&|])(wrangler[[:space:]]+deploy|wrangler[[:space:]]+d1[[:space:]]+execute[^|;&]*--remote|deploy-azure\.sh)([[:space:]]|$)'; then
  printf '{"decision":"force_ask","reason":"Production deployment or remote D1 mutation requires explicit user confirmation."}\n'
else
  printf '{"decision":"allow"}\n'
fi
