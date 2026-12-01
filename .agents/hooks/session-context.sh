#!/usr/bin/env bash
set -euo pipefail

# Consume stdin payload cleanly even if empty
cat >/dev/null || true

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BRANCH="$(git -C "$REPO_ROOT" branch --show-current 2>/dev/null || echo "unknown")"
DIRTY_COUNT="$(git -C "$REPO_ROOT" status --short 2>/dev/null | wc -l | tr -d ' ')"
PWA_VER="$(node -e "try{console.log(require('$REPO_ROOT/pwa/package.json').version)}catch{console.log('unknown')}" 2>/dev/null || echo "unknown")"

MSG="Workspace context: branch=${BRANCH}, dirtyFiles=${DIRTY_COUNT}, pwa=v${PWA_VER}. Read AGENTS.md before editing."

if command -v python3 >/dev/null 2>&1; then
  MSG="$MSG" python3 -c 'import json, os; print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": os.environ["MSG"]}}]}))'
else
  MSG="$MSG" node -e 'console.log(JSON.stringify({injectSteps:[{systemMessage:{systemMessage:process.env.MSG}}]}))'
fi
