"""Optional PIN authentication helpers for LAN/Tailscale access."""

from __future__ import annotations

import hmac
from fastapi import Request

from backend.config import SettingsManager

PIN_COOKIE_NAME = "ytclean_pin"


def verify_pin(candidate: str | None, expected: str) -> bool:
    if not expected:
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), expected.strip())


def is_request_authorized(request: Request, settings_mgr: SettingsManager) -> bool:
    expected = settings_mgr.get().pin_code.strip()
    if not expected:
        return True

    candidates = [
        request.headers.get("X-Pin"),
        request.cookies.get(PIN_COOKIE_NAME),
        request.query_params.get("pin"),
    ]
    return any(verify_pin(c, expected) for c in candidates)
