#!/usr/bin/env python3
"""Export your local google-colab-cli OAuth token as base64 for Render's COLAB_TOKEN_B64 env var.

Instructions are printed to stderr; only the base64 token is printed to stdout so you can
either copy it directly from the terminal or pipe it to wl-copy / xclip / pbcopy.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
from pathlib import Path

KEYRING_SERVICE = "google-colab-cli"
KEYRING_USERNAME = "oauth_token"
LEGACY_TOKEN_PATH = Path.home() / ".config" / "colab-cli" / "token.json"


def _find_colab_python() -> str | None:
    """Locate the Python interpreter belonging to the installed `colab` CLI."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        candidate = Path.home() / ".local" / "bin" / "colab"
        if candidate.is_file():
            colab_bin = str(candidate)

    if colab_bin:
        try:
            first_line = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                interp = first_line[2:].strip().split()[0]
                if interp and Path(interp).is_file():
                    return interp
        except Exception:
            pass

    uv_fallback = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    if uv_fallback.is_file():
        return str(uv_fallback)
    return None


def _ensure_keyring_env() -> None:
    """Re-exec with colab-cli's venv Python if `keyring` is missing in the current interpreter."""
    try:
        import keyring  # noqa: F401
        return
    except ImportError:
        pass

    if os.environ.get("_YTCLEAN_EXPORT_REEXEC") == "1":
        return

    colab_py = _find_colab_python()
    if colab_py and Path(colab_py).resolve() != Path(sys.executable).resolve():
        os.environ["_YTCLEAN_EXPORT_REEXEC"] = "1"
        os.execv(colab_py, [colab_py, str(Path(__file__).resolve()), *sys.argv[1:]])


def _load_token_json() -> tuple[str | None, str]:
    """Return (token_json, source_description)."""
    try:
        import keyring  # type: ignore[import-untyped]

        val = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        if val and val.strip().startswith("{"):
            return val.strip(), f"system keyring ({KEYRING_SERVICE}/{KEYRING_USERNAME})"
    except Exception:
        pass

    if LEGACY_TOKEN_PATH.is_file():
        raw = LEGACY_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            return raw, str(LEGACY_TOKEN_PATH)

    return None, ""


def main() -> None:
    _ensure_keyring_env()

    parser = argparse.ArgumentParser(description="Export google-colab-cli token as COLAB_TOKEN_B64.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that a valid Colab OAuth token can be read without printing the secret.",
    )
    args = parser.parse_args()

    raw, source = _load_token_json()
    if not raw:
        print(
            "No google-colab-cli OAuth token found in your system keyring or ~/.config/colab-cli/token.json.\n"
            "Sign in once first by running:\n"
            "  colab usage\n"
            f"Then re-run: python3 {Path(__file__).resolve()}",
            file=sys.stderr,
        )
        sys.exit(1)

    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not parsed.get("refresh_token"):
        print(f"Found token in {source}, but it is missing 'refresh_token'. Re-authenticate with `colab usage`.", file=sys.stderr)
        sys.exit(1)

    if args.check:
        print(f"OK: valid Colab OAuth token found in {source} (has refresh_token).", file=sys.stderr)
        return

    b64 = base64.b64encode(raw.encode("utf-8")).decode("ascii")
    print(f"Found Colab OAuth token in {source}.", file=sys.stderr)
    print("Paste the line below into Render -> Environment -> COLAB_TOKEN_B64:", file=sys.stderr)
    print(b64)


if __name__ == "__main__":
    main()
