"""Durable session state storage for the Azure Container Apps wake controller.

Uses Azure Blob Storage when AZURE_STORAGE_CONNECTION_STRING is configured so
scaling Azure Container Apps down to 0 replicas never loses the active Colab
tunnel URL, ephemeral session token, or idle-tracking metadata. Falls back to
an atomic local JSON file when running locally or in automated tests.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

ColabLifecycleState = Literal["sleeping", "waking", "ready", "error"]


@dataclass
class SessionState:
    state: ColabLifecycleState = "sleeping"
    tunnel_url: str = ""
    session_token: str = ""
    gpu_tier: str = ""
    gpu_name: str = ""
    session_name: str = "ytclean"
    started_at: float = 0.0
    last_activity_at: float = 0.0
    usage_summary: str = ""
    last_error: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> SessionState:
        raw_state = str(data.get("state") or "sleeping")
        valid_state: ColabLifecycleState = (
            raw_state if raw_state in ("sleeping", "waking", "ready", "error") else "sleeping"  # type: ignore[assignment]
        )
        return cls(
            state=valid_state,
            tunnel_url=str(data.get("tunnel_url") or ""),
            session_token=str(data.get("session_token") or ""),
            gpu_tier=str(data.get("gpu_tier") or ""),
            gpu_name=str(data.get("gpu_name") or ""),
            session_name=str(data.get("session_name") or "ytclean"),
            started_at=float(data.get("started_at") or 0.0),
            last_activity_at=float(data.get("last_activity_at") or 0.0),
            usage_summary=str(data.get("usage_summary") or ""),
            last_error=str(data.get("last_error") or ""),
        )

    def to_dict(self) -> dict:
        return asdict(self)


class SessionStateStore:
    """Thread-safe tiny JSON state store backed by Azure Blob Storage or local file."""

    def __init__(
        self,
        *,
        local_path: str | Path | None = None,
        azure_connection_string: str | None = None,
        container_name: str | None = None,
        blob_name: str = "session.json",
    ) -> None:
        self._lock = threading.RLock()
        self._conn_str = (
            azure_connection_string
            if azure_connection_string is not None
            else os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
        )
        self._container_name = (
            container_name
            or os.environ.get("AZURE_STATE_CONTAINER", "ytclean-state").strip()
            or "ytclean-state"
        )
        self._blob_name = blob_name
        default_local = os.environ.get("COLAB_STATE_FILE", "/tmp/colab_controller_state.json")
        self._local_path = Path(local_path) if local_path is not None else Path(default_local)
        self._blob_client = None
        self._container_ensured = False

    @property
    def backend_name(self) -> str:
        return "azure-blob" if self._conn_str else "local-file"

    def _get_blob_client(self):
        if self._blob_client is not None:
            return self._blob_client
        from azure.storage.blob import BlobServiceClient  # type: ignore[import-not-found]

        service = BlobServiceClient.from_connection_string(self._conn_str)
        container = service.get_container_client(self._container_name)
        if not self._container_ensured:
            try:
                container.create_container()
            except Exception:
                # Ignore ContainerAlreadyExists or pre-created container errors
                pass
            self._container_ensured = True
        self._blob_client = container.get_blob_client(self._blob_name)
        return self._blob_client

    def load(self) -> SessionState:
        with self._lock:
            if self._conn_str:
                try:
                    blob = self._get_blob_client()
                    raw = blob.download_blob().readall().decode("utf-8")
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        return SessionState.from_dict(data)
                except Exception as exc:
                    name = type(exc).__name__
                    if "ResourceNotFound" not in name:
                        logger.warning("Azure Blob load failed (%s); returning empty state.", name)
                    return SessionState()
                return SessionState()

            if not self._local_path.is_file():
                return SessionState()
            try:
                data = json.loads(self._local_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return SessionState.from_dict(data)
            except Exception as exc:
                logger.warning("Local state read failed: %s", exc)
            return SessionState()

    def save(self, state: SessionState) -> None:
        payload = json.dumps(state.to_dict(), separators=(",", ":"), sort_keys=True)
        with self._lock:
            if self._conn_str:
                blob = self._get_blob_client()
                blob.upload_blob(payload.encode("utf-8"), overwrite=True)
                return

            self._local_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".ytclean_state_", suffix=".tmp", dir=str(self._local_path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                os.chmod(tmp_name, 0o600)
                os.replace(tmp_name, self._local_path)
            finally:
                if os.path.exists(tmp_name):
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass

    def clear(self, usage_summary: str = "") -> None:
        fresh = SessionState(state="sleeping", usage_summary=usage_summary)
        self.save(fresh)
