"""Pure baseline regression checker for HYPERCLEAN v3 evaluation reports."""

from __future__ import annotations

from typing import Any


def check_baseline_regression(
    current_results: dict[str, Any],
    baseline_results: dict[str, Any],
    max_sdr_drop: float = 0.5,
) -> list[str]:
    """Return human-readable failure messages if any shared (candidate, bucket) SDR drops beyond threshold."""
    failures: list[str] = []
    for candidate, cur_buckets in current_results.items():
        base_buckets = baseline_results.get(candidate)
        if not isinstance(cur_buckets, dict) or not isinstance(base_buckets, dict):
            continue
        for bucket, cur_metrics in cur_buckets.items():
            base_metrics = base_buckets.get(bucket)
            if not isinstance(cur_metrics, dict) or not isinstance(base_metrics, dict):
                continue
            cur_sdr = cur_metrics.get("sdr")
            base_sdr = base_metrics.get("sdr")
            if isinstance(cur_sdr, int | float) and isinstance(base_sdr, int | float):
                drop = float(base_sdr) - float(cur_sdr)
                if drop > max_sdr_drop:
                    failures.append(
                        f"{candidate}.{bucket}: SDR dropped by {drop:.2f} dB "
                        f"({base_sdr:.2f} -> {cur_sdr:.2f}, limit {max_sdr_drop:.2f})"
                    )
    return failures
