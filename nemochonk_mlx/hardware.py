"""Hardware-aware auto-tuning and macOS Jetsam memory guardrails for Apple Silicon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import mlx.core as mx


@dataclass(frozen=True)
class HardwareProfile:
    device_name: str
    total_memory_gb: float
    working_set_gb: float
    recommended_mtp_depth: int
    recommended_prefix_slots: int
    jetsam_soft_limit_gb: float


def detect_hardware_profile(device_info: Dict[str, Any] | None = None) -> HardwareProfile:
    """Detect Apple Silicon tier and compute bandwidth/memory-optimal defaults.

    Bandwidth-optimal MTP depth for 512-expert MoE:
    - M3/M4 Ultra (~800 GB/s): depth=3
    - M3/M4 Max (~400-546 GB/s): depth=2
    - M3/M4 Pro / Base (<=273 GB/s): depth=1
    """
    info = device_info if device_info is not None else (
        mx.device_info() if mx.metal.is_available() else {}
    )
    name = str(info.get("device_name", "Apple Silicon"))
    name_low = name.lower()

    total_gb = round(float(info.get("memory_size", 64 * 1024**3)) / 1e9, 1)
    ws_gb = round(
        float(info.get("max_recommended_working_set_size", 48 * 1024**3)) / 1e9, 1
    )

    if "ultra" in name_low:
        mtp_depth = 3
    elif "max" in name_low:
        mtp_depth = 2
    else:
        mtp_depth = 1

    if total_gb >= 96.0:
        prefix_slots = 4
    elif total_gb >= 60.0:
        prefix_slots = 2
    else:
        prefix_slots = 1

    # Soft limit at 88% of recommended working set to avoid macOS Jetsam kills
    jetsam_soft = round(ws_gb * 0.88, 2)

    return HardwareProfile(
        device_name=name,
        total_memory_gb=total_gb,
        working_set_gb=ws_gb,
        recommended_mtp_depth=mtp_depth,
        recommended_prefix_slots=prefix_slots,
        jetsam_soft_limit_gb=jetsam_soft,
    )


def enforce_jetsam_guardrail(prefix_cache, profile: HardwareProfile) -> bool:
    """Evict cached prefix snapshots and clear MLX buffer cache if approaching Jetsam limit.

    Returns True if memory pressure relief was triggered.
    """
    if not mx.metal.is_available():
        return False
    active_gb = mx.get_active_memory() / 1e9
    if active_gb >= profile.jetsam_soft_limit_gb:
        prefix_cache.clear()
        mx.clear_cache()
        return True
    return False
