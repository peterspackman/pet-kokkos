"""scikit-build-core metadata for mlip-kk wheel variants."""

from __future__ import annotations

import os
import re
from pathlib import Path

VARIANTS = {
    "": [],
    "cu12": [
        "nvidia-cuda-runtime-cu12>=12.4",
        "nvidia-cublas-cu12>=12.4",
        "nvidia-cufft-cu12>=11.2",
    ],
    "cu13": [
        "nvidia-cuda-runtime>=13.0,<14",
        "nvidia-cublas>=13.0,<14",
        "nvidia-cufft>=12.0,<13",
    ],
    "rocm6": [],
    "rocm7": [],
}


def variant() -> str:
    v = (
        os.environ.get("MLIP_KK_VARIANT")
        or os.environ.get("MLIP_KOKKOS_VARIANT")
        or os.environ.get("PET_KOKKOS_VARIANT")
        or ""
    ).strip()
    if v not in VARIANTS:
        raise ValueError(f"MLIP_KK_VARIANT={v!r}: not one of {sorted(VARIANTS)}")
    return v


def dynamic_metadata(field: str, settings: dict | None = None):
    if field == "version":
        text = Path("CMakeLists.txt").read_text()
        m = re.search(r"project\(\s*(?:mlip_kk|mlip_kokkos|pet_kokkos)\s+VERSION\s+([0-9.]+)", text)
        version = m.group(1) if m else "0.1.0"
        return f"{version}+{variant()}" if variant() else version
    if field == "dependencies":
        return ["numpy>=1.24", *VARIANTS[variant()]]
    raise ValueError(f"mlip_variant: no metadata for {field}")
