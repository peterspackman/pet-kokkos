"""Backward-compatible shim re-exporting mlip_kokkos under the legacy pet_kokkos name."""

from __future__ import annotations

from mlip_kokkos import (  # noqa: F401
    Calculator,
    D3,
    _core,
    backend,
    d3_functionals,
    data_dir,
    detect_architecture,
    download,
    metatomic_plugin,
    precision_modes,
)

__all__ = [
    "Calculator",
    "D3",
    "d3_functionals",
    "detect_architecture",
    "backend",
    "precision_modes",
    "download",
    "data_dir",
    "metatomic_plugin",
]
