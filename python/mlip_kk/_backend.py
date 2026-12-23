"""The compiled core, with a clear error when a GPU build cannot load it."""

from __future__ import annotations

from importlib import metadata


def _variant() -> str:
    for pkg in ("mlip-kk", "mlip-kokkos", "pet-kokkos"):
        try:
            return metadata.version(pkg).partition("+")[2]
        except metadata.PackageNotFoundError:
            continue
    return ""


try:
    from . import _core as core
except ImportError as e:
    v = _variant()
    if not v:
        raise
    need = {
        "cu": "an NVIDIA driver (libcuda.so.1) and the nvidia-* CUDA wheels",
        "rocm": "ROCm installed, its libraries (libamdhip64, rocBLAS, hipBLASLt) on the library path",
    }["cu" if v.startswith("cu") else "rocm"]
    raise ImportError(
        f"mlip_kk GPU build ({v}) needs {need}: {e}."
    ) from e
