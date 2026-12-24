"""Backward-compatible shim forwarding pet_kokkos._backend to mlip_kk._backend."""

from __future__ import annotations

from mlip_kk._backend import core  # noqa: F401
