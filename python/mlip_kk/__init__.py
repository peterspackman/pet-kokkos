"""mlip-kk: unified PET, MACE, and MACE-POLAR interatomic potentials on Kokkos.

>>> import mlip_kk
>>> calc = mlip_kk.Calculator("models/mace-polar-1-s")
>>> result = calc.compute(numbers, positions, cell, pbc=(True, True, True))
>>> result["energy"], result["forces"], result["virial"]

Auto-detects PET, MACE, and PolarMACE checkpoints from their JSON metadata.
Units are Angstrom, eV, eV/A. ``virial`` is W = +V * stress in symmetric Voigt
order [xx, yy, zz, xy, xz, yz] (matching pet_kokkos). For ASE, see
``mlip_kk.ase.MLIPCalculator``.
"""

from __future__ import annotations

import atexit
import weakref
from typing import Iterable, Sequence

import numpy as np

from ._backend import core as _core
from .models import data_dir, download, resolve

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

_live: "weakref.WeakSet" = weakref.WeakSet()


def backend() -> str:
    """The Kokkos execution space this build computes on (Serial, OpenMP, Threads, Cuda, HIP)."""
    return _core.backend()


def precision_modes() -> tuple[str, str]:
    """The process-wide (gemm, attention) modes."""
    return tuple(_core.precision_modes())


def detect_architecture(model: str) -> str:
    """Detect a model's architecture ('pet', 'mace', or 'mace-polar')."""
    return _core.detect_architecture(model)


def metatomic_plugin() -> str | None:
    """The bundled metatomic plugin's path, when this build carries one."""
    from pathlib import Path

    path = Path(_core.__file__).with_name("pet-kokkos-metatomic.so")
    return str(path) if path.exists() else None


def _arrays(numbers, positions, cell, pbc):
    numbers = np.ascontiguousarray(numbers, dtype=np.int32)
    positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    if cell is not None:
        cell = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
    if pbc is None:
        pbc = (cell is not None,) * 3
    elif isinstance(pbc, (bool, np.bool_)):
        pbc = (bool(pbc),) * 3
    pbc = tuple(bool(p) for p in pbc)
    return numbers, positions, cell, pbc


def _field3(external_field) -> tuple[float, float, float]:
    if external_field is None:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(external_field, dtype=np.float64).reshape(3)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def d3_functionals(damping: str = "bj") -> list[str]:
    """The functionals with published D3 parameters for a damping, 'bj' or 'zero'."""
    return list(_core.d3_functionals(damping))


class D3:
    """Grimme's DFT-D3 dispersion correction on the device."""

    def __init__(
        self,
        functional: str | None = None,
        damping: str = "bj",
        atm: bool = False,
        *,
        s6: float | None = None,
        s8: float | None = None,
        a1: float | None = None,
        a2: float | None = None,
        rs6: float | None = None,
        rs8: float | None = None,
        alpha: float | None = None,
        s9: float | None = None,
        cutoff: float | None = None,
        cutoff_taper: float | None = None,
        cn_cutoff: float | None = None,
        cn_taper: float | None = None,
        atm_cutoff: float | None = None,
        atm_taper: float | None = None,
        tail: bool = True,
        reference: bool = False,
        precision: str | None = None,
    ):
        self.functional = functional
        self._d3 = _core.D3(
            functional, damping, atm, s6=s6, s8=s8, a1=a1, a2=a2, rs6=rs6, rs8=rs8, alpha=alpha, s9=s9,
            cutoff=cutoff, cutoff_taper=cutoff_taper, cn_cutoff=cn_cutoff, cn_taper=cn_taper,
            atm_cutoff=atm_cutoff, atm_taper=atm_taper, tail=tail, reference=reference,
            precision=precision,
        )
        _live.add(self)

    def compute(self, numbers, positions, cell=None, pbc=None, *, forces=True) -> dict:
        z, x, c, p = _arrays(numbers, positions, cell, pbc)
        return self._d3.compute(z, x, c, p, forces)

    def compute_batch(self, structures: Iterable[Sequence], *, forces=True) -> list[dict]:
        return self._d3.compute_batch([_arrays(*s[:4]) for s in structures], forces)

    @property
    def params(self) -> dict:
        return self._d3.params

    @property
    def cutoffs(self) -> dict:
        return self._d3.cutoffs

    def ghost_cutoff(self, exchange: bool = False) -> float:
        return self._d3.ghost_cutoff(exchange)

    def close(self) -> None:
        self._d3.close()

    def __enter__(self) -> "D3":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        p = self.params
        return f"D3({self.functional!r}, damping={p['damping']!r}, s9={p['s9']})"


class Calculator:
    """A loaded MLIP model (PET, MACE, or MACE-POLAR), auto-detected from its JSON."""

    def __init__(
        self,
        model: str = "pet-mad-s",
        *,
        gemm: str | None = None,
        attention: str | None = None,
        device_neighbors: bool = True,
        cache_neighbors: bool | None = None,
        neighbor_skin: float = 0.5,
        recompute: str | None = None,
        memory_budget_gib: float = 0.0,
        max_batch_atoms: int = 0,
        non_conservative: bool = False,
        uncertainty: bool = False,
        smooth_cutoff: bool = False,
        d3: "str | D3 | None" = None,
        d3_damping: str = "bj",
        d3_atm: bool = False,
    ):
        self.model = resolve(model)
        if isinstance(d3, str):
            d3 = D3(d3, d3_damping, d3_atm)
        self.d3 = d3
        self.non_conservative = non_conservative
        self._calc = _core.Calculator(
            self.model,
            gemm=gemm,
            attention=attention,
            device_neighbors=device_neighbors,
            cache_neighbors=cache_neighbors,
            neighbor_skin=neighbor_skin,
            recompute=recompute,
            memory_budget_gib=memory_budget_gib,
            max_batch_atoms=max_batch_atoms,
            non_conservative=non_conservative,
            uncertainty=uncertainty,
            smooth_cutoff=smooth_cutoff,
            d3=None if d3 is None else d3._d3,
        )
        _live.add(self)

    def compute(
        self,
        numbers,
        positions,
        cell=None,
        pbc=None,
        *,
        forces: bool = True,
        charge: float = 0.0,
        spin_multiplicity: float = 1.0,
        external_field=None,
    ) -> dict:
        z, x, c, p = _arrays(numbers, positions, cell, pbc)
        return self._calc.compute(
            z, x, c, p, forces, float(charge), float(spin_multiplicity), _field3(external_field)
        )

    def compute_batch(self, structures: Iterable[Sequence], *, forces: bool = True) -> list[dict]:
        """Several structures in one batched evaluation.

        Each item is (numbers, positions, cell, pbc[, charge, spin_multiplicity, external_field]).
        """
        items = []
        for s in structures:
            z, x, c, p = _arrays(*s[:4])
            q = float(s[4]) if len(s) > 4 else 0.0
            m = float(s[5]) if len(s) > 5 else 1.0
            ef = _field3(s[6]) if len(s) > 6 else (0.0, 0.0, 0.0)
            items.append((z, x, c, p, q, m, ef))
        return self._calc.compute_batch(items, forces)

    def response(
        self,
        numbers,
        positions,
        cell=None,
        pbc=None,
        *,
        displacements=None,
        strains=None,
        charge: int = 0,
        spin_multiplicity: int = 1,
    ) -> dict:
        z, x, c, p = _arrays(numbers, positions, cell, pbc)
        n = len(z)
        u = np.zeros((0, n, 3)) if displacements is None else np.ascontiguousarray(displacements, dtype=np.float64)
        e = np.zeros((0, 3, 3)) if strains is None else np.ascontiguousarray(strains, dtype=np.float64)
        u = u.reshape(-1, n, 3)
        e = e.reshape(-1, 3, 3)
        K = max(len(u), len(e))
        if len(u) == 0:
            u = np.zeros((K, n, 3))
        if len(e) == 0:
            e = np.zeros((K, 3, 3))
        return self._calc.response(z, x, c, p, u, e, int(charge), int(spin_multiplicity))

    @property
    def architecture(self) -> str:
        return self._calc.architecture

    @property
    def cutoff(self) -> float:
        return self._calc.cutoff

    @property
    def atomic_types(self) -> list[int]:
        return self._calc.atomic_types

    @property
    def has_non_conservative_forces(self) -> bool:
        return self._calc.has_non_conservative_forces

    @property
    def has_non_conservative_stress(self) -> bool:
        return self._calc.has_non_conservative_stress

    @property
    def has_uncertainty(self) -> bool:
        return self._calc.has_uncertainty

    @property
    def n_ensemble(self) -> int:
        return self._calc.n_ensemble

    def memory_report(self) -> str:
        return self._calc.memory_report()

    @property
    def closed(self) -> bool:
        return self._calc.closed

    def close(self) -> None:
        self._calc.close()

    def __enter__(self) -> "Calculator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@atexit.register
def _shutdown() -> None:
    for obj in list(_live):
        obj.close()
        if hasattr(obj, "_calc"):
            del obj._calc
        if hasattr(obj, "_d3"):
            del obj._d3
    _core._finalize()
