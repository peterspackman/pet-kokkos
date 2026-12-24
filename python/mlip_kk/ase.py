"""An ASE calculator over mlip_kk.Calculator (PET, MACE, and MACE-POLAR).

>>> from mlip_kk.ase import MLIPCalculator
>>> atoms.calc = MLIPCalculator("models/mace-polar-1-s")
>>> atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()

Reads optional ``atoms.info["charge"]``, ``atoms.info["spin"]`` (multiplicity 2S+1),
and ``atoms.info["external_field"]`` (V/A, for MACE-POLAR). Populates ``charges``
and ``dipole`` for MACE-POLAR models and LLPR uncertainty keys for PET models.
"""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from . import Calculator as _MLIP

# mlip_kk Python virial order is xx yy zz xy xz yz; ASE stress is xx yy zz yz xz xy.
_TO_ASE_VOIGT = [0, 1, 2, 5, 4, 3]


class MLIPCalculator(Calculator):
    implemented_properties = [
        "energy",
        "free_energy",
        "energies",
        "forces",
        "stress",
        "charges",
        "dipole",
    ]

    def __init__(self, model: str = "pet-mad-s", *, cache_neighbors: bool = True, **options):
        super().__init__()
        self.mlip = _MLIP(model, cache_neighbors=cache_neighbors, **options)
        # Backward-compat alias for callers inspecting calc.pet
        self.pet = self.mlip
        props = ["energy", "free_energy", "energies", "forces", "stress"]
        if self.mlip.architecture == "mace-polar":
            props.extend(["charges", "dipole"])
        self.implemented_properties = props
        self._last_info: tuple[float, float, tuple[float, float, float]] | None = None

    @staticmethod
    def _info_state(atoms) -> tuple[float, float, tuple[float, float, float]]:
        ef = atoms.info.get("external_field", None)
        if ef is None:
            ef_tuple = (0.0, 0.0, 0.0)
        else:
            arr = np.asarray(ef, dtype=np.float64).reshape(3)
            ef_tuple = (float(arr[0]), float(arr[1]), float(arr[2]))
        return (
            float(atoms.info.get("charge", 0.0)),
            float(atoms.info.get("spin", 1.0)),
            ef_tuple,
        )

    def reset(self):
        super().reset()
        self._last_info = None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if atoms is not None and self._last_info is not None:
            cur = self._info_state(atoms)
            prev = self._last_info
            if (
                abs(cur[0] - prev[0]) > tol
                or abs(cur[1] - prev[1]) > tol
                or any(abs(a - b) > tol for a, b in zip(cur[2], prev[2]))
            ):
                changes.append("info")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        charge, spin, efield = self._info_state(atoms)
        self._last_info = (charge, spin, efield)
        pbc = tuple(bool(p) for p in atoms.pbc)
        cell = np.asarray(atoms.cell.array, dtype=np.float64) if any(pbc) else None
        want_forces = any(p in properties for p in ("forces", "stress"))
        r = self.mlip.compute(
            atoms.numbers,
            atoms.positions,
            cell,
            pbc,
            forces=want_forces,
            charge=charge,
            spin_multiplicity=spin,
            external_field=efield,
        )
        self.results["energy"] = self.results["free_energy"] = float(r["energy"])
        self.results["energies"] = np.array(r["energies"])
        for key in (
            "energy_uncertainty",
            "energies_uncertainty",
            "energy_ensemble",
            "charges",
            "spins",
            "dipole",
            "interaction_energy",
            "electrostatic_energy",
            "electron_energy",
        ):
            if key in r:
                self.results[key] = r[key]
        if want_forces:
            self.results["forces"] = np.array(r["forces"])
            if all(pbc):
                if "stress" in r:
                    self.results["stress"] = np.array(r["stress"])
                elif "virial" in r:
                    self.results["stress"] = np.asarray(r["virial"])[_TO_ASE_VOIGT] / atoms.get_volume()


PETCalculator = MLIPCalculator
MACECalculator = MLIPCalculator
