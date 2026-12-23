"""An ASE calculator over mlip_kokkos.Calculator (PET, MACE, and MACE-POLAR).

>>> from mlip_kokkos.ase import MLIPCalculator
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

# mlip_kokkos Python virial order is xx yy zz xy xz yz; ASE stress is xx yy zz yz xz xy.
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

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        pbc = tuple(bool(p) for p in atoms.pbc)
        cell = np.asarray(atoms.cell.array, dtype=np.float64) if any(pbc) else None
        want_forces = any(p in properties for p in ("forces", "stress"))
        r = self.mlip.compute(
            atoms.numbers,
            atoms.positions,
            cell,
            pbc,
            forces=want_forces,
            charge=float(atoms.info.get("charge", 0.0)),
            spin_multiplicity=float(atoms.info.get("spin", 1.0)),
            external_field=atoms.info.get("external_field", None),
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
