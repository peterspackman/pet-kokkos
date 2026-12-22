#!/usr/bin/env python3
"""Generate FP64 PyTorch golden reference fixtures for mace-polar-kokkos.

Covers:
  1. Neutral open molecule (water)
  2. Charged open-shell ion (H3O+ / O2- radical, charge=+1, spin=2)
  3. Open molecule in external electric field (ethanol + E_ext)
  4. Multi-species periodic crystal (ice Ih / distorted NaCl / urea-like periodic cell, 3D PBC)
     with exact energy, forces, stress, virials, charges, spins, dipoles,
     electrostatic_energy, interaction_energy, and electron_energy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.serialization.add_safe_globals([slice])
from ase import Atoms  # noqa: E402
from mace.calculators import MACECalculator  # noqa: E402


def build_test_structures() -> list[dict[str, Any]]:
    cases = []

    # 1. Neutral water molecule (open)
    cases.append(
        {
            "name": "water_neutral",
            "atomic_numbers": [8, 1, 1],
            "positions": [
                [0.0, 0.0, 0.0],
                [0.757, 0.586, 0.12],
                [-0.757, 0.586, -0.05],
            ],
            "cell": [[0.0, 0.0, 0.0]] * 3,
            "pbc": [False, False, False],
            "charge": 0,
            "spin": 1,
            "external_field": [0.0, 0.0, 0.0],
        }
    )

    # 2. Charged radical cation (H2O+, charge=+1, spin=2)
    cases.append(
        {
            "name": "water_cation_doublet",
            "atomic_numbers": [8, 1, 1],
            "positions": [
                [0.05, -0.02, 0.01],
                [0.82, 0.61, 0.08],
                [-0.79, 0.59, -0.07],
            ],
            "cell": [[0.0, 0.0, 0.0]] * 3,
            "pbc": [False, False, False],
            "charge": 1,
            "spin": 2,
            "external_field": [0.0, 0.0, 0.0],
        }
    )

    # 3. Ethanol in an external electric field (non-zero charge=-1, spin=1, E_ext != 0)
    cases.append(
        {
            "name": "ethanol_efield",
            "atomic_numbers": [6, 6, 8, 1, 1, 1, 1, 1, 1],
            "positions": [
                [-0.748, 0.015, 0.024],
                [0.761, -0.031, -0.042],
                [1.362, 1.241, 0.052],
                [-1.121, 0.532, 0.912],
                [-1.132, 0.541, -0.854],
                [-1.148, -0.998, 0.014],
                [1.135, -0.571, -0.918],
                [1.142, -0.558, 0.842],
                [2.318, 1.158, -0.015],
            ],
            "cell": [[0.0, 0.0, 0.0]] * 3,
            "pbc": [False, False, False],
            "charge": 0,
            "spin": 1,
            "external_field": [0.04, -0.03, 0.025],
        }
    )

    # 4. Distorted triclinic periodic crystal (NaCl + water-like mixed elements, 8 atoms, 3D PBC)
    cases.append(
        {
            "name": "nacl_triclinic_pbc",
            "atomic_numbers": [11, 17, 11, 17, 11, 17, 11, 17],
            "positions": [
                [0.05, 0.02, -0.03],
                [2.81, 0.04, 0.01],
                [2.85, 2.79, 0.05],
                [0.02, 2.83, -0.02],
                [0.01, 2.82, 2.84],
                [2.80, 2.81, 2.80],
                [2.78, -0.03, 2.83],
                [-0.04, 0.03, 2.81],
            ],
            "cell": [
                [5.64, 0.12, -0.08],
                [0.09, 5.58, 0.14],
                [-0.05, 0.07, 5.69],
            ],
            "pbc": [True, True, True],
            "charge": 0,
            "spin": 1,
            "external_field": [0.0, 0.0, 0.0],
        }
    )

    # 5. Periodic water box (2 molecules, 6 atoms, 3D PBC)
    cases.append(
        {
            "name": "water_dimer_pbc",
            "atomic_numbers": [8, 1, 1, 8, 1, 1],
            "positions": [
                [1.00, 1.10, 1.05],
                [1.76, 1.68, 1.12],
                [0.26, 1.71, 0.98],
                [3.90, 3.80, 3.70],
                [4.65, 3.22, 3.81],
                [3.21, 3.18, 3.62],
            ],
            "cell": [
                [6.50, 0.0, 0.0],
                [0.20, 6.40, 0.0],
                [0.0, -0.15, 6.60],
            ],
            "pbc": [True, True, True],
            "charge": 0,
            "spin": 1,
            "external_field": [0.0, 0.0, 0.0],
        }
    )

    return cases


def evaluate_golden(model_path: Path, out_json: Path, device: str = "cuda") -> None:
    raw_model = torch.load(model_path, map_location="cpu", weights_only=False)
    has_polar = hasattr(raw_model, "coulomb_energy") and hasattr(raw_model, "lr_source_maps")
    supported_z = set(int(z) for z in raw_model.atomic_numbers.tolist())
    del raw_model

    calc = MACECalculator(
        model_paths=str(model_path),
        device=device,
        default_dtype="float64",
        model_type="PolarMACE" if has_polar else "MACE",
    )
    cases = build_test_structures()
    out_cases = []
    for c in cases:
        if not set(c["atomic_numbers"]).issubset(supported_z):
            print(f"  [skip] {c['name']:22s} (unsupported elements)")
            continue
        if not has_polar and (
            c["charge"] != 0 or c["spin"] != 1 or any(abs(v) > 0 for v in c["external_field"])
        ):
            # Non-polar MACE ignores charge/spin/external_field; evaluate neutral zero-field copy
            c = dict(c)
            c["charge"] = 0
            c["spin"] = 1
            c["external_field"] = [0.0, 0.0, 0.0]
        atoms = Atoms(
            numbers=c["atomic_numbers"],
            positions=c["positions"],
            cell=c["cell"],
            pbc=c["pbc"],
        )
        if has_polar:
            atoms.info["charge"] = c["charge"]
            atoms.info["spin"] = c["spin"]
            if any(abs(v) > 0 for v in c["external_field"]):
                atoms.info["external_field"] = np.array(c["external_field"], dtype=np.float64)
        atoms.calc = calc
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces().tolist()
        is_pbc = any(c["pbc"])
        if is_pbc:
            stress_voigt_ase = atoms.get_stress().tolist()
            vol = abs(float(np.linalg.det(np.array(c["cell"], dtype=np.float64))))
            s = stress_voigt_ase
            dEdstrain = [
                s[0] * vol, s[1] * vol, s[2] * vol,
                s[5] * vol, s[4] * vol, s[3] * vol,  # [xx, yy, zz, xy, xz, yz]
            ]
        else:
            stress_voigt_ase = [0.0] * 6
            dEdstrain = [0.0] * 6

        res = calc.results
        entry = dict(c)
        entry.update(
            {
                "energy": energy,
                "forces": forces,
                "stress_ase_voigt": stress_voigt_ase,
                "dEdstrain_voigt": dEdstrain,  # [xx, yy, zz, xy, xz, yz] = V * stress
            }
        )
        if has_polar:
            entry.update(
                {
                    "interaction_energy": float(res["interaction_energy"]),
                    "electrostatic_energy": float(res["electrostatic_energy"]),
                    "electron_energy": float(res["electron_energy"]),
                    "charges": np.asarray(res["charges"], dtype=np.float64).tolist(),
                    "spins": np.asarray(res["spins"], dtype=np.float64).tolist(),
                    "dipole": np.asarray(res["dipole"], dtype=np.float64).tolist(),
                    "density_coefficients": np.asarray(
                        res["density_coefficients"], dtype=np.float64
                    ).tolist(),
                    "fukui_functions": np.asarray(res["fukui_functions"], dtype=np.float64).tolist(),
                }
            )
            print(
                f"  {c['name']:22s}  E={energy:14.8f} eV  E_el={entry['electrostatic_energy']:10.6f}  "
                f"E_loc={entry['electron_energy']:10.6f}  max|F|={np.max(np.abs(forces)):8.5f}"
            )
        else:
            print(
                f"  {c['name']:22s}  E={energy:14.8f} eV  max|F|={np.max(np.abs(forces)):8.5f}"
            )
        out_cases.append(entry)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model": model_path.name, "has_polar": has_polar, "cases": out_cases}, f, indent=2)
    print(f"Wrote {len(out_cases)} golden cases to {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate_golden(args.model, args.out, device=args.device)


if __name__ == "__main__":
    main()
