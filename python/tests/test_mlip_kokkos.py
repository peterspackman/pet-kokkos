"""Unified mlip_kokkos Python tests: PET, MACE, MACE-POLAR, D3, and ASE MLIPCalculator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import mlip_kokkos

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
MACE_TESTS = ROOT / "tests" / "mace"


def _require_model(name: str) -> str:
    prefix = MODELS / name
    if not (Path(f"{prefix}.json").exists() and Path(f"{prefix}.safetensors").exists()):
        pytest.skip(f"model {name} not present in {MODELS}")
    return str(prefix)


def test_detect_architecture():
    if (MODELS / "pet-mad-xs.json").exists():
        assert mlip_kokkos.detect_architecture(str(MODELS / "pet-mad-xs")) == "pet"
    if (MODELS / "mace-off23-small.json").exists():
        assert mlip_kokkos.detect_architecture(str(MODELS / "mace-off23-small")) == "mace"
    if (MODELS / "mace-polar-1-s.json").exists():
        assert mlip_kokkos.detect_architecture(str(MODELS / "mace-polar-1-s")) == "mace-polar"


@pytest.mark.parametrize(
    "model_name,golden_name,expected_arch",
    [
        ("mace-off23-small", "golden_off23_small.json", "mace"),
        ("mace-polar-1-s", "golden_polar_1_s.json", "mace-polar"),
    ],
)
def test_mace_and_polar_goldens(model_name, golden_name, expected_arch):
    prefix = _require_model(model_name)
    golden_path = MACE_TESTS / golden_name
    if not golden_path.exists():
        pytest.skip(f"missing {golden_path}")

    cases = json.loads(golden_path.read_text())["cases"]
    calc = mlip_kokkos.Calculator(prefix)
    assert calc.architecture == expected_arch
    assert calc.cutoff > 0.0

    batch_items = []
    singles = []
    for c in cases:
        z = np.asarray(c["atomic_numbers"], dtype=np.int32)
        pos = np.asarray(c["positions"], dtype=np.float64)
        pbc = tuple(bool(p) for p in c["pbc"])
        cell = np.asarray(c["cell"], dtype=np.float64) if any(pbc) else None
        q = float(c.get("charge", 0.0))
        sp = float(c.get("spin", 1.0))
        ef = c.get("external_field", [0.0, 0.0, 0.0])

        r = calc.compute(z, pos, cell, pbc, forces=True, charge=q, spin_multiplicity=sp, external_field=ef)
        singles.append(r)
        batch_items.append((z, pos, cell, pbc, q, sp, ef))

        assert abs(r["energy"] - c["energy"]) <= max(2e-3, 1e-5 * abs(c["energy"]))
        assert np.max(np.abs(r["forces"] - np.asarray(c["forces"]))) <= 5e-3
        if all(pbc) and "stress" in c:
            ref_s = np.asarray(c["stress"], dtype=np.float64)
            assert np.max(np.abs(r["stress"] - ref_s)) <= 2e-4
            vol = abs(np.linalg.det(cell))
            assert np.max(np.abs(r["virial"][[0, 1, 2, 5, 4, 3]] / vol - r["stress"])) <= 1e-10
        if expected_arch == "mace-polar":
            assert "charges" in r and "dipole" in r
            assert np.max(np.abs(r["charges"] - np.asarray(c["charges"]))) <= 1e-3
            assert np.max(np.abs(r["dipole"] - np.asarray(c["dipole"]))) <= 1e-3

    # Batched evaluation matches single evaluations
    batched = calc.compute_batch(batch_items, forces=True)
    assert len(batched) == len(singles)
    for a, b in zip(singles, batched):
        assert abs(a["energy"] - b["energy"]) <= 1e-4 * max(1.0, abs(a["energy"]))
        assert np.max(np.abs(a["forces"] - b["forces"])) <= 1e-4
    calc.close()


def test_mace_with_d3():
    prefix = _require_model("mace-off23-small")
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.76, 1.59, 1.0],
            [0.24, 1.59, 1.0],
            [4.0, 3.5, 3.2],
            [4.76, 4.09, 3.2],
            [3.24, 4.09, 3.2],
        ],
        dtype=np.float64,
    )
    cell = np.diag([6.5, 6.5, 6.5])
    pbc = (True, True, True)

    plain = mlip_kokkos.Calculator(prefix)
    with_d3 = mlip_kokkos.Calculator(prefix, d3="pbe", d3_atm=True)
    d3 = mlip_kokkos.D3("pbe", atm=True)

    a = with_d3.compute(z, pos, cell, pbc)
    b = plain.compute(z, pos, cell, pbc)
    d = d3.compute(z, pos, cell, pbc)

    assert abs(a["energy"] - (b["energy"] + d["energy"])) < 1e-9
    assert np.max(np.abs(a["forces"] - (b["forces"] + d["forces"]))) < 1e-9
    assert np.max(np.abs(a["virial"] - (b["virial"] + d["virial"]))) < 1e-9
    assert np.max(np.abs(a["energies"] - (b["energies"] + d["energies"]))) < 1e-9
    plain.close()
    with_d3.close()
    d3.close()


@pytest.mark.parametrize("model_name", ["mace-off23-small", "mace-polar-1-s"])
def test_ase_mlip_calculator_fd(model_name):
    pytest.importorskip("ase")
    from ase import Atoms
    from mlip_kokkos.ase import MLIPCalculator

    prefix = _require_model(model_name)
    atoms = Atoms(
        symbols="H2OH2O",
        positions=[
            [1.0, 1.0, 1.0],
            [1.76, 1.59, 1.0],
            [0.24, 1.59, 1.0],
            [4.0, 3.5, 3.2],
            [4.76, 4.09, 3.2],
            [3.24, 4.09, 3.2],
        ],
        cell=[6.5, 6.5, 6.5],
        pbc=True,
    )
    atoms.calc = MLIPCalculator(prefix)
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    num_forces = atoms.calc.calculate_numerical_forces(atoms, d=1e-3)
    num_stress = atoms.calc.calculate_numerical_stress(atoms, d=1e-3)
    assert np.max(np.abs(forces - num_forces)) <= 5e-3
    assert np.max(np.abs(stress - num_stress)) <= 2e-4
    atoms.calc.mlip.close()
