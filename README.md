# mlip-kk

A C++/Kokkos inference and analytic-gradient engine for machine-learning interatomic potentials — **PET**, **MACE**, and **MACE-POLAR** — with optional GPU-resident **Grimme DFT-D3** dispersion and zero runtime dependency on `libtorch`.

Runs on CPUs (Serial, OpenMP, Threads), NVIDIA GPUs (CUDA), and AMD GPUs (HIP / CDNA), with unified C++, CLI, Python/ASE, and LAMMPS (`MLIP-KK`) interfaces.

---

## Supported Architectures

| Architecture | Models | Key Features |
|---|---|---|
| **PET** | `pet-mad`, `pet-mols`, `pet-omol`, `pet-oam`, `pet-omad` | CUTLASS & AMD MFMA fused GEMMs, flash/MFMA attention, adaptive cutoffs, exact HVP, metatomic plugin ([details](docs/PET_README.md)) |
| **MACE** | `mace-off23`, `mace-omat-0`, `mace-mp` | Splined radial MLPs, zero-atomic CSR tensor products, coupled-basis symmetric contractions, ZBL pair repulsion ([details](docs/MACE_README.md)) |
| **MACE-POLAR** | `mace-polar-1-s`, `mace-polar-1-m`, `mace-polar-1-l` | GTO multipole electrostatics (direct Ewald + `KokkosFFT` smooth-PME with NPT plan caching), Fukui charge/spin equilibration, external electric fields, GPU-aware MPI distribution |
| **DFT-D3** | Any functional (`pbe`, `pbesol`, `r2scan`, …) | Device-resident BJ / zero damping + optional 3-body ATM, composable with any architecture |

Checkpoints are exported once to `<model>.json` + `<model>.safetensors`:

```bash
# PET (from lab-cosmo/upet or local .ckpt)
uv run tools/pet/convert_pet.py --model pet-mad-xs --out models/pet-mad-xs

# MACE or MACE-POLAR (from PyTorch .model)
python tools/mace/convert_mace_polar.py --model mace-polar-1-m.model --out models/mace-polar-1-m
```

---

## Quick Start

### CLI (`mlip-kk`)

```bash
mlip-kk models/mace-polar-1-m structure.xyz --forces --stress
mlip-kk models/pet-mad-s structure.xyz --forces --d3 pbe
```

### Python & ASE (`mlip_kk`)

```bash
pip install .   # or: uv pip install .
```

```python
import mlip_kk
from mlip_kk.ase import MLIPCalculator

# Direct API (auto-detects PET, MACE, or MACE-POLAR)
calc = mlip_kk.Calculator("models/mace-polar-1-m")
res = calc.compute(numbers, positions, cell, pbc=(True, True, True), charge=0.0, spin_multiplicity=1.0)

# ASE Calculator (with optional DFT-D3)
atoms.calc = MLIPCalculator("models/mace-omat-0-medium", d3="pbe")
```

A backward-compatible `pet_kokkos` shim (`PETCalculator`) is included alongside `mlip_kk`.

### LAMMPS (`MLIP-KK`)

Patch a LAMMPS source tree (`stable` or `develop`) and build with `-D PKG_MLIP-KK=ON` (plus `-D PKG_KOKKOS=ON` for GPU-resident `mlip/kk`):

```bash
./lammps/patch_lammps.sh /path/to/lammps
```

```lammps
units      metal
boundary   p p p
newton     on

# Architecture is auto-detected; mode auto selects 1-cutoff exchange on >1 MPI ranks
pair_style mlip/kk models/mace-polar-1-m charge 0 spin 1 efield 0.0 0.0 0.0
pair_coeff * * H O
```

Supports `compute pe/atom`, `compute stress/atom`, DFT-D3 (`d3 pbe ...`), `eflag_only` (MC/FEP), backward-compatible `pair_style pet` / `pet/kk` aliases, and GPU-aware multi-rank MPI across PET, MACE, and MACE-POLAR. See [lammps/README.md](lammps/README.md).

### C++ (`mlip::`)

```cpp
#include "mlip/mlip.hpp"

Kokkos::ScopeGuard kokkos(argc, argv);

mlip::Options opts;
opts.d3 = mlip::D3Options{.functional = "pbe", .damping = "bj", .atm = false};
mlip::Calculator calc("models/mace-polar-1-m", opts);

// Host batched evaluation
mlip::Results res = calc.compute(systems, /*compute_forces=*/true);

// Zero-copy device stepping loop (relaxation / MD)
mlip::DeviceGeom geom = calc.stage(systems);
mlip::DeviceResults dres = calc.compute_device(geom, /*compute_forces=*/true);
```

**Sign & unit conventions** (uniform across all architectures):
- Energies in eV, lengths in Å, forces `F = -dE/dr` in eV/Å.
- `dEdstrain = +V * stress = +dE/d(strain)` and `virial = -dEdstrain` in symmetric Voigt `[xx, yy, zz, xy, xz, yz]` (eV).
- `stress_ase_voigt = dEdstrain / V` in ASE Voigt `[xx, yy, zz, yz, xz, xy]` (eV/Å³).

---

## Performance

LAMMPS `mlip/kk` liquid-water MD on **AMD MI250X** (Pawsey Setonix, ROCm 7.0.1, `MLIP_PME=1`, GPU-aware MPI, 1-cutoff `mode exchange`):

| Atoms | Model | 1 GCD (ms/step) | 2 GCD (ms/step) | 4 GCD (ms/step) | 4-GCD `ns/day` (0.5 / 1.0 fs) |
|---:|---|---:|---:|---:|---:|
| 648 | `mace-polar-1-s` (FP32, NPT) | 9.82 | — | — | 4.40 / 8.80 *(1 GCD)* |
| 648 | `mace-polar-1-m` (FP32, NPT) | 15.88 | — | — | 2.72 / 5.44 *(1 GCD)* |
| 5,184 | `mace-polar-1-s` (FP32, NVT) | 45.80 | 26.63 (`1.72×`) | 19.03 (`2.41×`) | 2.27 / 4.54 |
| 5,184 | `mace-polar-1-m` (FP32, NPT) | 83.27 | 49.22 (`1.69×`) | 32.18 (`2.59×`) | 1.34 / 2.69 |
| 5,184 | `mace-off23-small` (FP32, NVT) | 7.37 | 4.76 (`1.55×`) | 3.41 (`2.16×`) | 12.67 / 25.34 |
| 17,496 | `mace-polar-1-s` (FP32, NVT) | 146.28 | 78.06 (`1.87×`) | 48.02 (`3.05×`) | 0.90 / 1.80 |
| 17,496 | `mace-polar-1-m` (FP32, NVT) | 269.15 | 147.99 (`1.82×`) | 86.51 (`3.11×`) | 0.50 / 1.00 |
| 17,496 | `mace-polar-1-m` (BF16, NVT) | 237.93 | 131.61 (`1.81×`) | 79.35 (`3.00×`) | 0.54 / 1.09 |
| 17,496 | `mace-off23-small` (FP32, NVT) | 21.92 | 12.44 (`1.76×`) | 7.19 (`3.05×`) | 6.01 / 12.02 |

For PET benchmarks (RTX 4080 SUPER & MI250X), see [docs/PET_README.md](docs/PET_README.md).

---

## Building

Requires CMake ≥ 3.18 and a C++20 compiler (C++17 against Kokkos 4). Kokkos, `nlohmann/json`, `KokkosFFT` (for GPU smooth-PME), and Catch2 are fetched automatically via CPM if not already provided by a parent project.

```bash
# CPU (OpenMP, mixed precision: FP32 network / FP64 geometry & accumulators)
cmake --preset openmp
cmake --build build-openmp -j 4
ctest --preset openmp

# NVIDIA CUDA (with CUTLASS fused GEMMs & KokkosFFT cuFFT smooth-PME)
cmake -B build-cuda -DMLIP_BACKEND=cuda -DMLIP_PRECISION=mixed \
      -DKokkos_ARCH_ADA89=ON \
      -DCMAKE_CXX_COMPILER=<path-to>/nvcc_wrapper
cmake --build build-cuda -j 4

# AMD HIP (MI250X, with MFMA GEMMs & KokkosFFT hipFFT smooth-PME)
cmake -B build-hip -DMLIP_BACKEND=hip -DMLIP_PRECISION=mixed \
      -DCMAKE_CXX_COMPILER=hipcc -DKokkos_ARCH_AMD_GFX90A=ON
cmake --build build-hip -j 8
```

### Key CMake Options

| Option | Default | Description |
|---|---|---|
| `MLIP_BACKEND` | `serial` | `serial`, `openmp`, `threads`, `cuda`, `hip` (auto-inherited when a parent provides `Kokkos::kokkos`) |
| `MLIP_PRECISION` | `mixed` | `mixed` (FP32 net / FP64 geom), `fp64`, `fp32` |
| `MLIP_ENABLE_PET` | `ON` | Build the PET backend (`pet::kokkos`) |
| `MLIP_ENABLE_MACE` | `ON` | Build the MACE / MACE-POLAR backend (`mace::kokkos`) |
| `MLIP_WITH_FFT` | `AUTO` | `AUTO \| ON \| OFF` (`KokkosFFT` smooth-PME; override at runtime via `MLIP_PME=0\|1`) |
| `MLIP_ARCH_NATIVE` | `ON` | Compile host code with `-march=native` |
| `MLIP_BUILD_APPS` | `ON` (top-level) | Build `mlip-kk`, `pet-eval`, `mace-eval` |
| `MLIP_BUILD_TESTS` | `ON` (top-level) | Build PET, MACE, and facade test suites |
| `MLIP_BUILD_PYTHON` | `OFF` | Build `mlip_kk` Python bindings (`nanobind`) |
| `MLIP_BUILD_METATOMIC` | `OFF` | Build metatomic plugin |

### CMake Targets

- `mlip::kk` (alias `mlip::kokkos`) — unified `mlip::Calculator` facade (links `mlip::core` + enabled backends)
- `mlip::core` — shared Kokkos types, `Workspace`, `SafeTensors`, vendor BLAS handles, `extxyz` I/O, and HIP MFMA kernels
- `pet::kokkos` — direct PET library (`MLIP_ENABLE_PET=ON`)
- `mace::kokkos` (alias `mace_polar::mace_polar`) — direct MACE / MACE-POLAR library (`MLIP_ENABLE_MACE=ON`)

---

## Repository Layout

```text
include/
  mlip/         # Unified mlip:: facade, engine/MPI hooks, and shared core headers
  pet/          # PET headers
  mace_polar/   # MACE & MACE-POLAR headers
src/
  core/         # Shared mlip_core library
  mlip/         # Unified Calculator facade & MACE MD edge session
  pet/          # PET kernels, DFT-D3, and runtime
  mace/         # MACE & MACE-POLAR kernels, smooth-PME, and runtime
apps/           # mlip-kk, pet-eval, mace-eval, pet-batch-probe
lammps/         # Unified LAMMPS MLIP-KK package (mlip, mlip/kk, pet, pet/kk)
python/         # Python package (mlip_kk + pet_kokkos shim) & wheel configs
metatomic/      # Metatomic plugin
tests/          # Facade, PET, and MACE / MACE-POLAR golden & finite-difference suites
tools/          # Model converters, golden generators, and profiling scripts
docs/           # Architecture-specific documentation (PET_README.md, MACE_README.md)
```
