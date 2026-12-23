# mlip-kk

Pure C++/Kokkos inference and analytic gradient engine for machine-learning interatomic potentials (**PET**, **MACE**, and **MACE-POLAR**), with zero `libtorch` dependency at runtime and first-class support for CPU (OpenMP/Serial/Threads), NVIDIA CUDA, and AMD HIP (MI250X/CDNA).

## Supported Architectures

- **PET** (Point Edge Transformer — `pet-mad`, `pet-mols`, `pet-omol`, `pet-oam`, `pet-omad`): custom CUTLASS & AMD MFMA fused GEMMs, flash/MFMA attention, adaptive cutoffs, exact HVP, DFT-D3, metatomic & Python bindings. See [docs/PET_README.md](docs/PET_README.md).
- **MACE & MACE-POLAR** (`mace-off23`, `mace-omat-0`, `mace-mp`, `mace-polar-1`): exact spherical harmonics, Chebyshev/cubic spline radials, coupled-basis symmetric contractions, Gaussian-type orbital multipole electrostatics (direct Ewald + `KokkosFFT` $O(N \log N)$ smooth-PME), Fukui equilibration, external electric fields, and zero-copy device neighbor injection. See [docs/MACE_README.md](docs/MACE_README.md).

## Unified C++ API (`mlip::`)

```cpp
#include "mlip/mlip.hpp"

// Optional Grimme DFT-D3 dispersion works across PET, MACE, and PolarMACE
mlip::Options opts;
opts.d3 = mlip::D3Options{.functional = "pbe", .damping = "bj", .atm = false};
mlip::Calculator calc("models/mace-omat-0-medium.json", "models/mace-omat-0-medium.safetensors", opts);

// Host evaluation (energy, forces, virial, dE/dstrain, ASE stress, charges/dipole)
mlip::Results res = calc.compute(systems, /*compute_forces=*/true);

// Zero-copy device stepping loop (for relaxation / MD / LAMMPS)
mlip::DeviceGeom geom = calc.stage(systems);
mlip::DeviceResults dres = calc.compute_device(geom, /*compute_forces=*/true);
```

Sign conventions are uniform across all architectures:
- `forces = -dE/dr` (eV/Å)
- `dEdstrain = +V * stress = +dE/d(strain)` in symmetric Voigt `[xx, yy, zz, xy, xz, yz]` (eV)
- `virial = -V * stress = -dEdstrain` in symmetric Voigt `[xx, yy, zz, xy, xz, yz]` (eV)
- `stress_ase_voigt = dEdstrain / V` in ASE Voigt `[xx, yy, zz, yz, xz, xy]` (eV/Å³)

## Python & ASE (`mlip_kk`)

```python
import mlip_kk
from mlip_kk.ase import MLIPCalculator

# Auto-detects PET, MACE, and MACE-POLAR; supports optional DFT-D3
calc = mlip_kk.Calculator("models/mace-polar-1-s")
res = calc.compute(numbers, positions, cell, pbc=(True, True, True), charge=0.0, spin_multiplicity=1.0)

atoms.calc = MLIPCalculator("models/mace-omat-0-medium", d3="pbe")
```

A backward-compatible `pet_kokkos` shim (`PETCalculator`) is also included. Install with `pip install .` (or `uv pip install .`).

## LAMMPS (`MLIP-KK`)

Patch a LAMMPS tree with `lammps/patch_lammps.sh /path/to/lammps` and configure with `-D PKG_MLIP-KK=ON` (and `-D PKG_KOKKOS=ON` for GPU-resident `pair_style mlip/kk` and alias `pet/kk`). Supports `compute pe/atom`, `compute stress/atom`, DFT-D3, 1-cutoff multi-rank MPI `mode exchange` (PET edge exchange; MACE & MACE-POLAR node-feature halo exchange), `mode ghosts`, and GPU-aware distributed MACE-POLAR electrostatics & Fukui equilibration. See [lammps/README.md](lammps/README.md).

## Building

```bash
# OpenMP CPU (mixed precision: FP32 network, FP64 geometry/accumulators)
cmake -B build-omp -DMLIP_BACKEND=openmp -DMLIP_PRECISION=mixed
cmake --build build-omp -j 4
ctest --test-dir build-omp --output-on-failure

# NVIDIA CUDA (with CUTLASS fused GEMMs & KokkosFFT cuFFT smooth-PME)
cmake -B build-cuda -DMLIP_BACKEND=cuda -DMLIP_PRECISION=mixed \
      -DCMAKE_CXX_COMPILER=$(pwd)/build-cuda/_deps/kokkos-src/bin/nvcc_wrapper

# AMD HIP (e.g. Setonix MI250X, with MFMA GEMMs & KokkosFFT hipFFT smooth-PME)
cmake -B build-hip -DMLIP_BACKEND=hip -DMLIP_PRECISION=mixed \
      -DCMAKE_CXX_COMPILER=hipcc -DKokkos_ARCH_AMD_GFX90A=ON
```

### Key CMake Options

| Option | Default | Description |
|---|---|---|
| `MLIP_BACKEND` | `serial` | `serial`, `openmp`, `threads`, `cuda`, `hip` |
| `MLIP_PRECISION` | `mixed` | `mixed` (FP32 net / FP64 geom), `fp64`, `fp32` |
| `MLIP_ENABLE_PET` | `ON` | Build the PET backend (`pet::kokkos`) |
| `MLIP_ENABLE_MACE` | `ON` | Build the MACE / MACE-POLAR backend (`mace::kokkos`) |
| `MLIP_WITH_FFT` | `AUTO` | `AUTO \| ON \| OFF` (`KokkosFFT` smooth-PME for MACE-POLAR; override at runtime via `MLIP_PME=0\|1`) |
| `MLIP_BUILD_APPS` | `ON` (top-level) | Build `mlip-kk`, `pet-eval`, `mace-eval` |
| `MLIP_BUILD_TESTS` | `ON` (top-level) | Build PET, MACE, and facade test suites |
| `MLIP_BUILD_PYTHON` | `OFF` | Build Python bindings (`nanobind`) |
| `MLIP_BUILD_METATOMIC` | `OFF` | Build metatomic plugin |

### CMake Targets

- `mlip::core` — shared Kokkos types, `Workspace`, `SafeTensors`, vendor BLAS handles, `extxyz` I/O, and HIP MFMA kernels
- `mlip::kk` (alias `mlip::kokkos`) — unified `mlip::Calculator` facade (links `mlip::core` + enabled backends)
- `pet::kokkos` — direct PET library (when `MLIP_ENABLE_PET=ON`)
- `mace::kokkos` / `mace_polar::mace_polar` — direct MACE / MACE-POLAR library (when `MLIP_ENABLE_MACE=ON`)

## Repository Layout

```
include/
  mlip/         # Unified facade, engine contract & shared core headers
  pet/          # PET headers
  mace_polar/   # MACE & MACE-POLAR headers
src/
  core/         # Shared mlip_core library (SafeTensors, vendor BLAS handles, extxyz I/O)
  mlip/         # Unified mlip::Calculator facade & MACE MD edge session
  pet/          # PET kernels, DFT-D3 & runtime
  mace/         # MACE & MACE-POLAR kernels, smooth-PME & runtime
apps/           # mlip-kk, pet-eval, mace-eval, pet-batch-probe
tests/
  test_mlip_facade.cpp
  pet/          # PET Catch2 test suite & goldens
  mace/         # MACE / MACE-POLAR golden, FD & edge-case tests
tools/
  pet/          # PET converters & profiling tools
  mace/         # MACE / MACE-POLAR converters & golden generators
lammps/         # Unified LAMMPS MLIP-KK package (mlip, mlip/kk, pet, pet/kk)
metatomic/      # Metatomic plugin
python/         # Python package (mlip_kk + pet_kokkos shim)
```
