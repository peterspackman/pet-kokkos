# mlip-kokkos

Pure C++/Kokkos inference and analytic gradient engine for machine-learning interatomic potentials (**PET**, **MACE**, and **MACE-POLAR**), with zero `libtorch` dependency at runtime and first-class support for CPU (OpenMP/Serial/Threads), NVIDIA CUDA, and AMD HIP (MI250X/CDNA).

## Supported Architectures

- **PET** (Point Edge Transformer — `pet-mad`, `pet-mols`, `pet-omol`, `pet-oam`, `pet-omad`): custom CUTLASS & AMD MFMA fused GEMMs, flash/MFMA attention, adaptive cutoffs, exact HVP, DFT-D3, metatomic & Python bindings. See [docs/PET_README.md](docs/PET_README.md).
- **MACE & MACE-POLAR** (`mace-off23`, `mace-omat-0`, `mace-mp`, `mace-polar-1`): exact spherical harmonics, Chebyshev/cubic spline radials, coupled-basis symmetric contractions, Gaussian-type orbital multipole electrostatics + Fukui equilibration + external fields, and zero-copy device neighbor injection. See [docs/MACE_README.md](docs/MACE_README.md).

## Unified C++ API (`mlip::`)

```cpp
#include "mlip/mlip.hpp"

// Auto-detects PET, MACE, or PolarMACE from the model JSON
mlip::Calculator calc("models/mace-polar-1-s.json", "models/mace-polar-1-s.safetensors");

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

## Building

```bash
# OpenMP CPU (mixed precision: FP32 network, FP64 geometry/accumulators)
cmake -B build-omp -DMLIP_BACKEND=openmp -DMLIP_PRECISION=mixed
cmake --build build-omp -j
ctest --test-dir build-omp --output-on-failure

# NVIDIA CUDA
cmake -B build-cuda -DMLIP_BACKEND=cuda -DMLIP_PRECISION=mixed \
      -DCMAKE_CXX_COMPILER=$(pwd)/build-cuda/_deps/kokkos-src/bin/nvcc_wrapper
# (or with nvcc_wrapper from your CPM cache)

# AMD HIP (e.g. Setonix MI250X)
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
| `MLIP_BUILD_APPS` | `ON` (top-level) | Build `mlip-eval`, `pet-eval`, `mace-eval` |
| `MLIP_BUILD_TESTS` | `ON` (top-level) | Build PET, MACE, and facade test suites |
| `MLIP_BUILD_PYTHON` | `OFF` | Build Python bindings (`nanobind`) |
| `MLIP_BUILD_METATOMIC` | `OFF` | Build metatomic plugin |

### CMake Targets

- `mlip::kokkos` — unified `mlip::Calculator` facade (links enabled backends)
- `pet::kokkos` — direct PET library (when `MLIP_ENABLE_PET=ON`)
- `mace::kokkos` / `mace_polar::mace_polar` — direct MACE / MACE-POLAR library (when `MLIP_ENABLE_MACE=ON`)

## Repository Layout

```
include/
  mlip/         # Unified facade headers (mlip::Calculator, System, DeviceGeom, Results)
  pet/          # PET headers
  mace_polar/   # MACE & MACE-POLAR headers
src/
  mlip/         # Unified facade implementation
  pet/          # PET kernels & runtime
  mace/         # MACE & MACE-POLAR kernels & runtime
apps/           # mlip-eval, pet-eval, mace-eval, pet-batch-probe
tests/
  test_mlip_facade.cpp
  pet/          # PET Catch2 test suite & goldens
  mace/         # MACE / MACE-POLAR golden, FD & edge-case tests
tools/
  pet/          # PET converters & profiling tools
  mace/         # MACE / MACE-POLAR converters & golden generators
lammps/         # LAMMPS pair styles
metatomic/      # Metatomic plugin
python/         # Python package
```
