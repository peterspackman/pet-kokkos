# mlip-kk

C++/Kokkos inference and analytic gradients for **PET**, **MACE**, and **MACE-POLAR** machine-learning interatomic potentials, with optional GPU-resident **Grimme DFT-D3** dispersion and no runtime dependency on `libtorch`.

Runs on CPUs (Serial, OpenMP, Threads), NVIDIA GPUs (CUDA), and AMD GPUs (HIP / CDNA), with C++, CLI, Python/ASE, LAMMPS (`MLIP-KK`), and metatomic interfaces.

## Architectures

| Architecture | Models | Notes |
|---|---|---|
| **PET** | `pet-mad`, `pet-mols`, `pet-omol`, `pet-oam`, `pet-omad` | CUTLASS & AMD MFMA fused GEMMs, flash/MFMA attention, adaptive cutoffs, exact HVP, metatomic plugin |
| **MACE** | `mace-off23`, `mace-omat-0`, `mace-mp` | Splined radial MLPs, zero-atomic CSR tensor products, coupled-basis symmetric contractions, ZBL repulsion |
| **MACE-POLAR** | `mace-polar-1-s`, `mace-polar-1-m`, `mace-polar-1-l` | GTO multipole electrostatics (direct Ewald + `KokkosFFT` smooth-PME with NPT plan caching), Fukui charge/spin equilibration, external electric fields, GPU-aware MPI |
| **DFT-D3** | Any functional (`pbe`, `pbesol`, `r2scan`, ...) | Device-resident BJ / zero damping + optional 3-body ATM, composable with any architecture |

Checkpoints are exported once to `<model>.json` + `<model>.safetensors`:

```bash
# PET (from lab-cosmo/upet or local .ckpt)
uv run tools/pet/convert_pet.py --model pet-mad-xs --out models/pet-mad-xs

# MACE or MACE-POLAR (from PyTorch .model)
python tools/mace/convert_mace_polar.py --model mace-polar-1-m.model --out models/mace-polar-1-m
```

## Quick Start

### CLI

```bash
mlip-kk models/mace-polar-1-m structure.xyz
mlip-kk --d3=pbe models/pet-mad-s structure.xyz
```

### Python and ASE

```bash
uv pip install mlip-kk                                                       # CPU
uv pip install mlip-kk --extra-index-url https://peterspackman.github.io/mlip-kk/cu12  # CUDA 12 (also cu13, rocm6, rocm7)
```

```python
import mlip_kk
from mlip_kk.ase import MLIPCalculator

# Auto-detects PET, MACE, or MACE-POLAR from the checkpoint
calc = mlip_kk.Calculator("models/pet-mad-s")
res = calc.compute(numbers, positions, cell, pbc=(True, True, True))

# ASE calculator (with optional DFT-D3, charge, spin, or external electric field)
atoms.calc = MLIPCalculator("models/mace-omat-0-medium", d3="pbe")
```

A backward-compatible `pet_kokkos` shim (`PETCalculator`) is bundled alongside `mlip_kk`.

### LAMMPS (`MLIP-KK`)

One `MLIP-KK` package provides `pair_style mlip` (CPU) and `pair_style mlip/kk` (GPU-resident Kokkos) for **PET**, **MACE**, and **MACE-POLAR** models (plus backward-compatible `pet` / `pet/kk` aliases). Patch a LAMMPS source tree (`stable` or `develop`) and build with `-D PKG_MLIP-KK=ON`:

```bash
./lammps/patch_lammps.sh /path/to/lammps
cmake -S /path/to/lammps/cmake -B build-lmp -D PKG_KOKKOS=ON -D PKG_MLIP-KK=ON -D BUILD_MPI=ON
```

```lammps
units      metal
boundary   p p p
newton     on

# Architecture is auto-detected from MODEL.json; mode auto selects 1-cutoff exchange on >1 MPI ranks

# PET (e.g. PET-MAD, PET-MOLS, PET-OMOL)
pair_style mlip/kk models/pet-mad-s gemm fp16 attn fp16
pair_coeff * * H O

# Generic MACE (e.g. MACE-OFF23, MACE-OMAT, MACE-MP) with Grimme DFT-D3
pair_style mlip/kk models/mace-omat-0-medium d3 pbe d3_damping bj d3_atm no
pair_coeff * * H C N O

# MACE-POLAR with charge, spin multiplicity, and external electric field
pair_style mlip/kk models/mace-polar-1-m charge 0 spin 1 efield 0.0 0.0 0.0
pair_coeff * * H O
```

Run on GPU with Kokkos:

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lmp
```

Supports `compute pe/atom`, `compute stress/atom`, `eflag_only` (MC/FEP), Grimme DFT-D3, and GPU-aware multi-rank MPI across all three architectures.

| Keyword | Values | Description |
|---|---|---|
| `mode` | `auto` \| `images` \| `exchange` \| `ghosts` | Domain decomposition (`auto`: `images` on 1 rank, 1-cutoff `exchange` on >1 ranks for PET, MACE, and MACE-POLAR) |
| `gpu_aware` | `auto` \| `yes` \| `no` | GPU-aware MPI for `exchange` and distributed MACE-POLAR electrostatics |
| `gemm` | `native` \| `tf32` \| `bf16` \| `fp16` \| `tf32x3` \| `fp8` \| `ozaki` | GEMM precision mode (PET and MACE) |
| `attn` | `native` \| `tf32` \| `tf32x3` \| `fp16` | Attention precision mode (PET) |
| `charge`, `spin` | floats | Total charge and spin multiplicity `2S + 1` (conditioned PET and MACE-POLAR) |
| `efield` | `Ex Ey Ez` (V/Å) | External electric field (MACE-POLAR) |
| `skin` | float (Å) | Neighbor skin thickness |
| `d3` | functional name | Enable Grimme DFT-D3 (`d3_damping`, `d3_atm`, `d3_cutoff`, `d3_cn_cutoff`, `d3_atm_cutoff`, `d3_taper`, `d3_tail`, `d3_precision`) |

### C++ (`mlip::`)

```cpp
#include "mlip/mlip.hpp"

Kokkos::ScopeGuard kokkos(argc, argv);

mlip::Options opts;
opts.d3 = mlip::D3Options{.functional = "pbe", .damping = "bj", .atm = false};
mlip::Calculator calc("models/mace-polar-1-m", opts);

mlip::Results res = calc.compute(systems, /*compute_forces=*/true);

// Device-resident stepping loop (relaxation / MD)
mlip::DeviceGeom geom = calc.stage(systems);
mlip::DeviceResults dres = calc.compute_device(geom, /*compute_forces=*/true);
```

Sign and unit conventions (uniform across all architectures):
- Energies in eV, lengths in Å, forces `F = -dE/dr` in eV/Å.
- `dEdstrain = +V * stress = +dE/d(strain)` and `virial = -dEdstrain` in symmetric Voigt `[xx, yy, zz, xy, xz, yz]` (eV).
- `stress_ase_voigt = dEdstrain / V` in ASE Voigt `[xx, yy, zz, yz, xz, xy]` (eV/Å³).

## Performance

Single evaluation (energy, forces, virial, and neighbor list) in fp32 on 648-atom liquid water:

| model | RTX 4080 SUPER | MI250X (1 GCD) |
|---|---:|---:|
| pet-mad-xs | 7.5 ms | 7.2 ms |
| pet-mad-s | 27.7 ms | 27.1 ms |
| pet-mad-m | — | 121 ms |
| pet-omat-l | 206 ms | — |

LAMMPS `mlip/kk` liquid water on MI250X (ROCm 7.0.1, `MLIP_PME=1`, `mode exchange`, fp32, ms/step):

| model | atoms | 1 GCD | 2 GCDs | 4 GCDs |
|---|---:|---:|---:|---:|
| mace-off23-small | 5,184 | 7.4 | 4.8 | 3.4 |
| mace-off23-small | 17,496 | 21.9 | 12.4 | 7.2 |
| mace-polar-1-s | 5,184 | 45.8 | 26.6 | 19.0 |
| mace-polar-1-s | 17,496 | 146.3 | 78.1 | 48.0 |
| mace-polar-1-m | 5,184 | 83.3 | 49.2 | 32.2 |
| mace-polar-1-m | 17,496 | 269.2 | 148.0 | 86.5 |

CPU OpenMP on 192-atom water (Ryzen 7 7800X3D, 8 threads, ms/eval):

| model | mlip-kk | PyTorch |
|---|---:|---:|
| mace-off23-small | 4.4 | 157 |
| mace-off23-medium | 10.8 | 686 |
| mace-omat-0-medium | 15.6 | 902 |
| mace-polar-1-s | 40.2 | 748 |
| mace-polar-1-m | 88.1 | 1934 |
| pet-mad-xs | 53.5 | 105 |
| pet-mad-s | 272 | 417 |

See [tools/pet/roofline.md](tools/pet/roofline.md) for the PET roofline breakdown.

## Building

Requires CMake >= 3.18 and a C++20 compiler (C++17 against Kokkos 4). Kokkos, `nlohmann/json`, `KokkosFFT` (for GPU smooth-PME), and Catch2 are fetched via CPM if not already provided by a parent project.

```bash
# CPU (OpenMP, mixed precision: FP32 network / FP64 geometry & accumulators)
cmake --preset openmp
cmake --build build-openmp -j 4
ctest --preset openmp

# NVIDIA CUDA (CUTLASS fused GEMMs & KokkosFFT cuFFT smooth-PME)
cmake -B build-cuda -DMLIP_BACKEND=cuda -DMLIP_PRECISION=mixed \
      -DKokkos_ARCH_ADA89=ON \
      -DCMAKE_CXX_COMPILER=<path-to>/nvcc_wrapper
cmake --build build-cuda -j 4

# AMD HIP (MI250X, MFMA GEMMs & KokkosFFT hipFFT smooth-PME)
cmake -B build-hip -DMLIP_BACKEND=hip -DMLIP_PRECISION=mixed \
      -DCMAKE_CXX_COMPILER=hipcc -DKokkos_ARCH_AMD_GFX90A=ON
cmake --build build-hip -j 8
```

### CMake Options

| Option | Default | Description |
|---|---|---|
| `MLIP_BACKEND` | `serial` | `serial`, `openmp`, `threads`, `cuda`, `hip` (inherited when a parent provides `Kokkos::kokkos`) |
| `MLIP_PRECISION` | `mixed` | `mixed` (FP32 net / FP64 geom), `fp64`, `fp32` |
| `MLIP_ENABLE_PET` | `ON` | Build the PET backend (`pet::kokkos`) |
| `MLIP_ENABLE_MACE` | `ON` | Build the MACE / MACE-POLAR backend (`mace::kokkos`) |
| `MLIP_WITH_FFT` | `AUTO` | `AUTO \| ON \| OFF` (`KokkosFFT` smooth-PME; override at runtime via `MLIP_PME=0\|1`) |
| `MLIP_ARCH_NATIVE` | `ON` | Compile host code with `-march=native` |
| `MLIP_USE_BLAS` | `ON` | Use CBLAS (OpenBLAS, MKL, BLIS, Accelerate) on host builds |
| `MLIP_BUILD_APPS` | `ON` (top-level) | Build `mlip-kk`, `pet-eval`, `pet-batch-probe` |
| `MLIP_BUILD_TESTS` | `ON` (top-level) | Build PET, MACE, and facade test suites |
| `MLIP_BUILD_PYTHON` | `OFF` | Build `mlip_kk` Python bindings (`nanobind`) |
| `MLIP_BUILD_METATOMIC` | `OFF` | Build metatomic plugin |

### CMake Targets

- `mlip::kk` (alias `mlip::kokkos`) — unified `mlip::Calculator` facade
- `mlip::core` — shared Kokkos types, `Workspace`, `SafeTensors`, vendor BLAS handles, `extxyz` I/O, and HIP MFMA kernels
- `pet::kokkos` — PET backend (`MLIP_ENABLE_PET=ON`)
- `mace::kokkos` (alias `mace_polar::mace_polar`) — MACE / MACE-POLAR backend (`MLIP_ENABLE_MACE=ON`)

## Layout

```text
include/
  mlip/         # Unified mlip:: facade, engine/MPI hooks, shared core headers
  pet/          # PET headers
  mace_polar/   # MACE & MACE-POLAR headers
src/
  core/         # Shared mlip_core library
  mlip/         # Unified Calculator facade & MACE MD edge session
  pet/          # PET kernels, DFT-D3, and runtime
  mace/         # MACE & MACE-POLAR kernels, smooth-PME, and runtime
apps/           # mlip-kk, pet-eval, pet-batch-probe
lammps/         # LAMMPS MLIP-KK package (mlip, mlip/kk, pet, pet/kk)
python/         # Python package (mlip_kk + pet_kokkos shim) & wheel configs
metatomic/      # Metatomic plugin
tests/          # Facade, PET, and MACE / MACE-POLAR golden & finite-difference suites
tools/          # Model converters, golden generators, and roofline notes
```
