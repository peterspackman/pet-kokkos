# mace-polar-kokkos

Standalone C++/Kokkos inference and analytic-gradient library for **MACE-POLAR-1** (`arXiv:2602.19411`, `PolarMACE` + `graph_longrange`) with no `libtorch` dependency at runtime.

Supports **Serial**, **OpenMP**, **CUDA** (NVIDIA), and **HIP** (AMD MI250X `gfx90a`) backends in `fp64`, `mixed` (FP32 network + FP64 geometry/electrostatics/accumulation), and `fp32` precision modes.

## Architecture
- **Checkpoint conversion (`tools/convert_mace_polar.py`)**: converts PyTorch `.model` checkpoints (`MACE-POLAR-1-S`, `MACE-POLAR-1-M`, `MACE-POLAR-1-L`) to `<out>.json` + `<out>.safetensors`, self-verifying every equivariant linear layer against PyTorch during export.
- **MACE nonlinear-residual backbone**: `ir_mul` per-group `IrrepTensor` layout for contiguous BLAS/cuBLAS/rocBLAS GEMMs, exact load-time factoring of species embeddings into edge radial MLPs (`~120x` FLOP reduction on layer 0), zero-atomic CSR `conv_tp` forward/backward with fused `l1=0` scalar path, and register-resident pre-contracted `SymmetricContraction` (`correlation = 3`).
- **Polarizable long-range block**: learnable Fukui charge/spin equilibration, non-SCF field recursion (`AgnosticEmbeddedOneBodyVariableUpdate`), local electron energy (`OneBodyMLPFieldReadout`), external electric field coupling with barycenter gauge invariance, exact realspace finite-difference GTO electrostatics (open molecules), and exact k-space GTO electrostatics with cached trig/Gaussian tables (periodic crystals) — including mixed open + periodic batches in one evaluation.
- **Full analytic reverse-mode AD**: exact conservative forces (`F = -dE/dr`), symmetric strain gradient (`dE/d(strain)`), virial, and stress for both open and triclinic periodic structures.

## Build & Test

### OpenMP (FP64 exact validation)
```bash
cmake -B build-omp-fp64 -G Ninja \
  -DMACE_POLAR_BACKEND=openmp \
  -DMACE_POLAR_PRECISION=fp64 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-omp-fp64 -j
ctest --test-dir build-omp-fp64 --output-on-failure
```

### CUDA (NVIDIA Ada `sm_89`, mixed precision)
```bash
NVCC_WRAPPER=$(find ~/.cache/CPM/kokkos -name nvcc_wrapper | head -n 1)
cmake -B build-cuda-mixed -G Ninja \
  -DCMAKE_CXX_COMPILER="$NVCC_WRAPPER" \
  -DMACE_POLAR_BACKEND=cuda \
  -DKokkos_ARCH_ADA89=ON \
  -DMACE_POLAR_PRECISION=mixed \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda-mixed -j
ctest --test-dir build-cuda-mixed --output-on-failure
```

### HIP (AMD MI250X `gfx90a`, e.g. Pawsey Setonix)
```bash
cmake -B build-hip-mixed -G Ninja \
  -DCMAKE_CXX_COMPILER=hipcc \
  -DMACE_POLAR_BACKEND=hip \
  -DKokkos_ARCH_AMD_GFX90A=ON \
  -DMACE_POLAR_PRECISION=mixed \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip-mixed -j
```

## Runtime Environment Variables
- `MACE_POLAR_TF32=1`: enable TF32 Tensor Cores on CUDA (`cuBLAS`) for faster GEMMs.
- `MACE_POLAR_PROFILE=1`: print per-stage timing breakdown (`neigh`, `kgeom`, `bb_fwd`, `pol_fwd`, `pol_bwd`, `bb_bwd`).
