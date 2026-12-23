# LAMMPS `MLIP-KK` Package (`mlip-kk`)

Unified LAMMPS package providing `pair_style mlip` and `pair_style mlip/kk` (plus backward-compatible aliases `pet` and `pet/kk`) for **PET**, **MACE**, and **MACE-POLAR** models without `libtorch`.

All architectures share a single `PairMLIP` / `PairMLIPKokkos` implementation driven directly by LAMMPS's own neighbour list, with full support for `compute pe/atom`, `compute stress/atom` (per-atom virial `vatom`), `eflag_only` (Monte Carlo / FEP), optional Grimme DFT-D3 (`d3`), and multi-rank MPI domain decomposition.

## Installation

```bash
./lammps/patch_lammps.sh /path/to/lammps
```

Then configure LAMMPS with `-D PKG_MLIP-KK=ON` (and `-D PKG_KOKKOS=ON` for `mlip/kk` / `pet/kk`):

```bash
# OpenMP / CPU with KOKKOS
cmake -S /path/to/lammps/cmake -B build-lmp \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_OPENMP=ON \
  -D PKG_MLIP-KK=ON -D BUILD_MPI=ON

# CUDA GPU with KOKKOS
cmake -S /path/to/lammps/cmake -B build-lmp-cuda \
  -D CMAKE_CXX_COMPILER=/path/to/lammps/lib/kokkos/bin/nvcc_wrapper \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ARCH_ADA89=ON \
  -D PKG_MLIP-KK=ON -D BUILD_MPI=ON
```

## Input Syntax

```lammps
units metal
newton on

# Architecture (PET, MACE, or MACE-POLAR) is auto-detected from MODEL.json
pair_style mlip/kk /path/to/mace-off23-small
pair_coeff * * H O

# MACE + DFT-D3 dispersion (works in both single-rank images and multi-rank MPI ghosts mode)
pair_style mlip/kk /path/to/mace-omat-0-medium d3 pbe d3_damping bj d3_atm no
pair_coeff * * H C N O

# MACE-POLAR with charge, spin multiplicity, and external electric field (V/A)
pair_style mlip/kk /path/to/mace-polar-1-s charge 0 spin 1 efield 0.0 0.0 0.01
pair_coeff * * H C O

# PET (alias `pet/kk` also works) with multi-rank 1-cutoff MPI exchange
pair_style pet/kk /path/to/pet-mad-s mode exchange gemm fp16 attn fp16
pair_coeff * * H O
```

## Keywords

| Keyword | Values | Description |
| --- | --- | --- |
| `mode` | `auto` \| `images` \| `exchange` \| `ghosts` | Domain decomposition mode (`auto`: `images` on 1 rank, 1-cutoff `exchange` on >1 ranks for PET, MACE, and MACE-POLAR; `ghosts` also supported for all three) |
| `gpu_aware` | `auto` \| `yes` \| `no` | GPU-aware MPI for `mode exchange` and distributed MACE-POLAR electrostatics |
| `charge` | float (default `0`) | Total system charge |
| `spin` | float (default `1`) | Spin multiplicity `2S + 1` |
| `efield` | `Ex Ey Ez` (V/A) | External electric field (MACE-POLAR) |
| `gemm` | `native` \| `tf32` \| `bf16` \| `fp16` \| `tf32x3` \| `fp8` \| `ozaki` | GEMM precision mode |
| `attn` | `native` \| `tf32` \| `tf32x3` \| `fp16` | Attention precision mode (PET) |
| `skin` | float (A) | Neighbor skin thickness |
| `d3` | functional name (e.g. `pbe`, `pbesol`, `r2scan`) | Enable Grimme DFT-D3 (`d3_damping`, `d3_atm`, `d3_cutoff`, `d3_cn_cutoff`, `d3_atm_cutoff`, `d3_taper`, `d3_tail`, `d3_precision`) |
