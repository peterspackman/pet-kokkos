# LAMMPS Integration (`ML-MLIP`: `pair_style mlip` / `mlip/kk` & `pet` / `pet/kk`)

Unified LAMMPS package `ML-MLIP` for **PET**, **MACE**, and **MACE-POLAR** potentials (+ optional GPU Grimme **DFT-D3** dispersion) through `mlip-kokkos`.

## Install into a LAMMPS tree

```sh
lammps/patch_lammps.sh /path/to/lammps          # copy the sources in
lammps/patch_lammps.sh /path/to/lammps --link   # or symlink them for development
```

This installs `src/ML-MLIP` (`pair_mlip.*`, `pair_pet.*`, `mlip_mace_bridge.h`), `src/KOKKOS/pair_mlip_kokkos.*`, `src/KOKKOS/pair_pet_kokkos.*`, and `cmake/Modules/Packages/ML-MLIP.cmake`, and registers `ML-MLIP` right after `KOKKOS` in `cmake/CMakeLists.txt`.

## Configure

With LAMMPS's `PKG_KOKKOS` (shares LAMMPS's Kokkos and runs device-resident `mlip/kk` / `pet/kk`):

```sh
cmake -S cmake -B build -C cmake/presets/kokkos-cuda.cmake \
      -D Kokkos_ARCH_ADA89=ON -D PKG_ML-MLIP=ON -D BUILD_MPI=ON
```

OpenMP Kokkos CPU build:

```sh
cmake -S cmake -B build -D PKG_KOKKOS=ON -D Kokkos_ENABLE_OPENMP=ON \
      -D PKG_ML-MLIP=ON -D CMAKE_BUILD_TYPE=Release
```

## Run

`pair_style mlip` (and `mlip/kk`) auto-detects PET, MACE, and MACE-POLAR checkpoints from `<MODEL>.json`:

```lammps
units       metal

# PET (full MPI exchange/images/ghosts + optional D3)
pair_style  mlip pet-mad-s d3 pbesol
pair_coeff  * * O H

# MACE (+ optional GPU D3)
pair_style  mlip models/mace-omat-0-medium d3 pbe
pair_coeff  * * O H

# MACE-POLAR (with optional charge, spin multiplicity, and external electric field in V/A)
pair_style  mlip models/mace-polar-1-s charge 0 spin 1 efield 0.0 0.0 0.01
pair_coeff  * * O H
```

Launch on GPU with KOKKOS:

```sh
lmp -k on g 1 -sf kk -in in.lmp
```

### Supported Keywords

- **PET models** (`pair_style mlip` or `pair_style pet`): delegates directly to `PairPET` / `PairPETKokkos` with full multi-rank MPI support (`mode images|exchange|ghosts`, `gpu_aware auto|yes|no`, `d3 FUNCTIONAL ...`).
- **MACE & MACE-POLAR models**: `charge Q`, `spin S`, `efield Ex Ey Ez` (V/A), `gemm native|tf32|bf16|fp16`, `skin R` (Å), and all D3 options (`d3 FUNCTIONAL`, `d3_damping bj|zero`, `d3_atm yes|no`, `d3_cutoff`, `d3_cn_cutoff`, `d3_atm_cutoff`, `d3_taper`, `d3_tail yes|no`, `d3_precision float|mixed|double`). Currently single-rank (`comm->nprocs == 1`) with zero-host-copy GPU stepping on `mlip/kk`.

## Licence

Files in `lammps/` are distributed under GPL-2.0 to match LAMMPS; the underlying `mlip-kokkos` library is BSD-3-Clause.
