// Unified MD-engine neighbor-list and stepping-loop contract for mlip::Calculator.
//
// Consumed by LAMMPS (package MLIP-KK: pair_style mlip, mlip/kk, pet, pet/kk)
// and any other host or Kokkos-device MD engine across PET, MACE, and PolarMACE.
#pragma once

#include <array>
#include <string>

#include "mlip/exchange.hpp"
#include "mlip/kokkos.hpp"

namespace mlip {

// Physical GPU device identity (PCI bus id), invariant to CUDA/HIP_VISIBLE_DEVICES.
// Used by MPI engines to compute Options::device_share. Empty on CPU builds.
std::string device_identity();

// Host CSR neighbor list supplied by an MD engine (e.g. classic LAMMPS Pair).
// Atoms [0, n_local) are owned and contribute to energy; [n_local, n_atoms) are ghosts.
// Atom i's pairs are [offsets[i], offsets[i+1]), i -> neighbors[e].
// Pairs beyond the model cutoff (skin) are ignored cleanly.
// A `half` list stores each pair once and is mirrored internally.
struct EngineEdgeListView {
  int n_atoms = 0;
  int n_local = -1;                     // -1: all atoms are owned
  const double* positions = nullptr;    // [n_atoms, 3] Angstrom
  const int* atomic_numbers = nullptr;  // [n_atoms]
  const int* offsets = nullptr;         // [n_atoms + 1]
  const int* neighbors = nullptr;       // [offsets[n_atoms]]
  const int* shifts = nullptr;          // [offsets[n_atoms], 3], optional (periodic images)
  const double* cell = nullptr;         // [9] lattice vectors as rows, with shifts
  bool half = false;
  double total_charge = 0.0;
  double total_spin = 1.0;
  std::array<double, 3> external_field{0.0, 0.0, 0.0};
  Exchange* exchange = nullptr;         // MPI 1-cutoff exchange hook (PET)
  PolarComm* polar_comm = nullptr;      // MPI collective hook (distributed MACE-POLAR)
  int periodic = -1;                    // bitmask of periodic axes; -1 = infer from shifts
};

// Device full neighbor list supplied by a Kokkos MD engine (e.g. LAMMPS KOKKOS).
// All array pointers except `cell` reside in device memory (MemSpace).
// Centre i = ilist[ii] (ii < n_centres) has numneigh[i] neighbours:
//   j = neighbors[i * stride_i + k * stride_k] & mask.
// With `image_of`, ghost j is mapped to owned atom image_of[j] and its lattice
// shift is computed on device from `positions` and `cell`.
struct DeviceEdgeListView {
  int n_atoms = 0;
  int n_local = -1;
  int n_centres = 0;
  const int* ilist = nullptr;           // [n_centres] (device)
  const int* numneigh = nullptr;        // indexed by atom (device)
  const int* neighbors = nullptr;       // 2D strided (device)
  long stride_i = 0;
  long stride_k = 1;
  int mask = ~0;
  const int* atomic_numbers = nullptr;  // [n_atoms] (device)
  const int* image_of = nullptr;        // [n_atoms], optional (device)
  const double* positions = nullptr;    // [n_atoms, 3] row-major (device); with image_of
  const double* cell = nullptr;         // [9] lattice vectors as rows (host); with image_of
  double total_charge = 0.0;
  double total_spin = 1.0;
  std::array<double, 3> external_field{0.0, 0.0, 0.0};
  Exchange* exchange = nullptr;         // MPI 1-cutoff exchange hook (PET)
  PolarComm* polar_comm = nullptr;      // MPI collective hook (distributed MACE-POLAR)
  int periodic = -1;                    // bitmask of periodic axes; -1 = infer from image_of
};

// Device array pointers for zero-copy stepping in compute_step(DeviceArrays, cell).
// Forces, per_atom_energy, and per_atom_virial are ACCUMULATED INTO (+=).
// Leaving forces == nullptr runs an energy-only forward pass (no backward).
struct DeviceArrays {
  const double* positions = nullptr;    // [n_atoms, 3] row-major (device)
  double* forces = nullptr;             // [n_atoms, 3] row-major (device), optional
  double* per_atom_energy = nullptr;    // [n_local] (device), optional
  double* per_atom_virial = nullptr;    // [n_atoms, 6] Voigt [xx,yy,zz,xy,xz,yz] (device), optional
  double virial_scale = 1.0;            // +1: dEdstrain (+V*stress), -1: LAMMPS virial (-V*stress)
};

// Scalar totals returned on host by compute_step(DeviceArrays, cell) (1 small D2H sync).
struct Totals {
  double energy = 0.0;
  double dEdstrain[6] = {0, 0, 0, 0, 0, 0};  // +V * stress, Voigt [xx, yy, zz, xy, xz, yz]
  double virial[6] = {0, 0, 0, 0, 0, 0};     // -dEdstrain (LAMMPS virial sign)
};

}  // namespace mlip
