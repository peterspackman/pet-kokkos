#pragma once

#include <array>
#include <vector>

namespace mace_polar {

// A single atomic configuration (Angstrom, eV).
// cell is row-major [3][3] where row i is lattice vector i.
struct System {
  int n_atoms = 0;
  std::vector<int> atomic_numbers;             // [n_atoms]
  std::vector<double> positions;               // [n_atoms * 3], Angstrom
  std::array<double, 9> cell = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::array<bool, 3> pbc = {false, false, false};
  double total_charge = 0.0;
  double total_spin = 1.0;                     // spin multiplicity 2S + 1
  std::array<double, 3> external_field = {0.0, 0.0, 0.0};  // V/A (MACE sign convention: +E_ext . dipole)
};

}  // namespace mace_polar
