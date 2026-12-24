#pragma once

#include <array>
#include <string>
#include <vector>

namespace mlip {

enum class Architecture {
  Auto,
  PET,
  MACE,
  PolarMACE,
};

inline const char* architecture_name(Architecture a) {
  switch (a) {
    case Architecture::Auto: return "auto";
    case Architecture::PET: return "pet";
    case Architecture::MACE: return "mace";
    case Architecture::PolarMACE: return "mace-polar";
  }
  return "unknown";
}

// Inspect a model checkpoint JSON file and determine its MLIP architecture.
Architecture detect_architecture(const std::string& json_path);

// Optional Grimme DFT-D3 dispersion settings (supported across PET, MACE, and PolarMACE).
struct D3Options {
  std::string functional;      // e.g. "pbe", "pbesol", "r2scan", "b3lyp"
  std::string damping = "bj";  // "bj" (rational) or "zero"
  bool atm = false;            // include Axilrod-Teller-Muto 3-body term (s9 = 1)
  bool tail = true;            // periodic continuum tail correction
  double pair_cutoff = 12.0;   // Angstrom
  double cn_cutoff = 8.0;      // Angstrom
  double atm_cutoff = 8.0;     // Angstrom
  double taper = 2.0;          // Angstrom
  std::string precision;       // "" (default), "float", "mixed", or "double"
};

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
  std::array<double, 3> external_field = {0.0, 0.0, 0.0};  // V/A (MACE-POLAR)
};

}  // namespace mlip
