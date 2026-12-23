#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "mlip/config.hpp"

namespace mlip {

// Read every frame in an extended-XYZ file.
// Recognizes Lattice="...", pbc="T T T", and optional charge=, spin=, external_field="Ex Ey Ez".
std::vector<System> read_extxyz(const std::string& path);
std::vector<System> read_extxyz(std::istream& in);

// Write one frame in ASE-compatible extended-XYZ format.
void write_extxyz(std::ostream& out, const System& system, const double* forces = nullptr,
                  const double* energy = nullptr);

// Chemical symbol <-> atomic number lookup (unknown -> "X" / 0).
const char* element_symbol(int atomic_number);
int element_number(const std::string& symbol);

}  // namespace mlip
