// Thin wrapper delegating PET extended-XYZ I/O to mlip_core.
#include "pet/io.hpp"

#include "mlip/io.hpp"

#include <cmath>

namespace pet {

const char* element_symbol(int atomic_number) { return mlip::element_symbol(atomic_number); }
int element_number(const std::string& symbol) { return mlip::element_number(symbol); }

namespace {

System from_mlip(const mlip::System& m) {
  System s;
  s.n_atoms = m.n_atoms;
  s.atomic_numbers = m.atomic_numbers;
  s.positions = m.positions;
  s.cell = m.cell;
  s.pbc = m.pbc;
  s.charge = static_cast<int>(std::llround(m.total_charge));
  s.spin_multiplicity = static_cast<int>(std::llround(m.total_spin));
  return s;
}

mlip::System to_mlip(const System& s) {
  mlip::System m;
  m.n_atoms = s.n_atoms;
  m.atomic_numbers = s.atomic_numbers;
  m.positions = s.positions;
  m.cell = s.cell;
  m.pbc = s.pbc;
  m.total_charge = static_cast<double>(s.charge);
  m.total_spin = static_cast<double>(s.spin_multiplicity);
  return m;
}

}  // namespace

std::vector<System> read_extxyz(std::istream& in) {
  const auto mframes = mlip::read_extxyz(in);
  std::vector<System> out;
  out.reserve(mframes.size());
  for (const auto& f : mframes) out.push_back(from_mlip(f));
  return out;
}

std::vector<System> read_extxyz(const std::string& path) {
  const auto mframes = mlip::read_extxyz(path);
  std::vector<System> out;
  out.reserve(mframes.size());
  for (const auto& f : mframes) out.push_back(from_mlip(f));
  return out;
}

void write_extxyz(std::ostream& out, const System& s, const double* forces, const double* energy) {
  mlip::write_extxyz(out, to_mlip(s), forces, energy);
}

}  // namespace pet
