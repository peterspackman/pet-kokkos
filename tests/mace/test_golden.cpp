#include "mace_polar/calculator.hpp"

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

mace_polar::System parse_case(const nlohmann::json& c) {
  mace_polar::System s;
  s.atomic_numbers = c.at("atomic_numbers").get<std::vector<int>>();
  s.n_atoms = static_cast<int>(s.atomic_numbers.size());
  for (const auto& p : c.at("positions")) {
    s.positions.push_back(p.at(0).get<double>());
    s.positions.push_back(p.at(1).get<double>());
    s.positions.push_back(p.at(2).get<double>());
  }
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 3; ++k) s.cell[3 * r + k] = c.at("cell").at(r).at(k).get<double>();
  for (int d = 0; d < 3; ++d) s.pbc[d] = c.at("pbc").at(d).get<bool>();
  s.total_charge = c.at("charge").get<double>();
  s.total_spin = c.at("spin").get<double>();
  for (int d = 0; d < 3; ++d) s.external_field[d] = c.at("external_field").at(d).get<double>();
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <model.json> <model.safetensors> <golden.json>\n";
    return 1;
  }

  mace_polar::Calculator calc(argv[1], argv[2]);
  std::ifstream in(argv[3]);
  if (!in) throw std::runtime_error(std::string("Cannot open ") + argv[3]);
  const auto j = nlohmann::json::parse(in);

#if defined(MACE_POLAR_FP64)
  // Note: Polar-1-M pickled conv_tp has float32-cast _w3j buffers (~2e-7), so allow 5e-6 in fp64.
  constexpr double tol_e = 5e-6;
  constexpr double tol_f = 5e-6;
  constexpr double tol_s = 5e-6;
  constexpr double tol_q = 5e-6;
#else
  constexpr double tol_e = 5e-3;
  constexpr double tol_f = 5e-3;
  constexpr double tol_s = 5e-3;
  constexpr double tol_q = 5e-3;
#endif

  int failures = 0;
  std::vector<mace_polar::System> all_systems;

  std::cout << std::scientific << std::setprecision(3);
  for (const auto& c : j.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    const auto sys = parse_case(c);
    all_systems.push_back(sys);

    const auto res = calc.compute(sys, true);

    const double ref_e = c.at("energy").get<double>();
    const bool has_polar = c.contains("charges");
    const double err_e = std::fabs(res.energy[0] - ref_e);
    const double err_inter = has_polar ? std::fabs(res.interaction_energy[0] - c.at("interaction_energy").get<double>()) : 0.0;
    const double err_el = has_polar ? std::fabs(res.electrostatic_energy[0] - c.at("electrostatic_energy").get<double>()) : 0.0;
    const double err_loc = has_polar ? std::fabs(res.electron_energy[0] - c.at("electron_energy").get<double>()) : 0.0;

    double err_f = 0.0;
    for (int i = 0; i < sys.n_atoms; ++i) {
      for (int d = 0; d < 3; ++d) {
        const double rf = c.at("forces").at(i).at(d).get<double>();
        err_f = std::max(err_f, std::fabs(res.forces[3 * i + d] - rf));
      }
    }

    double err_s = 0.0;
    for (int k = 0; k < 6; ++k) {
      const double rs = c.at("stress_ase_voigt").at(k).get<double>();
      err_s = std::max(err_s, std::fabs(res.stress_ase_voigt[k] - rs));
    }

    double err_q = 0.0;
    double err_dip = 0.0;
    if (has_polar) {
      for (int i = 0; i < sys.n_atoms; ++i) {
        const double rq = c.at("charges").at(i).get<double>();
        err_q = std::max(err_q, std::fabs(res.charges[i] - rq));
      }
      for (int d = 0; d < 3; ++d) {
        const double rd = c.at("dipole").at(d).get<double>();
        err_dip = std::max(err_dip, std::fabs(res.dipole[d] - rd));
      }
    }

    const bool ok = (err_e <= tol_e && err_f <= tol_f && err_s <= tol_s && err_q <= tol_q &&
                     err_dip <= tol_q);
    if (!ok) ++failures;

    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(22) << name
              << " dE=" << err_e << " (int=" << err_inter << " el=" << err_el << " loc=" << err_loc
              << ") dF=" << err_f << " dS=" << err_s << " dQ=" << err_q << " dDip=" << err_dip
              << "\n";
  }

  // Also test batched evaluation (mixed open molecules + periodic crystals in ONE batch!)
  const auto batch_res = calc.compute(all_systems, true);
  int aoff = 0;
  double batch_err_e = 0.0, batch_err_f = 0.0, batch_err_s = 0.0;
  for (std::size_t b = 0; b < all_systems.size(); ++b) {
    const auto& c = j.at("cases").at(b);
    batch_err_e = std::max(batch_err_e, std::fabs(batch_res.energy[b] - c.at("energy").get<double>()));
    for (int i = 0; i < all_systems[b].n_atoms; ++i) {
      for (int d = 0; d < 3; ++d) {
        batch_err_f = std::max(
            batch_err_f,
            std::fabs(batch_res.forces[3 * (aoff + i) + d] - c.at("forces").at(i).at(d).get<double>()));
      }
    }
    for (int k = 0; k < 6; ++k) {
      batch_err_s = std::max(
          batch_err_s,
          std::fabs(batch_res.stress_ase_voigt[6 * b + k] - c.at("stress_ase_voigt").at(k).get<double>()));
    }
    aoff += all_systems[b].n_atoms;
  }
  const bool batch_ok = (batch_err_e <= tol_e && batch_err_f <= tol_f && batch_err_s <= tol_s);
  if (!batch_ok) ++failures;
  std::cout << (batch_ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(22)
            << "BATCHED_MIXED_ALL"
            << " dE=" << batch_err_e << " dF=" << batch_err_f << " dS=" << batch_err_s << "\n";

  return failures == 0 ? 0 : 1;
}
