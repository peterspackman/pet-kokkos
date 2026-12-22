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

mace_polar::System apply_strain(const mace_polar::System& s, const double eps[3][3]) {
  mace_polar::System out = s;
  for (int i = 0; i < s.n_atoms; ++i) {
    const double x = s.positions[3 * i + 0];
    const double y = s.positions[3 * i + 1];
    const double z = s.positions[3 * i + 2];
    out.positions[3 * i + 0] = x + x * eps[0][0] + y * eps[1][0] + z * eps[2][0];
    out.positions[3 * i + 1] = y + x * eps[0][1] + y * eps[1][1] + z * eps[2][1];
    out.positions[3 * i + 2] = z + x * eps[0][2] + y * eps[1][2] + z * eps[2][2];
  }
  for (int r = 0; r < 3; ++r) {
    const double a = s.cell[3 * r + 0];
    const double b = s.cell[3 * r + 1];
    const double c = s.cell[3 * r + 2];
    out.cell[3 * r + 0] = a + a * eps[0][0] + b * eps[1][0] + c * eps[2][0];
    out.cell[3 * r + 1] = b + a * eps[0][1] + b * eps[1][1] + c * eps[2][1];
    out.cell[3 * r + 2] = c + a * eps[0][2] + b * eps[1][2] + c * eps[2][2];
  }
  return out;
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

  // Differentiate the geometry-dependent energy (excluding constant atomic self-energy E0,
  // which can be ~1e5 eV and otherwise introduces float64 cancellation in (E+ - E-)/(2h)).
  auto eval_e_geom = [&](const mace_polar::System& s) -> double {
    const auto r = calc.compute(s, false);
    const double ext_e = s.external_field[0] * r.dipole[0] +
                         s.external_field[1] * r.dipole[1] +
                         s.external_field[2] * r.dipole[2];
    return r.interaction_energy[0] + r.electrostatic_energy[0] + r.electron_energy[0] + ext_e;
  };

#if defined(MACE_POLAR_FP64)
  constexpr double h = 1e-5;
  constexpr double tol_f = 5e-7;
  constexpr double tol_s = 1e-7;
#else
  constexpr double h = 1e-3;
  constexpr double tol_f = 5e-3;
  constexpr double tol_s = 1e-2;
#endif

  int failures = 0;
  std::cout << std::scientific << std::setprecision(3);

  for (const auto& c : j.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    const auto sys = parse_case(c);
    const auto res = calc.compute(sys, true);

    // Check forces by central finite differences (up to first 3 atoms per structure to keep fast)
    const int n_chk = std::min(sys.n_atoms, 3);
    double max_f_err = 0.0;
    for (int i = 0; i < n_chk; ++i) {
      for (int d = 0; d < 3; ++d) {
        auto sp = sys, sm = sys;
        sp.positions[3 * i + d] += h;
        sm.positions[3 * i + d] -= h;
        const double ep = eval_e_geom(sp);
        const double em = eval_e_geom(sm);
        const double f_fd = -(ep - em) / (2.0 * h);
        max_f_err = std::max(max_f_err, std::fabs(res.forces[3 * i + d] - f_fd));
      }
    }

    // Check dE/d(strain) by central finite differences for periodic structures
    double max_s_err = 0.0;
    if (sys.pbc[0] || sys.pbc[1] || sys.pbc[2]) {
      // Voigt [xx, yy, zz, xy, xz, yz]
      const int idx_a[6] = {0, 1, 2, 0, 0, 1};
      const int idx_b[6] = {0, 1, 2, 1, 2, 2};
      for (int k = 0; k < 6; ++k) {
        double ep_m[3][3] = {}, em_m[3][3] = {};
        const int a = idx_a[k], b = idx_b[k];
        if (a == b) {
          ep_m[a][a] = +h;
          em_m[a][a] = -h;
        } else {
          ep_m[a][b] = +0.5 * h;
          ep_m[b][a] = +0.5 * h;
          em_m[a][b] = -0.5 * h;
          em_m[b][a] = -0.5 * h;
        }
        const double ep = eval_e_geom(apply_strain(sys, ep_m));
        const double em = eval_e_geom(apply_strain(sys, em_m));
        const double ds_fd = (ep - em) / (2.0 * h);
        max_s_err = std::max(max_s_err, std::fabs(res.dEdstrain[k] - ds_fd));
      }
    }

    const bool ok = (max_f_err <= tol_f && max_s_err <= tol_s);
    if (!ok) ++failures;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(22) << name
              << " FD_dF=" << max_f_err << " FD_dStrain=" << max_s_err << "\n";
  }

  return failures == 0 ? 0 : 1;
}
