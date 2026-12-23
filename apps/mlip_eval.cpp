#include "mlip/mlip.hpp"

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

mlip::System parse_case(const nlohmann::json& c) {
  mlip::System s;
  s.atomic_numbers = c.at("atomic_numbers").get<std::vector<int>>();
  s.n_atoms = static_cast<int>(s.atomic_numbers.size());
  for (const auto& p : c.at("positions")) {
    s.positions.push_back(p.at(0).get<double>());
    s.positions.push_back(p.at(1).get<double>());
    s.positions.push_back(p.at(2).get<double>());
  }
  if (c.contains("cell") && c.at("cell").is_array()) {
    const auto& cell = c.at("cell");
    if (cell.size() == 3 && cell.at(0).is_array()) {
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) s.cell[3 * r + k] = cell.at(r).at(k).get<double>();
    } else if (cell.size() == 9) {
      for (int i = 0; i < 9; ++i) s.cell[i] = cell.at(i).get<double>();
    }
  }
  if (c.contains("pbc") && c.at("pbc").is_array() && c.at("pbc").size() == 3) {
    for (int d = 0; d < 3; ++d) s.pbc[d] = c.at("pbc").at(d).get<bool>();
  }
  if (c.contains("charge")) s.total_charge = c.at("charge").get<double>();
  if (c.contains("spin")) s.total_spin = c.at("spin").get<double>();
  if (c.contains("external_field") && c.at("external_field").is_array() &&
      c.at("external_field").size() == 3) {
    for (int d = 0; d < 3; ++d) s.external_field[d] = c.at("external_field").at(d).get<double>();
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc < 3) {
    std::cerr << "Usage:\n"
              << "  " << argv[0] << " <model.json> <model.safetensors> <cases.json> [n_bench]\n"
              << "  " << argv[0] << " <model_prefix> <cases.json> [n_bench]\n";
    return 1;
  }

  std::unique_ptr<mlip::Calculator> calc;
  std::string cases_path;
  int n_bench = 10;

  const std::string arg1 = argv[1];
  const bool explicit_pair =
      (argc >= 4) && (arg1.size() > 5 && arg1.substr(arg1.size() - 5) == ".json");
  if (explicit_pair) {
    calc = std::make_unique<mlip::Calculator>(argv[1], argv[2]);
    cases_path = argv[3];
    if (argc >= 5) n_bench = std::atoi(argv[4]);
  } else {
    calc = std::make_unique<mlip::Calculator>(argv[1]);
    cases_path = argv[2];
    if (argc >= 4) n_bench = std::atoi(argv[3]);
  }

  std::ifstream in(cases_path);
  if (!in) {
    std::cerr << "mlip-eval: cannot open '" << cases_path << "'\n";
    return 1;
  }
  const auto j = nlohmann::json::parse(in);

  std::vector<mlip::System> systems;
  if (j.contains("cases") && j.at("cases").is_array()) {
    for (const auto& c : j.at("cases")) systems.push_back(parse_case(c));
  } else {
    systems.push_back(parse_case(j));
  }

  // Warmup
  auto res = calc->compute(systems, true);
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < std::max(1, n_bench); ++it) res = calc->compute(systems, true);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, n_bench);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Architecture: " << mlip::architecture_name(calc->architecture())
            << "  cutoff=" << calc->cutoff() << " A"
            << "  batch=" << systems.size()
            << "  time=" << ms << " ms/eval\n";

  int atom_off = 0;
  for (std::size_t i = 0; i < systems.size(); ++i) {
    const int n = res.n_atoms[i];
    double max_f = 0.0;
    for (int a = 0; a < n; ++a) {
      const double* f = &res.forces[std::size_t(atom_off + a) * 3];
      max_f = std::max(max_f, std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]));
    }
    atom_off += n;
    std::cout << "  [" << i << "] N=" << n << "  E=" << res.energy[i]
              << " eV  max|F|=" << max_f << " eV/A";
    if (calc->architecture() == mlip::Architecture::PolarMACE) {
      std::cout << "  E_el=" << res.electrostatic_energy[i]
                << "  E_loc=" << res.electron_energy[i];
    }
    std::cout << "\n";
  }
  return 0;
}
