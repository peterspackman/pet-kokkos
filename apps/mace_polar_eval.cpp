#include "mace_polar/calculator.hpp"

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <model.json> <model.safetensors> <golden.json> [n_bench]\n";
    return 1;
  }
  const std::string json_path = argv[1];
  const std::string st_path = argv[2];
  const std::string cases_path = argv[3];
  const int n_bench = (argc >= 5) ? std::atoi(argv[4]) : 10;

  mace_polar::Calculator calc(json_path, st_path);
  std::ifstream in(cases_path);
  const auto j = nlohmann::json::parse(in);

  std::vector<mace_polar::System> systems;
  for (const auto& c : j.at("cases")) {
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
    systems.push_back(std::move(s));
  }

  // Warmup
  auto res = calc.compute(systems, true);
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < n_bench; ++it) res = calc.compute(systems, true);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_bench;

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Batched (" << systems.size() << " structures): " << ms << " ms/eval\n";
  for (std::size_t i = 0; i < systems.size(); ++i) {
    std::cout << "  [" << i << "] E=" << res.energy[i]
              << "  E_el=" << res.electrostatic_energy[i]
              << "  E_loc=" << res.electron_energy[i] << "\n";
  }
  return 0;
}
