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

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

mlip::System parse_json_case(const nlohmann::json& c) {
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

std::vector<mlip::System> load_structures(const std::string& path) {
  if (ends_with(path, ".json")) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("mlip-eval: cannot open '" + path + "'");
    const auto j = nlohmann::json::parse(in);
    std::vector<mlip::System> systems;
    if (j.contains("cases") && j.at("cases").is_array()) {
      for (const auto& c : j.at("cases")) systems.push_back(parse_json_case(c));
    } else {
      systems.push_back(parse_json_case(j));
    }
    return systems;
  }
  return mlip::read_extxyz(path);
}

mlip::GemmMode parse_gemm(const std::string& s) {
  if (s == "native") return mlip::GemmMode::Native;
  if (s == "tf32") return mlip::GemmMode::TF32;
  if (s == "bf16") return mlip::GemmMode::BF16;
  if (s == "fp16") return mlip::GemmMode::FP16;
  if (s == "3xtf32") return mlip::GemmMode::TF32x3;
  if (s == "fp8") return mlip::GemmMode::FP8;
  if (s == "ozaki") return mlip::GemmMode::Ozaki;
  throw std::runtime_error("mlip-eval: unknown --gemm mode '" + s + "'");
}

mlip::AttentionMode parse_attn(const std::string& s) {
  if (s == "native") return mlip::AttentionMode::Native;
  if (s == "tf32") return mlip::AttentionMode::TF32;
  if (s == "3xtf32") return mlip::AttentionMode::TF32x3;
  if (s == "fp16") return mlip::AttentionMode::FP16;
  throw std::runtime_error("mlip-eval: unknown --attn mode '" + s + "'");
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);

  mlip::Options opts;
  bool compute_forces = true;
  int n_bench = 10;
  std::string d3_func, d3_damp = "bj";
  bool d3_atm = false;
  std::vector<std::string> pos;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-forces") {
      compute_forces = false;
    } else if (a.rfind("--gemm=", 0) == 0) {
      opts.gemm = parse_gemm(a.substr(7));
    } else if (a.rfind("--attn=", 0) == 0) {
      opts.attention = parse_attn(a.substr(7));
    } else if (a.rfind("--bench=", 0) == 0) {
      n_bench = std::max(1, std::atoi(a.substr(8).c_str()));
    } else if (a.rfind("--d3=", 0) == 0) {
      d3_func = a.substr(5);
    } else if (a.rfind("--d3-damping=", 0) == 0) {
      d3_damp = a.substr(13);
    } else if (a == "--d3-atm") {
      d3_atm = true;
    } else if (a == "--cache-neighbors") {
      opts.cache_neighbors = true;
    } else if (a == "--no-cache-neighbors") {
      opts.cache_neighbors = false;
    } else {
      pos.push_back(a);
    }
  }
  if (!d3_func.empty()) {
    mlip::D3Options d3;
    d3.functional = d3_func;
    d3.damping = d3_damp;
    d3.atm = d3_atm;
    opts.d3 = d3;
  }

  if (pos.size() < 2) {
    std::cerr << "Usage:\n"
              << "  " << argv[0] << " [options] <model.json> <model.safetensors> <struct.xyz|cases.json> [n_bench]\n"
              << "  " << argv[0] << " [options] <model_prefix> <struct.xyz|cases.json> [n_bench]\n"
              << "Options:\n"
              << "  --gemm=native|tf32|bf16|fp16|3xtf32|fp8|ozaki\n"
              << "  --attn=native|tf32|3xtf32|fp16\n"
              << "  --d3=FUNCTIONAL  --d3-damping=bj|zero  --d3-atm\n"
              << "  --no-forces  --bench=N  --cache-neighbors  --no-cache-neighbors\n";
    return 1;
  }

  std::unique_ptr<mlip::Calculator> calc;
  std::string struct_path;

  const bool explicit_pair = (pos.size() >= 3) && ends_with(pos[0], ".json") &&
                             ends_with(pos[1], ".safetensors");
  if (explicit_pair) {
    calc = std::make_unique<mlip::Calculator>(pos[0], pos[1], opts);
    struct_path = pos[2];
    if (pos.size() >= 4) n_bench = std::max(1, std::atoi(pos[3].c_str()));
  } else {
    calc = std::make_unique<mlip::Calculator>(pos[0], opts);
    struct_path = pos[1];
    if (pos.size() >= 3) n_bench = std::max(1, std::atoi(pos[2].c_str()));
  }

  const auto systems = load_structures(struct_path);
  if (systems.empty()) {
    std::cerr << "mlip-eval: no structures loaded from '" << struct_path << "'\n";
    return 1;
  }

  // Warmup
  auto res = calc->compute(systems, compute_forces);
  Kokkos::fence();
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < n_bench; ++it) res = calc->compute(systems, compute_forces);
  Kokkos::fence();
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_bench;

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Architecture: " << mlip::architecture_name(calc->architecture())
            << "  cutoff=" << calc->cutoff() << " A"
            << "  batch=" << systems.size()
            << "  time=" << ms << " ms/eval"
            << "  ws=" << (calc->workspace_bytes() / (1024.0 * 1024.0)) << " MiB\n";

  int atom_off = 0;
  for (std::size_t i = 0; i < systems.size(); ++i) {
    const int n = res.n_atoms[i];
    double max_f = 0.0;
    if (compute_forces && !res.forces.empty()) {
      for (int a = 0; a < n; ++a) {
        const double* f = &res.forces[std::size_t(atom_off + a) * 3];
        max_f = std::max(max_f, std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]));
      }
    }
    atom_off += n;
    std::cout << "  [" << i << "] N=" << n << "  E=" << res.energy[i] << " eV";
    if (compute_forces) std::cout << "  max|F|=" << max_f << " eV/A";
    if (calc->architecture() == mlip::Architecture::PolarMACE) {
      std::cout << "  E_el=" << res.electrostatic_energy[i]
                << "  E_loc=" << res.electron_energy[i];
    }
    std::cout << "\n";
  }
  return 0;
}
