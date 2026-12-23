#include "mlip/mlip.hpp"

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#endif

#if defined(MLIP_HAVE_MACE)
#include "mace_polar/calculator.hpp"
#endif

namespace {

int g_fail = 0;

void check_true(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_fail;
  }
}

void check_near(double a, double b, double tol, const std::string& msg) {
  const double err = std::fabs(a - b);
  if (!(err <= tol)) {
    std::cerr << "[FAIL] " << msg << ": got " << a << " vs " << b << " (err=" << err
              << ", tol=" << tol << ")\n";
    ++g_fail;
  }
}

mlip::System make_water_molecule() {
  mlip::System s;
  s.atomic_numbers = {8, 1, 1};
  s.n_atoms = 3;
  s.positions = {
      0.0, 0.0, 0.0,
      0.757, 0.586, 0.0,
      -0.757, 0.586, 0.0,
  };
  s.pbc = {false, false, false};
  return s;
}

mlip::System make_periodic_water_box() {
  mlip::System s;
  s.atomic_numbers = {8, 1, 1, 8, 1, 1};
  s.n_atoms = 6;
  s.positions = {
      1.0, 1.0, 1.0,
      1.76, 1.59, 1.0,
      0.24, 1.59, 1.0,
      4.0, 3.5, 3.2,
      4.76, 4.09, 3.2,
      3.24, 4.09, 3.2,
  };
  s.cell = {6.5, 0.0, 0.0, 0.0, 6.5, 0.0, 0.0, 0.0, 6.5};
  s.pbc = {true, true, true};
  return s;
}

std::string find_first_existing(const std::vector<std::string>& candidates) {
  for (const auto& p : candidates) {
    if (std::filesystem::exists(p + ".json") && std::filesystem::exists(p + ".safetensors")) {
      return p;
    }
  }
  return "";
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);

  const std::string models_dir = MLIP_TEST_MODELS_DIR;
  int ran_backends = 0;

  // 1. Verify error handling on missing JSON
  {
    bool threw = false;
    try {
      (void) mlip::detect_architecture(models_dir + "/does-not-exist-model.json");
    } catch (const std::exception&) {
      threw = true;
    }
    check_true(threw, "detect_architecture throws on missing JSON");
  }

  const std::vector<mlip::System> batch = {make_water_molecule(), make_periodic_water_box()};

#if defined(MLIP_HAVE_PET)
  {
    const std::string pet_prefix = find_first_existing({
        models_dir + "/pet-mad-xs",
        models_dir + "/pet-mad-s",
        models_dir + "/pet-mols-s",
    });
    if (!pet_prefix.empty()) {
      ++ran_backends;
      std::cout << "[mlip_facade] Testing PET via " << pet_prefix << "\n";
      const auto arch = mlip::detect_architecture(pet_prefix + ".json");
      check_true(arch == mlip::Architecture::PET, "PET detect_architecture");

      mlip::Calculator calc(pet_prefix);
      check_true(calc.architecture() == mlip::Architecture::PET, "PET calculator architecture");
      check_true(calc.cutoff() > 0.0, "PET cutoff > 0");
      check_true(calc.supports(8) && calc.supports(1), "PET supports O, H");
      check_true(calc.as_pet() != nullptr, "PET as_pet() non-null");
#if defined(MLIP_HAVE_MACE)
      check_true(calc.as_mace() == nullptr, "PET as_mace() null");
#endif

      // Compare against direct pet::Calculator
      pet::Calculator direct(pet_prefix + ".json", pet_prefix + ".safetensors");
      const auto res = calc.compute(batch, true);
      std::vector<pet::System> pbatch;
      for (const auto& s : batch) {
        pet::System p;
        p.n_atoms = s.n_atoms;
        p.atomic_numbers = s.atomic_numbers;
        p.positions = s.positions;
        p.cell = s.cell;
        p.pbc = s.pbc;
        pbatch.push_back(std::move(p));
      }
      const auto pref = direct.compute(pbatch, true);

      const double tol = std::is_same_v<mlip::Net, double> ? 1e-10 : 1e-5;
      check_true(res.energy.size() == 2, "PET batch energy size");
      for (int b = 0; b < 2; ++b) {
        check_near(res.energy[b], pref.energy[b], tol, "PET E[" + std::to_string(b) + "]");
        for (int k = 0; k < 6; ++k) {
          check_near(res.dEdstrain[b * 6 + k], pref.virial[b * 6 + k], tol,
                     "PET dEdstrain matches pet::virial");
          check_near(res.virial[b * 6 + k], -res.dEdstrain[b * 6 + k], 1e-12,
                     "PET virial == -dEdstrain");
        }
      }
      for (std::size_t i = 0; i < pref.forces.size(); ++i) {
        check_near(res.forces[i], pref.forces[i], tol, "PET force[" + std::to_string(i) + "]");
      }

      // Check ASE Voigt stress for periodic box (b = 1)
      const double vol = 6.5 * 6.5 * 6.5;
      check_near(res.stress_ase_voigt[6 + 0], res.dEdstrain[6 + 0] / vol, 1e-12, "PET stress xx");
      check_near(res.stress_ase_voigt[6 + 3], res.dEdstrain[6 + 5] / vol, 1e-12, "PET stress yz");
      check_near(res.stress_ase_voigt[6 + 4], res.dEdstrain[6 + 4] / vol, 1e-12, "PET stress xz");
      check_near(res.stress_ase_voigt[6 + 5], res.dEdstrain[6 + 3] / vol, 1e-12, "PET stress xy");

      // Device staging + compute_device parity
      auto dg = calc.stage(batch);
      const auto dr = calc.compute_device(dg, true);
      auto h_e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.energy);
      auto h_f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.forces);
      auto h_de = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.dEdstrain);
      auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.virial);
      for (int b = 0; b < 2; ++b) {
        check_near(h_e(b), res.energy[b], 1e-5, "PET device E[" + std::to_string(b) + "]");
        for (int k = 0; k < 6; ++k) {
          check_near(h_de(b, k), res.dEdstrain[b * 6 + k], 1e-4, "PET device dEdstrain");
          check_near(h_v(b, k), -h_de(b, k), 1e-12, "PET device virial == -dEdstrain");
        }
      }
      for (int i = 0; i < dg.Ntot; ++i) {
        for (int d = 0; d < 3; ++d) {
          check_near(h_f(i, d), res.forces[i * 3 + d], 1e-4, "PET device force");
        }
      }
    } else {
      std::cout << "[mlip_facade] No PET model found in " << models_dir << " (skipping PET checks)\n";
    }
  }
#endif

#if defined(MLIP_HAVE_MACE)
  {
    const std::vector<std::pair<std::string, mlip::Architecture>> mace_models = {
        {models_dir + "/mace-off23-small", mlip::Architecture::MACE},
        {models_dir + "/mace-polar-1-s", mlip::Architecture::PolarMACE},
    };
    for (const auto& [prefix, expected_arch] : mace_models) {
      if (!std::filesystem::exists(prefix + ".json") ||
          !std::filesystem::exists(prefix + ".safetensors")) {
        std::cout << "[mlip_facade] Missing " << prefix << " (skipping)\n";
        continue;
      }
      ++ran_backends;
      std::cout << "[mlip_facade] Testing " << mlip::architecture_name(expected_arch)
                << " via " << prefix << "\n";
      const auto arch = mlip::detect_architecture(prefix + ".json");
      check_true(arch == expected_arch, "MACE detect_architecture");

      mlip::Calculator calc(prefix);
      check_true(calc.architecture() == expected_arch, "MACE calculator architecture");
      check_true(calc.cutoff() > 0.0, "MACE cutoff > 0");
      check_true(calc.supports(8) && calc.supports(1), "MACE supports O, H");
      check_true(calc.as_mace() != nullptr, "MACE as_mace() non-null");
#if defined(MLIP_HAVE_PET)
      check_true(calc.as_pet() == nullptr, "MACE as_pet() null");
#endif

      mace_polar::Calculator direct(prefix + ".json", prefix + ".safetensors");
      const auto res = calc.compute(batch, true);
      std::vector<mace_polar::System> mbatch;
      for (const auto& s : batch) {
        mace_polar::System m;
        m.n_atoms = s.n_atoms;
        m.atomic_numbers = s.atomic_numbers;
        m.positions = s.positions;
        m.cell = s.cell;
        m.pbc = s.pbc;
        m.total_charge = s.total_charge;
        m.total_spin = s.total_spin;
        m.external_field = s.external_field;
        mbatch.push_back(std::move(m));
      }
      const auto mref = direct.compute(mbatch, true);

      const double tol = std::is_same_v<mlip::Net, double> ? 1e-10 : 1e-5;
      for (int b = 0; b < 2; ++b) {
        check_near(res.energy[b], mref.energy[b], tol, "MACE E[" + std::to_string(b) + "]");
        for (int k = 0; k < 6; ++k) {
          check_near(res.dEdstrain[b * 6 + k], mref.dEdstrain[b * 6 + k], tol, "MACE dEdstrain");
          check_near(res.virial[b * 6 + k], -res.dEdstrain[b * 6 + k], 1e-12, "MACE virial == -dEdstrain");
          check_near(res.stress_ase_voigt[b * 6 + k], mref.stress_ase_voigt[b * 6 + k], tol,
                     "MACE stress_ase_voigt");
        }
      }
      for (std::size_t i = 0; i < mref.forces.size(); ++i) {
        check_near(res.forces[i], mref.forces[i], tol, "MACE force");
      }

      // Device staging + compute_device parity
      auto dg = calc.stage(batch);
      const auto dr = calc.compute_device(dg, true);
      auto h_e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.energy);
      auto h_f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.forces);
      auto h_de = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.dEdstrain);
      auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.virial);
      for (int b = 0; b < 2; ++b) {
        check_near(h_e(b), res.energy[b], tol, "MACE device E");
        for (int k = 0; k < 6; ++k) {
          check_near(h_de(b, k), res.dEdstrain[b * 6 + k], tol, "MACE device dEdstrain");
          check_near(h_v(b, k), -h_de(b, k), 1e-12, "MACE device virial == -dEdstrain");
        }
      }
      for (int i = 0; i < dg.Ntot; ++i) {
        for (int d = 0; d < 3; ++d) {
          check_near(h_f(i, d), res.forces[i * 3 + d], tol, "MACE device force");
        }
      }
      calc.release_workspace();
      check_true(calc.workspace_bytes() == 0, "MACE release_workspace frees memory");
    }
  }
#endif

  std::cout << "[mlip_facade] Tested " << ran_backends << " model(s), failures=" << g_fail << "\n";
  return g_fail == 0 ? 0 : 1;
}
