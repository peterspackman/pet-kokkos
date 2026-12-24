#include "mlip/mlip.hpp"

#include <Kokkos_Core.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#endif

#if defined(MLIP_HAVE_MACE)
#include "mace_polar/calculator.hpp"
#include "mace_polar/gemm.hpp"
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

  // 1b. Verify shared mlip::write_extxyz / mlip::read_extxyz round-trip
  {
    std::ostringstream oss;
    mlip::write_extxyz(oss, batch[1]);
    std::istringstream iss(oss.str());
    const auto frames = mlip::read_extxyz(iss);
    check_true(frames.size() == 1, "extxyz round-trip frame count");
    if (frames.size() == 1) {
      check_true(frames[0].n_atoms == batch[1].n_atoms, "extxyz round-trip n_atoms");
      check_true(frames[0].atomic_numbers == batch[1].atomic_numbers, "extxyz round-trip Z");
      check_true(frames[0].pbc == batch[1].pbc, "extxyz round-trip pbc");
      for (int i = 0; i < 9; ++i) check_near(frames[0].cell[i], batch[1].cell[i], 1e-10, "extxyz cell");
      for (std::size_t i = 0; i < batch[1].positions.size(); ++i)
        check_near(frames[0].positions[i], batch[1].positions[i], 1e-10, "extxyz pos");
    }
  }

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
      // Engine set_neighbors / compute_step (host & device) + per-atom virial identity
      if (expected_arch == mlip::Architecture::MACE) {
        const auto& sys = batch[1];  // periodic water box (6 atoms, 6.5 A cube)
        const int N = sys.n_atoms;
        const double rc = calc.cutoff();
        const double rc2 = (rc + 0.5) * (rc + 0.5);  // include skin pairs!
        std::vector<int> off(N + 1, 0), nbr, shifts;
        for (int i = 0; i < N; ++i) {
          for (int j = 0; j < N; ++j) {
            for (int sx = -1; sx <= 1; ++sx)
              for (int sy = -1; sy <= 1; ++sy)
                for (int sz = -1; sz <= 1; ++sz) {
                  if (i == j && sx == 0 && sy == 0 && sz == 0) continue;
                  const double dx = sys.positions[3 * j + 0] - sys.positions[3 * i + 0] + sx * sys.cell[0];
                  const double dy = sys.positions[3 * j + 1] - sys.positions[3 * i + 1] + sy * sys.cell[4];
                  const double dz = sys.positions[3 * j + 2] - sys.positions[3 * i + 2] + sz * sys.cell[8];
                  if (dx * dx + dy * dy + dz * dz < rc2) {
                    nbr.push_back(j);
                    shifts.push_back(sx);
                    shifts.push_back(sy);
                    shifts.push_back(sz);
                  }
                }
          }
          off[i + 1] = static_cast<int>(nbr.size());
        }
        mlip::EngineEdgeListView ev;
        ev.n_atoms = N;
        ev.n_local = N;
        ev.atomic_numbers = sys.atomic_numbers.data();
        ev.offsets = off.data();
        ev.neighbors = nbr.data();
        ev.shifts = shifts.data();
        ev.cell = sys.cell.data();
        ev.periodic = 7;
        calc.set_neighbors(ev);

        // Host compute_step with atom_virial
        const auto sr = calc.compute_step(sys.positions.data(), sys.cell.data(), true, true);
        check_near(sr.energy[0], res.energy[1], tol, "MACE engine host step E");
        for (int i = 0; i < N * 3; ++i)
          check_near(sr.forces[i], res.forces[batch[0].n_atoms * 3 + i], tol, "MACE engine host step F");
        double av_sum[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < N; ++i)
          for (int k = 0; k < 6; ++k) av_sum[k] += sr.atom_virial[6 * i + k];
        for (int k = 0; k < 6; ++k) {
          check_near(sr.dEdstrain[k], res.dEdstrain[6 + k], tol, "MACE engine host step dEdstrain");
          check_near(av_sum[k], sr.dEdstrain[k], tol, "MACE engine host sum(atom_virial) == dEdstrain");
        }

        // Device compute_step with DeviceArrays (forces, pe/atom, vatom with virial_scale = -1)
        Kokkos::View<double*, mlip::MemSpace> d_pos("t:pos", N * 3);
        Kokkos::View<double*, mlip::MemSpace> d_f("t:f", N * 3);
        Kokkos::View<double*, mlip::MemSpace> d_ea("t:ea", N);
        Kokkos::View<double*, mlip::MemSpace> d_va("t:va", N * 6);
        auto h_p = Kokkos::create_mirror_view(d_pos);
        for (int i = 0; i < N * 3; ++i) h_p(i) = sys.positions[i];
        Kokkos::deep_copy(d_pos, h_p);
        Kokkos::deep_copy(d_f, 0.0);
        Kokkos::deep_copy(d_ea, 0.0);
        Kokkos::deep_copy(d_va, 0.0);

        mlip::DeviceArrays da;
        da.positions = d_pos.data();
        da.forces = d_f.data();
        da.per_atom_energy = d_ea.data();
        da.per_atom_virial = d_va.data();
        da.virial_scale = -1.0;
        const auto tot = calc.compute_step(da, sys.cell.data());
        check_near(tot.energy, res.energy[1], tol, "MACE engine dev step E");
        auto h_df = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_f);
        auto h_dea = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ea);
        auto h_dva = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_va);
        for (int i = 0; i < N * 3; ++i)
          check_near(h_df(i), res.forces[batch[0].n_atoms * 3 + i], tol, "MACE engine dev step F");
        double ea_sum = 0.0;
        for (int i = 0; i < N; ++i) ea_sum += h_dea(i);
        check_near(ea_sum, tot.energy, tol, "MACE engine dev sum(pe/atom) == E");
        double dva_sum[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < N; ++i)
          for (int k = 0; k < 6; ++k) dva_sum[k] += h_dva(6 * i + k);
        for (int k = 0; k < 6; ++k) {
          check_near(tot.virial[k], -tot.dEdstrain[k], 1e-12, "MACE engine dev virial == -dEdstrain");
          check_near(dva_sum[k], tot.virial[k], tol, "MACE engine dev sum(vatom) == virial");
        }
      }

      check_true(!calc.workspace_breakdown().empty(), "MACE workspace_breakdown non-empty");
#if defined(MLIP_HAVE_PET)
      if (expected_arch == mlip::Architecture::MACE) {
        mlip::Options d3_opts;
        mlip::D3Options d3;
        d3.functional = "pbe";
        d3.damping = "bj";
        d3.atm = true;
        d3_opts.d3 = d3;
        mlip::Calculator calc_d3(prefix, d3_opts);
        const auto res_d3 = calc_d3.compute(batch, true);
        auto dg_d3 = calc_d3.stage(batch);
        const auto dr_d3 = calc_d3.compute_device(dg_d3, true);
        auto h_ed3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr_d3.energy);
        auto h_fd3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr_d3.forces);
        auto h_dsd3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr_d3.dEdstrain);
        for (int b = 0; b < 2; ++b) {
          check_true(res_d3.energy[b] < res.energy[b], "MACE+D3 lowers energy");
          check_near(h_ed3(b), res_d3.energy[b], tol, "MACE+D3 device E parity");
          for (int k = 0; k < 6; ++k)
            check_near(h_dsd3(b, k), res_d3.dEdstrain[b * 6 + k], tol, "MACE+D3 device dEdstrain");
        }
        for (int i = 0; i < dg_d3.Ntot; ++i)
          for (int d = 0; d < 3; ++d)
            check_near(h_fd3(i, d), res_d3.forces[i * 3 + d], tol, "MACE+D3 device force");
      }
#endif
      calc.release_workspace();
      check_true(calc.workspace_bytes() == 0, "MACE release_workspace frees memory");
    }
  }
#endif

#if defined(MLIP_HAVE_MACE)
  // 2b. Verify mace_polar::gemm Native vs BF16 vs FP16 on NT/NN and beta=0/1
  {
    auto test_gemm_case = [&](int M, int N, int K, bool transB, double beta) {
      mace_polar::View2D A("g:A", M, K);
      mace_polar::View2D B("g:B", transB ? N : K, transB ? K : N);
      mace_polar::View2D C0("g:C0", M, N), Cref("g:Cref", M, N), Cbf("g:Cbf", M, N), Cfp("g:Cfp", M, N);
      auto hA = Kokkos::create_mirror_view(A);
      auto hB = Kokkos::create_mirror_view(B);
      auto hC0 = Kokkos::create_mirror_view(C0);
      for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) hA(i, k) = static_cast<mace_polar::Net>(0.01 * std::sin(i * 1.7 + k * 0.3));
      for (int i = 0; i < static_cast<int>(B.extent(0)); ++i)
        for (int j = 0; j < static_cast<int>(B.extent(1)); ++j)
          hB(i, j) = static_cast<mace_polar::Net>(0.01 * std::cos(i * 0.9 - j * 1.1));
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) hC0(i, j) = static_cast<mace_polar::Net>(0.02 * std::sin(i * 0.5 + j * 0.7));
      Kokkos::deep_copy(A, hA);
      Kokkos::deep_copy(B, hB);
      Kokkos::deep_copy(C0, hC0);
      Kokkos::deep_copy(Cref, C0);
      Kokkos::deep_copy(Cbf, C0);
      Kokkos::deep_copy(Cfp, C0);
      {
        mace_polar::ScopedGemmMode g(mace_polar::GemmMode::Native);
        mace_polar::gemm(Cref, A, B, mace_polar::Net(1), mace_polar::Net(beta), false, transB);
      }
      {
        mace_polar::ScopedGemmMode g(mace_polar::GemmMode::BF16);
        mace_polar::gemm(Cbf, A, B, mace_polar::Net(1), mace_polar::Net(beta), false, transB);
      }
      {
        mace_polar::ScopedGemmMode g(mace_polar::GemmMode::FP16);
        mace_polar::gemm(Cfp, A, B, mace_polar::Net(1), mace_polar::Net(beta), false, transB);
      }
      auto hRef = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Cref);
      auto hBf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Cbf);
      auto hFp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Cfp);
      double max_bf = 0.0, max_fp = 0.0, max_ref = 0.0;
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
          max_ref = std::max(max_ref, std::fabs(double(hRef(i, j))));
          max_bf = std::max(max_bf, std::fabs(double(hBf(i, j)) - double(hRef(i, j))));
          max_fp = std::max(max_fp, std::fabs(double(hFp(i, j)) - double(hRef(i, j))));
        }
      }
      const std::string tag = "MACE gemm(" + std::to_string(M) + "," + std::to_string(N) + "," +
                              std::to_string(K) + ",tB=" + std::to_string(int(transB)) +
                              ",b=" + std::to_string(int(beta)) + ")";
      check_true(max_bf <= 1e-2 * std::max(1.0, max_ref),
                 tag + " BF16 err=" + std::to_string(max_bf) + " ref=" + std::to_string(max_ref));
      check_true(max_fp <= 2e-3 * std::max(1.0, max_ref),
                 tag + " FP16 err=" + std::to_string(max_fp) + " ref=" + std::to_string(max_ref));
    };
    test_gemm_case(137, 96, 68, true, 0.0);
    test_gemm_case(137, 96, 68, false, 0.0);
    test_gemm_case(137, 96, 68, false, 1.0);
    test_gemm_case(260, 192, 128, true, 0.0);
    test_gemm_case(260, 192, 128, false, 1.0);
  }
#endif

  std::cout << "[mlip_facade] Tested " << ran_backends << " model(s), failures=" << g_fail << "\n";
  return g_fail == 0 ? 0 : 1;
}
