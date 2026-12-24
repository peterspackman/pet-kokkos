#include "mace_polar/calculator.hpp"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mace_polar;

namespace {

bool check_near(const std::string& label, double a, double b, double tol) {
  const double err = std::fabs(a - b);
  if (err > tol || !std::isfinite(a) || !std::isfinite(b)) {
    std::cerr << "[FAIL] " << label << ": got=" << a << " ref=" << b << " err=" << err
              << " tol=" << tol << "\n";
    return false;
  }
  return true;
}

bool check_vec(const std::string& label, const std::vector<double>& a,
               const std::vector<double>& b, double tol) {
  if (a.size() != b.size()) {
    std::cerr << "[FAIL] " << label << ": size mismatch\n";
    return false;
  }
  double max_err = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      std::cerr << "[FAIL] " << label << ": NaN/Inf at " << i << "\n";
      return false;
    }
    max_err = std::max(max_err, std::fabs(a[i] - b[i]));
  }
  if (max_err > tol) {
    std::cerr << "[FAIL] " << label << ": max_err=" << max_err << " tol=" << tol << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc < 5) {
    std::cerr << "Usage: test_edge_cases <polar.json> <polar.st> <off23.json> <off23.st>\n";
    return 2;
  }

  bool ok = true;
#if defined(MACE_POLAR_FP64)
  constexpr double kTolE = 1e-8;
  constexpr double kTolF = 1e-7;
#else
  constexpr double kTolE = 2e-4;
  constexpr double kTolF = 2e-3;
#endif

  Calculator calc_pol(argv[1], argv[2]);
  Calculator calc_off(argv[3], argv[4]);

  // 1. C1: Small primitive periodic cell (kg.n_k == 0) evaluated alone vs batched with a larger cell
  {
    System small_cell;
    small_cell.n_atoms = 2;
    small_cell.atomic_numbers = {8, 1};
    small_cell.positions = {0.0, 0.0, 0.0, 0.96, 0.2, 0.1};
    small_cell.cell = {2.5, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 2.5};
    small_cell.pbc = {true, true, true};

    System big_cell;
    big_cell.n_atoms = 3;
    big_cell.atomic_numbers = {8, 1, 1};
    big_cell.positions = {1.0, 1.0, 1.0, 1.96, 1.0, 1.0, 0.76, 1.92, 1.0};
    big_cell.cell = {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0};
    big_cell.pbc = {true, true, true};

    auto r_solo = calc_pol.compute(small_cell, true);
    auto r_batch = calc_pol.compute({small_cell, big_cell}, true);
    ok &= check_near("C1 small_cell solo vs batched E", r_solo.energy[0], r_batch.energy[0], kTolE);
    ok &= check_near("C1 small_cell solo vs batched elec_E", r_solo.electrostatic_energy[0],
                     r_batch.electrostatic_energy[0], kTolE);
    std::vector<double> f_batch0(r_batch.forces.begin(), r_batch.forces.begin() + 6);
    ok &= check_vec("C1 small_cell solo vs batched F", r_solo.forces, f_batch0, kTolF);
  }

  // 2. C2: Mixed 2D slab PBC with zero non-periodic cell row (generic MACE + FD force check)
  {
    System slab;
    slab.n_atoms = 3;
    slab.atomic_numbers = {8, 1, 1};
    slab.positions = {0.5, 0.5, 1.2, 1.46, 0.5, 1.3, 0.3, 1.42, 1.1};
    slab.cell = {4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0};
    slab.pbc = {true, true, false};

    auto r0 = calc_off.compute(slab, true);
#if defined(MACE_POLAR_FP64)
    const double eps = 1e-5;
    const double fd_tol = 1e-6;
#else
    const double eps = 1e-3;
    const double fd_tol = 5e-3;
#endif
    double max_fd_err = 0.0;
    for (int i = 0; i < slab.n_atoms * 3; ++i) {
      System sp = slab, sm = slab;
      sp.positions[i] += eps;
      sm.positions[i] -= eps;
      const double ep = calc_off.compute(sp, false).energy[0];
      const double em = calc_off.compute(sm, false).energy[0];
      const double f_fd = -(ep - em) / (2.0 * eps);
      max_fd_err = std::max(max_fd_err, std::fabs(r0.forces[i] - f_fd));
    }
    ok &= check_near("C2 2D slab mixed-PBC FD forces", max_fd_err, 0.0, fd_tol);

    // PolarMACE must cleanly reject mixed PBC
    bool threw = false;
    try {
      (void)calc_pol.compute(slab, false);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      std::cerr << "[FAIL] C2 PolarMACE did not reject mixed PBC\n";
      ok = false;
    }
  }

  // 3. H2: Unwrapped coordinates (pos + 1e5 * lattice) invariance
  {
    System w;
    w.n_atoms = 3;
    w.atomic_numbers = {8, 1, 1};
    w.positions = {1.1, 2.2, 3.3, 2.05, 2.3, 3.4, 0.85, 3.1, 3.2};
    w.cell = {5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0};
    w.pbc = {true, true, true};

    System w_shift = w;
    for (int i = 0; i < 3; ++i) {
      w_shift.positions[3 * i + 0] += 100000.0;
      w_shift.positions[3 * i + 1] -= 75000.0;
      w_shift.positions[3 * i + 2] += 50000.0;
    }
    auto r_ref = calc_off.compute(w, true);
    auto r_sh = calc_off.compute(w_shift, true);
    ok &= check_near("H2 unwrapped coords E", r_sh.energy[0], r_ref.energy[0], kTolE);
    ok &= check_vec("H2 unwrapped coords F", r_sh.forces, r_ref.forces, kTolF);
  }

  // 4. Zero-copy stage() + compute_device() parity vs host compute() across Verlet HIT & MISS
  {
    System s0;
    s0.n_atoms = 6;
    s0.atomic_numbers = {8, 1, 1, 8, 1, 1};
    s0.positions = {0.5, 0.5, 0.5, 1.46, 0.5, 0.5, 0.25, 1.42, 0.5,
                    3.2, 2.8, 2.1, 4.16, 2.8, 2.2, 3.0, 3.72, 2.0};
    s0.cell = {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0};
    s0.pbc = {true, true, true};

    System s1;
    s1.n_atoms = 3;
    s1.atomic_numbers = {8, 1, 1};
    s1.positions = {0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0};
    s1.pbc = {false, false, false};

    std::vector<System> batch = {s0, s1};
    auto check_dev_parity = [&](const Calculator& calc, const std::string& tag,
                                const std::vector<System>& cur, DeviceGeom& dg) {
      auto r_host = calc.compute(cur, true);
      auto r_dev = calc.compute_device(dg, true);
      Kokkos::fence();
      auto he = Kokkos::create_mirror_view_and_copy(HostSpace(), r_dev.energy);
      auto hf = Kokkos::create_mirror_view_and_copy(HostSpace(), r_dev.forces);
      auto hv = Kokkos::create_mirror_view_and_copy(HostSpace(), r_dev.virial);
      auto hds = Kokkos::create_mirror_view_and_copy(HostSpace(), r_dev.dEdstrain);
      for (int b = 0; b < dg.B; ++b) {
        ok &= check_near(tag + " E[" + std::to_string(b) + "]", he(b), r_host.energy[b], kTolE);
        for (int k = 0; k < 6; ++k) {
          ok &= check_near(tag + " vir[" + std::to_string(b) + "]", hv(b, k),
                           r_host.virial[6 * b + k], kTolF);
          ok &= check_near(tag + " dEdstrain[" + std::to_string(b) + "]", hds(b, k),
                           r_host.dEdstrain[6 * b + k], kTolF);
        }
      }
      std::vector<double> df(dg.Ntot * 3);
      for (int i = 0; i < dg.Ntot; ++i)
        for (int d = 0; d < 3; ++d) df[3 * i + d] = hf(i, d);
      ok &= check_vec(tag + " F", df, r_host.forces, kTolF);
    };

    // Generic MACE: initial MISS, small move HIT, large move MISS
    DeviceGeom dg_off = calc_off.stage(batch);
    if (!dg_off.staged) {
      std::cerr << "[FAIL] stage() did not set staged=true\n";
      ok = false;
    }
    check_dev_parity(calc_off, "dev_off step0(miss)", batch, dg_off);

    // Small move within Verlet skin (0.05 A -> HIT)
    batch[0].positions[0] += 0.05;
    batch[1].positions[3] -= 0.03;
    {
      auto hp = Kokkos::create_mirror_view_and_copy(HostSpace(), dg_off.pos);
      hp(0, 0) += 0.05;
      hp(7, 0) -= 0.03;
      Kokkos::deep_copy(dg_off.pos, hp);
    }
    check_dev_parity(calc_off, "dev_off step1(hit)", batch, dg_off);

    // Large move exceeding Verlet skin (0.8 A in z -> MISS, no atom collision)
    batch[0].positions[2] += 0.8;
    {
      auto hp = Kokkos::create_mirror_view_and_copy(HostSpace(), dg_off.pos);
      hp(0, 2) += 0.8;
      Kokkos::deep_copy(dg_off.pos, hp);
    }
    check_dev_parity(calc_off, "dev_off step2(rebuild)", batch, dg_off);

    // Check per_atom_energy sum == energy on non-polar MACE
    auto r_pa = calc_off.compute(batch[0], false);
    double pa_sum = 0.0;
    for (double v : r_pa.per_atom_energy) pa_sum += v;
    ok &= check_near("per_atom_energy sum == energy", pa_sum, r_pa.energy[0], kTolE);

    // PolarMACE: device parity on mixed periodic + open batch
    DeviceGeom dg_pol = calc_pol.stage(batch);
    check_dev_parity(calc_pol, "dev_pol step0", batch, dg_pol);
    batch[0].positions[1] += 0.04;
    {
      auto hp = Kokkos::create_mirror_view_and_copy(HostSpace(), dg_pol.pos);
      hp(0, 1) += 0.04;
      Kokkos::deep_copy(dg_pol.pos, hp);
    }
    check_dev_parity(calc_pol, "dev_pol step1(hit)", batch, dg_pol);

    // 5. External EdgeListView injection parity (LAMMPS pair_style_kokkos integration API)
    {
      System mol;
      mol.n_atoms = 3;
      mol.atomic_numbers = {8, 1, 1};
      mol.positions = {0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0};
      mol.pbc = {false, false, false};

      DeviceGeom dg = calc_off.stage({mol});
      std::vector<int> esrc, edst, soff(4, 0);
      std::vector<double> evec, edist;
      const double rmax = calc_off.cutoff();
      for (int i = 0; i < 3; ++i) {
        soff[i] = static_cast<int>(esrc.size());
        for (int j = 0; j < 3; ++j) {
          if (i == j) continue;
          const double dx = mol.positions[3 * j + 0] - mol.positions[3 * i + 0];
          const double dy = mol.positions[3 * j + 1] - mol.positions[3 * i + 1];
          const double dz = mol.positions[3 * j + 2] - mol.positions[3 * i + 2];
          const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (r <= rmax) {
            esrc.push_back(i);
            edst.push_back(j);
            evec.push_back(dx); evec.push_back(dy); evec.push_back(dz);
            edist.push_back(r);
          }
        }
      }
      soff[3] = static_cast<int>(esrc.size());
      const int E = soff[3];
      dg.edges.provided = true;
      dg.edges.n_edges = E;
      dg.edges.edge_src = IView1D("t:esrc", E);
      dg.edges.edge_dst = IView1D("t:edst", E);
      dg.edges.edge_vec = RView2D("t:evec", E, 3);
      dg.edges.edge_dist = RView1D("t:edist", E);
      dg.edges.src_offsets = IView1D("t:soff", 4);
      auto h_es = Kokkos::create_mirror_view(dg.edges.edge_src);
      auto h_ed = Kokkos::create_mirror_view(dg.edges.edge_dst);
      auto h_ev = Kokkos::create_mirror_view(dg.edges.edge_vec);
      auto h_er = Kokkos::create_mirror_view(dg.edges.edge_dist);
      auto h_so = Kokkos::create_mirror_view(dg.edges.src_offsets);
      for (int e = 0; e < E; ++e) {
        h_es(e) = esrc[e]; h_ed(e) = edst[e]; h_er(e) = edist[e];
        for (int d = 0; d < 3; ++d) h_ev(e, d) = evec[3 * e + d];
      }
      for (int i = 0; i < 4; ++i) h_so(i) = soff[i];
      Kokkos::deep_copy(dg.edges.edge_src, h_es);
      Kokkos::deep_copy(dg.edges.edge_dst, h_ed);
      Kokkos::deep_copy(dg.edges.edge_vec, h_ev);
      Kokkos::deep_copy(dg.edges.edge_dist, h_er);
      Kokkos::deep_copy(dg.edges.src_offsets, h_so);

      check_dev_parity(calc_off, "EdgeListView injection", {mol}, dg);
    }
  }

  // 6. workspace_bytes() and release_workspace()
  {
    if (calc_off.workspace_bytes() == 0) {
      std::cerr << "[FAIL] workspace_bytes() expected > 0 after compute\n";
      ok = false;
    }
    calc_off.release_workspace();
    if (calc_off.workspace_bytes() != 0) {
      std::cerr << "[FAIL] workspace_bytes() expected 0 after release_workspace()\n";
      ok = false;
    }
  }

  if (ok) {
    std::cout << "[PASS] All edge-case, device-API, & EdgeListView tests passed!\n";
    return 0;
  }
  return 1;
}
