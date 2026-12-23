/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#ifndef LMP_MLIP_MACE_BRIDGE_H
#define LMP_MLIP_MACE_BRIDGE_H

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "update.h"
#include "utils.h"

#include "mlip/mlip.hpp"

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#endif

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace LAMMPS_NS {

// Shared MACE / MACE-POLAR (+ optional DFT-D3) bridge used by both PairMLIP
// (host) and PairMLIPKokkos (device-resident zero-host-copy).
struct MlipMaceBridge {
  bool active = false;
  std::unique_ptr<mlip::Calculator> calc;
  double cutoff = 0.0;
  std::vector<int> type_z;     // [ntypes + 1] atomic number
  std::vector<int> type_spec;  // [ntypes + 1] model species index
  double total_charge = 0.0;
  double total_spin = 1.0;
  std::array<double, 3> ext_field = {0.0, 0.0, 0.0};

  // Persistent device-resident geometry for PairMLIPKokkos (reallocated only when nlocal changes).
  mlip::DeviceGeom dev_geom;
  mlip::IView1D d_type_spec;
  int dev_nlocal = -1;

  static void ensure_kokkos()
  {
    if (Kokkos::is_initialized()) return;
    Kokkos::initialize(Kokkos::InitializationSettings().set_map_device_id_by("mpi_rank"));
    std::atexit([] {
      if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
    });
  }

  static bool resolve_spec(const std::string &spec, std::string &json_out, std::string &st_out)
  {
    namespace fs = std::filesystem;
    auto check = [&](const fs::path &p) {
      const fs::path j = p.string() + ".json";
      const fs::path w = p.string() + ".safetensors";
      if (fs::exists(j) && fs::exists(w)) {
        json_out = j.string();
        st_out = w.string();
        return true;
      }
      return false;
    };
    if (check(spec)) return true;
    if (spec.size() > 5 && spec.substr(spec.size() - 5) == ".json") {
      const std::string base = spec.substr(0, spec.size() - 5);
      if (fs::exists(spec) && fs::exists(base + ".safetensors")) {
        json_out = spec;
        st_out = base + ".safetensors";
        return true;
      }
    }
    if (const char *env = std::getenv("MLIP_MODEL_DIR"); env && *env) {
      std::string s(env);
      std::size_t pos = 0;
      while (pos <= s.size()) {
        const std::size_t sep = s.find(':', pos);
        const std::string dir = s.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos);
        if (!dir.empty() && check(fs::path(dir) / spec)) return true;
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
    }
#if defined(MLIP_HAVE_PET)
    for (const auto &dir : pet::model_search_dirs()) {
      if (check(fs::path(dir) / spec)) return true;
    }
    try {
      pet::resolve_model(spec, json_out, st_out);
      return true;
    } catch (const std::exception &) {
    }
#endif
    return false;
  }

  // Returns true if arg[0] is a PET checkpoint (caller should delegate to PairPET).
  static bool is_pet_model(LAMMPS *lmp, const char *spec, std::string &json_out, std::string &st_out)
  {
    if (!resolve_spec(spec, json_out, st_out)) {
      lmp->error->all(FLERR, "pair_style mlip: model '{}' not found", spec);
    }
    const auto arch = mlip::detect_architecture(json_out);
    return arch == mlip::Architecture::PET;
  }

  void settings(LAMMPS *lmp, const std::string &json_path, const std::string &st_path, int narg, char **arg)
  {
    active = true;
    mlip::Options opts;
    opts.cache_neighbors = true;

    std::string d3_func, d3_damp = "bj", d3_prec;
    bool d3_atm = false, d3_tail = true;
    double d3_cut = 12.0, d3_cn = 8.0, d3_atm_cut = 8.0, d3_taper = 2.0;

    auto yes = [&](const std::string &key, const std::string &val) {
      if (val == "yes") return true;
      if (val == "no") return false;
      lmp->error->all(FLERR, "Illegal pair_style mlip keyword: {} {} (yes or no)", key, val);
      return false;
    };

    int k = 1;
    while (k < narg) {
      const std::string key = arg[k];
      if (key == "efield") {
        if (k + 3 >= narg) lmp->error->all(FLERR, "pair_style mlip: efield requires 3 values (Ex Ey Ez in V/A)");
        ext_field[0] = utils::numeric(FLERR, arg[k + 1], false, lmp);
        ext_field[1] = utils::numeric(FLERR, arg[k + 2], false, lmp);
        ext_field[2] = utils::numeric(FLERR, arg[k + 3], false, lmp);
        k += 4;
        continue;
      }
      if (k + 1 >= narg) lmp->error->all(FLERR, "Illegal pair_style mlip keyword: {} (missing value)", key);
      const std::string val = arg[k + 1];
      if (key == "charge") total_charge = utils::numeric(FLERR, val, false, lmp);
      else if (key == "spin") total_spin = utils::numeric(FLERR, val, false, lmp);
      else if (key == "skin") opts.neighbor_skin = utils::numeric(FLERR, val, false, lmp);
      else if (key == "gemm") {
        if (val == "native") opts.gemm = mlip::GemmMode::Native;
        else if (val == "tf32") opts.gemm = mlip::GemmMode::TF32;
        else if (val == "bf16") opts.gemm = mlip::GemmMode::BF16;
        else if (val == "fp16") opts.gemm = mlip::GemmMode::FP16;
        else lmp->error->all(FLERR, "pair_style mlip: unknown gemm mode '{}'", val);
      } else if (key == "d3") d3_func = val;
      else if (key == "d3_damping") d3_damp = val;
      else if (key == "d3_atm") d3_atm = yes(key, val);
      else if (key == "d3_tail") d3_tail = yes(key, val);
      else if (key == "d3_precision") d3_prec = val;
      else if (key == "d3_cutoff") d3_cut = utils::numeric(FLERR, val, false, lmp);
      else if (key == "d3_cn_cutoff") d3_cn = utils::numeric(FLERR, val, false, lmp);
      else if (key == "d3_atm_cutoff") d3_atm_cut = utils::numeric(FLERR, val, false, lmp);
      else if (key == "d3_taper") d3_taper = utils::numeric(FLERR, val, false, lmp);
      else lmp->error->all(FLERR, "Illegal pair_style mlip keyword: {} {}", key, val);
      k += 2;
    }

    if (lmp->comm->nprocs > 1) {
      lmp->error->all(FLERR, "pair_style mlip: MACE/PolarMACE currently requires 1 MPI rank");
    }

    if (!d3_func.empty()) {
      mlip::D3Options d3;
      d3.functional = d3_func;
      d3.damping = d3_damp;
      d3.atm = d3_atm;
      d3.tail = d3_tail;
      d3.pair_cutoff = d3_cut;
      d3.cn_cutoff = d3_cn;
      d3.atm_cutoff = d3_atm_cut;
      d3.taper = d3_taper;
      d3.precision = d3_prec;
      opts.d3 = d3;
    }

    ensure_kokkos();
    try {
      calc = std::make_unique<mlip::Calculator>(json_path, st_path, opts);
    } catch (const std::exception &e) {
      lmp->error->all(FLERR, "pair_style mlip: {}", e.what());
    }
    cutoff = calc->cutoff();
    if (lmp->comm->me == 0) {
      utils::logmesg(lmp, "pair_style mlip: loaded {} (cutoff {:.4g} A){}\n",
                     mlip::architecture_name(calc->architecture()), cutoff,
                     d3_func.empty() ? "" : (" + D3(" + d3_func + ")"));
    }
  }

  void coeff(LAMMPS *lmp, int narg, char **arg)
  {
    const int n = lmp->atom->ntypes;
    if (narg != 2 + n)
      lmp->error->all(FLERR, "Incorrect args for pair coefficients: pair_coeff * * followed by {} elements", n);
    if (std::strcmp(arg[0], "*") != 0 || std::strcmp(arg[1], "*") != 0)
      lmp->error->all(FLERR, "Incorrect args for pair coefficients: pair_style mlip takes pair_coeff * *");

    const auto types = calc->atomic_types();
    type_z.assign(n + 1, 0);
    type_spec.assign(n + 1, -1);
    for (int t = 1; t <= n; ++t) {
      const int zt = mlip::element_number(arg[1 + t]);
      auto it = std::find(types.begin(), types.end(), zt);
      if (zt == 0 || it == types.end())
        lmp->error->all(FLERR, "pair_style mlip: model does not support element '{}'", arg[1 + t]);
      type_z[t] = zt;
      type_spec[t] = static_cast<int>(it - types.begin());
    }
    d_type_spec = mlip::IView1D();
  }

  void init_style(LAMMPS *lmp)
  {
    if (std::strcmp(lmp->update->unit_style, "metal") != 0)
      lmp->error->all(FLERR, "Pair style mlip requires metal units");
    dev_nlocal = -1;
  }

  static void cell_rows(const Domain *domain, double cell[9])
  {
    const double *h = domain->h;
    const double c[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
    std::copy(c, c + 9, cell);
  }

  void compute_host(LAMMPS *lmp, bool eflag_global, bool eflag_atom, bool vflag_global, bool forces,
                    double &eng_vdwl, double *eatom, double virial[6])
  {
    const int nlocal = lmp->atom->nlocal;
    double **x = lmp->atom->x;
    double **f = lmp->atom->f;
    const int *type = lmp->atom->type;

    mlip::System sys;
    sys.n_atoms = nlocal;
    sys.atomic_numbers.resize(nlocal);
    sys.positions.resize(static_cast<std::size_t>(nlocal) * 3);
    for (int i = 0; i < nlocal; ++i) {
      sys.atomic_numbers[i] = type_z[type[i]];
      sys.positions[3 * i + 0] = x[i][0];
      sys.positions[3 * i + 1] = x[i][1];
      sys.positions[3 * i + 2] = x[i][2];
    }
    cell_rows(lmp->domain, sys.cell.data());
    sys.pbc = {lmp->domain->xperiodic != 0, lmp->domain->yperiodic != 0, lmp->domain->zperiodic != 0};
    sys.total_charge = total_charge;
    sys.total_spin = total_spin;
    sys.external_field = ext_field;

    mlip::Results r;
    try {
      r = calc->compute(sys, forces);
    } catch (const std::exception &e) {
      lmp->error->one(FLERR, "pair_style mlip: {}", e.what());
    }

    if (eflag_global) eng_vdwl += r.energy[0];
    if (eflag_atom && r.per_atom_energy.size() >= static_cast<std::size_t>(nlocal)) {
      for (int i = 0; i < nlocal; ++i) eatom[i] += r.per_atom_energy[i];
    }
    if (!forces) return;
    for (int i = 0; i < nlocal; ++i) {
      f[i][0] += r.forces[3 * i + 0];
      f[i][1] += r.forces[3 * i + 1];
      f[i][2] += r.forces[3 * i + 2];
    }
    if (vflag_global && r.virial.size() >= 6) {
      // mlip::Results::virial is already -dE/d(strain), matching LAMMPS's virial sign.
      for (int k = 0; k < 6; ++k) virial[k] += r.virial[k];
    }
  }
};

}    // namespace LAMMPS_NS

#endif
