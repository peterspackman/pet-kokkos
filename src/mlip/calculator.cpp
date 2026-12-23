#include "mlip/calculator.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#include "pet/d3.hpp"
#endif

#if defined(MLIP_HAVE_MACE)
#include "mace_polar/calculator.hpp"
#endif

namespace mlip {

namespace {

double cell_volume(const std::array<double, 9>& c) {
  const double bx = c[4] * c[8] - c[5] * c[7];
  const double by = c[5] * c[6] - c[3] * c[8];
  const double bz = c[3] * c[7] - c[4] * c[6];
  return std::fabs(c[0] * bx + c[1] * by + c[2] * bz);
}

void resolve_model_paths(const std::string& spec, std::string& json_out, std::string& st_out) {
  namespace fs = std::filesystem;
  const fs::path p_json = spec + ".json";
  const fs::path p_st = spec + ".safetensors";
  if (fs::exists(p_json) && fs::exists(p_st)) {
    json_out = p_json.string();
    st_out = p_st.string();
    return;
  }
  if (spec.size() > 5 && spec.substr(spec.size() - 5) == ".json") {
    const std::string base = spec.substr(0, spec.size() - 5);
    if (fs::exists(spec) && fs::exists(base + ".safetensors")) {
      json_out = spec;
      st_out = base + ".safetensors";
      return;
    }
  }
#if defined(MLIP_HAVE_PET)
  pet::resolve_model(spec, json_out, st_out);
  return;
#else
  throw std::runtime_error("mlip: could not find model files '" + p_json.string() + "' and '" +
                           p_st.string() + "'");
#endif
}

#if defined(MLIP_HAVE_PET)
pet::D3Settings make_d3_settings(const D3Options& d) {
  auto s = pet::D3Settings::functional(d.functional, pet::d3_damping(d.damping), d.atm);
  s.cutoffs.pair = d.pair_cutoff;
  s.cutoffs.cn = d.cn_cutoff;
  s.cutoffs.atm = d.atm_cutoff;
  s.cutoffs.pair_taper = d.taper;
  s.cutoffs.cn_taper = d.taper;
  s.cutoffs.atm_taper = d.taper;
  s.cutoffs.tail = d.tail;
  if (!d.precision.empty()) s.precision = pet::d3_precision(d.precision);
  return s;
}
#endif

}  // namespace

Architecture detect_architecture(const std::string& json_path) {
  std::ifstream in(json_path);
  if (!in) throw std::runtime_error("mlip: cannot open model JSON '" + json_path + "'");
  const auto j = nlohmann::json::parse(in);

  if (j.contains("architecture") && j.at("architecture").is_string()) {
    const std::string arch = j.at("architecture").get<std::string>();
    if (arch == "pet") return Architecture::PET;
    if (arch == "mace") return Architecture::MACE;
    if (arch == "mace-polar" || arch == "polar_mace") return Architecture::PolarMACE;
  }
  if (j.contains("format") && j.at("format").is_string() &&
      j.at("format").get<std::string>() == "mace-polar-kokkos") {
    const bool has_polar =
        j.contains("has_polar") ? j.at("has_polar").get<bool>() : j.contains("polar");
    return has_polar ? Architecture::PolarMACE : Architecture::MACE;
  }
  if (j.contains("hypers") && j.at("hypers").is_object() && j.at("hypers").contains("d_pet")) {
    return Architecture::PET;
  }
  if (j.contains("num_interactions") && j.contains("interactions")) {
    const bool has_polar =
        j.contains("has_polar") ? j.at("has_polar").get<bool>() : j.contains("polar");
    return has_polar ? Architecture::PolarMACE : Architecture::MACE;
  }
  throw std::runtime_error("mlip: unable to detect architecture from '" + json_path + "'");
}

struct Calculator::Impl {
  Architecture arch = Architecture::Auto;
#if defined(MLIP_HAVE_PET)
  std::unique_ptr<pet::Calculator> pet_calc;
  mutable RView2D pet_neg_virial;
  std::unique_ptr<pet::D3> mace_d3;
  IView1D mace_ztab;
#endif
#if defined(MLIP_HAVE_MACE)
  std::unique_ptr<mace_polar::Calculator> mace_calc;
#endif
};

Calculator::Calculator(const std::string& json_path, const std::string& safetensors_path,
                       Options opts)
    : impl_(std::make_unique<Impl>()) {
  const Architecture detected = detect_architecture(json_path);
  const Architecture target =
      (opts.architecture == Architecture::Auto) ? detected : opts.architecture;
  impl_->arch = target;

  if (target == Architecture::PET) {
#if defined(MLIP_HAVE_PET)
    pet::Options po;
    po.device_neighbors = opts.device_neighbors;
    if (opts.cache_neighbors.has_value()) po.cache_neighbors = *opts.cache_neighbors;
    po.graphs = opts.graphs;
    po.non_conservative = opts.non_conservative;
    po.smooth_cutoff = opts.smooth_cutoff;
    if (opts.gemm.has_value()) {
      switch (*opts.gemm) {
        case GemmMode::Native: po.gemm = pet::GemmMode::Native; break;
        case GemmMode::TF32:   po.gemm = pet::GemmMode::TF32; break;
        case GemmMode::BF16:   po.gemm = pet::GemmMode::BF16; break;
        case GemmMode::FP16:   po.gemm = pet::GemmMode::FP16; break;
        case GemmMode::TF32x3: po.gemm = pet::GemmMode::TF32x3; break;
        case GemmMode::FP8:    po.gemm = pet::GemmMode::FP8; break;
        case GemmMode::Ozaki:  po.gemm = pet::GemmMode::Ozaki; break;
      }
    }
    if (opts.attention.has_value()) {
      switch (*opts.attention) {
        case AttentionMode::Native: po.attention = pet::AttentionMode::Native; break;
        case AttentionMode::TF32:   po.attention = pet::AttentionMode::TF32; break;
        case AttentionMode::TF32x3: po.attention = pet::AttentionMode::TF32x3; break;
        case AttentionMode::FP16:   po.attention = pet::AttentionMode::FP16; break;
      }
    }
    if (opts.d3.has_value()) {
      po.d3 = make_d3_settings(*opts.d3);
    }
    impl_->pet_calc = std::make_unique<pet::Calculator>(json_path, safetensors_path, po);
#else
    throw std::runtime_error(
        "mlip: model '" + json_path + "' requires PET support, but mlip-kokkos was built with MLIP_ENABLE_PET=OFF");
#endif
  } else if (target == Architecture::MACE || target == Architecture::PolarMACE) {
#if defined(MLIP_HAVE_MACE)
    mace_polar::Options mo;
    if (opts.cache_neighbors.has_value()) mo.cache_neighbors = *opts.cache_neighbors;
    mo.neighbor_skin = opts.neighbor_skin;
    if (opts.gemm.has_value()) {
      switch (*opts.gemm) {
        case GemmMode::Native: mo.gemm = mace_polar::GemmMode::Native; break;
        case GemmMode::TF32:   mo.gemm = mace_polar::GemmMode::TF32; break;
        case GemmMode::BF16:   mo.gemm = mace_polar::GemmMode::BF16; break;
        case GemmMode::FP16:   mo.gemm = mace_polar::GemmMode::FP16; break;
        default:               mo.gemm = mace_polar::GemmMode::Native; break;
      }
    }
    impl_->mace_calc = std::make_unique<mace_polar::Calculator>(json_path, safetensors_path, mo);
    // Keep exact PolarMACE vs MACE distinction from loaded model config
    impl_->arch = impl_->mace_calc->model().has_polar ? Architecture::PolarMACE : Architecture::MACE;
    if (opts.d3.has_value()) {
#if defined(MLIP_HAVE_PET)
      impl_->mace_d3 = std::make_unique<pet::D3>(make_d3_settings(*opts.d3));
      impl_->mace_ztab = upload_int1("mlip:mace_ztab", impl_->mace_calc->model().atomic_numbers);
#else
      throw std::runtime_error(
          "mlip: Options::d3 requires MLIP_ENABLE_PET=ON in this build");
#endif
    }
#else
    throw std::runtime_error(
        "mlip: model '" + json_path + "' requires MACE support, but mlip-kokkos was built with MLIP_ENABLE_MACE=OFF");
#endif
  } else {
    throw std::runtime_error("mlip: unsupported architecture");
  }
}

Calculator::Calculator(const std::string& model_spec, Options opts) {
  std::string json_path, st_path;
  resolve_model_paths(model_spec, json_path, st_path);
  *this = Calculator(json_path, st_path, std::move(opts));
}

Calculator::~Calculator() = default;
Calculator::Calculator(Calculator&&) noexcept = default;
Calculator& Calculator::operator=(Calculator&&) noexcept = default;

Results Calculator::compute(const System& system, bool compute_forces) const {
  return compute(std::vector<System>{system}, compute_forces);
}

Results Calculator::compute(const std::vector<System>& systems, bool compute_forces) const {
  Results out;
  const int B = static_cast<int>(systems.size());
  if (B == 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    std::vector<pet::System> psys;
    psys.reserve(B);
    for (const auto& s : systems) {
      pet::System p;
      p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      p.atomic_numbers = s.atomic_numbers;
      p.positions = s.positions;
      p.cell = s.cell;
      p.pbc = s.pbc;
      p.charge = static_cast<int>(std::llround(s.total_charge));
      p.spin_multiplicity = static_cast<int>(std::llround(s.total_spin));
      psys.push_back(std::move(p));
    }
    const pet::Results pr =
        (B == 1) ? impl_->pet_calc->compute(psys[0], compute_forces)
                 : impl_->pet_calc->compute(psys, compute_forces);

    out.energy = pr.energy;
    out.per_atom_energy = pr.per_atom_energy;
    out.interaction_energy = pr.energy;
    out.electrostatic_energy.assign(B, 0.0);
    out.electron_energy.assign(B, 0.0);
    out.forces = pr.forces;
    out.n_atoms = pr.n_atoms;

    if (compute_forces && static_cast<int>(pr.virial.size()) == B * 6) {
      // pet::Results::virial is +V * stress = +dE/d(strain) in Voigt [xx, yy, zz, xy, xz, yz].
      out.dEdstrain = pr.virial;
      out.virial.resize(std::size_t(B) * 6, 0.0);
      out.stress_ase_voigt.resize(std::size_t(B) * 6, 0.0);
      for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 6; ++k) out.virial[std::size_t(b) * 6 + k] = -out.dEdstrain[std::size_t(b) * 6 + k];
        const bool any_pbc = systems[b].pbc[0] || systems[b].pbc[1] || systems[b].pbc[2];
        const double vol = any_pbc ? cell_volume(systems[b].cell) : 0.0;
        if (vol > 1e-12) {
          const double inv_v = 1.0 / vol;
          const double* d = &out.dEdstrain[std::size_t(b) * 6];
          double* st = &out.stress_ase_voigt[std::size_t(b) * 6];
          // Voigt [xx, yy, zz, xy, xz, yz] -> ASE Voigt [xx, yy, zz, yz, xz, xy]
          st[0] = d[0] * inv_v;
          st[1] = d[1] * inv_v;
          st[2] = d[2] * inv_v;
          st[3] = d[5] * inv_v;
          st[4] = d[4] * inv_v;
          st[5] = d[3] * inv_v;
        }
      }
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    std::vector<mace_polar::System> msys;
    msys.reserve(B);
    for (const auto& s : systems) {
      mace_polar::System m;
      m.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      m.atomic_numbers = s.atomic_numbers;
      m.positions = s.positions;
      m.cell = s.cell;
      m.pbc = s.pbc;
      m.total_charge = s.total_charge;
      m.total_spin = s.total_spin;
      m.external_field = s.external_field;
      msys.push_back(std::move(m));
    }
    mace_polar::Results mr = impl_->mace_calc->compute(msys, compute_forces);
    out.energy = std::move(mr.energy);
    out.per_atom_energy = std::move(mr.per_atom_energy);
    out.interaction_energy = std::move(mr.interaction_energy);
    out.electrostatic_energy = std::move(mr.electrostatic_energy);
    out.electron_energy = std::move(mr.electron_energy);
    out.forces = std::move(mr.forces);
    out.dEdstrain = std::move(mr.dEdstrain);
    out.virial = std::move(mr.virial);
    out.stress_ase_voigt = std::move(mr.stress_ase_voigt);
    out.charges = std::move(mr.charges);
    out.spins = std::move(mr.spins);
    out.dipole = std::move(mr.dipole);
    out.n_atoms = std::move(mr.n_atoms);
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) {
      std::vector<pet::System> psys;
      psys.reserve(B);
      for (const auto& s : systems) {
        pet::System p;
        p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
        p.atomic_numbers = s.atomic_numbers;
        p.positions = s.positions;
        p.cell = s.cell;
        p.pbc = s.pbc;
        psys.push_back(std::move(p));
      }
      const pet::Results d3r = impl_->mace_d3->compute(psys, compute_forces);
      for (int b = 0; b < B; ++b) {
        out.energy[b] += d3r.energy[b];
        if (b < static_cast<int>(out.interaction_energy.size())) out.interaction_energy[b] += d3r.energy[b];
      }
      if (out.per_atom_energy.size() == d3r.per_atom_energy.size()) {
        for (std::size_t i = 0; i < d3r.per_atom_energy.size(); ++i)
          out.per_atom_energy[i] += d3r.per_atom_energy[i];
      }
      if (compute_forces) {
        for (std::size_t i = 0; i < d3r.forces.size(); ++i) out.forces[i] += d3r.forces[i];
        for (int b = 0; b < B; ++b) {
          for (int k = 0; k < 6; ++k) {
            out.dEdstrain[std::size_t(b) * 6 + k] += d3r.virial[std::size_t(b) * 6 + k];
            out.virial[std::size_t(b) * 6 + k] = -out.dEdstrain[std::size_t(b) * 6 + k];
          }
          const bool any_pbc = systems[b].pbc[0] || systems[b].pbc[1] || systems[b].pbc[2];
          const double vol = any_pbc ? cell_volume(systems[b].cell) : 0.0;
          if (vol > 1e-12) {
            const double inv_v = 1.0 / vol;
            const double* d = &out.dEdstrain[std::size_t(b) * 6];
            double* st = &out.stress_ase_voigt[std::size_t(b) * 6];
            st[0] = d[0] * inv_v;
            st[1] = d[1] * inv_v;
            st[2] = d[2] * inv_v;
            st[3] = d[5] * inv_v;
            st[4] = d[4] * inv_v;
            st[5] = d[3] * inv_v;
          }
        }
      }
    }
#endif
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

DeviceGeom Calculator::stage(const std::vector<System>& systems) const {
  DeviceGeom out;
  const int B = static_cast<int>(systems.size());
  if (B == 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    std::vector<pet::System> psys;
    psys.reserve(B);
    for (const auto& s : systems) {
      pet::System p;
      p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      p.atomic_numbers = s.atomic_numbers;
      p.positions = s.positions;
      p.cell = s.cell;
      p.pbc = s.pbc;
      p.charge = static_cast<int>(std::llround(s.total_charge));
      p.spin_multiplicity = static_cast<int>(std::llround(s.total_spin));
      psys.push_back(std::move(p));
    }
    pet::DeviceGeom pg = impl_->pet_calc->stage(psys);
    out.pos = pg.pos;
    out.sid = pg.sid;
    out.spec = pg.spec;
    out.soff = pg.soff;
    out.scnt = pg.scnt;
    out.sper = pg.sper;
    out.scell = pg.scell;
    out.int_charge = pg.charge;
    out.int_spin = pg.spin;
    out.staged = pg.staged;
    out.Ntot = pg.Ntot;
    out.B = pg.B;
    out.is_staged = true;
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    std::vector<mace_polar::System> msys;
    msys.reserve(B);
    for (const auto& s : systems) {
      mace_polar::System m;
      m.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      m.atomic_numbers = s.atomic_numbers;
      m.positions = s.positions;
      m.cell = s.cell;
      m.pbc = s.pbc;
      m.total_charge = s.total_charge;
      m.total_spin = s.total_spin;
      m.external_field = s.external_field;
      msys.push_back(std::move(m));
    }
    mace_polar::DeviceGeom mg = impl_->mace_calc->stage(msys);
    out.pos = mg.pos;
    out.sid = mg.sid;
    out.spec = mg.spec;
    out.soff = mg.soff;
    out.scnt = mg.scnt;
    out.sper = mg.sper;
    out.scell = mg.scell;
    out.charge = mg.charge;
    out.spin = mg.spin;
    out.ext_field = mg.ext_field;
    out.Ntot = mg.Ntot;
    out.B = mg.B;
    out.is_staged = mg.staged;
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

DeviceResults Calculator::compute_device(const DeviceGeom& geom, bool compute_forces) const {
  DeviceResults out;
  if (geom.B <= 0 || geom.Ntot <= 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    pet::DeviceGeom pg;
    pg.pos = geom.pos;
    pg.sid = geom.sid;
    pg.spec = geom.spec;
    pg.soff = geom.soff;
    pg.scnt = geom.scnt;
    pg.sper = geom.sper;
    pg.scell = geom.scell;
    pg.charge = geom.int_charge;
    pg.spin = geom.int_spin;
    pg.staged = geom.staged;
    pg.Ntot = geom.Ntot;
    pg.B = geom.B;
    pet::BatchResult pr = impl_->pet_calc->compute_device(pg, compute_forces);
    out.energy = pr.energy;
    out.per_atom_energy = pr.per_atom;
    out.forces = pr.forces;
    out.dEdstrain = pr.virial;  // pet::BatchResult::virial is +V * stress = +dE/d(strain)
    if (compute_forces && pr.virial.extent(0) >= static_cast<std::size_t>(geom.B)) {
      if (static_cast<int>(impl_->pet_neg_virial.extent(0)) < geom.B) {
        impl_->pet_neg_virial =
            RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:pet_virial"), geom.B, 6);
      }
      auto dst = Kokkos::subview(impl_->pet_neg_virial, std::make_pair(0, geom.B), Kokkos::ALL);
      auto src = pr.virial;
      Kokkos::parallel_for(
          "mlip:neg_virial",
          Kokkos::RangePolicy<ExecSpace>(0, geom.B * 6),
          KOKKOS_LAMBDA(int idx) {
            const int b = idx / 6;
            const int k = idx % 6;
            dst(b, k) = -src(b, k);
          });
      out.virial = dst;
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    mace_polar::DeviceGeom mg;
    mg.pos = geom.pos;
    mg.sid = geom.sid;
    mg.spec = geom.spec;
    mg.soff = geom.soff;
    mg.scnt = geom.scnt;
    mg.sper = geom.sper;
    mg.scell = geom.scell;
    mg.charge = geom.charge;
    mg.spin = geom.spin;
    mg.ext_field = geom.ext_field;
    mg.edges.edge_src = geom.edges.edge_src;
    mg.edges.edge_dst = geom.edges.edge_dst;
    mg.edges.edge_vec = geom.edges.edge_vec;
    mg.edges.edge_dist = geom.edges.edge_dist;
    mg.edges.src_offsets = geom.edges.src_offsets;
    mg.edges.dst_offsets = geom.edges.dst_offsets;
    mg.edges.dst_edges = geom.edges.dst_edges;
    mg.edges.n_edges = geom.edges.n_edges;
    mg.edges.provided = geom.edges.provided;
    mg.Ntot = geom.Ntot;
    mg.B = geom.B;
    mg.staged = geom.is_staged;

    mace_polar::DeviceResults mr = impl_->mace_calc->compute_device(mg, compute_forces);
    out.energy = mr.energy;
    out.per_atom_energy = mr.per_atom_energy;
    out.forces = mr.forces;
    out.dEdstrain = mr.dEdstrain;
    out.virial = mr.virial;
    out.charges = mr.charges;
    out.dipole = mr.dipole;
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) {
      pet::D3::Atoms at;
      at.pos = geom.pos;
      at.type = geom.spec;
      at.ztab = impl_->mace_ztab;
      at.sid = geom.sid;
      at.soff = geom.soff;
      at.scnt = geom.scnt;
      at.sper = geom.sper;
      at.scell = geom.scell;
      at.N = geom.Ntot;
      at.B = geom.B;
      const pet::D3::Out d3o = impl_->mace_d3->evaluate(at, compute_forces, false);
      auto e = out.energy;
      auto d3e = d3o.energy;
      Kokkos::parallel_for(
          "mlip:add_d3_e", RangePolicy(0, geom.B),
          KOKKOS_LAMBDA(int b) { e(b) += static_cast<Real>(d3e(b)); });
      if (out.per_atom_energy.extent(0) >= static_cast<std::size_t>(geom.Ntot)) {
        auto ea = out.per_atom_energy;
        auto d3ea = d3o.per_atom;
        Kokkos::parallel_for(
            "mlip:add_d3_ea", RangePolicy(0, geom.Ntot),
            KOKKOS_LAMBDA(int i) { ea(i) += static_cast<Real>(d3ea(i)); });
      }
      if (compute_forces) {
        auto f = out.forces;
        auto d3f = d3o.forces;
        Kokkos::parallel_for(
            "mlip:add_d3_f", RangePolicy(0, geom.Ntot * 3), KOKKOS_LAMBDA(int idx) {
              const int i = idx / 3, d = idx % 3;
              f(i, d) += static_cast<Real>(d3f(i, d));
            });
        auto ds = out.dEdstrain;
        auto v = out.virial;
        auto d3v = d3o.virial;
        Kokkos::parallel_for(
            "mlip:add_d3_v", RangePolicy(0, geom.B * 6), KOKKOS_LAMBDA(int idx) {
              const int b = idx / 6, k = idx % 6;
              const Real dv = static_cast<Real>(d3v(b, k));
              ds(b, k) += dv;
              v(b, k) = -ds(b, k);
            });
      }
    }
#endif
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

Architecture Calculator::architecture() const { return impl_->arch; }

double Calculator::cutoff() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->cutoff();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->cutoff();
#endif
  return 0.0;
}

std::vector<int> Calculator::atomic_types() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->atomic_types();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->model().atomic_numbers;
#endif
  return {};
}

bool Calculator::supports(int atomic_number) const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->supports(atomic_number);
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    const auto& zs = impl_->mace_calc->model().atomic_numbers;
    return std::find(zs.begin(), zs.end(), atomic_number) != zs.end();
  }
#endif
  return false;
}

std::size_t Calculator::workspace_bytes() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->workspace_bytes();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->workspace_bytes();
#endif
  return 0;
}

std::vector<std::pair<std::string, std::size_t>> Calculator::workspace_breakdown() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->workspace_breakdown();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->workspace_breakdown();
#endif
  return {};
}

void Calculator::release_workspace() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) impl_->pet_neg_virial = RView2D();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) impl_->mace_calc->release_workspace();
#endif
}

#if defined(MLIP_HAVE_PET)
pet::Calculator* Calculator::as_pet() const { return impl_->pet_calc.get(); }
#endif

#if defined(MLIP_HAVE_MACE)
mace_polar::Calculator* Calculator::as_mace() const { return impl_->mace_calc.get(); }
#endif

#if defined(MLIP_HAVE_PET)
pet::D3Settings make_d3_settings(const D3Options& d) {
  auto s = pet::D3Settings::functional(d.functional, pet::d3_damping(d.damping), d.atm);
  s.cutoffs.pair = d.pair_cutoff;
  s.cutoffs.cn = d.cn_cutoff;
  s.cutoffs.atm = d.atm_cutoff;
  s.cutoffs.pair_taper = d.taper;
  s.cutoffs.cn_taper = d.taper;
  s.cutoffs.atm_taper = d.taper;
  s.cutoffs.tail = d.tail;
  if (!d.precision.empty()) s.precision = pet::d3_precision(d.precision);
  return s;
}
#endif

}  // namespace mlip
