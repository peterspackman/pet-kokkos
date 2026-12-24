// mlip_kk._core: unified PET, MACE, MACE-POLAR, and D3 bindings (nanobind).
//
// Inputs are host NumPy arrays; outputs are NumPy arrays owning their memory.
// Virial follows the pet_kokkos Python convention: W = +V * stress = +dE/d(strain)
// in symmetric Voigt order [xx, yy, zz, xy, xz, yz] so ASE stress is W[[0,1,2,5,4,3]] / V.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mlip/mlip.hpp"

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#include "pet/d3.hpp"
#include "pet/gemm.hpp"
#endif

#if defined(MLIP_HAVE_MACE)
#include "mace_polar/calculator.hpp"
#include "mace_polar/gemm.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

void start_kokkos() {
  if (Kokkos::is_finalized())
    throw std::runtime_error("mlip_kk: Kokkos was finalized already (is the interpreter shutting down?)");
  if (!Kokkos::is_initialized()) {
    Kokkos::InitializationSettings s;
    s.set_disable_warnings(true);
    Kokkos::initialize(s);
  }
}

void finalize_kokkos() {
  if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
}

template <class T>
nb::ndarray<nb::numpy, T> owned(std::vector<T> v, std::initializer_list<std::size_t> shape) {
  auto* p = new std::vector<T>(std::move(v));
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<T>*>(q); });
  return nb::ndarray<nb::numpy, T>(p->data(), shape, owner);
}

using Numbers = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Positions = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Cell = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Field3 = std::array<double, 3>;

mlip::System make_mlip_system(Numbers numbers, Positions positions, std::optional<Cell> cell,
                              std::array<bool, 3> pbc, double charge, double spin_multiplicity,
                              Field3 external_field) {
  const std::size_t n = numbers.shape(0);
  if (positions.shape(0) != n)
    throw std::invalid_argument("mlip_kk: numbers and positions differ in length");
  mlip::System s;
  s.n_atoms = static_cast<int>(n);
  s.atomic_numbers.assign(numbers.data(), numbers.data() + n);
  s.positions.assign(positions.data(), positions.data() + 3 * n);
  if (cell)
    for (int i = 0; i < 9; ++i) s.cell[i] = cell->data()[i];
  else if (pbc[0] || pbc[1] || pbc[2])
    throw std::invalid_argument("mlip_kk: a periodic system needs a cell");
  s.pbc = pbc;
  s.total_charge = charge;
  s.total_spin = spin_multiplicity;
  s.external_field = external_field;
  return s;
}

std::vector<std::string> search_dirs() {
  std::vector<std::string> dirs;
  auto push_env = [&](const char* env_name) {
    if (const char* e = std::getenv(env_name); e && *e) {
      std::string s(e);
      std::size_t pos = 0;
      while (pos <= s.size()) {
        const std::size_t sep = s.find(':', pos);
        const std::string item = s.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos);
        if (!item.empty()) dirs.push_back(item);
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
    }
  };
  push_env("MLIP_MODEL_DIR");
#if defined(MLIP_HAVE_PET)
  for (const auto& d : pet::model_search_dirs()) {
    if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) dirs.push_back(d);
  }
#else
  dirs.push_back("./models");
  dirs.push_back(".");
#endif
  return dirs;
}

bool resolve_spec(const std::string& spec, std::string& json_out, std::string& st_out) {
  namespace fs = std::filesystem;
  auto check_prefix = [&](const fs::path& prefix) {
    const fs::path j = prefix.string() + ".json";
    const fs::path w = prefix.string() + ".safetensors";
    if (fs::exists(j) && fs::exists(w)) {
      json_out = j.string();
      st_out = w.string();
      return true;
    }
    return false;
  };
  if (check_prefix(spec)) return true;
  if (spec.size() > 5 && spec.substr(spec.size() - 5) == ".json") {
    const std::string base = spec.substr(0, spec.size() - 5);
    if (fs::exists(spec) && fs::exists(base + ".safetensors")) {
      json_out = spec;
      st_out = base + ".safetensors";
      return true;
    }
  }
  for (const auto& dir : search_dirs()) {
    if (check_prefix(fs::path(dir) / spec)) return true;
  }
#if defined(MLIP_HAVE_PET)
  try {
    pet::resolve_model(spec, json_out, st_out);
    return true;
  } catch (const std::exception&) {
  }
#endif
  return false;
}

mlip::GemmMode parse_mlip_gemm(const std::string& s) {
  if (s == "native") return mlip::GemmMode::Native;
  if (s == "tf32") return mlip::GemmMode::TF32;
  if (s == "bf16") return mlip::GemmMode::BF16;
  if (s == "fp16") return mlip::GemmMode::FP16;
  if (s == "3xtf32" || s == "tf32x3") return mlip::GemmMode::TF32x3;
  if (s == "fp8") return mlip::GemmMode::FP8;
  if (s == "ozaki") return mlip::GemmMode::Ozaki;
  throw std::invalid_argument("mlip_kk: unknown gemm mode '" + s + "'");
}

#if defined(MLIP_HAVE_PET)
pet::System to_pet_system(const mlip::System& m) {
  pet::System p;
  p.n_atoms = m.n_atoms;
  p.atomic_numbers = m.atomic_numbers;
  p.positions = m.positions;
  p.cell = m.cell;
  p.pbc = m.pbc;
  p.charge = static_cast<int>(std::llround(m.total_charge));
  p.spin_multiplicity = static_cast<int>(std::llround(m.total_spin));
  return p;
}

nb::dict pet_structure(const pet::Results& r, std::size_t b, std::size_t a0, std::size_t n, bool forces) {
  nb::dict d;
  d["energy"] = b < r.energy.size() ? r.energy[b] : 0.0;
  if (r.per_atom_energy.size() >= a0 + n)
    d["energies"] = owned(std::vector<double>(r.per_atom_energy.begin() + a0, r.per_atom_energy.begin() + a0 + n), {n});
  else
    d["energies"] = owned(std::vector<double>(n, 0.0), {n});
  if (b < r.energy_uncertainty.size()) {
    d["energy_uncertainty"] = r.energy_uncertainty[b];
    d["energies_uncertainty"] = owned(
        std::vector<double>(r.per_atom_energy_uncertainty.begin() + a0, r.per_atom_energy_uncertainty.begin() + a0 + n),
        {n});
    if (r.n_ensemble > 0) {
      const std::size_t K = r.n_ensemble;
      d["energy_ensemble"] = owned(
          std::vector<double>(r.energy_ensemble.begin() + b * K, r.energy_ensemble.begin() + (b + 1) * K), {K});
    }
  }
  if (forces && !r.forces.empty()) {
    d["forces"] = owned(std::vector<double>(r.forces.begin() + 3 * a0, r.forces.begin() + 3 * (a0 + n)), {n, 3});
    if (r.virial.size() >= 6 * (b + 1))
      d["virial"] = owned(std::vector<double>(r.virial.begin() + 6 * b, r.virial.begin() + 6 * (b + 1)), {6});
  }
  return d;
}

class D3 {
 public:
  D3(std::optional<std::string> functional, const std::string& damping, bool atm, std::optional<double> s6,
     std::optional<double> s8, std::optional<double> a1, std::optional<double> a2_bohr, std::optional<double> rs6,
     std::optional<double> rs8, std::optional<double> alpha, std::optional<double> s9, std::optional<double> cutoff,
     std::optional<double> cutoff_taper, std::optional<double> cn_cutoff, std::optional<double> cn_taper,
     std::optional<double> atm_cutoff, std::optional<double> atm_taper, bool tail, bool reference,
     std::optional<std::string> precision) {
    const pet::D3Damping d = pet::d3_damping(damping);
    if (functional) s_ = pet::D3Settings::functional(*functional, d, atm);
    else s_.params.damping = d, s_.params.s9 = atm ? 1.0 : 0.0;
    pet::D3Params& p = s_.params;
    if (s6) p.s6 = *s6;
    if (s8) p.s8 = *s8;
    if (a1) p.a1 = *a1;
    if (a2_bohr) p.a2 = *a2_bohr * 0.529177210903;
    if (rs6) p.rs6 = *rs6;
    if (rs8) p.rs8 = *rs8;
    if (alpha) p.alpha = *alpha;
    if (s9) p.s9 = *s9;
    pet::D3Cutoffs& c = s_.cutoffs;
    if (reference) c = pet::D3Cutoffs::reference();
    if (cutoff) c.pair = *cutoff;
    if (cutoff_taper) c.pair_taper = *cutoff_taper;
    if (cn_cutoff) c.cn = *cn_cutoff;
    if (cn_taper) c.cn_taper = *cn_taper;
    if (atm_cutoff) c.atm = *atm_cutoff;
    if (atm_taper) c.atm_taper = *atm_taper;
    c.tail = tail && !reference;
    if (precision) s_.precision = pet::d3_precision(*precision);
    if (!functional && !(a1 || rs6))
      throw std::invalid_argument("mlip_kk.D3: give a functional, or its parameters (s8 and a1, a2 or rs6)");
  }
  const pet::D3Settings& settings() const { return s_; }

  nb::dict compute(Numbers numbers, Positions positions, std::optional<Cell> cell, std::array<bool, 3> pbc,
                   bool forces) {
    pet::D3& d3 = get();
    const pet::System s = to_pet_system(make_mlip_system(numbers, positions, cell, pbc, 0.0, 1.0, {0, 0, 0}));
    pet::Results r;
    {
      nb::gil_scoped_release release;
      r = d3.compute(s, forces);
    }
    return pet_structure(r, 0, 0, std::size_t(s.n_atoms), forces);
  }

  nb::list compute_batch(
      const std::vector<std::tuple<Numbers, Positions, std::optional<Cell>, std::array<bool, 3>>>& items,
      bool forces) {
    pet::D3& d3 = get();
    std::vector<pet::System> systems;
    systems.reserve(items.size());
    for (const auto& [z, x, c, p] : items)
      systems.push_back(to_pet_system(make_mlip_system(z, x, c, p, 0.0, 1.0, {0, 0, 0})));
    pet::Results r;
    {
      nb::gil_scoped_release release;
      r = d3.compute(systems, forces);
    }
    nb::list out;
    std::size_t a0 = 0;
    for (std::size_t b = 0; b < systems.size(); ++b) {
      out.append(pet_structure(r, b, a0, std::size_t(systems[b].n_atoms), forces));
      a0 += systems[b].n_atoms;
    }
    return out;
  }

  nb::dict params() const {
    const pet::D3Params& p = s_.params;
    nb::dict d;
    d["damping"] = p.damping == pet::D3Damping::BJ ? "bj" : "zero";
    d["s6"] = p.s6, d["s8"] = p.s8, d["a1"] = p.a1, d["a2"] = p.a2 / 0.529177210903;
    d["rs6"] = p.rs6, d["rs8"] = p.rs8, d["alpha"] = p.alpha, d["s9"] = p.s9;
    return d;
  }

  nb::dict cutoffs() const {
    const pet::D3Cutoffs& c = s_.cutoffs;
    nb::dict d;
    d["cutoff"] = c.pair, d["cutoff_taper"] = c.pair_taper, d["cn_cutoff"] = c.cn, d["cn_taper"] = c.cn_taper;
    d["atm_cutoff"] = c.atm, d["atm_taper"] = c.atm_taper, d["tail"] = c.tail;
    d["precision"] = pet::d3_precision_name(s_.precision);
    return d;
  }

  double ghost_cutoff(bool exchange) const {
    const pet::D3Cutoffs& c = s_.cutoffs;
    const double reach = std::max(c.pair, s_.params.s9 != 0.0 ? c.atm : 0.0);
    return exchange ? std::max(reach, c.cn) : reach + c.cn;
  }

  void close() {
    closed_ = true;
    d3_.reset();
  }

 private:
  pet::D3& get() {
    if (closed_) throw std::runtime_error("mlip_kk: this D3 was closed");
    if (!d3_) {
      start_kokkos();
      d3_ = std::make_unique<pet::D3>(s_);
    }
    return *d3_;
  }
  pet::D3Settings s_;
  std::unique_ptr<pet::D3> d3_;
  bool closed_ = false;
};
#endif

nb::dict mlip_structure(const mlip::Results& r, mlip::Architecture arch, std::size_t b, std::size_t a0,
                        std::size_t n, bool forces) {
  nb::dict d;
  d["energy"] = r.energy[b];
  if (r.per_atom_energy.size() >= a0 + n) {
    d["energies"] =
        owned(std::vector<double>(r.per_atom_energy.begin() + a0, r.per_atom_energy.begin() + a0 + n), {n});
  } else {
    d["energies"] = owned(std::vector<double>(n, 0.0), {n});
  }
  if (arch == mlip::Architecture::PolarMACE) {
    if (b < r.interaction_energy.size()) d["interaction_energy"] = r.interaction_energy[b];
    if (b < r.electrostatic_energy.size()) d["electrostatic_energy"] = r.electrostatic_energy[b];
    if (b < r.electron_energy.size()) d["electron_energy"] = r.electron_energy[b];
    if (r.charges.size() >= a0 + n)
      d["charges"] = owned(std::vector<double>(r.charges.begin() + a0, r.charges.begin() + a0 + n), {n});
    if (r.spins.size() >= a0 + n)
      d["spins"] = owned(std::vector<double>(r.spins.begin() + a0, r.spins.begin() + a0 + n), {n});
    if (r.dipole.size() >= 3 * (b + 1))
      d["dipole"] = owned(std::vector<double>(r.dipole.begin() + 3 * b, r.dipole.begin() + 3 * (b + 1)), {3});
  }
  if (forces && !r.forces.empty()) {
    d["forces"] = owned(std::vector<double>(r.forces.begin() + 3 * a0, r.forces.begin() + 3 * (a0 + n)), {n, 3});
    // Python virial convention matches pet_kokkos: +V * stress = +dE/d(strain), Voigt [xx, yy, zz, xy, xz, yz].
    if (r.dEdstrain.size() >= 6 * (b + 1)) {
      d["virial"] =
          owned(std::vector<double>(r.dEdstrain.begin() + 6 * b, r.dEdstrain.begin() + 6 * (b + 1)), {6});
    }
    if (r.stress_ase_voigt.size() >= 6 * (b + 1)) {
      d["stress"] = owned(
          std::vector<double>(r.stress_ase_voigt.begin() + 6 * b, r.stress_ase_voigt.begin() + 6 * (b + 1)), {6});
    }
  }
  return d;
}

class Calculator {
 public:
  Calculator(const std::string& model, std::optional<std::string> gemm, std::optional<std::string> attention,
             bool device_neighbors, std::optional<bool> cache_neighbors, double neighbor_skin,
             std::optional<std::string> recompute, double memory_budget_gib, int max_batch_atoms,
             bool non_conservative, bool uncertainty, bool smooth_cutoff,
#if defined(MLIP_HAVE_PET)
             const D3* d3
#else
             const void* d3
#endif
  ) {
    start_kokkos();
    std::string json_path, st_path;
    if (!resolve_spec(model, json_path, st_path)) {
      throw std::runtime_error("mlip_kk: model '" + model + "' not found");
    }
    arch_ = mlip::detect_architecture(json_path);

    if (arch_ == mlip::Architecture::PET) {
#if defined(MLIP_HAVE_PET)
      pet::Options o;
      if (d3) o.d3 = d3->settings();
      o.non_conservative = non_conservative;
      o.uncertainty = uncertainty;
      o.smooth_cutoff = smooth_cutoff;
      o.device_neighbors = device_neighbors;
      o.cache_neighbors = cache_neighbors.value_or(false);
      o.memory_budget_bytes = std::size_t(memory_budget_gib * double(1ull << 30));
      o.max_batch_atoms = max_batch_atoms;
      if (recompute) {
        bool found = false;
        for (auto r : {pet::Recompute::Auto, pet::Recompute::Never, pet::Recompute::Wide, pet::Recompute::Layers})
          if (*recompute == pet::recompute_name(r)) o.recompute = r, found = true;
        if (!found) throw std::invalid_argument("mlip_kk: recompute must be auto, never, wide or layers");
      }
      if (gemm) o.gemm = pet::parse_gemm_mode(gemm->c_str());
      if (attention) o.attention = pet::parse_attention_mode(attention->c_str());
      pet_calc_ = std::make_unique<pet::Calculator>(json_path, st_path, o);
#else
      throw std::runtime_error("mlip_kk: PET support is disabled in this build");
#endif
    } else {
#if defined(MLIP_HAVE_MACE)
      if (non_conservative)
        throw std::invalid_argument("mlip_kk: non_conservative is only supported for PET models");
      if (uncertainty)
        throw std::invalid_argument("mlip_kk: uncertainty is only supported for PET models");
      mlip::Options o;
      o.architecture = arch_;
      if (gemm) o.gemm = parse_mlip_gemm(*gemm);
      if (cache_neighbors.has_value()) o.cache_neighbors = *cache_neighbors;
      o.neighbor_skin = neighbor_skin;
      mlip_calc_ = std::make_unique<mlip::Calculator>(json_path, st_path, o);
      arch_ = mlip_calc_->architecture();
#if defined(MLIP_HAVE_PET)
      if (d3) mace_d3_ = std::make_unique<pet::D3>(d3->settings());
#else
      if (d3) throw std::runtime_error("mlip_kk: D3 requires PET support in this build");
#endif
#else
      throw std::runtime_error("mlip_kk: MACE support is disabled in this build");
#endif
    }
  }

  nb::dict compute(Numbers numbers, Positions positions, std::optional<Cell> cell, std::array<bool, 3> pbc,
                   bool forces, double charge, double spin_multiplicity, Field3 external_field) const {
    const mlip::System s = make_mlip_system(numbers, positions, cell, pbc, charge, spin_multiplicity, external_field);
    return compute_impl({s}, forces)[0];
  }

  nb::list compute_batch(
      const std::vector<std::tuple<Numbers, Positions, std::optional<Cell>, std::array<bool, 3>, double, double,
                                   Field3>>& items,
      bool forces) const {
    std::vector<mlip::System> systems;
    systems.reserve(items.size());
    for (const auto& [z, x, c, p, q, m, ef] : items)
      systems.push_back(make_mlip_system(z, x, c, p, q, m, ef));
    return compute_impl(systems, forces);
  }

  nb::dict response(Numbers numbers, Positions positions, std::optional<Cell> cell, std::array<bool, 3> pbc,
                    nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> displacements,
                    nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> strains, int charge,
                    int spin_multiplicity) const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (!pet_calc_)
      throw std::runtime_error("mlip_kk: analytic Hessian-vector product response() is only implemented for PET models");
    const pet::System s = to_pet_system(
        make_mlip_system(numbers, positions, cell, pbc, double(charge), double(spin_multiplicity), {0, 0, 0}));
    const std::size_t n = s.n_atoms, K = std::max(displacements.shape(0), strains.shape(0));
    if ((displacements.size() &&
         (displacements.shape(0) != K || displacements.shape(1) != n || displacements.shape(2) != 3)) ||
        (strains.size() && (strains.shape(0) != K || strains.shape(1) != 3 || strains.shape(2) != 3)))
      throw std::invalid_argument("mlip_kk: displacements must be [K, N, 3] and strains [K, 3, 3]");
    std::vector<double> u(displacements.data(), displacements.data() + displacements.size());
    std::vector<double> e(strains.data(), strains.data() + strains.size());
    pet::Calculator::Response r;
    {
      nb::gil_scoped_release release;
      r = pet_calc_->response(s, int(K), u, e);
    }
    nb::dict d;
    d["forces"] = owned(std::move(r.forces), {K, n, 3});
    d["virial"] = owned(std::move(r.virial), {K, 6});
    d["base_forces"] = owned(std::move(r.base), {n, 3});
    return d;
#else
    (void) numbers, (void) positions, (void) cell, (void) pbc, (void) displacements, (void) strains, (void) charge,
        (void) spin_multiplicity;
    throw std::runtime_error("mlip_kk: PET support is disabled in this build");
#endif
  }

  void close() {
#if defined(MLIP_HAVE_PET)
    pet_calc_.reset();
    mace_d3_.reset();
#endif
    mlip_calc_.reset();
  }

  bool closed() const {
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return false;
#endif
    return !mlip_calc_;
  }

  std::string architecture() const {
    check_open();
    return mlip::architecture_name(arch_);
  }

  double cutoff() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->cutoff();
#endif
    return mlip_calc_->cutoff();
  }

  std::vector<int> atomic_types() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->atomic_types();
#endif
    return mlip_calc_->atomic_types();
  }

  std::string length_unit() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->length_unit();
#endif
    return "angstrom";
  }

  std::string energy_unit() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->energy_unit();
#endif
    return "eV";
  }

  double energy_scale() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->energy_scale();
#endif
    return 1.0;
  }

  bool has_non_conservative_forces() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->has_non_conservative_forces();
#endif
    return false;
  }

  bool has_non_conservative_stress() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->has_non_conservative_stress();
#endif
    return false;
  }

  bool has_uncertainty() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->has_uncertainty();
#endif
    return false;
  }

  int n_ensemble() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->n_ensemble();
#endif
    return 0;
  }

  std::string memory_report() const {
    check_open();
#if defined(MLIP_HAVE_PET)
    if (pet_calc_) return pet_calc_->memory_report();
#endif
    const double mib = double(mlip_calc_->workspace_bytes()) / (1024.0 * 1024.0);
    return std::string(mlip::architecture_name(arch_)) + ": workspace=" + std::to_string(mib) + " MiB";
  }

 private:
  void check_open() const {
    if (closed()) throw std::runtime_error("mlip_kk: this Calculator was closed");
  }

  nb::list compute_impl(const std::vector<mlip::System>& systems, bool forces) const {
    check_open();
    nb::list out;
    if (systems.empty()) return out;

#if defined(MLIP_HAVE_PET)
    if (pet_calc_) {
      std::vector<pet::System> psys;
      psys.reserve(systems.size());
      for (const auto& s : systems) psys.push_back(to_pet_system(s));
      pet::Results r;
      {
        nb::gil_scoped_release release;
        r = (psys.size() == 1) ? pet_calc_->compute(psys[0], forces) : pet_calc_->compute(psys, forces);
      }
      std::size_t a0 = 0;
      for (std::size_t b = 0; b < psys.size(); ++b) {
        out.append(pet_structure(r, b, a0, std::size_t(psys[b].n_atoms), forces));
        a0 += psys[b].n_atoms;
      }
      return out;
    }
#endif

    mlip::Results r;
    {
      nb::gil_scoped_release release;
      r = mlip_calc_->compute(systems, forces);
#if defined(MLIP_HAVE_PET)
      if (mace_d3_) {
        std::vector<pet::System> psys;
        psys.reserve(systems.size());
        for (const auto& s : systems) psys.push_back(to_pet_system(s));
        const pet::Results d3r = mace_d3_->compute(psys, forces);
        for (std::size_t b = 0; b < systems.size(); ++b) {
          r.energy[b] += d3r.energy[b];
          if (b < r.interaction_energy.size()) r.interaction_energy[b] += d3r.energy[b];
        }
        if (r.per_atom_energy.size() == d3r.per_atom_energy.size()) {
          for (std::size_t i = 0; i < d3r.per_atom_energy.size(); ++i)
            r.per_atom_energy[i] += d3r.per_atom_energy[i];
        }
        if (forces) {
          for (std::size_t i = 0; i < d3r.forces.size(); ++i) r.forces[i] += d3r.forces[i];
          for (std::size_t b = 0; b < systems.size(); ++b) {
            for (int k = 0; k < 6; ++k) {
              r.dEdstrain[b * 6 + k] += d3r.virial[b * 6 + k];
              r.virial[b * 6 + k] = -r.dEdstrain[b * 6 + k];
            }
            const bool any_pbc = systems[b].pbc[0] || systems[b].pbc[1] || systems[b].pbc[2];
            if (any_pbc) {
              const auto& c = systems[b].cell;
              const double bx = c[4] * c[8] - c[5] * c[7];
              const double by = c[5] * c[6] - c[3] * c[8];
              const double bz = c[3] * c[7] - c[4] * c[6];
              const double vol = std::fabs(c[0] * bx + c[1] * by + c[2] * bz);
              if (vol > 1e-12) {
                const double inv_v = 1.0 / vol;
                const double* d = &r.dEdstrain[b * 6];
                double* st = &r.stress_ase_voigt[b * 6];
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
      }
#endif
    }
    std::size_t a0 = 0;
    for (std::size_t b = 0; b < systems.size(); ++b) {
      out.append(mlip_structure(r, arch_, b, a0, std::size_t(systems[b].n_atoms), forces));
      a0 += systems[b].n_atoms;
    }
    return out;
  }

  mlip::Architecture arch_ = mlip::Architecture::Auto;
#if defined(MLIP_HAVE_PET)
  std::unique_ptr<pet::Calculator> pet_calc_;
  std::unique_ptr<pet::D3> mace_d3_;
#endif
  std::unique_ptr<mlip::Calculator> mlip_calc_;
};

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "mlip-kk: unified PET, MACE, and MACE-POLAR machine-learned potentials on Kokkos";

  m.def("backend", [] { return std::string(Kokkos::DefaultExecutionSpace::name()); },
        "The Kokkos execution space this build computes on (Serial, OpenMP, Threads, Cuda, HIP).");
  m.def("model_search_dirs", &search_dirs, "Where named models are looked for, in order.");
  m.def(
      "detect_architecture",
      [](const std::string& spec) {
        std::string j, w;
        if (!resolve_spec(spec, j, w)) {
          if (std::filesystem::exists(spec)) j = spec;
          else throw std::runtime_error("mlip_kk: cannot find model '" + spec + "'");
        }
        return std::string(mlip::architecture_name(mlip::detect_architecture(j)));
      },
      "spec"_a, "Detect a checkpoint's architecture ('pet', 'mace', or 'mace-polar').");
  m.def(
      "precision_modes",
      [] {
#if defined(MLIP_HAVE_PET)
        const char* gemm[] = {"native", "tf32", "bf16", "fp16", "fp8", "ozaki", "3xtf32"};
        return std::make_pair(std::string(gemm[int(pet::gemm_mode())]),
                              std::string(pet::attention_mode_name(pet::attention_mode())));
#else
        return std::make_pair(std::string("native"), std::string("native"));
#endif
      },
      "The process-wide (gemm, attention) modes.");
  m.def(
      "find_model",
      [](const std::string& spec) -> std::optional<std::pair<std::string, std::string>> {
        std::string j, w;
        if (resolve_spec(spec, j, w)) return std::make_pair(j, w);
        return std::nullopt;
      },
      "spec"_a, "A model's (json, safetensors) paths, or None when it is not found.");
  m.def("_finalize", &finalize_kokkos);

#if defined(MLIP_HAVE_PET)
  m.def(
      "d3_functionals",
      [](const std::string& damping) { return pet::d3_functionals(pet::d3_damping(damping)); }, "damping"_a = "bj",
      "The functionals with D3 parameters for a damping (bj or zero).");

  nb::class_<D3>(m, "D3")
      .def(nb::init<std::optional<std::string>, const std::string&, bool, std::optional<double>, std::optional<double>,
                    std::optional<double>, std::optional<double>, std::optional<double>, std::optional<double>,
                    std::optional<double>, std::optional<double>, std::optional<double>, std::optional<double>,
                    std::optional<double>, std::optional<double>, std::optional<double>, std::optional<double>, bool,
                    bool, std::optional<std::string>>(),
           "functional"_a.none(), "damping"_a = "bj", "atm"_a = false, "s6"_a = nb::none(), "s8"_a = nb::none(),
           "a1"_a = nb::none(), "a2"_a = nb::none(), "rs6"_a = nb::none(), "rs8"_a = nb::none(),
           "alpha"_a = nb::none(), "s9"_a = nb::none(), "cutoff"_a = nb::none(), "cutoff_taper"_a = nb::none(),
           "cn_cutoff"_a = nb::none(), "cn_taper"_a = nb::none(), "atm_cutoff"_a = nb::none(),
           "atm_taper"_a = nb::none(), "tail"_a = true, "reference"_a = false, "precision"_a = nb::none())
      .def("compute", &D3::compute, "numbers"_a, "positions"_a, "cell"_a = nb::none(),
           "pbc"_a = std::array<bool, 3>{false, false, false}, "forces"_a = true)
      .def("compute_batch", &D3::compute_batch, "items"_a, "forces"_a = true)
      .def("ghost_cutoff", &D3::ghost_cutoff, "exchange"_a = false)
      .def("close", &D3::close)
      .def_prop_ro("params", &D3::params)
      .def_prop_ro("cutoffs", &D3::cutoffs);
#endif

  nb::class_<Calculator>(m, "Calculator")
      .def(nb::init<const std::string&, std::optional<std::string>, std::optional<std::string>, bool,
                    std::optional<bool>, double, std::optional<std::string>, double, int, bool, bool, bool,
#if defined(MLIP_HAVE_PET)
                    const D3*
#else
                    const void*
#endif
                    >(),
           "model"_a, "gemm"_a = nb::none(), "attention"_a = nb::none(), "device_neighbors"_a = true,
           "cache_neighbors"_a = nb::none(), "neighbor_skin"_a = 0.5, "recompute"_a = nb::none(),
           "memory_budget_gib"_a = 0.0, "max_batch_atoms"_a = 0, "non_conservative"_a = false,
           "uncertainty"_a = false, "smooth_cutoff"_a = false, "d3"_a = nb::none())
      .def("compute", &Calculator::compute, "numbers"_a, "positions"_a, "cell"_a = nb::none(),
           "pbc"_a = std::array<bool, 3>{false, false, false}, "forces"_a = true, "charge"_a = 0.0,
           "spin_multiplicity"_a = 1.0, "external_field"_a = Field3{0.0, 0.0, 0.0})
      .def("compute_batch", &Calculator::compute_batch, "items"_a, "forces"_a = true)
      .def("response", &Calculator::response, "numbers"_a, "positions"_a, "cell"_a.none(), "pbc"_a,
           "displacements"_a, "strains"_a, "charge"_a = 0, "spin_multiplicity"_a = 1)
      .def("close", &Calculator::close)
      .def_prop_ro("closed", &Calculator::closed)
      .def_prop_ro("architecture", &Calculator::architecture)
      .def_prop_ro("cutoff", &Calculator::cutoff)
      .def_prop_ro("atomic_types", &Calculator::atomic_types)
      .def_prop_ro("length_unit", &Calculator::length_unit)
      .def_prop_ro("energy_unit", &Calculator::energy_unit)
      .def_prop_ro("energy_scale", &Calculator::energy_scale)
      .def_prop_ro("has_non_conservative_forces", &Calculator::has_non_conservative_forces)
      .def_prop_ro("has_non_conservative_stress", &Calculator::has_non_conservative_stress)
      .def_prop_ro("has_uncertainty", &Calculator::has_uncertainty)
      .def_prop_ro("n_ensemble", &Calculator::n_ensemble)
      .def("memory_report", &Calculator::memory_report);
}
