#include "pet/calculator.hpp"
#include "pet/cutoff.hpp"

#include "pet/checkpoint.hpp"
#include "pet/device_geometry.hpp"
#include "pet/device_neighbors.hpp"
#include "pet/gemm.hpp"
#include "pet/graph.hpp"
#include "pet/ozaki.hpp"
#include "pet/model.hpp"
#include "pet/neighbors.hpp"

#include <Kokkos_Core.hpp>
// After Kokkos_Core.hpp, which defines KOKKOS_ENABLE_HIP; for hipMemGetInfo.
#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifndef PET_KOKKOS_MODEL_DIR
#define PET_KOKKOS_MODEL_DIR "."
#endif

namespace pet {

namespace {

constexpr const char* kDefaultModel = "pet-mad-xs";

// The batch width is the smaller of two ceilings. Memory: the backward's saves
// are [atoms x neighbours, width], so the cost is bytes per edge slot, a model
// constant (~60 KiB for pet-mols-s), not bytes per atom. Throughput: past
// ~kMaxEdgeSlots a bigger batch stops being cheaper per structure.
//
// The recommended budget is a share of the card (the pool is grow-only, so
// counting what it already holds as free would let it ratchet itself up forever)
// with headroom for reallocation peaks, fragmentation and a larger next M. A
// batch compute() is given is split only past what the card has.
constexpr double kMemHeadroom = 0.8;
constexpr double kMemCardFraction = 0.7;
// The backward's saves may take the device less a reserve for what lives outside
// the pool: the CUDA/HIP context, BLAS workspaces, the neighbour data, an
// engine's own arrays.
constexpr double kReserveFraction = 0.1;
constexpr double kReserveMin = 1.5 * 1024 * 1024 * 1024;
constexpr long kMaxEdgeSlots = 131072;
constexpr long kMinSampleSlots = 4096;  // below this, fixed-size buffers dominate the sample

void device_memory(const Options& o, std::size_t& free_b, std::size_t& total_b) {
  const std::size_t budget_override = o.memory_budget_bytes;
  free_b = total_b = 0;
#if defined(KOKKOS_ENABLE_CUDA)
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) free_b = total_b = 0;
#elif defined(KOKKOS_ENABLE_HIP)
  if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) free_b = total_b = 0;
#endif
  if (budget_override > 0) free_b = total_b = budget_override;  // also simulates a smaller card
  if (total_b == 0) free_b = total_b = std::size_t(4) * 1024u * 1024u * 1024u;
  if (o.device_share > 1) free_b /= o.device_share, total_b /= o.device_share;
}

bool model_dir_has(const std::string& dir, const std::string& name, std::string& json_out,
                   std::string& weights_out) {
  const std::string j = dir + "/" + name + ".json";
  const std::string s = dir + "/" + name + ".safetensors";
  std::error_code ec;
  if (!std::filesystem::exists(j, ec) || !std::filesystem::exists(s, ec)) return false;
  json_out = j;
  weights_out = s;
  return true;
}

void find_named_model(const std::string& name, std::string& json_out, std::string& weights_out) {
  const auto dirs = model_search_dirs();
  for (const auto& d : dirs)
    if (model_dir_has(d, name, json_out, weights_out)) return;

  std::string msg = "PET model '" + name +
                    "' not found. Model weights ship separately from the source tree -- set "
                    "PET_MODEL_DIR to a directory containing " +
                    name + ".json and " + name + ".safetensors.\nSearched:";
  for (const auto& d : dirs) msg += "\n  " + d;
  throw std::runtime_error(msg);
}

// Edges within the cutoff before the adaptive cutoff prunes them: every pair for
// a molecule, the cutoff sphere at the cell's mean density for anything periodic.
double raw_edges_estimate(const System& s, double rc) {
  const double n = s.n_atoms;
  if (!(s.pbc[0] || s.pbc[1] || s.pbc[2])) return n * (n - 1);
  const auto& c = s.cell;
  const double vol = std::fabs(c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                               c[2] * (c[3] * c[7] - c[4] * c[6]));
  return vol > 0 ? n * n / vol * (4.0 / 3.0) * detail::PET_PI * rc * rc * rc : n * (n - 1);
}

// The neighbour count a system's rows will be padded to, before its list exists:
// the mean within the cutoff (the budget's headroom covers the busiest atom), or
// with an adaptive cutoff at most twice its target.
double neighbors_estimate(const System& s, const Hypers& h) {
  const double mean = raw_edges_estimate(s, h.cutoff) / std::max(1, s.n_atoms);
  return std::max(1.0, h.adaptive() ? std::min(mean, 2.0 * h.num_neighbors_adaptive) : mean);
}

}  // namespace

std::string device_identity() {
  char id[64] = {0};
#if defined(KOKKOS_ENABLE_CUDA)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(id, sizeof(id), dev) != cudaSuccess) id[0] = 0;
#elif defined(KOKKOS_ENABLE_HIP)
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetPCIBusId(id, sizeof(id), dev) != hipSuccess) id[0] = 0;
#endif
  return id;
}

std::vector<std::string> model_search_dirs() {
  std::vector<std::string> dirs;
  auto add = [&dirs](std::string d) {
    if (!d.empty()) dirs.push_back(std::move(d));
  };

  const char* e = std::getenv("PET_MODEL_DIR");
  const std::string env = e ? e : "";
  for (std::size_t p = 0, q; p <= env.size(); p = q + 1) {
    q = std::min(env.find(':', p), env.size());
    add(env.substr(p, q - p));
  }
  add("models");
  add(".");
  if (const char* x = std::getenv("XDG_DATA_HOME"); x && x[0])
    add(std::string(x) + "/pet/models");
  else if (const char* h = std::getenv("HOME"); h && h[0])
    add(std::string(h) + "/.local/share/pet/models");
  add(PET_KOKKOS_MODEL_DIR);
  return dirs;
}

void resolve_model(const std::string& spec, std::string& json_out, std::string& weights_out) {
  if (spec.empty()) {
    find_named_model(kDefaultModel, json_out, weights_out);
    return;
  }
  // A path prefix if it has a '/' or <spec>.json exists; else a name.
  std::error_code ec;
  if (spec.find('/') != std::string::npos || std::filesystem::exists(spec + ".json", ec)) {
    json_out = spec + ".json";
    weights_out = spec + ".safetensors";
    return;
  }
  find_named_model(spec, json_out, weights_out);
}

struct Calculator::Impl {
  Checkpoint ckpt;
  PetModel model;
  Options opts;

  // Neighbour-build scratch, kept across calls like the model's own.
  Workspace nbr_ws;
  EdgeMap nbr_edge_map{16};
  int nbr_m_high = 0;
  NefCache cache;
  // compute_step's totals -- energy, virial, whether fixed shapes held -- in one
  // small copy to pinned host memory.
  RView1D totals{"pet:totals", 8};
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> h_totals{"pet:h_totals", 8};
  // With fixed shapes, a whole step -- geometry, network, totals -- as one graph;
  // over several ranks, as graphs between the exchange's calls (ex_graph, for
  // ex_key, with what it returns), recorded through Cut standing in for the
  // engine.
  GraphCache<BatchResult> step_graph;
  SegmentedGraph ex_graph;
  GraphCache<BatchResult>::Key ex_key;
  BatchResult ex_out;
  struct Cut : Exchange {
    Exchange* real = nullptr;
    SegmentedGraph* rec = nullptr;
    void atoms_forward(RView1D a) override { rec->cut([r = real, a] { r->atoms_forward(a); }); }
    void atoms_reverse(RView1D a) override { rec->cut([r = real, a] { r->atoms_reverse(a); }); }
    void set_live(IView1D live) override { rec->cut([r = real, live] { r->set_live(live); }); }
    void edges(View2D out, View2D in) override { rec->cut([r = real, out, in] { r->edges(out, in); }); }
  } cut;
  EdgeSession md;  // an engine's list (compute_edges, set_neighbors)
  // response()'s last structure and its host list: a Krylov solver asks for
  // product after product at one geometry, and the list is most of a small
  // call's cost.
  System resp_system;
  EdgeData resp_edges;
  bool resp_cached = false;
  // Its tangents and slots on the device, kept so a recorded product's inputs
  // stay where it recorded them.
  RView1D resp_vdot;
  IView1D resp_slot;
  int resp_chunk_cap = 0;  // directions per pass after one ran out of memory; 0 = none yet

  std::vector<int> atomic_types;

  // D3 (Options::d3): the correction, each PET species' atomic number for it,
  // and an engine session's one structure as D3 reads it.
  std::unique_ptr<D3> d3;
  IView1D d3_ztab;
  IView1D d3_soff{"pet:d3_soff", 1}, d3_scnt{"pet:d3_scnt", 1}, d3_sper{"pet:d3_sper", 1};
  int d3_periodic = 0, d3_atoms = 0;  // the session's periodic axes, and the atoms D3 sees
  D3::Out d3_out;                     // compute_step's, for its per-atom virial

  static Checkpoint adjusted(Checkpoint c, const Options& o) {
    if (o.smooth_cutoff && c.hypers.cutoff_function == CutoffFunction::Cosine)
      c.hypers.cutoff_function = CutoffFunction::Smooth;
    return c;
  }

  Impl(const std::string& json_path, const std::string& weights_path, Options o)
      : ckpt(adjusted(Checkpoint(json_path, weights_path), o)), model(ckpt), opts(o) {
    for (int z = 0; z < (int) ckpt.species_to_index.size(); ++z)
      if (ckpt.species_to_index[z] >= 0) atomic_types.push_back(z);
    if (o.gemm) gemm_mode() = *o.gemm;
    if (o.attention) attention_mode() = *o.attention;
    if (const char* f = std::getenv("PET_MD_FIXED")) opts.md_fixed_shapes = f[0] == '1';
    std::size_t free_b = 0, total_b = 0;
    device_memory(o, free_b, total_b);
    // PET_GRAPHS=0 is for profilers that fence around every kernel.
    const char* g = std::getenv("PET_GRAPHS");
#if defined(KOKKOS_ENABLE_HIP)
    // On HIP only when asked for (PET_GRAPHS=1): under ROCm 7.0.1 on an MI250X a
    // stepping engine's replayed graph gave garbage forces from its second
    // replay on (tests [edges]; eager runs are right), and graphs never made an
    // evaluation there faster (pet-mad-s, 5184 water 147.7 ms either way;
    // pet-mad-xs, 648 water 6.3 ms).
    model.set_graphs(o.graphs && g && g[0] == '1');
#else
    model.set_graphs(o.graphs && !(g && g[0] == '0'));
#endif
    model.set_non_conservative(o.non_conservative);
    model.set_uncertainty(o.uncertainty);
    // PET_RECOMPUTE=never|wide|layers|auto overrides the option, to compare tiers.
    Recompute rc = o.recompute;
    if (const char* r = std::getenv("PET_RECOMPUTE"))
      for (Recompute t : {Recompute::Auto, Recompute::Never, Recompute::Wide, Recompute::Layers})
        if (std::string(r) == recompute_name(t)) rc = t;
    const double t = double(total_b);
    model.set_memory_policy(std::size_t(std::max(t / 2, t - std::max(kReserveMin, kReserveFraction * t))), rc);
    // Process-global, as the two searches are meant to agree. PET_NEIGHBORS=builtin
    // overrides the option, to check one against the other without rebuilding.
    const char* nb = std::getenv("PET_NEIGHBORS");
    const bool builtin = o.neighbors == Options::Neighbors::Builtin || (nb && std::string(nb) == "builtin");
    neighbor_backend() = builtin ? NeighborBackend::Builtin : NeighborBackend::Vesin;
    if (o.d3) {
      d3 = std::make_unique<D3>(*o.d3);
      std::vector<int> z(std::max<std::size_t>(1, atomic_types.size()), 0);
      for (int t : atomic_types) {
        if (t > 103) throw std::invalid_argument("pet: D3 covers elements 1-103; the model has Z = " + std::to_string(t));
        z[ckpt.species_to_index[t]] = t;
      }
      d3_ztab = IView1D("pet:d3_ztab", z.size());
      Kokkos::deep_copy(d3_ztab, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(z.data(), z.size()));
    }
  }

  // D3's view of staged structures.
  D3::Atoms d3_staged(const DeviceGeom& g) const {
    D3::Atoms a;
    a.pos = g.pos, a.type = g.spec, a.ztab = d3_ztab, a.sid = g.sid, a.soff = g.soff, a.scnt = g.scnt;
    a.sper = g.sper, a.scell = g.scell, a.N = g.Ntot, a.B = g.B;
    return a;
  }

  // After an engine's list is set: how D3 sees its atoms. With an exchange, the
  // owned atoms and their ghosts; periodic (the list has shifts or images, or
  // says so), the owned atoms alone in the cell, the ghosts being their images;
  // else every atom, the owned ones' energy.
  void d3_session(int periodic, bool shifted) {
    if (!d3) return;
    const int N = md.dev.n_atoms, nl = md.dev.n_local < 0 ? N : md.dev.n_local;
    int per = periodic >= 0 ? (periodic & 7) : (shifted ? 7 : 0);
    if (md.dev.exchange) per = 0;
    d3_periodic = per;
    d3_atoms = per ? nl : N;
    Kokkos::deep_copy(d3_soff, 0), Kokkos::deep_copy(d3_scnt, d3_atoms), Kokkos::deep_copy(d3_sper, per);
    d3->reset_grid();
  }
  D3::Atoms d3_session_atoms() const {
    D3::Atoms a;
    const int N = md.dev.n_atoms, nl = md.dev.n_local < 0 ? N : md.dev.n_local;
    a.pos = md.pos, a.type = md.dev.species, a.ztab = d3_ztab, a.sid = md.dev.struct_id;
    a.soff = d3_soff, a.scnt = d3_scnt, a.sper = d3_sper;
    a.scell = RView2D(const_cast<Real*>(md.d_cell.data()), 1, 9);
    a.N = d3_atoms, a.B = 1;
    a.n_local = (!d3_periodic && nl < N) ? nl : -1;
    a.exchange = md.dev.exchange;
    return a;
  }

  // The edge slots (atoms x neighbours) a batch may take in memory: the budget
  // over the bytes per slot measured so far, or before there is a sample over
  // the model's estimate, with a quarter more for what else the pool holds. card_fraction caps the budget at a share of the card: the
  // recommendation keeps to kMemCardFraction, a split only to what is there.
  double memory_slots(double card_fraction) const {
    const std::size_t pool = model.workspace_bytes();
    const long slots = model.peak_edge_slots();
    const bool sampled = pool > 0 && slots >= kMinSampleSlots;
    const double bytes_per_slot = sampled ? double(pool) / double(slots) : 1.25 * double(model.bytes_per_slot());
    std::size_t free_b = 0, total_b = 0;
    device_memory(opts, free_b, total_b);
    const double budget =
        std::min(double(free_b) + double(pool), double(total_b) * card_fraction) * kMemHeadroom;
    return budget / bytes_per_slot;
  }

  // Consecutive runs of the systems, each at least one, whose padded slots fit
  // memory_slots() and whose atoms fit max_batch_atoms.
  std::vector<std::pair<std::size_t, std::size_t>> memory_runs(const std::vector<System>& systems) const {
    const double cap = memory_slots(1.0);
    const long max_atoms = opts.max_batch_atoms > 0 ? opts.max_batch_atoms : std::numeric_limits<long>::max();
    std::vector<std::pair<std::size_t, std::size_t>> runs;
    std::size_t b = 0;
    long atoms = 0;
    double m = 0;
    for (std::size_t i = 0; i < systems.size(); ++i) {
      const long a = systems[i].n_atoms;
      const double mi = std::max(m, neighbors_estimate(systems[i], ckpt.hypers));
      if (i > b && (double(atoms + a) * mi > cap || atoms + a > max_atoms)) {
        runs.emplace_back(b, i);
        b = i, atoms = 0, m = 0;
      }
      atoms += a;
      m = std::max(m, neighbors_estimate(systems[i], ckpt.hypers));
    }
    runs.emplace_back(b, systems.size());
    return runs;
  }
};

Calculator::Calculator(const std::string& spec, Options opts) {
  std::string j, w;
  resolve_model(spec, j, w);
  *this = Calculator(j, w, opts);
}

Calculator::Calculator(const std::string& model_json, const std::string& model_weights,
                       Options opts) {
  if (!Kokkos::is_initialized())
    throw std::runtime_error("pet::Calculator: Kokkos must be initialized before constructing a model.");
  impl_ = std::make_unique<Impl>(model_json, model_weights, opts);
}

Calculator::~Calculator() = default;
Calculator::Calculator(Calculator&&) noexcept = default;
Calculator& Calculator::operator=(Calculator&&) noexcept = default;

const Hypers& Calculator::hypers() const { return impl_->ckpt.hypers; }
double Calculator::cutoff() const { return impl_->ckpt.hypers.cutoff; }
const std::vector<int>& Calculator::atomic_types() const { return impl_->atomic_types; }
const std::string& Calculator::length_unit() const { return impl_->ckpt.length_unit; }
const std::string& Calculator::energy_unit() const { return impl_->ckpt.energy_unit; }
double Calculator::energy_scale() const { return impl_->ckpt.energy_scale; }
bool Calculator::has_non_conservative_forces() const { return impl_->model.has_nc_force(); }
bool Calculator::has_non_conservative_stress() const { return impl_->model.has_nc_stress(); }
bool Calculator::has_uncertainty() const { return impl_->model.has_uncertainty(); }
int Calculator::n_ensemble() const { return impl_->model.n_ensemble(); }
Options& Calculator::options() { return impl_->opts; }
const Options& Calculator::options() const { return impl_->opts; }

bool Calculator::supports(int atomic_number) const {
  const auto& m = impl_->ckpt.species_to_index;
  return atomic_number >= 0 && atomic_number < (int) m.size() && m[atomic_number] >= 0;
}

DeviceGeom Calculator::stage(const std::vector<System>& systems) const {
  impl_->cache = NefCache{};
  return stage_systems(impl_->nbr_ws, systems, impl_->ckpt.species_to_index);
}

static void add_uncertainty(Results& out, const PetModel& model);

// D3's results added to PET's, on the host.
static void add_results(Results& out, const Results& d, bool forces) {
  auto add = [](std::vector<double>& to, const std::vector<double>& from) {
    if (to.size() != from.size()) throw std::logic_error("pet: D3 and PET results differ in shape");
    for (std::size_t k = 0; k < to.size(); ++k) to[k] += from[k];
  };
  add(out.energy, d.energy);
  add(out.per_atom_energy, d.per_atom_energy);
  if (forces) add(out.forces, d.forces), add(out.virial, d.virial);
}

// D3's results added to PET's in place, on the device: the first rows (D3 may
// see fewer atoms than PET, the owned ones of a periodic engine).
static void add_device(BatchResult& br, const D3::Out& o, bool forces) {
  auto e = br.energy, pa = br.per_atom;
  auto de = o.energy, dpa = o.per_atom;
  const int B = std::min<int>(e.extent(0), de.extent(0)), N = std::min<int>(pa.extent(0), dpa.extent(0));
  const bool f = forces && br.forces.extent(0) > 0 && o.forces.extent(0) > 0;
  auto F = br.forces, W = br.virial;
  auto dF = o.forces, dW = o.virial;
  const int NF = f ? std::min<int>(F.extent(0), dF.extent(0)) : 0;
  Kokkos::parallel_for(
      "pet_add_d3", RangePolicy(0, std::max(B, N)), KOKKOS_LAMBDA(int i) {
        if (i < B) {
          e(i) += de(i);
          if (f)
            for (int k = 0; k < 6; ++k) W(i, k) += dW(i, k);
        }
        if (i < N) pa(i) += dpa(i);
        if (i < NF)
          for (int c = 0; c < 3; ++c) F(i, c) += dF(i, c);
      });
}

Results Calculator::compute(const System& system, bool compute_forces) const {
  // Small structures stay on the host path, where the device build's fixed cost
  // would dominate; it is also the path the goldens pin to 1e-9.
  if (impl_->opts.device_neighbors && raw_edges_estimate(system, cutoff()) >= kDeviceSingleMinRawEdges)
    return compute_batch({system}, compute_forces);

  const int N = system.n_atoms;
  EdgeData ed = build_edge_data(system, impl_->ckpt.hypers, impl_->ckpt.species_to_index);
  Results out;
  out.n_atoms = {N};
  EnergyResult r;
  if (compute_forces) {
    r = impl_->model.energy_forces(ed, out.forces);
    out.struct_id.assign(N, 0);
    out.virial.assign(r.virial, r.virial + 6);
  } else {
    r = impl_->model.energy(ed);
  }
  out.energy = {r.total};
  out.per_atom_energy = std::move(r.per_atom);
  add_uncertainty(out, impl_->model);
  if (impl_->d3) add_results(out, impl_->d3->compute(system, compute_forces), compute_forces);
  return out;
}

// D3's part of response(): its forces and virial differentiated along each
// direction by central differences, all 2K displaced structures as one batch.
// D3 is double and smooth (C3 tapers), so a step of 1e-4 A per unit t leaves
// ~1e-8 relative of truncation and roundoff.
static void add_d3_response(const D3& d3, const System& s, int K, const std::vector<double>& u,
                            const std::vector<double>& e, Calculator::Response& r) {
  const int N = s.n_atoms;
  const double h = 1e-4;
  const Results base = d3.compute(s, true);
  if (r.base.size() == base.forces.size())
    for (std::size_t k = 0; k < base.forces.size(); ++k) r.base[k] += base.forces[k];
  if (K <= 0) return;
  std::vector<System> moved;
  moved.reserve(2 * std::size_t(K));
  for (int k = 0; k < K; ++k)
    for (const double sg : {h, -h}) {
      System m = s;
      auto strain = [&](double* x) {
        double y[3] = {x[0], x[1], x[2]};
        if (!e.empty())
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) y[a] += sg * e[std::size_t(k) * 9 + 3 * a + b] * x[b];
        for (int a = 0; a < 3; ++a) x[a] = y[a];
      };
      for (int i = 0; i < N; ++i) {
        strain(&m.positions[3 * i]);
        if (!u.empty())
          for (int c = 0; c < 3; ++c) m.positions[3 * i + c] += sg * u[(std::size_t(k) * N + i) * 3 + c];
      }
      for (int row = 0; row < 3; ++row) strain(&m.cell[3 * row]);
      moved.push_back(std::move(m));
    }
  const Results d = d3.compute(moved, true);
  for (int k = 0; k < K; ++k) {
    const std::size_t p = std::size_t(2 * k) * N * 3, m = std::size_t(2 * k + 1) * N * 3;
    for (int q = 0; q < 3 * N; ++q) r.forces[std::size_t(k) * N * 3 + q] += (d.forces[p + q] - d.forces[m + q]) / (2 * h);
    for (int q = 0; q < 6; ++q)
      r.virial[std::size_t(k) * 6 + q] += (d.virial[12 * k + q] - d.virial[12 * k + 6 + q]) / (2 * h);
  }
}

Calculator::Response Calculator::response(const System& system, int K, const std::vector<double>& displacements,
                                          const std::vector<double>& strains) const {
  const int N = system.n_atoms;
  if (K < 0 || (!displacements.empty() && (int) displacements.size() != K * N * 3) ||
      (!strains.empty() && (int) strains.size() != K * 9))
    throw std::invalid_argument("pet::Calculator::response: displacements must be [K][N*3] and strains [K][9]");
  // The host list, which keeps each raw edge's slot: the tangents are the raw
  // edges', v' = u_j - u_i + e v. Kept for the next call at the same structure.
  Impl& I = *impl_;
  const System& c = I.resp_system;
  const bool same = I.resp_cached && c.n_atoms == N && c.atomic_numbers == system.atomic_numbers &&
                    c.positions == system.positions && c.cell == system.cell && c.pbc == system.pbc &&
                    c.charge == system.charge && c.spin_multiplicity == system.spin_multiplicity;
  if (!same) {
    I.resp_edges = build_edge_data(system, I.ckpt.hypers, I.ckpt.species_to_index);
    I.resp_system = system;
    I.resp_cached = true;
  }
  const EdgeData& ed = I.resp_edges;
  const int R = ed.n_raw;
  // Each direction keeps a copy of the network's activations: as many directions
  // per pass as half the card holds, at about 1.5x the saves' estimate apiece.
  std::size_t free_b = 0, total_b = 0;
  device_memory(I.opts, free_b, total_b);
  const double per_dir = 1.5 * double(I.model.bytes_per_slot()) * double(N) * double(std::max(1, ed.max_neighbors));
  // The estimate can be short (a supercell's pool holds more than the saves): a
  // pass that runs out of memory gives the pool back and runs again at half the
  // directions, and later calls start from there.
  int chunk = std::max(1, std::min(std::max(K, 1), int(0.5 * double(total_b) / per_dir)));
  if (I.resp_chunk_cap > 0) chunk = std::min(chunk, I.resp_chunk_cap);
  // and as many as the kernels' 32-bit element indices reach
  const int by_index = I.model.max_index_directions(N, ed.max_neighbors, R);
  if (by_index < 1 && K > 0)
    throw std::runtime_error("pet: " + std::to_string(N) +
                             " atoms are too many for a Hessian-vector product on one device (tensors past 2^31 "
                             "elements)");
  chunk = std::max(1, std::min(chunk, by_index));

  Response r;
  r.K = K;
  r.forces.assign(std::size_t(K) * N * 3, 0.0);
  r.virial.assign(std::size_t(K) * 6, 0.0);
  for (int k0 = 0; k0 < std::max(K, 1);) {
    const int kc = std::min(chunk, K - k0);
    DeviceEdgeData dev = I.model.upload_edge_data(ed, true);
    const std::size_t nv = std::size_t(std::max(chunk, 1)) * R * 3;
    if (I.resp_vdot.extent(0) < nv) I.resp_vdot = RView1D("pet:vdot", nv);
    if ((int) I.resp_slot.extent(0) < R) I.resp_slot = IView1D("pet:raw_slot", R);
    IView1D raw_slot(I.resp_slot.data(), R);
    RView2D vdot(I.resp_vdot.data(), std::size_t(std::max(kc, 0)) * R, 3);
    auto hs = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, raw_slot);  // every entry written
    for (int e = 0; e < R; ++e) hs(e) = ed.raw_slot[e];
    Kokkos::deep_copy(raw_slot, hs);
    auto hv = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, vdot);
    for (int k = 0; k < kc; ++k)
      for (int e = 0; e < R; ++e) {
        const int i = ed.raw_center[e], j = ed.raw_neigh[e];
        const double* v = &ed.raw_vec[std::size_t(e) * 3];
        const std::size_t kk = std::size_t(k0 + k);
        for (int x = 0; x < 3; ++x) {
          double t = 0.0;
          if (!displacements.empty())
            t += displacements[(kk * N + j) * 3 + x] - displacements[(kk * N + i) * 3 + x];
          if (!strains.empty())
            for (int y = 0; y < 3; ++y) t += strains[kk * 9 + x * 3 + y] * v[y];
          hv(std::size_t(k) * R + e, x) = t;
        }
      }
    Kokkos::deep_copy(vdot, hv);
    dev.raw_slot = raw_slot;
    HvpOut o;
    try {
      o = I.model.hvp(dev, std::max(kc, 0), vdot);
    } catch (const std::exception& e) {
      const bool oom = dynamic_cast<const std::bad_alloc*>(&e) || std::strstr(e.what(), "failed to allocate");
      if (!oom || kc <= 1) throw;
      I.model.release_workspace();
      I.resp_chunk_cap = chunk = std::max(1, kc / 2);
      continue;
    }
    if (k0 == 0) {
      auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.forces);
      r.base.assign(f.data(), f.data() + std::size_t(N) * 3);
    }
    if (kc <= 0) break;
    auto df = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.dforces);
    auto w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.dvir9);
    std::copy(df.data(), df.data() + std::size_t(kc) * N * 3, r.forces.begin() + std::size_t(k0) * N * 3);
    for (int k = 0; k < kc; ++k) {
      const double v[6] = {w(k, 0), w(k, 4), w(k, 8), 0.5 * (w(k, 1) + w(k, 3)), 0.5 * (w(k, 2) + w(k, 6)),
                           0.5 * (w(k, 5) + w(k, 7))};
      std::copy(v, v + 6, r.virial.begin() + std::size_t(k0 + k) * 6);
    }
    k0 += kc;
  }
  if (I.d3) add_d3_response(*I.d3, system, K, displacements, strains, r);
  return r;
}

Results Calculator::compute(const std::vector<System>& systems, bool compute_forces) const {
  if (systems.empty()) return {};
  if (systems.size() == 1) return compute(systems[0], compute_forces);
  // A batch that would outgrow device memory runs as several, joined in order.
  const auto runs = impl_->memory_runs(systems);
  if (runs.size() == 1) return compute_batch(systems, compute_forces);
  Results out;
  // A run the estimate let through that still does not fit is halved and tried
  // again, rather than failing a call whose structures each fit on their own.
  std::function<Results(std::size_t, std::size_t)> run = [&](std::size_t b, std::size_t e) -> Results {
    if (e - b == 1) return compute(systems[b], compute_forces);
    try {
      return compute_batch({systems.begin() + b, systems.begin() + e}, compute_forces);
    } catch (const std::runtime_error& err) {
      if (!std::strstr(err.what(), "out of device memory")) throw;
      impl_->model.release_workspace();
      const std::size_t m = b + (e - b) / 2;
      Results lo = run(b, m);
      const Results hi = run(m, e);
      auto join = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
      join(lo.energy, hi.energy), join(lo.per_atom_energy, hi.per_atom_energy), join(lo.forces, hi.forces);
      join(lo.virial, hi.virial), join(lo.n_atoms, hi.n_atoms), join(lo.energy_uncertainty, hi.energy_uncertainty);
      join(lo.per_atom_energy_uncertainty, hi.per_atom_energy_uncertainty);
      join(lo.energy_ensemble, hi.energy_ensemble);
      for (const int id : hi.struct_id) lo.struct_id.push_back(id + int(m - b));
      lo.n_ensemble = std::max(lo.n_ensemble, hi.n_ensemble);
      return lo;
    }
  };
  for (const auto& [b, e] : runs) {
    const Results r = run(b, e);
    auto append = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
    append(out.energy, r.energy);
    append(out.per_atom_energy, r.per_atom_energy);
    append(out.forces, r.forces);
    append(out.virial, r.virial);
    append(out.n_atoms, r.n_atoms);
    append(out.energy_uncertainty, r.energy_uncertainty);
    append(out.per_atom_energy_uncertainty, r.per_atom_energy_uncertainty);
    append(out.energy_ensemble, r.energy_ensemble);
    out.n_ensemble = r.n_ensemble;
    for (const int id : r.struct_id) out.struct_id.push_back(id + int(b));
  }
  return out;
}

// A device view into a row-major host vector.
template <class T, class V>
static void to_host(std::vector<T>& out, const V& v) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  const std::size_t n0 = h.extent(0), n1 = h.extent(1);
  out.resize(n0 * n1);
  for (std::size_t i = 0; i < n0; ++i)
    for (std::size_t c = 0; c < n1; ++c) {
      if constexpr (V::rank == 1) out[i] = h(i);
      else out[i * n1 + c] = h(i, c);
    }
}

// The latest evaluation's uncertainty, when it was asked for.
static void add_uncertainty(Results& out, const PetModel& model) {
  if (!model.uncertainty()) return;
  const Uncertainty& u = model.last_uncertainty();
  to_host(out.energy_uncertainty, u.energy);
  to_host(out.per_atom_energy_uncertainty, u.per_atom);
  out.n_ensemble = model.n_ensemble();
  if (out.n_ensemble) to_host(out.energy_ensemble, u.ensemble);
}

Results Calculator::compute_batch(const std::vector<System>& systems, bool compute_forces) const {
  auto& I = *impl_;
  BatchResult br;
  if (I.opts.device_neighbors) {
    const DeviceGeom g = stage_systems(I.nbr_ws, systems, I.ckpt.species_to_index);
    DeviceEdgeData dev = build_nef_device(g, I.ckpt.hypers, I.model.probes(), I.model.n_probes(), I.nbr_ws,
                                          I.nbr_edge_map, I.nbr_m_high, I.opts.cache_neighbors ? &I.cache : nullptr);
    br = I.model.energy_forces_batch(dev, compute_forces);
    if (I.d3) add_device(br, I.d3->evaluate(I.d3_staged(g), compute_forces), compute_forces);
  } else {
    br = I.model.energy_forces_batch(systems, compute_forces);
  }

  Results out;
  for (const auto& s : systems) out.n_atoms.push_back(s.n_atoms);
  to_host(out.energy, br.energy);
  to_host(out.per_atom_energy, br.per_atom);
  add_uncertainty(out, I.model);
  if (compute_forces) {
    to_host(out.forces, br.forces);
    to_host(out.struct_id, br.struct_id);
    to_host(out.virial, br.virial);
  }
  if (I.d3 && !I.opts.device_neighbors) add_results(out, I.d3->compute(systems, compute_forces), compute_forces);
  return out;
}

// An evaluation on the session's list, back in the engine's order.
Results Calculator::session_results(const DeviceEdgeData& dev, bool compute_forces, bool edge_gradients,
                                    bool keep_grid) const {
  auto& I = *impl_;
  BatchResult br = I.model.energy_forces_batch(dev, compute_forces);
  D3::Out d3o;
  if (I.d3) add_device(br, d3o = I.d3->evaluate(I.d3_session_atoms(), compute_forces, keep_grid), compute_forces);
  Results out;
  out.n_atoms = {dev.n_atoms};
  to_host(out.energy, br.energy);
  to_host(out.per_atom_energy, br.per_atom);
  add_uncertainty(out, I.model);
  if (!compute_forces) return out;
  to_host(out.forces, br.forces);
  to_host(out.virial, br.virial);
  out.struct_id.assign(dev.n_atoms, 0);
  if (!edge_gradients) return out;
  if (I.d3 && d3o.atom_virial.extent(0) > 0) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d3o.atom_virial);
    out.atom_virial.assign(std::size_t(dev.n_atoms) * 6, 0.0);
    for (std::size_t i = 0; i < h.extent(0); ++i)
      for (int k = 0; k < 6; ++k) out.atom_virial[6 * i + k] = h(i, k);
  }
  if (I.model.non_conservative())
    throw std::runtime_error("pet::Calculator: edge gradients need the backward, which non_conservative skips");
  // A half list's pair gets both directions: g(i -> j) - g(j -> i).
  const EdgeSession& s = I.md;
  out.edge_gradient.assign(std::size_t(s.n_pairs) * 3, 0.0);
  if (br.edge_grad.extent(0) > 0) {
    std::vector<double> g;
    to_host(g, br.edge_grad);
    if (s.src.empty())  // a list set on the device: the edges are the engine's pairs, as listed
      for (std::size_t k = 0; k < out.edge_gradient.size() && k < g.size(); ++k) out.edge_gradient[k] = g[k];
    for (std::size_t e = 0; e < s.src.size(); ++e)
      for (int c = 0; c < 3; ++c) out.edge_gradient[std::size_t(s.src[e]) * 3 + c] += s.dir[e] * g[e * 3 + c];
  }
  return out;
}

Results Calculator::compute_edges(const EdgeListView& edges, bool compute_forces, bool edge_gradients) const {
  auto& I = *impl_;
  I.md.set(edges, I.ckpt.species_to_index);
  I.d3_session(edges.periodic, edges.shifts && edges.cell);
  const DeviceEdgeData& dev =
      I.md.step(edges.positions, false, edges.cell, I.ckpt.hypers, I.model.probes(), I.model.n_probes(), false);
  return session_results(dev, compute_forces, edge_gradients, false);
}

BatchResult Calculator::compute_pairs(const DevicePairListView& pairs, const double* positions, const double* cell,
                                      bool compute_forces) const {
  auto& I = *impl_;
  I.md.set(pairs, I.ckpt.species_to_index);
  I.d3_session(pairs.periodic, cell != nullptr);
  const DeviceEdgeData& dev =
      I.md.step(positions, true, cell, I.ckpt.hypers, I.model.probes(), I.model.n_probes(), false);
  BatchResult br = I.model.energy_forces_batch(dev, compute_forces);
  if (I.d3) add_device(br, I.d3->evaluate(I.d3_session_atoms(), compute_forces), compute_forces);
  return br;
}

void Calculator::set_neighbors(const EdgeListView& list) {
  impl_->md.set(list, impl_->ckpt.species_to_index);
  impl_->d3_session(list.periodic, list.shifts && list.cell);
}
void Calculator::set_neighbors(const DeviceEdgeListView& list) {
  impl_->md.set(list, impl_->ckpt.species_to_index);
  impl_->d3_session(list.periodic, list.image_of && list.cell);
}

Results Calculator::compute_step(const double* positions, const double* cell, bool compute_forces,
                                 bool edge_gradients) const {
  auto& I = *impl_;
  for (;;) {
    const DeviceEdgeData& dev = I.md.step(positions, false, cell, I.ckpt.hypers, I.model.probes(),
                                          I.model.n_probes(), I.opts.md_fixed_shapes);
    Results r = session_results(dev, compute_forces, edge_gradients, true);
    const bool d3_over = I.d3 && I.d3->overflowed();
    if (!I.md.overflowed() && !d3_over) return r;
    if (d3_over) I.d3->reset_grid();  // an atom left D3's box: again, around where they are now
    else I.md.grow();                 // the capacities did not hold: again, with more room
  }
}

Calculator::Totals Calculator::compute_step(const DeviceArrays& a, const double* cell) const {
  auto& I = *impl_;
  // The totals first, with whether fixed shapes held: if not, again with more
  // room, before anything is added into the engine's arrays.
  Totals t;
  BatchResult br;
  const bool forces = a.forces != nullptr;
  auto work = [&]() -> BatchResult {
    const DeviceEdgeData& dev = I.md.step(a.positions, true, cell, I.ckpt.hypers, I.model.probes(),
                                          I.model.n_probes(), I.opts.md_fixed_shapes);
    BatchResult r = I.model.energy_forces_batch(dev, forces);
    if (I.d3) {
      I.d3_out = I.d3->evaluate(I.d3_session_atoms(), forces, true);
      add_device(r, I.d3_out, forces);
    }
    auto tot = I.totals, energy = r.energy;
    auto virial = r.virial;
    auto over = dev.overflow;
    IView1D d3_over = I.d3 ? I.d3->overflow_flag() : IView1D();
    const bool has_virial = forces && virial.extent(0) > 0, has_over = over.extent(0) > 0;
    const bool has_d3_over = d3_over.extent(0) > 0;
    Kokkos::parallel_for(
        "md_totals", RangePolicy(0, 1), KOKKOS_LAMBDA(int) {
          tot(0) = energy(0);
          for (int k = 0; k < 6; ++k) tot(1 + k) = has_virial ? virial(0, k) : 0.0;
          tot(7) = (has_over ? over(0) : 0) + (has_d3_over && d3_over(0) ? 2 : 0);
        });
    Kokkos::deep_copy(ExecSpace(), I.h_totals, tot);
    return r;
  };
  for (;;) {
    // Recorded once the capacities are sized (sizing reads counts back). The
    // cell reaches a replay through set_cell.
#if defined(PET_HAVE_GRAPHS)
    const bool record = I.opts.md_fixed_shapes && I.model.graphs() && I.md.M > 0 && !ozaki_active();
#else
    const bool record = false;
#endif
    Exchange* const engine = I.md.dev.exchange;
    if (record) {
      I.md.set_cell(cell);
      const GraphCache<BatchResult>::Key key{
          (std::uintptr_t) forces, (std::uintptr_t) a.positions, (std::uintptr_t) I.md.dev.n_atoms,
          (std::uintptr_t) I.md.dev.n_raw, (std::uintptr_t) I.md.M, (std::uintptr_t) I.md.E_cap,
          (std::uintptr_t) I.md.L_cap, (std::uintptr_t) engine, I.md.ws.generation(), I.model.ws_generation(),
          lowp_generation(), numerics_key(), I.d3 ? I.d3->generation() : 0};
      const bool just_sized = I.md.sized;  // the last step ran these shapes: nothing left to allocate
      I.md.sized = false;
      I.model.set_graphs(false);  // one recording: the model's own graph is inside it
      if (!engine) {
        br = I.step_graph.run(key, work, just_sized);
      } else if (I.ex_graph.ready() && key == I.ex_key) {
        I.ex_graph.replay();
        br = I.ex_out;
      } else if (just_sized) {
        I.cut.real = engine, I.cut.rec = &I.ex_graph;
        I.md.dev.exchange = &I.cut;
        try {
          I.ex_graph.begin();
          br = work();
          I.ex_graph.finish();
        } catch (...) {
          I.md.dev.exchange = engine;
          I.model.set_graphs(true);
          throw;
        }
        I.md.dev.exchange = engine;
        I.ex_key = key, I.ex_out = br;
      } else {
        br = work();
      }
      I.model.set_graphs(true);
    } else {
      br = work();
    }
    ExecSpace().fence("pet: compute_step totals");
    if (I.h_totals(7) == 0.0) break;
    const int over = int(I.h_totals(7));
    if (over & 2) I.d3->reset_grid();  // an atom left D3's box: again, around where they are now
    if (over & 1) I.md.grow();         // the capacities did not hold: again, with more room
  }
  t.energy = I.h_totals(0);
  const DeviceEdgeData& dev = I.md.dev;
  const int N = dev.n_atoms;
  using Out = Kokkos::View<double**, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryUnmanaged>;
  if (a.forces) {
    auto forces = br.forces;
    const Out f(a.forces, N, 3);
    Kokkos::parallel_for(
        "md_add_forces", RangePolicy(0, N), KOKKOS_LAMBDA(int i) {
          for (int c = 0; c < 3; ++c) f(i, c) += forces(i, c);
        });
  }
  if (a.per_atom_energy) {
    auto e = br.per_atom;
    const Kokkos::View<double*, MemSpace, Kokkos::MemoryUnmanaged> out(a.per_atom_energy, N);
    Kokkos::parallel_for(
        "md_add_energy", RangePolicy(0, N), KOKKOS_LAMBDA(int i) { out(i) += e(i); });
  }
  // Each directed edge's sym(v (x) g), half to each end, gathered per atom: its
  // own edges, their partners (the edges into it), and the partnerless edges
  // into it.
  if (a.per_atom_virial && I.model.non_conservative())
    throw std::runtime_error("pet::Calculator: per-atom virials need the backward, which non_conservative skips");
  if (a.per_atom_virial && br.edge_grad.extent(0) > 0) {
    auto g = br.edge_grad;
    auto v = dev.raw_vec;
    auto roff = dev.raw_off, rrev = dev.raw_reverse, ooff = dev.orphan_off, oedge = dev.orphan_edge;
    const bool orphans = oedge.extent(0) > 0;
    const double scale = 0.5 * a.virial_scale;
    const Out w(a.per_atom_virial, N, 6);
    Kokkos::parallel_for(
        "md_atom_virial", RangePolicy(0, N), KOKKOS_LAMBDA(int i) {
          double s[6] = {0, 0, 0, 0, 0, 0};
          auto add = [&](int e) {
            s[0] += v(e, 0) * g(e, 0), s[1] += v(e, 1) * g(e, 1), s[2] += v(e, 2) * g(e, 2);
            s[3] += 0.5 * (v(e, 0) * g(e, 1) + v(e, 1) * g(e, 0));
            s[4] += 0.5 * (v(e, 0) * g(e, 2) + v(e, 2) * g(e, 0));
            s[5] += 0.5 * (v(e, 1) * g(e, 2) + v(e, 2) * g(e, 1));
          };
          for (int e = roff(i); e < roff(i + 1); ++e) {
            add(e);
            if (rrev(e) >= 0) add(rrev(e));
          }
          if (orphans)
            for (int k = ooff(i); k < ooff(i + 1); ++k) add(oedge(k));
          for (int k = 0; k < 6; ++k) w(i, k) += scale * s[k];
        });
  }
  if (a.per_atom_virial && I.d3 && a.forces) {
    auto dw = I.d3_out.atom_virial;
    const Out w(a.per_atom_virial, N, 6);
    const double scale = a.virial_scale;
    Kokkos::parallel_for(
        "md_atom_virial_d3", RangePolicy(0, dw.extent(0)), KOKKOS_LAMBDA(int i) {
          for (int k = 0; k < 6; ++k) w(i, k) += scale * dw(i, k);
        });
  }
  if (!a.forces) return t;
  for (int k = 0; k < 6; ++k) t.virial[k] = I.h_totals(1 + k);
  return t;
}

double Calculator::ghost_cutoff() const {
  const Hypers& h = impl_->ckpt.hypers;
  const int feedforward = h.featurizer_type == FeaturizerType::FeedForward ? 1 : 0;
  const double pet = (h.num_gnn_layers + feedforward + (h.adaptive() ? 1 : 0)) * h.cutoff;
  return impl_->d3 ? std::max(pet, impl_->d3->ghost_cutoff(false)) : pet;
}

double Calculator::exchange_ghost_cutoff() const {
  return impl_->d3 ? std::max(cutoff(), impl_->d3->ghost_cutoff(true)) : cutoff();
}

const D3* Calculator::d3() const { return impl_->d3.get(); }

BatchResult Calculator::compute_device(const DeviceGeom& geom, bool compute_forces) const {
  DeviceEdgeData dev = build_nef_device(
      geom, impl_->ckpt.hypers, impl_->model.probes(), impl_->model.n_probes(), impl_->nbr_ws,
      impl_->nbr_edge_map, impl_->nbr_m_high,
      impl_->opts.cache_neighbors ? &impl_->cache : nullptr);
  BatchResult br = impl_->model.energy_forces_batch(dev, compute_forces);
  if (impl_->d3) add_device(br, impl_->d3->evaluate(impl_->d3_staged(geom), compute_forces), compute_forces);
  return br;
}

std::size_t Calculator::workspace_bytes() const { return impl_->model.workspace_bytes(); }

std::vector<std::pair<std::string, std::size_t>> Calculator::workspace_breakdown() const {
  return impl_->model.workspace_breakdown();
}

MemoryPlan Calculator::memory_plan() const { return impl_->model.memory_plan(); }
std::string Calculator::memory_report() const { return impl_->model.memory_report(); }

int Calculator::recommended_batch_atoms() const {
  if (impl_->opts.max_batch_atoms > 0) return impl_->opts.max_batch_atoms;

  // Before the first evaluation M is unknown: sizes that fit a 16 GiB card.
  const int bootstrap =
      (impl_->ckpt.hypers.featurizer_type == FeaturizerType::Residual) ? 2048 : 4096;

  const std::size_t pool = impl_->model.workspace_bytes();
  const long slots = impl_->model.peak_edge_slots();
  if (pool == 0 || slots < kMinSampleSlots) return bootstrap;

  const int m = std::max(1, impl_->model.peak_max_neighbors());
  const long by_memory = static_cast<long>(impl_->memory_slots(kMemCardFraction) / m);
  const long by_throughput = kMaxEdgeSlots / m;
  long atoms = std::min(by_memory, by_throughput);
  atoms = std::min<long>(std::max<long>(atoms, 256), 65536);
  return static_cast<int>(atoms);
}

}  // namespace pet
