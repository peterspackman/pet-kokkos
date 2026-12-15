// The high-level entry point: load a PET model once, evaluate structures with it
// many times.
//
// Units are the model's: Angstrom, eV, eV/A. The virial is the symmetric
// W = V * stress, in Voigt order [xx, yy, zz, xy, xz, yz]; a strain-DOF optimizer
// usually wants the off-diagonals doubled (dE/d(eps)), which is the consumer's
// to do.
//
// Kokkos must be initialized before a Calculator is made and stay so while it
// lives. The library never initializes or finalizes Kokkos: that belongs to the
// application.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pet/config.hpp"
#include "pet/d3.hpp"
#include "pet/device_geometry.hpp"
#include "pet/gemm.hpp"
#include "pet/kokkos.hpp"
#include "pet/model.hpp"
#include "pet/neighbors.hpp"

namespace pet {

// Anything that changes the answer beyond rounding is off by default.
struct Options {
  // Build neighbour lists on the device. Host and device lists hold the same
  // edges in the same order, so they agree to a few fp32 ulps (~3e-8 relative);
  // tests/test_device_vs_host.cpp holds them to it.
  bool device_neighbors = true;

  // Keep a Verlet cache of the neighbour topology across calls, for a caller
  // stepping the same atoms (MD, a relaxation). See NefCache.
  bool cache_neighbors = false;

  // How the network's GEMMs run: fp32-accurate (Native on the CUDA cores, TF32x3
  // on tensor cores), or a faster, less exact mode on tensor cores (TF32, BF16,
  // FP16, FP8; see gemm.hpp). Unset leaves the default: PET_GEMM, else
  // default_gemm_mode() (Native). Process-global.
  std::optional<GemmMode> gemm;

  // How attention's products run: Native fp32, TF32x3 (as accurate, on tensor
  // cores) or TF32 (see gemm.hpp). Unset leaves the default: PET_ATTN, else
  // default_attention_mode() (Native). Process-global.
  std::optional<AttentionMode> attention;

  // The host neighbour search: vesin's cell list, or the built-in O(N^2) one.
  // Without vesin in the build, the built-in one either way. They agree on the
  // edges, not on their order, so results differ in the last bits.
  enum class Neighbors { Builtin, Vesin };
  Neighbors neighbors = Neighbors::Vesin;

  // Device memory an evaluation may use, in bytes; 0 asks the device.
  std::size_t memory_budget_bytes = 0;
  // Processes sharing the device (MPI ranks on one GPU): the budget is split.
  int device_share = 1;

  // How much of the forward the backward recomputes instead of keeping (see
  // pet::Recompute). Auto keeps everything that fits memory_budget_bytes.
  Recompute recompute = Recompute::Auto;

  // Replay a repeated evaluation (same shapes and buffers, as in a stepping
  // loop) as one CUDA graph: bit-identical, much faster for small structures.
  // CUDA, and HIP when PET_GRAPHS=1 (see calculator.cpp); PET_GRAPHS=0 turns
  // it off.
  bool graphs = true;

  // A cap on atoms per batch ahead of the memory estimate; 0 = none.
  int max_batch_atoms = 0;

  // Forces and virial from the model's non-conservative heads (upet's
  // non_conservative=True): the forward pass alone, no backward, so roughly
  // twice as fast -- but they are not the energy's gradient, so an energy and
  // its forces no longer agree, and the forces are not exactly rotationally
  // equivariant. Each structure's net force is taken out (not over several
  // ranks). Throws at construction for a model without a force head; without a
  // stress head the virial is zero. Edge gradients and per-atom virials come
  // from the backward and are not available.
  bool non_conservative = false;

  // Also compute the model's LLPR energy uncertainty (upet's
  // energy_uncertainty): each structure's and each atom's, and, for a model
  // with one, the energy ensemble. A small extra cost after the forward
  // (a triangular product per atom over the last-layer features). Throws at
  // construction for a model without one. Results-returning calls only.
  bool uncertainty = false;

  // A model whose edges taper with the cosine (pet-mols-s) has a second
  // derivative that jumps at both ends of the taper, so its Hessian jumps
  // wherever a pair distance crosses one -- which a strain derivative of the
  // force constants (quasi-harmonic free energies) trips over. This swaps in a
  // taper with the same ends and its first three derivatives zero there. It
  // changes the model (slightly: the factors differ by at most a few hundredths
  // within the taper); off by default, and nothing for a bump-tapered model.
  bool smooth_cutoff = false;

  // Add Grimme's D3 dispersion (pet/d3.hpp) to the energy, per-atom energy,
  // forces and virial of every evaluation: D3Settings::functional("pbesol"),
  // say, for a model trained on PBEsol. Off by default, and read once, when
  // the Calculator is made. D3 is not in edge gradients (compute_edges'
  // edge_gradient is PET's own; D3's forces and virial are in the totals), and
  // response() takes D3's part by central differences of its forces.
  std::optional<D3Settings> d3;

  // compute_step: give every step between neighbour-list rebuilds the same
  // shapes -- capacities for the kept edges and the neighbour count, sized with
  // room to move and grown (the step redone) when outgrown -- so each replays
  // one CUDA/HIP graph instead of launching ~200 kernels. PET_MD_FIXED=0|1
  // overrides it.
  bool md_fixed_shapes = false;
};

// Energy, forces and virial for B structures of Ntot atoms in all.
struct Results {
  std::vector<double> energy;           // [B] eV
  std::vector<double> per_atom_energy;  // [Ntot] eV
  std::vector<double> forces;           // [Ntot*3] eV/A, F = -dE/dx
  std::vector<double> virial;           // [B*6] eV, the symmetric W, Voigt order
  std::vector<int> struct_id;           // [Ntot] each atom's structure
  std::vector<int> n_atoms;             // [B]
  // compute_edges only: dE/dv for each of the engine's edges v = r_j - r_i, in
  // its order (0 past the cutoff). Forces, the virial, per-atom stress, heat
  // flux... are all folds of it: F_i = sum over i's edges of g - sum over edges
  // into i of g, W = sum over edges of v (x) g.
  std::vector<double> edge_gradient;    // [n_edges*3] eV/A
  // With edge gradients and Options::d3: D3's share of the per-atom virial
  // (W = sum v (x) dE/dv, Voigt; each pair half to each end), which is in no
  // edge gradient. [n_atoms*6] eV; empty otherwise.
  std::vector<double> atom_virial;
  // Options::uncertainty only: the LLPR energy uncertainty (a standard
  // deviation), and the ensemble's members, which average to `energy`.
  std::vector<double> energy_uncertainty;           // [B] eV
  std::vector<double> per_atom_energy_uncertainty;  // [Ntot] eV
  std::vector<double> energy_ensemble;              // [B*n_ensemble] eV
  int n_ensemble = 0;
};

// Whether the build can use vesin for the host neighbour search.
bool vesin_available();

// Where a named model is looked for, in order: $PET_MODEL_DIR (':'-separated),
// ./models and ., $XDG_DATA_HOME/pet/models (else ~/.local/share/pet/models),
// and this source tree's models/. A directory counts only if it holds both
// <name>.json and <name>.safetensors.
std::vector<std::string> model_search_dirs();

// The physical device this process computes on (its PCI bus id), the same
// whichever devices CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES leave visible:
// processes that report the same one share it (Options::device_share). Empty
// without a GPU.
std::string device_identity();

// A model name ("pet-mad-xs") or a path prefix to <spec>.json and
// <spec>.safetensors, to the two paths; empty is the default model. Throws,
// listing where it looked, if a named model is not found.
void resolve_model(const std::string& spec, std::string& json_out, std::string& weights_out);

// A single structure goes to the device neighbour path when its raw edge count
// (every pair within the cutoff) is estimated above this. The host path's cost
// is its single-threaded work over that list; the device's is mostly fixed. At
// PET-MAD's 7.5 A raw cutoff a 64-atom diamond cell (~20k raw edges) is 2.4x
// faster on the device (3.1 vs 7.4 ms, the device search on its cell list), an
// 8-atom one (~2.5k) 1.5x faster on the host, a molecule far faster there.
constexpr double kDeviceSingleMinRawEdges = 1e4;

// A loaded model. Reuse one across calls: it holds the scratch pools, caches and
// recorded graphs that make a stepping loop cheap.
class Calculator {
 public:
  // Resolve `spec` as above; empty = the default model.
  explicit Calculator(const std::string& spec = "", Options opts = {});
  Calculator(const std::string& model_json, const std::string& model_weights, Options opts = {});
  ~Calculator();
  Calculator(Calculator&&) noexcept;
  Calculator& operator=(Calculator&&) noexcept;
  Calculator(const Calculator&) = delete;
  Calculator& operator=(const Calculator&) = delete;

  // One structure, on the host or device neighbour path by size
  // (kDeviceSingleMinRawEdges).
  Results compute(const System& system, bool compute_forces = true) const;
  // Several structures as one evaluation. Edges never cross structures, so each
  // gets the answer it would alone (to the bit on the host path). A batch too big
  // for device memory (or for max_batch_atoms) runs as several, in order; one
  // structure goes to the overload above.
  Results compute(const std::vector<System>& systems, bool compute_forces = true) const;

  // The derivatives of the forces and the virial along K directions, exactly: a
  // Hessian-vector product, by differentiating the forward and backward along
  // each direction, with no finite step. Direction k displaces the atoms by
  // displacements[k] ([N * 3], A per unit t) and strains the structure by
  // strains[k] ([9], row-major e: positions and cell go to x (I + t e)^T); either
  // may be empty, as zeros. One structure (not a batch), any of the models'
  // featurizers and adaptive cutoffs; not long-range or ZBL terms.
  struct Response {
    int K = 0;
    std::vector<double> forces;   // [K][N * 3] d(forces)/dt, eV/A per unit t
    std::vector<double> virial;   // [K][6] d(virial)/dt, as Results::virial
    std::vector<double> base;     // [N * 3] the forces themselves
  };
  Response response(const System& system, int K, const std::vector<double>& displacements,
                    const std::vector<double>& strains) const;

  // Structures staged on the device, from this Calculator's pool, for a caller
  // that steps them there (a relaxation, MD): move geom.pos and geom.scell in
  // place, then compute_device. Staging resets the neighbour cache.
  DeviceGeom stage(const std::vector<System>& systems) const;
  // From staged geometry, results left on the device. With a smaller geom.B and
  // geom.Ntot, the leading structures only. A driver that packs the structures
  // still running to the front writes where each went in geom.staged, and the
  // neighbour cache (cache_neighbors) follows them without searching again.
  BatchResult compute_device(const DeviceGeom& geom, bool compute_forces = true) const;

  // Atoms and edges from an MD engine's own neighbour list (see EdgeListView):
  // the energy of the owned atoms, forces on every atom, ghosts included (the
  // engine sums those back to their owners), the virial and the edge gradients.
  // Ghosts must reach ghost_cutoff() past the owned atoms, and every atom within
  // ghost_cutoff() - cutoff() must have its full neighbour list.
  // Edge gradients cost a copy of every edge back to the host: off when unused.
  // It replaces any list set_neighbors holds.
  Results compute_edges(const EdgeListView& edges, bool compute_forces = true, bool edge_gradients = true) const;

  // The same for an MD engine stepping one list: set_neighbors when the engine
  // rebuilds it, then compute_step every step with the atoms' positions in the
  // same order (and the cell, if the list has shifts). The list crosses to the
  // device once per rebuild; a step moves positions and results. Pairs that
  // drift past the cutoff weigh nothing; pairs past the list's own reach are the
  // engine's to rebuild for, as with any Verlet list. See md_fixed_shapes.
  void set_neighbors(const EdgeListView& list);
  // A list already on the device (DeviceEdgeListView), set without a host copy.
  void set_neighbors(const DeviceEdgeListView& list);
  Results compute_step(const double* positions, const double* cell = nullptr, bool compute_forces = true,
                       bool edge_gradients = false) const;

  // compute_step for an engine whose arrays live on the device (LAMMPS's KOKKOS
  // package): device pointers, [n, 3] row-major doubles, forces added into. Only
  // the totals cross to the host. Optional per-atom outputs, added into too:
  // energy [n], and the virial [n, 6] (xx yy zz xy xz yz) -- each pair's
  // symmetrised v (x) dE/dv, half to each end, times virial_scale (LAMMPS's sign
  // is -1). They sum to the returned virial (times virial_scale). No forces
  // pointer: the energy only, without the backward pass.
  struct DeviceArrays {
    const double* positions = nullptr;
    double* forces = nullptr;
    double* per_atom_energy = nullptr;
    double* per_atom_virial = nullptr;
    double virial_scale = 1.0;
  };
  struct Totals {
    double energy = 0.0;
    double virial[6] = {0, 0, 0, 0, 0, 0};  // as Results::virial
  };
  Totals compute_step(const DeviceArrays& arrays, const double* cell = nullptr) const;
  // An engine's pairs on the device in any order (DevicePairListView), set and
  // evaluated in one call: positions [n_atoms, 3] row-major device memory in the
  // engine's order, cell [9] host memory (needed with shifts). The results stay
  // on the device, in the list's numbering (renumber applied), in this
  // Calculator's own views: valid until its next evaluation. It replaces any
  // list set_neighbors holds.
  BatchResult compute_pairs(const DevicePairListView& pairs, const double* positions, const double* cell = nullptr,
                            bool compute_forces = true) const;
  // How far past its owned atoms an engine must supply ghosts: one cutoff per
  // message-passing layer, one more for the feedforward featurizer, which
  // combines the reversed messages once more after the last layer, and one more
  // for an adaptive cutoff, which needs each of those atoms' complete
  // neighbourhoods; with D3, at least its reach
  // (D3::ghost_cutoff without an exchange).
  double ghost_cutoff() const;
  // The same for an engine with an Exchange (ghosts one cutoff deep): PET's
  // cutoff, or with D3 its pair cutoff if longer.
  double exchange_ghost_cutoff() const;
  // The D3 correction Options::d3 asked for, or null.
  const D3* d3() const;

  const Hypers& hypers() const;
  double cutoff() const;
  const std::vector<int>& atomic_types() const;  // supported atomic numbers, ascending
  bool supports(int atomic_number) const;
  const std::string& length_unit() const;
  const std::string& energy_unit() const;
  // Applied internally; exposed as a fingerprint of which checkpoint is loaded.
  double energy_scale() const;
  // Whether the model has non-conservative force and stress heads
  // (Options::non_conservative).
  bool has_non_conservative_forces() const;
  bool has_non_conservative_stress() const;
  // Whether the model has an LLPR energy uncertainty (Options::uncertainty),
  // and its ensemble's size (0: none).
  bool has_uncertainty() const;
  int n_ensemble() const;

  // Atoms per batch the device can afford: the smaller of what memory allows
  // (the backward's saves scale with atoms x neighbours) and where throughput
  // stops improving. The neighbour count is known only once something has been
  // evaluated, so ask per chunk.
  int recommended_batch_atoms() const;

  // Device scratch held, and what holds it.
  std::size_t workspace_bytes() const;
  std::vector<std::pair<std::string, std::size_t>> workspace_breakdown() const;
  // The latest evaluation's memory decision (shapes, recompute tier, estimate
  // against budget), and the same with the pool and device memory as text.
  MemoryPlan memory_plan() const;
  std::string memory_report() const;

  Options& options();
  const Options& options() const;

 private:
  Results compute_batch(const std::vector<System>& systems, bool compute_forces) const;
  Results session_results(const DeviceEdgeData& dev, bool compute_forces, bool edge_gradients, bool keep_grid) const;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pet
