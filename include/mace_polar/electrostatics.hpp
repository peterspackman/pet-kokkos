#pragma once

#include <array>
#include <memory>
#include <vector>

#include "mace_polar/kokkos.hpp"
#include "mace_polar/model.hpp"
#include "mace_polar/neighbors.hpp"

namespace mace_polar {

struct PmeState;

// Precomputed per-graph k-vector list + cached trig/Gaussian tables on device
// (or smooth-PME plans/splines when KokkosFFT PME is active).
// Reused across all recursion steps, both spin channels, energy, and backward.
struct KSpaceGeometry {
  int n_graphs = 0;
  int n_k = 0;
  int total_pairs = 0;
  bool has_cached_trig = false;
  bool any_open = false;
  bool any_pbc = false;
  bool use_pme = false;
  std::shared_ptr<PmeState> pme;

  std::vector<int> k_offsets;  // [n_graphs + 1]
  RView2D k_vecs;              // [n_k, 3]
  RView1D k_norm2;             // [n_k]
  IView1D k_graph;             // [n_k]
  RView1D volumes;             // [n_graphs]
  IView1D graph_is_pbc;        // [n_graphs], 1 if periodic, 0 if open
  IView1D atom_offsets;        // [n_graphs + 1]
  IView1D k_offsets_dev;       // [n_graphs + 1]

  // Cached per-k Gaussians and per-(k, atom) cos/sin tables (Workspace-backed)
  RView1D ed;                  // [n_k] exp(-0.5 * sig_d^2 * k^2)
  RView2D es;                  // [n_k, n_sig] exp(-0.5 * sig_r[s]^2 * k^2)
  std::vector<int> pair_offsets_host;  // [n_graphs + 1]
  IView1D pair_offsets;                // [n_graphs + 1], graph b has (k_cnt[b] * a_cnt[b]) pairs
  RView1D cos_kr;                      // [total_pairs]
  RView1D sin_kr;                      // [total_pairs]
};

KSpaceGeometry build_kspace_geometry(Workspace& ws, const BatchedGraph& g, const PolarParams& p);
void update_kspace_trig(KSpaceGeometry& kg, const BatchedGraph& g);
// Fast NPT / cell-relaxation path: when smooth-PME is active and existing FFT grid dimensions
// remain valid for the updated cells, refresh only the reciprocal metric + volumes + B-splines
// without recreating cuFFT/hipFFT plans. Returns true if updated in place.
bool try_update_kspace_cell(KSpaceGeometry& kg, const BatchedGraph& g, const PolarParams& p);

// Forward GTO electrostatic features for a single spin channel.
// When cache_slot >= 0 and smooth-PME is active, caches the global F[Q] spectrum for reuse in backward.
void gto_features_fwd(Workspace& ws, RView2D out_feat, RView2D q, const BatchedGraph& g,
                      const KSpaceGeometry& kgeom, const PolarParams& p, int cache_slot = -1);

// Exact analytic VJP of gto_features_fwd.
// When cache_slot >= 0 and smooth-PME is active, reuses the cached global F[Q] spectrum from forward.
void gto_features_bwd(Workspace& ws, RView2D d_q, RView2D d_pos, RView2D d_strain, RView2D d_feat,
                      RView2D q, const BatchedGraph& g, const KSpaceGeometry& kgeom,
                      const PolarParams& p, int cache_slot = -1);

// Forward GTO electrostatic Coulomb energy.
// If per_atom_e is non-empty, accumulates per-owned-atom electrostatic energy share
// (E_kspace / N_global - E_self_i) so sum_i per_atom_e(i) == energy(b) across ranks.
void gto_energy_fwd(Workspace& ws, RView1D energy, RView2D q, const BatchedGraph& g,
                    const KSpaceGeometry& kgeom, const PolarParams& p,
                    RView1D per_atom_e = RView1D());

// Exact analytic VJP of gto_energy_fwd.
// When reuse_fwd_spec is true and smooth-PME is active, reuses pg.spec_q from gto_energy_fwd.
void gto_energy_bwd(Workspace& ws, RView2D d_q, RView2D d_pos, RView2D d_strain, RView2D q,
                    const BatchedGraph& g, const KSpaceGeometry& kgeom, const PolarParams& p,
                    bool reuse_fwd_spec = false);

}  // namespace mace_polar
