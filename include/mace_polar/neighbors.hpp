#pragma once

#include <array>
#include <vector>

#include "mace_polar/config.hpp"
#include "mace_polar/kokkos.hpp"

namespace mlip {
class Exchange;
class PolarComm;
}

namespace mace_polar {

// Batched graph representation on host & device.
// Edges follow MACE convention:
//   sender   = edge_src[e]
//   receiver = edge_dst[e]
//   vec[e]   = pos[dst] - pos[src] + shift[e] @ cell[graph]
//   dist[e]  = |vec[e]|
// Includes CSR adjacency by sender (src_offsets) AND by receiver (dst_offsets, dst_edges)
// so both forward scatter and backward gather run with ZERO atomic_adds!
struct BatchedGraph {
  int n_graphs = 0;
  int n_atoms = 0;
  int n_edges = 0;
  // Owned-atom count for domain-decomposed MD (B == 1): atoms [0, n_local)
  // contribute to energy; [n_local, n_atoms) are ghosts. -1 means all owned.
  int n_local = -1;
  // Always compute d_strain = sum_e sym(v_e (x) g_e) even when pbcs == 0 (for MD ghost mode).
  bool force_virial = false;
  // Optional MPI collective hook for distributed PolarMACE (B == 1).
  mlip::PolarComm* polar_comm = nullptr;
  // Optional 1-cutoff node-feature halo exchange for multi-layer MACE / PolarMACE.
  mlip::Exchange* node_exchange = nullptr;

  // Host metadata (small, per-graph)
  std::vector<int> atom_offsets;            // [n_graphs + 1]
  std::vector<int> n_atoms_per_graph;       // [n_graphs]
  std::vector<std::array<double, 9>> cells; // [n_graphs], rows = lattice vectors
  std::vector<std::array<double, 9>> rcells;// [n_graphs], rows = 2*pi * cell^{-T}
  std::vector<double> volumes;              // [n_graphs]
  std::vector<std::array<int, 3>> pbcs;     // [n_graphs]
  std::vector<double> total_charges;        // [n_graphs]
  std::vector<double> total_spins;          // [n_graphs]
  std::vector<std::array<double, 3>> external_fields;  // [n_graphs]

  // Device views (allocated from Workspace)
  IView1D species;       // [n_atoms] index into model.atomic_numbers
  IView1D batch;         // [n_atoms] owning graph id
  RView2D positions;     // [n_atoms, 3]
  IView1D edge_src;      // [n_edges]
  IView1D edge_dst;      // [n_edges]
  RView2D edge_vec;      // [n_edges, 3]
  RView1D edge_dist;     // [n_edges]

  // CSR by sender (edges are already ordered by sender i: [src_offsets(i), src_offsets(i+1)))
  IView1D src_offsets;   // [n_atoms + 1]
  // CSR by receiver: edges into j are dst_edges[dst_offsets(j) .. dst_offsets(j+1))
  IView1D dst_offsets;   // [n_atoms + 1]
  IView1D dst_edges;     // [n_edges]
};

// Persistent Verlet-skin candidate neighbor cache owned by Calculator::Impl.
// Reuses candidate (src, dst, shift) pairs whenever max atom displacement + cell drift < skin,
// turning steady-state neighbor list construction into a single O(E_cand) device filter pass!
struct NeighborCache {
  bool valid = false;
  bool device_refs_valid = false;
  double r_max = 0.0;
  double skin = 0.5;
  int n_graphs = 0;
  int n_atoms = 0;
  int n_cand = 0;

  std::vector<int> atom_offsets;
  std::vector<int> n_atoms_per_graph;
  std::vector<int> atomic_numbers;
  std::vector<std::array<int, 3>> pbcs;
  std::vector<std::array<double, 9>> ref_cells;
  std::vector<std::array<double, 9>> ref_inv_cells;
  std::vector<double> ref_diam;
  std::vector<double> ref_positions;

  // Device snapshots for zero-host-copy Verlet validity checks in compute_device()
  RView2D d_ref_pos;        // [n_atoms, 3]
  RView2D d_ref_cells;      // [n_graphs, 9]
  RView2D d_ref_inv_cells;  // [n_graphs, 9]
  RView1D d_ref_diam;       // [n_graphs]
  IView1D d_soff;           // [n_graphs]
  IView1D d_scnt;           // [n_graphs]
  IView1D d_sper;           // [n_graphs]

  IView1D species;       // [n_atoms]
  IView1D batch;         // [n_atoms]
  IView1D cand_src_off;  // [n_atoms + 1]
  IView1D cand_dst;      // [n_cand]
  IView2D cand_shift;    // [n_cand, 3]
};

// Build a batched neighbor list directly on ExecSpace using Workspace scratch
// (optionally leveraging Verlet skin caching + GPU cell list when cache != nullptr).
BatchedGraph build_batched_graph(Workspace& ws,
                                 const std::vector<System>& systems,
                                 const std::vector<int>& z_to_species,
                                 double r_max,
                                 NeighborCache* cache = nullptr,
                                 double skin = -1.0);

// Zero-copy device-resident batched neighbor list builder for DeviceGeom stepping loops.
// On Verlet cache hit, performs only a single device reduction and O(E_cand) device filter.
BatchedGraph build_batched_graph_device(Workspace& ws,
                                        int B, int Ntot,
                                        RView2D pos, IView1D sid, IView1D spec,
                                        IView1D soff, IView1D scnt, IView1D sper,
                                        RView2D scell,
                                        double r_max,
                                        NeighborCache* cache = nullptr,
                                        double skin = -1.0,
                                        bool need_host_cells = false);

}  // namespace mace_polar
