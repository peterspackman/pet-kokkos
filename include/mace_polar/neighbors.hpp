#pragma once

#include <array>
#include <vector>

#include "mace_polar/config.hpp"
#include "mace_polar/kokkos.hpp"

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

// Build a batched neighbor list directly on ExecSpace using Workspace scratch.
BatchedGraph build_batched_graph(Workspace& ws,
                                 const std::vector<System>& systems,
                                 const std::vector<int>& z_to_species,
                                 double r_max);

}  // namespace mace_polar
