// Domain-decomposition communication hook for MD engines (e.g. LAMMPS over MPI)
// when running with 1-cutoff ghosts and exchanging edge/atom data between ranks.
//
// Each rank evaluates its owned atoms; ghosts have no neighbour lists.
// The engine implements the four device-resident moves below.
#pragma once

#include "mlip/kokkos.hpp"

#include <stdexcept>

namespace mlip {

class Exchange {
 public:
  virtual ~Exchange() = default;

  // `a` [n_atoms] holds the owned atoms' values: fill each ghost's from its owner.
  virtual void atoms_forward(RView1D a) = 0;

  // Add each ghost's entry of `a` into its owner's, and zero the ghost's.
  virtual void atoms_reverse(RView1D a) = 0;

  // Once per evaluation, before any edges(): which edges to ghosts are kept
  // this step. Each entry is an index into the edges to ghosts in the engine's
  // list order, ascending; entries past the kept ones are -1.
  virtual void set_live(IView1D live) = 0;

  // One row per kept edge to a ghost, in set_live's order. Send each row of
  // `out` to the rank owning that ghost, where it belongs to the partner edge;
  // fill `in` with the partner edges' rows in the same order.
  virtual void edges(View2D out, View2D in) = 0;

  // Multi-channel node-feature halo exchange (1-cutoff mode exchange for multi-layer MACE / PolarMACE).
  // nodes_forward: fill ghost rows [n_local, N) from their owning ranks [0, n_local).
  // nodes_reverse: reverse-sum ghost rows [n_local, N) into owners [0, n_local) and zero ghosts.
  virtual void nodes_forward(View2D /*f*/) {
    throw std::runtime_error("mlip::Exchange::nodes_forward not implemented");
  }
  virtual void nodes_reverse(View2D /*f*/) {
    throw std::runtime_error("mlip::Exchange::nodes_reverse not implemented");
  }
};

// Collective reduction hook for distributed long-range MACE-POLAR across MPI
// ranks (global Fukui charge/spin equilibration, external-field barycenter,
// and distributed reciprocal-space PME / Ewald electrostatics).
class PolarComm {
 public:
  virtual ~PolarComm() = default;
  virtual int num_ranks() const = 0;
  virtual int rank() const = 0;
  virtual int global_n_atoms() const = 0;
  // Sum `count` doubles in-place across all ranks (HOST memory).
  virtual void allreduce_sum_host(double* buf, std::size_t count) = 0;
  // Sum `count` doubles in-place across all ranks (DEVICE / MemSpace memory).
  virtual void allreduce_sum_device(double* buf, std::size_t count) = 0;
};

}  // namespace mlip
