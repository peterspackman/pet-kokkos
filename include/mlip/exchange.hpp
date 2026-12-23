// Domain-decomposition communication hook for MD engines (e.g. LAMMPS over MPI)
// when running with 1-cutoff ghosts and exchanging edge/atom data between ranks.
//
// Each rank evaluates its owned atoms; ghosts have no neighbour lists.
// The engine implements the four device-resident moves below.
#pragma once

#include "mlip/kokkos.hpp"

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
};

}  // namespace mlip
