/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mlip,PairMLIP);
// clang-format on
#else

#ifndef LMP_PAIR_MLIP_H
#define LMP_PAIR_MLIP_H

#include "mlip_mace_bridge.h"
#include "pair_pet.h"

namespace LAMMPS_NS {

// Unified MLIP pair style auto-dispatching PET, MACE, and MACE-POLAR (+ optional DFT-D3).
// PET checkpoints delegate directly to PairPET (full MPI exchange/images/ghosts).
class PairMLIP : public PairPET {
 public:
  PairMLIP(class LAMMPS *);
  ~PairMLIP() override = default;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

 protected:
  MlipMaceBridge mace;
};

}    // namespace LAMMPS_NS

#endif
#endif
