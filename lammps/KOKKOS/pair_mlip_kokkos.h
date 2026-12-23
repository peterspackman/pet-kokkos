/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mlip/kk,PairMLIPKokkos<LMPDeviceType>);
PairStyle(mlip/kk/device,PairMLIPKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_MLIP_KOKKOS_H
#define LMP_PAIR_MLIP_KOKKOS_H

#include "mlip_mace_bridge.h"
#include "pair_pet_kokkos.h"

namespace LAMMPS_NS {

// Unified GPU/Kokkos MLIP pair style auto-dispatching PET, MACE, and MACE-POLAR (+ optional DFT-D3).
// - PET models run PairPETKokkos verbatim (full MPI exchange/images/ghosts, device neighbor list).
// - MACE / PolarMACE models run zero-host-copy device stepping via mlip::Calculator::compute_device().
template <class DeviceType> class PairMLIPKokkos : public PairPETKokkos<DeviceType> {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairMLIPKokkos(class LAMMPS *);
  ~PairMLIPKokkos() override = default;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void compute(int, int) override;

  // Public because nvcc refuses device lambdas inside private members.
  void compute_mace_device(int eflag, int vflag);

 private:
  MlipMaceBridge mace;
};

}    // namespace LAMMPS_NS

#endif
#endif
