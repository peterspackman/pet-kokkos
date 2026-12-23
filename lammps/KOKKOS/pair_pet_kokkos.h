/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(pet/kk,PairPETKokkos<LMPDeviceType>);
PairStyle(pet/kk/device,PairPETKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_PET_KOKKOS_H
#define LMP_PAIR_PET_KOKKOS_H

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "pair_kokkos.h"
#include "pair_pet.h"

namespace pet {
struct DeviceEdgeListView;
}

namespace LAMMPS_NS {

// pair_style pet on LAMMPS's KOKKOS package: pet-kokkos shares LAMMPS's Kokkos
// and reads positions from, and adds forces and per-atom energy and virial to,
// LAMMPS's device arrays. The host sees the neighbour list only when LAMMPS
// rebuilds it, and the totals each step.
template <class DeviceType> class PairPETKokkos : public PairPET, public KokkosBase {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairPETKokkos(class LAMMPS *);
  ~PairPETKokkos() override;
  void compute(int, int) override;
  void init_style() override;

  // Mode exchange on the device: per-atom values through LAMMPS's device comm
  // (GPU-aware MPI, if LAMMPS has it), never the host.
  void atoms_forward(pet::RView1D a) override;
  void atoms_reverse(pet::RView1D a) override;
  int pack_forward_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_xfloat_1d &, int, int *) override;
  void unpack_forward_comm_kokkos(int, int, DAT::tdual_xfloat_1d &) override;
  int pack_reverse_comm_kokkos(int, int, DAT::tdual_xfloat_1d &) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_xfloat_1d &) override;

  // Public only because nvcc refuses a device lambda inside a private member.
  void rebuild();
  void route_on_device(const pet::DeviceEdgeListView &v);
  void atoms_map(const pet::RView1D &owner);
  const double *positions();

 protected:
  typename AT::tdual_efloat_1d k_eatom;
  typename AT::tdual_virial_array k_vatom;

 private:
  Kokkos::View<double *[3], Kokkos::LayoutRight, DeviceType> x_rows;  // x, if LAMMPS's is not row-major
  Kokkos::View<int *, DeviceType> d_type_z, d_z, d_owned_by_tag, d_image_of;  // for a rebuild on the device
  bool mpi_gpu_aware() const override;
  pet::RView1D d_atom;  // what the device comm hooks move
  // Mode exchange's atom values, point to point with the owners rather than by
  // LAMMPS's swaps (atoms_map, at each rebuild): this rank's ghosts grouped by
  // owning rank (gh_order, gh_sc/gh_sd per rank), the owned atoms each rank asks
  // this one for (srv_idx, srv_sc/srv_sd), and for the reverse each owned atom's
  // arrivals in a fixed order (rev_off/rev_pos), summed without atomics.
  bool p2p_atoms = false;
  pet::IView1D d_gh_order, d_srv_idx, d_rev_off, d_rev_pos;
  pet::RView1D d_val_out, d_val_in;
  std::vector<int> gh_sc, gh_sd, srv_sc, srv_sd;
  void lammps_forward(pet::RView1D a);
};

}    // namespace LAMMPS_NS

#endif
#endif
