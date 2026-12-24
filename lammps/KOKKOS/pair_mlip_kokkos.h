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
PairStyle(pet/kk,PairMLIPKokkos<LMPDeviceType>);
PairStyle(pet/kk/device,PairMLIPKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_MLIP_KOKKOS_H
#define LMP_PAIR_MLIP_KOKKOS_H

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "pair_kokkos.h"
#include "pair_mlip.h"

#include <type_traits>

namespace mlip {
struct DeviceEdgeListView;
}

namespace LAMMPS_NS {

namespace detail_mlip_kk {
template <typename F> struct UnpackCommArg;
template <typename C, typename T> struct UnpackCommArg<void (C::*)(int, int, T &)> {
  using type = T;
};

template <typename D, typename A, typename = void> struct EatomView {
  using type = typename A::tdual_efloat_1d;
};
template <typename D, typename A> struct EatomView<D, A, std::void_t<typename D::ttransform_kkacc_1d>> {
  using type = typename D::ttransform_kkacc_1d;
};

template <typename D, typename A, typename = void> struct VatomView {
  using type = typename A::tdual_virial_array;
};
template <typename D, typename A> struct VatomView<D, A, std::void_t<typename D::ttransform_kkacc_1d_6>> {
  using type = typename D::ttransform_kkacc_1d_6;
};
}  // namespace detail_mlip_kk

// Unified Kokkos device pair style for PET, MACE, and MACE-POLAR through
// mlip-kk. Shares LAMMPS's Kokkos runtime, consumes LAMMPS's device
// NeighListKokkos directly on rebuild, and reads/accumulates positions, forces,
// per-atom energy, and per-atom virial in place on device with a single scalar
// totals readback per step.
template <class DeviceType> class PairMLIPKokkos : public PairMLIP, public KokkosBase {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  using CommBuf = typename detail_mlip_kk::UnpackCommArg<decltype(&KokkosBase::unpack_forward_comm_kokkos)>::type;

  PairMLIPKokkos(class LAMMPS *);
  ~PairMLIPKokkos() override;
  void compute(int, int) override;
  void init_style() override;

  // Mode exchange on the device: per-atom values through LAMMPS's device comm
  // (or direct P2P), never staging through host unnecessarily.
  void atoms_forward(mlip::RView1D a) override;
  void atoms_reverse(mlip::RView1D a) override;
  void nodes_forward(mlip::View2D f) override;
  void nodes_reverse(mlip::View2D f) override;
  int pack_forward_comm_kokkos(int, DAT::tdual_int_1d, CommBuf &, int, int *) override;
  void unpack_forward_comm_kokkos(int, int, CommBuf &) override;
  int pack_reverse_comm_kokkos(int, int, CommBuf &) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, CommBuf &) override;

  // Public because nvcc refuses a device lambda inside a private member.
  void rebuild();
  void route_on_device(const mlip::DeviceEdgeListView &v);
  void atoms_map(const mlip::RView1D &owner);
  const double *positions();

 protected:
  typename detail_mlip_kk::EatomView<DAT, AT>::type k_eatom;
  typename detail_mlip_kk::VatomView<DAT, AT>::type k_vatom;

 private:
  Kokkos::View<double *[3], Kokkos::LayoutRight, DeviceType> x_rows;
  Kokkos::View<double *[3], Kokkos::LayoutRight, DeviceType> f_rows;
  Kokkos::View<double *, Kokkos::LayoutRight, DeviceType> e_rows;
  Kokkos::View<double *[6], Kokkos::LayoutRight, DeviceType> v_rows;
  Kokkos::View<int *, DeviceType> d_type_z, d_z, d_owned_by_tag, d_image_of;
  bool mpi_gpu_aware() const override;
  mlip::RView1D d_atom;
  bool p2p_atoms = false;
  mlip::IView1D d_gh_order, d_srv_idx, d_rev_off, d_rev_pos;
  mlip::RView1D d_val_out, d_val_in;
  mlip::View1D d_node_out_buf, d_node_in_buf;
  std::vector<int> gh_sc, gh_sd, srv_sc, srv_sd;
  void lammps_forward(mlip::RView1D a);
};

}    // namespace LAMMPS_NS

#endif
#endif
