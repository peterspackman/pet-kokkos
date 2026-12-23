/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#include "pair_mlip_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "domain.h"
#include "error.h"
#include "memory_kokkos.h"

#include <algorithm>
#include <array>

using namespace LAMMPS_NS;

template <class DeviceType>
PairMLIPKokkos<DeviceType>::PairMLIPKokkos(LAMMPS *lmp) : PairPETKokkos<DeviceType>(lmp) {}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::settings(int narg, char **arg)
{
  if (narg < 1)
    this->error->all(FLERR, "Illegal pair_style mlip/kk command: pair_style mlip/kk MODEL [options...]");

  std::string json_path, st_path;
  if (MlipMaceBridge::is_pet_model(this->lmp, arg[0], json_path, st_path)) {
    mace.active = false;
    PairPETKokkos<DeviceType>::settings(narg, arg);
    return;
  }

  this->no_virial_fdotr_compute = 1;
  this->ghostneigh = 0;
  mace.settings(this->lmp, json_path, st_path, narg, arg);
  this->cutoff = mace.cutoff;
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::coeff(int narg, char **arg)
{
  if (!mace.active) {
    PairPETKokkos<DeviceType>::coeff(narg, arg);
    return;
  }
  if (!this->allocated) this->allocate();
  mace.coeff(this->lmp, narg, arg);
  const int n = this->atom->ntypes;
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) this->setflag[i][j] = 1;
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::init_style()
{
  if (!mace.active) {
    PairPETKokkos<DeviceType>::init_style();
    return;
  }
  mace.init_style(this->lmp);
}

template <class DeviceType> double PairMLIPKokkos<DeviceType>::init_one(int i, int j)
{
  if (!mace.active) return PairPETKokkos<DeviceType>::init_one(i, j);
  this->cutghost[i][j] = this->cutghost[j][i] = this->cutoff;
  return this->cutoff;
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::compute_mace_device(int eflag, int vflag)
{
  this->ev_init(eflag, vflag);
  const int nlocal = this->atom->nlocal;
  const bool forces = !this->energy_only(0);

  auto *atomKK = this->atomKK;
  atomKK->sync(this->execution_space, X_MASK | TYPE_MASK);
  if (forces) atomKK->sync(this->execution_space, F_MASK);

  using Exec = typename DeviceType::execution_space;
  using Range = Kokkos::RangePolicy<Exec>;

  if (mace.d_type_spec.extent(0) != mace.type_spec.size()) {
    mace.d_type_spec = mlip::IView1D("mlip:type_spec", mace.type_spec.size());
    Kokkos::deep_copy(
        mace.d_type_spec,
        Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            mace.type_spec.data(), mace.type_spec.size()));
  }

  if (mace.dev_nlocal != nlocal || !mace.dev_geom.is_staged) {
    mace.dev_nlocal = nlocal;
    mlip::DeviceGeom &g = mace.dev_geom;
    g.Ntot = nlocal;
    g.B = 1;
    g.is_staged = true;
    g.pos = mlip::RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:pos"), nlocal, 3);
    g.sid = mlip::IView1D("mlip:sid", nlocal);  // zeroed -> structure 0
    g.spec = mlip::IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:spec"), nlocal);
    g.soff = mlip::IView1D("mlip:soff", 1);     // 0
    g.scnt = mlip::IView1D("mlip:scnt", 1);
    Kokkos::deep_copy(g.scnt, nlocal);
    g.sper = mlip::IView1D("mlip:sper", 1);
    g.scell = mlip::RView2D("mlip:scell", 1, 9);
    g.charge = mlip::RView1D("mlip:charge", 1);
    g.spin = mlip::RView1D("mlip:spin", 1);
    g.ext_field = mlip::RView2D("mlip:ext_field", 1, 3);
    Kokkos::deep_copy(g.charge, static_cast<mlip::Real>(mace.total_charge));
    Kokkos::deep_copy(g.spin, static_cast<mlip::Real>(mace.total_spin));
    auto h_ef = Kokkos::create_mirror_view(g.ext_field);
    for (int d = 0; d < 3; ++d) h_ef(0, d) = static_cast<mlip::Real>(mace.ext_field[d]);
    Kokkos::deep_copy(g.ext_field, h_ef);
  }

  // Update positions, species, cell, and periodic mask directly on device.
  auto x = atomKK->k_x.template view<DeviceType>();
  auto type = atomKK->k_type.template view<DeviceType>();
  auto pos = mace.dev_geom.pos;
  auto spec = mace.dev_geom.spec;
  auto d_ts = mace.d_type_spec;
  Kokkos::parallel_for(
      "mlip:pack_atoms", Range(0, nlocal), KOKKOS_LAMBDA(int i) {
        pos(i, 0) = static_cast<mlip::Real>(x(i, 0));
        pos(i, 1) = static_cast<mlip::Real>(x(i, 1));
        pos(i, 2) = static_cast<mlip::Real>(x(i, 2));
        spec(i) = d_ts(type(i));
      });

  double cell[9];
  MlipMaceBridge::cell_rows(this->domain, cell);
  auto h_cell = Kokkos::create_mirror_view(mace.dev_geom.scell);
  for (int k = 0; k < 9; ++k) h_cell(0, k) = static_cast<mlip::Real>(cell[k]);
  Kokkos::deep_copy(mace.dev_geom.scell, h_cell);

  const int per = this->periodic_axes();
  Kokkos::deep_copy(mace.dev_geom.sper, per);

  mlip::DeviceResults dr;
  try {
    dr = mace.calc->compute_device(mace.dev_geom, forces);
  } catch (const std::exception &e) {
    this->pet_error(FLERR, e);
  }

  if (this->eflag_global) {
    mlip::Real e0 = 0;
    Kokkos::deep_copy(e0, Kokkos::subview(dr.energy, 0));
    this->eng_vdwl += static_cast<double>(e0);
  }

  if (this->eflag_atom && dr.per_atom_energy.extent(0) >= static_cast<std::size_t>(nlocal)) {
    const int nall = nlocal + this->atom->nghost;
    if ((int) this->k_eatom.extent(0) < nall) {
      this->memoryKK->destroy_kokkos(this->k_eatom, this->eatom);
      this->memoryKK->create_kokkos(this->k_eatom, this->eatom, nall, "pair:eatom");
    }
    this->k_eatom.template sync<DeviceType>();
    auto d_ea = this->k_eatom.template view<DeviceType>();
    auto src_ea = dr.per_atom_energy;
    Kokkos::parallel_for(
        "mlip:add_eatom", Range(0, nlocal), KOKKOS_LAMBDA(int i) { d_ea(i) += static_cast<double>(src_ea(i)); });
    this->k_eatom.template modify<DeviceType>();
    this->k_eatom.template sync<LMPHostType>();
  }

  if (!forces) return;

  auto f = atomKK->k_f.template view<DeviceType>();
  auto df = dr.forces;
  Kokkos::parallel_for(
      "mlip:add_forces", Range(0, nlocal), KOKKOS_LAMBDA(int i) {
        f(i, 0) += static_cast<double>(df(i, 0));
        f(i, 1) += static_cast<double>(df(i, 1));
        f(i, 2) += static_cast<double>(df(i, 2));
      });
  atomKK->modified(this->execution_space, F_MASK);

  if (this->vflag_global && dr.virial.extent(0) >= 1) {
    auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dr.virial);
    for (int k = 0; k < 6; ++k) this->virial[k] += static_cast<double>(h_v(0, k));
  }
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::compute(int eflag, int vflag)
{
  if (!mace.active) {
    PairPETKokkos<DeviceType>::compute(eflag, vflag);
    return;
  }
  compute_mace_device(eflag, vflag);
}

namespace LAMMPS_NS {
template class PairMLIPKokkos<LMPDeviceType>;
}
