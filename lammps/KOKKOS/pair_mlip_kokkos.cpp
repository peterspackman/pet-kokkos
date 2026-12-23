/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Peter Spackman
------------------------------------------------------------------------- */

#include "pair_mlip_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

#include "mlip/calculator.hpp"

#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

using namespace LAMMPS_NS;

template <class DeviceType> PairMLIPKokkos<DeviceType>::PairMLIPKokkos(LAMMPS *lmp) : PairMLIP(lmp)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK | TAG_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  full_list = true;  // KOKKOS builds full lists on the device
  reverse_comm_device = 1;
}

template <class DeviceType> PairMLIPKokkos<DeviceType>::~PairMLIPKokkos()
{
  if (copymode) return;
  memoryKK->destroy_kokkos(k_eatom, eatom);
  memoryKK->destroy_kokkos(k_vatom, vatom);
  eatom = nullptr, vatom = nullptr;
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::init_style()
{
  PairMLIP::init_style();
  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> && !std::is_same_v<DeviceType, LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::rebuild()
{
  auto k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  atomKK->sync(execution_space, X_MASK | TAG_MASK | TYPE_MASK);
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost, ntypes = atom->ntypes;
  using Range = Kokkos::RangePolicy<DeviceType>;
  if ((int) d_type_z.extent(0) != ntypes + 1) {
    d_type_z = decltype(d_type_z)("mlip:type_z", ntypes + 1);
    Kokkos::deep_copy(d_type_z,
                      Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(type_z.data(), ntypes + 1));
  }
  if ((int) d_z.extent(0) < nall) {
    d_z = decltype(d_z)("mlip:z", nall);
    d_image_of = decltype(d_image_of)("mlip:image_of", nall);
  }
  auto type = atomKK->k_type.template view<DeviceType>();
  auto tag = atomKK->k_tag.template view<DeviceType>();
  auto z = d_z, type_z_d = d_type_z;
  if (nall > 0) Kokkos::parallel_for("mlip_z", Range(0, nall), KOKKOS_LAMBDA(int i) { z(i) = type_z_d(type(i)); });

  mlip::DeviceEdgeListView v;
  v.n_atoms = mode == Mode::Images ? nlocal : nall;
  v.n_local = nlocal;
  v.n_centres = list->inum + (mode == Mode::Ghosts ? list->gnum : 0);
  v.ilist = k_list->d_ilist.data();
  v.numneigh = k_list->d_numneigh.data();
  v.neighbors = k_list->d_neighbors.data();
  v.stride_i = k_list->d_neighbors.stride(0);
  v.stride_k = k_list->d_neighbors.stride(1);
  v.mask = NEIGHMASK;
  v.atomic_numbers = d_z.data();
  v.total_charge = total_charge;
  v.total_spin = total_spin;
  v.external_field = external_field;

  double cell[9];
  if (mode == Mode::Images) {
    tagint max_tag = 0;
    Kokkos::parallel_reduce(
        "mlip_max_tag", Range(0, nall), KOKKOS_LAMBDA(int i, tagint &m) { m = tag(i) > m ? tag(i) : m; },
        Kokkos::Max<tagint>(max_tag));
    max_tag = std::max<tagint>(max_tag, 0);
    if ((tagint) d_owned_by_tag.extent(0) <= max_tag)
      d_owned_by_tag = decltype(d_owned_by_tag)("mlip:owned_by_tag", max_tag + 1);
    auto by_tag = d_owned_by_tag, image_of = d_image_of;
    Kokkos::deep_copy(by_tag, -1);
    Kokkos::parallel_for("mlip_owned_by_tag", Range(0, nlocal), KOKKOS_LAMBDA(int i) { by_tag(tag(i)) = i; });
    Kokkos::parallel_for("mlip_image_of", Range(0, nall), KOKKOS_LAMBDA(int j) { image_of(j) = by_tag(tag(j)); });
    cell_rows(cell);
    v.image_of = d_image_of.data();
    v.positions = positions();
    v.cell = cell;
    v.periodic = periodic_axes();
  }
  if (mode == Mode::Exchange) {
    if (calc->architecture() == mlip::Architecture::PET) {
      route_on_device(v);
    } else {
      // MACE / PolarMACE only exchange node features across 1-cutoff ghosts (no edge matching).
      const int me = comm->me;
      mlip::RView1D owner("mlip:owner", nall);
      if (nlocal > 0) Kokkos::parallel_for("mlip_me", Range(0, nlocal), KOKKOS_LAMBDA(int i) { owner(i) = me; });
      lammps_forward(owner);
      peers.clear();
      atoms_map(owner);
    }
    v.exchange = &link;
  }
  if ((mode == Mode::Ghosts || mode == Mode::Exchange) &&
      calc->architecture() == mlip::Architecture::PolarMACE) {
    cell_rows(cell);
    v.cell = cell;
    v.periodic = periodic_axes();
    if (comm->nprocs > 1) v.polar_comm = &polar_link;
  }
  try {
    calc->set_neighbors(v);
  } catch (std::exception &e) {
    mlip_error(FLERR, e);
  }
  listed = true;
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::route_on_device(const mlip::DeviceEdgeListView &v)
{
  using Range = Kokkos::RangePolicy<DeviceType>;
  using U64 = Kokkos::View<uint64_t *, DeviceType>;
  using IV = Kokkos::View<int *, DeviceType>;
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost, nprocs = comm->nprocs, me = comm->me;
  const int NC = v.n_centres;
  const int *ilist = v.ilist, *numneigh = v.numneigh, *nbr = v.neighbors;
  const long si = v.stride_i, sk = v.stride_k;
  auto tag = atomKK->k_tag.template view<DeviceType>();
  const double *x = positions();

  tagint max_tag = 0;
  Kokkos::parallel_reduce(
      "mlip_max_tag", Range(0, nall), KOKKOS_LAMBDA(int i, tagint &m) { m = tag(i) > m ? tag(i) : m; },
      Kokkos::Max<tagint>(max_tag));
  max_tag = std::max<tagint>(max_tag, 0);
  if (int64_t(max_tag) >= (int64_t(1) << 31))
    error->one(FLERR, "pair_style {} mode exchange: atom IDs past 2^31", force->pair_style);

  mlip::RView1D owner("mlip:owner", nall);
  Kokkos::parallel_for("mlip_me", Range(0, nlocal), KOKKOS_LAMBDA(int i) { owner(i) = me; });
  lammps_forward(owner);

  IV count("mlip:count", nall + 1), off("mlip:off", nall + 1);
  Kokkos::parallel_for("mlip_ex_count", Range(0, NC), KOKKOS_LAMBDA(int ii) {
    const int i = ilist[ii];
    int c = 0;
    for (int k = 0; k < numneigh[i]; ++k) c += (nbr[i * si + k * sk] & NEIGHMASK) >= nlocal;
    count(i) = c;
  });
  Kokkos::parallel_scan("mlip_ex_off", Range(0, nall + 1), KOKKOS_LAMBDA(int i, int &c, bool final) {
    if (final) off(i) = c;
    if (i < nall) c += count(i);
  });
  int R = 0;
  Kokkos::deep_copy(R, Kokkos::subview(off, nall));
  n_remote = R;
  IV rem_i("mlip:rem_i", R), rem_j("mlip:rem_j", R);
  Kokkos::parallel_for("mlip_ex_remote", Range(0, NC), KOKKOS_LAMBDA(int ii) {
    const int i = ilist[ii];
    int r = off(i);
    for (int k = 0; k < numneigh[i]; ++k) {
      const int j = nbr[i * si + k * sk] & NEIGHMASK;
      if (j >= nlocal) rem_i(r) = i, rem_j(r) = j, ++r;
    }
  });

  U64 by_rank("mlip:by_rank", R);
  Kokkos::parallel_for("mlip_ex_dest", Range(0, R), KOKKOS_LAMBDA(int r) {
    by_rank(r) = uint64_t(int(owner(rem_j(r)))) << 32 | uint32_t(r);
  });
  if (R > 0) Kokkos::sort(by_rank);
  d_send_order = mlip::IView1D("mlip:send_order", R), d_send_block = mlip::IView1D("mlip:send_block", R);
  d_send_displs = mlip::IView1D("mlip:send_displs", nprocs + 1);
  auto order = d_send_order, block = d_send_block, displs = d_send_displs;
  Kokkos::parallel_for("mlip_ex_displs", Range(0, nprocs + 1), KOKKOS_LAMBDA(int p) {
    int lo = 0, hi = R;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (int(by_rank(mid) >> 32) < p) lo = mid + 1;
      else hi = mid;
    }
    displs(p) = lo;
  });
  Kokkos::parallel_for("mlip_ex_order", Range(0, R), KOKKOS_LAMBDA(int q) {
    order(q) = int(by_rank(q) & 0xffffffffu);
    block(q) = displs(int(by_rank(q) >> 32));
  });
  std::vector<int> sd(nprocs + 1);
  Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace>(sd.data(), nprocs + 1), displs);
  send_counts.resize(nprocs), send_displs.assign(sd.begin(), sd.end() - 1), recv_counts.resize(nprocs);
  for (int p = 0; p < nprocs; ++p) send_counts[p] = sd[p + 1] - sd[p];
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, world);
  recv_displs.assign(nprocs, 0);
  for (int p = 1; p < nprocs; ++p) recv_displs[p] = recv_displs[p - 1] + recv_counts[p - 1];
  const int n_recv = recv_displs[nprocs - 1] + recv_counts[nprocs - 1];
  set_peers();
  d_recv_displs = mlip::IView1D("mlip:recv_displs", nprocs);
  Kokkos::deep_copy(d_recv_displs,
                    Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(recv_displs.data(), nprocs));

  Kokkos::View<double *, DeviceType> keys_out("mlip:keys_out", 5 * std::size_t(R)),
      keys_in("mlip:keys_in", 5 * std::size_t(n_recv));
  Kokkos::parallel_for("mlip_ex_keys", Range(0, R), KOKKOS_LAMBDA(int q) {
    const int r = order(q), i = rem_i(r), j = rem_j(r);
    double *k = &keys_out(5 * std::size_t(q));
    k[0] = tag(j), k[1] = tag(i);
    for (int c = 0; c < 3; ++c) k[2 + c] = x[3 * j + c] - x[3 * i + c];
  });
  exchange_rows(keys_out.data(), keys_in.data(), 5 * sizeof(double), send_counts, send_displs, recv_counts,
                recv_displs);

  U64 mine("mlip:mine", R);
  IV mine_r("mlip:mine_r", R);
  Kokkos::parallel_for("mlip_ex_mine", Range(0, R), KOKKOS_LAMBDA(int r) {
    mine(r) = uint64_t(tag(rem_i(r))) << 32 | uint64_t(tag(rem_j(r))), mine_r(r) = r;
  });
  if (R > 0) Kokkos::Experimental::sort_by_key(typename DeviceType::execution_space(), mine, mine_r);
  d_recv_map = mlip::IView1D("mlip:recv_map", n_recv);
  auto map = d_recv_map;
  int unmatched = 0;
  Kokkos::parallel_reduce(
      "mlip_ex_match", Range(0, n_recv),
      KOKKOS_LAMBDA(int q, int &u) {
        const double *k = &keys_in(5 * std::size_t(q));
        const uint64_t want = uint64_t(k[0]) << 32 | uint64_t(k[1]);
        int lo = 0, hi = R;
        while (lo < hi) {
          const int mid = (lo + hi) / 2;
          if (mine(mid) < want) lo = mid + 1;
          else hi = mid;
        }
        int found = -1;
        for (int a = lo; a < R && mine(a) == want && found < 0; ++a) {
          const int r = mine_r(a), o = rem_i(r), h = rem_j(r);
          double d = 0;
          for (int c = 0; c < 3; ++c) d += Kokkos::fabs(x[3 * h + c] - x[3 * o + c] + k[2 + c]);
          if (d < 1e-6) found = r;
        }
        map(q) = found;
        u += found < 0;
      },
      unmatched);
  int all = 0;
  MPI_Allreduce(&unmatched, &all, 1, MPI_INT, MPI_SUM, world);
  if (all && comm->me == 0)
    error->warning(FLERR, "pair_style {} mode exchange: {} edge rows found no partner edge", force->pair_style, all);
  atoms_map(owner);
  exchange_views();
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::atoms_map(const mlip::RView1D &owner)
{
  using Range = Kokkos::RangePolicy<DeviceType>;
  using U64 = Kokkos::View<uint64_t *, DeviceType>;
  using IV = Kokkos::View<int *, DeviceType>;
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost, nprocs = comm->nprocs, G = nall - nlocal;
  auto tag = atomKK->k_tag.template view<DeviceType>();
  auto bounds = [](U64 keys, int n, IV out, int count) {
    Kokkos::parallel_for(
        "mlip_bounds", Kokkos::RangePolicy<DeviceType>(0, count), KOKKOS_LAMBDA(int v) {
          int lo = 0, hi = n;
          while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (int(keys(mid) >> 32) < v) lo = mid + 1;
            else hi = mid;
          }
          out(v) = lo;
        });
  };

  U64 key("mlip:gh_key", G);
  Kokkos::parallel_for(
      "mlip_gh_key", Range(0, G),
      KOKKOS_LAMBDA(int q) { key(q) = uint64_t(int(owner(nlocal + q))) << 32 | uint32_t(nlocal + q); });
  if (G > 0) Kokkos::sort(key);
  d_gh_order = mlip::IView1D("mlip:gh_order", G);
  IV gd("mlip:gh_displs", nprocs + 1);
  bounds(key, G, gd, nprocs + 1);
  auto gh = d_gh_order;
  Kokkos::parallel_for("mlip_gh_order", Range(0, G), KOKKOS_LAMBDA(int q) { gh(q) = int(key(q) & 0xffffffffu); });
  std::vector<int> h(nprocs + 1);
  Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace>(h.data(), nprocs + 1), gd);
  gh_sd.assign(h.begin(), h.end() - 1), gh_sc.resize(nprocs), srv_sc.resize(nprocs), srv_sd.assign(nprocs, 0);
  for (int p = 0; p < nprocs; ++p) gh_sc[p] = h[p + 1] - h[p];
  MPI_Alltoall(gh_sc.data(), 1, MPI_INT, srv_sc.data(), 1, MPI_INT, world);
  for (int p = 1; p < nprocs; ++p) srv_sd[p] = srv_sd[p - 1] + srv_sc[p - 1];
  const int S = srv_sd[nprocs - 1] + srv_sc[nprocs - 1];
  for (int p = 0; p < nprocs; ++p)
    if (p != comm->me && (gh_sc[p] > 0 || srv_sc[p] > 0) && std::find(peers.begin(), peers.end(), p) == peers.end())
      peers.push_back(p);
  std::sort(peers.begin(), peers.end());

  using T64 = Kokkos::View<int64_t *, DeviceType>;
  T64 tags_out("mlip:gh_tags", G), tags_in("mlip:srv_tags", S);
  Kokkos::parallel_for("mlip_gh_tags", Range(0, G),
                       KOKKOS_LAMBDA(int q) { tags_out(q) = static_cast<int64_t>(tag(gh(q))); });
  exchange_rows(tags_out.data(), tags_in.data(), sizeof(int64_t), gh_sc, gh_sd, srv_sc, srv_sd);

  // O(nlocal) sort + binary search (supports full 64-bit tagint and sparse/large IDs without O(max_tag) VRAM)
  T64 owned_tags("mlip:owned_tags", nlocal);
  IV owned_idx("mlip:owned_idx", nlocal);
  if (nlocal > 0) {
    Kokkos::parallel_for("mlip_owned_tags", Range(0, nlocal), KOKKOS_LAMBDA(int i) {
      owned_tags(i) = static_cast<int64_t>(tag(i));
      owned_idx(i) = i;
    });
    Kokkos::Experimental::sort_by_key(typename DeviceType::execution_space(), owned_tags, owned_idx);
  }
  d_srv_idx = mlip::IView1D("mlip:srv_idx", S);
  auto idx = d_srv_idx;
  int missing = 0;
  if (S > 0)
    Kokkos::parallel_reduce(
        "mlip_srv_idx", Range(0, S),
        KOKKOS_LAMBDA(int q, int &m) {
          const int64_t t = tags_in(q);
          int lo = 0, hi = nlocal;
          while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (owned_tags(mid) < t) lo = mid + 1;
            else hi = mid;
          }
          if (lo < nlocal && owned_tags(lo) == t) {
            idx(q) = owned_idx(lo);
          } else {
            idx(q) = 0;
            m += 1;
          }
        },
        missing);
  if (missing) error->one(FLERR, "pair_style {}: {} ghosts asked of this rank are not its atoms", force->pair_style, missing);

  U64 rk("mlip:rev_key", S);
  if (S > 0)
    Kokkos::parallel_for(
        "mlip_rev_key", Range(0, S), KOKKOS_LAMBDA(int q) { rk(q) = uint64_t(idx(q)) << 32 | uint32_t(q); });
  if (S > 0) Kokkos::sort(rk);
  d_rev_off = mlip::IView1D("mlip:rev_off", nlocal + 1), d_rev_pos = mlip::IView1D("mlip:rev_pos", S);
  bounds(rk, S, d_rev_off, nlocal + 1);
  auto pos = d_rev_pos;
  if (S > 0) Kokkos::parallel_for("mlip_rev_pos", Range(0, S), KOKKOS_LAMBDA(int k) { pos(k) = int(rk(k) & 0xffffffffu); });
  d_val_out = mlip::RView1D("mlip:val_out", S), d_val_in = mlip::RView1D("mlip:val_in", G);
  p2p_atoms = true;
}

template <class DeviceType> const double *PairMLIPKokkos<DeviceType>::positions()
{
  auto x = atomKK->k_x.template view<DeviceType>();
  if constexpr (std::is_same_v<typename decltype(x)::array_layout, Kokkos::LayoutRight> &&
                std::is_same_v<typename decltype(x)::non_const_value_type, double>) {
    return x.data();
  } else {
    if (x_rows.extent(0) < x.extent(0)) x_rows = decltype(x_rows)("mlip:x_rows", x.extent(0));
    const int n = static_cast<int>(x.extent(0));
    auto xr = x_rows;
    Kokkos::parallel_for("mlip_x_stage", Kokkos::RangePolicy<DeviceType>(0, n * 3), KOKKOS_LAMBDA(int idx) {
      const int i = idx / 3, c = idx % 3;
      xr(i, c) = static_cast<double>(x(i, c));
    });
    return x_rows.data();
  }
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  ev_init(eflag_in, vflag_in, 0);
  if (eflag_atom) {
    if (static_cast<int>(k_eatom.extent(0)) < maxeatom) {
      memoryKK->destroy_kokkos(k_eatom, eatom);
      memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
    } else if (maxeatom > 0) {
      Kokkos::deep_copy(typename DeviceType::execution_space(), k_eatom.template view<DeviceType>(), 0.0);
    }
  }
  if (vflag_atom) {
    if (static_cast<int>(k_vatom.extent(0)) < maxvatom) {
      memoryKK->destroy_kokkos(k_vatom, vatom);
      memoryKK->create_kokkos(k_vatom, vatom, maxvatom, "pair:vatom");
    } else if (maxvatom > 0) {
      Kokkos::deep_copy(typename DeviceType::execution_space(), k_vatom.template view<DeviceType>(), 0.0);
    }
  }

  atomKK->sync(execution_space, X_MASK | F_MASK | TYPE_MASK);
  if (neighbor->ago == 0 || !listed) rebuild();

  const int nlocal = atom->nlocal;
  const int nv = mode == Mode::Images ? nlocal : nlocal + atom->nghost;
  const bool want_forces = !energy_only(0);

  auto f = atomKK->k_f.template view<DeviceType>();
  mlip::DeviceArrays a;
  a.positions = positions();
  a.virial_scale = -1.0;  // convert dEdstrain (+V*stress) -> LAMMPS virial (-V*stress)

  bool stage_forces = false;
  if (want_forces) {
    if constexpr (std::is_same_v<typename decltype(f)::array_layout, Kokkos::LayoutRight> &&
                  std::is_same_v<typename decltype(f)::non_const_value_type, double>) {
      a.forces = f.data();
    } else {
      stage_forces = true;
      if (static_cast<int>(f_rows.extent(0)) < nv)
        f_rows = decltype(f_rows)("mlip:f_rows", nv);
      if (nv > 0)
        Kokkos::deep_copy(typename DeviceType::execution_space(),
                          Kokkos::subview(f_rows, std::make_pair(0, nv), Kokkos::ALL), 0.0);
      a.forces = f_rows.data();
    }
  }

  bool stage_eatom = false;
  if (eflag_atom) {
    auto ea = k_eatom.template view<DeviceType>();
    if constexpr (std::is_same_v<typename decltype(ea)::non_const_value_type, double>) {
      a.per_atom_energy = ea.data();
    } else {
      stage_eatom = true;
      if (static_cast<int>(e_rows.extent(0)) < nlocal)
        e_rows = decltype(e_rows)("mlip:e_rows", nlocal);
      if (nlocal > 0)
        Kokkos::deep_copy(typename DeviceType::execution_space(),
                          Kokkos::subview(e_rows, std::make_pair(0, nlocal)), 0.0);
      a.per_atom_energy = e_rows.data();
    }
  }

  bool stage_vatom = false;
  if (vflag_atom && a.forces) {
    auto va = k_vatom.template view<DeviceType>();
    if constexpr (std::is_same_v<typename decltype(va)::array_layout, Kokkos::LayoutRight> &&
                  std::is_same_v<typename decltype(va)::non_const_value_type, double>) {
      a.per_atom_virial = va.data();
    } else {
      stage_vatom = true;
      if (static_cast<int>(v_rows.extent(0)) < nv)
        v_rows = decltype(v_rows)("mlip:v_rows", nv);
      if (nv > 0)
        Kokkos::deep_copy(typename DeviceType::execution_space(),
                          Kokkos::subview(v_rows, std::make_pair(0, nv), Kokkos::ALL), 0.0);
      a.per_atom_virial = v_rows.data();
    }
  }

  double cell[9];
  cell_rows(cell);
  mlip::Totals t;
  try {
    t = calc->compute_step(a, cell);
  } catch (std::exception &e) {
    mlip_error(FLERR, e);
  }
  log_memory_plan();

  if (stage_forces && nv > 0) {
    auto fr = f_rows;
    Kokkos::parallel_for(
        "mlip_f_scatter", Kokkos::RangePolicy<DeviceType>(0, nv * 3),
        KOKKOS_LAMBDA(int idx) {
          const int i = idx / 3, c = idx % 3;
          f(i, c) += fr(i, c);
        });
  }
  if (stage_eatom && nlocal > 0) {
    auto ea = k_eatom.template view<DeviceType>();
    auto er = e_rows;
    Kokkos::parallel_for(
        "mlip_eatom_scatter", Kokkos::RangePolicy<DeviceType>(0, nlocal),
        KOKKOS_LAMBDA(int i) { ea(i) += er(i); });
  }
  if (stage_vatom && nv > 0) {
    auto va = k_vatom.template view<DeviceType>();
    auto vr = v_rows;
    Kokkos::parallel_for(
        "mlip_vatom_scatter", Kokkos::RangePolicy<DeviceType>(0, nv * 6),
        KOKKOS_LAMBDA(int idx) {
          const int i = idx / 6, k = idx % 6;
          va(i, k) += vr(i, k);
        });
  }

  if (eflag_global) eng_vdwl += t.energy;
  if (vflag_global && a.forces)
    for (int k = 0; k < 6; ++k) virial[k] += t.virial[k];
  if (eflag_atom) {
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (vflag_atom) {
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }
  if (a.forces) atomKK->modified(execution_space, F_MASK);
}

namespace {
template <typename K, typename = void> struct LegacyPairComm {
  static bool fwd(const K *k) { return k->forward_pair_comm_classic; }
  static bool rev(const K *k) { return k->reverse_pair_comm_classic; }
};
template <typename K> struct LegacyPairComm<K, std::void_t<decltype(std::declval<const K *>()->forward_pair_comm_legacy)>> {
  static bool fwd(const K *k) { return k->forward_pair_comm_legacy; }
  static bool rev(const K *k) { return k->reverse_pair_comm_legacy; }
};
}  // namespace

template <class DeviceType> bool PairMLIPKokkos<DeviceType>::mpi_gpu_aware() const
{
  return comm->nprocs > 1 ? lmp->kokkos->gpu_aware_flag : PairMLIP::mpi_gpu_aware();
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::atoms_forward(mlip::RView1D a)
{
  if (!p2p_atoms) return lammps_forward(a);
  using Range = Kokkos::RangePolicy<DeviceType>;
  auto out = d_val_out, in = d_val_in;
  auto idx = d_srv_idx, gh = d_gh_order;
  Kokkos::parallel_for("mlip_atoms_out", Range(0, idx.extent(0)), KOKKOS_LAMBDA(int q) { out(q) = a(idx(q)); });
  exchange_rows(out.data(), in.data(), sizeof(mlip::Real), srv_sc, srv_sd, gh_sc, gh_sd);
  Kokkos::parallel_for("mlip_atoms_in", Range(0, gh.extent(0)), KOKKOS_LAMBDA(int q) { a(gh(q)) = in(q); });
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::lammps_forward(mlip::RView1D a)
{
  if (LegacyPairComm<KokkosLMP>::fwd(lmp->kokkos)) return PairMLIP::atoms_forward(a);
  d_atom = a;
  comm->forward_comm(this);
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::atoms_reverse(mlip::RView1D a)
{
  const int nlocal = atom->nlocal;
  using Range = Kokkos::RangePolicy<DeviceType>;
  if (p2p_atoms) {
    auto out = d_val_in, in = d_val_out;
    auto gh = d_gh_order, off = d_rev_off, pos = d_rev_pos;
    Kokkos::parallel_for("mlip_atoms_back", Range(0, gh.extent(0)), KOKKOS_LAMBDA(int q) { out(q) = a(gh(q)); });
    exchange_rows(out.data(), in.data(), sizeof(mlip::Real), gh_sc, gh_sd, srv_sc, srv_sd);
    Kokkos::parallel_for(
        "mlip_atoms_sum", Range(0, nlocal), KOKKOS_LAMBDA(int i) {
          double s = 0.0;
          for (int k = off(i); k < off(i + 1); ++k) s += in(pos(k));
          a(i) += s;
        });
    Kokkos::parallel_for(
        "mlip_zero_ghosts", Range(nlocal, a.extent(0)), KOKKOS_LAMBDA(int i) { a(i) = 0; });
    return;
  }
  if (LegacyPairComm<KokkosLMP>::rev(lmp->kokkos)) return PairMLIP::atoms_reverse(a);
  d_atom = a;
  comm->reverse_comm(this);
  Kokkos::parallel_for(
      "mlip_zero_ghosts", Kokkos::RangePolicy<DeviceType>(nlocal, a.extent(0)), KOKKOS_LAMBDA(int i) { a(i) = 0; });
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::nodes_forward(mlip::View2D f)
{
  if (!p2p_atoms) return PairMLIP::nodes_forward(f);
  using Range = Kokkos::RangePolicy<DeviceType>;
  const int D = static_cast<int>(f.extent(1));
  const int S = static_cast<int>(d_srv_idx.extent(0));
  const int G = static_cast<int>(d_gh_order.extent(0));
  if (D <= 0) return;
  const std::size_t need_out = std::max<std::size_t>(std::size_t(S) * D, 1);
  const std::size_t need_in = std::max<std::size_t>(std::size_t(G) * D, 1);
  if (d_node_out_buf.extent(0) < need_out)
    d_node_out_buf = mlip::View1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:node_out"), need_out);
  if (d_node_in_buf.extent(0) < need_in)
    d_node_in_buf = mlip::View1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:node_in"), need_in);
  mlip::View2D out(d_node_out_buf.data(), std::max(S, 1), D);
  mlip::View2D in(d_node_in_buf.data(), std::max(G, 1), D);
  auto idx = d_srv_idx, gh = d_gh_order;
  if (S > 0)
    Kokkos::parallel_for(
        "mlip_nodes_out", Range(0, std::size_t(S) * D),
        KOKKOS_LAMBDA(std::size_t k) { out(k / D, k % D) = f(idx(k / D), k % D); });
  exchange_rows(out.data(), in.data(), D * sizeof(mlip::Net), srv_sc, srv_sd, gh_sc, gh_sd);
  if (G > 0)
    Kokkos::parallel_for(
        "mlip_nodes_in", Range(0, std::size_t(G) * D),
        KOKKOS_LAMBDA(std::size_t k) { f(gh(k / D), k % D) = in(k / D, k % D); });
}

template <class DeviceType> void PairMLIPKokkos<DeviceType>::nodes_reverse(mlip::View2D f)
{
  if (!p2p_atoms) return PairMLIP::nodes_reverse(f);
  using Range = Kokkos::RangePolicy<DeviceType>;
  const int nlocal = atom->nlocal;
  const int nall = static_cast<int>(f.extent(0));
  const int D = static_cast<int>(f.extent(1));
  const int S = static_cast<int>(d_srv_idx.extent(0));
  const int G = static_cast<int>(d_gh_order.extent(0));
  if (D <= 0) return;
  const std::size_t need_in = std::max<std::size_t>(std::size_t(G) * D, 1);
  const std::size_t need_out = std::max<std::size_t>(std::size_t(S) * D, 1);
  if (d_node_in_buf.extent(0) < need_in)
    d_node_in_buf = mlip::View1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:node_in"), need_in);
  if (d_node_out_buf.extent(0) < need_out)
    d_node_out_buf = mlip::View1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:node_out"), need_out);
  mlip::View2D out(d_node_in_buf.data(), std::max(G, 1), D);
  mlip::View2D in(d_node_out_buf.data(), std::max(S, 1), D);
  auto gh = d_gh_order, off = d_rev_off, pos = d_rev_pos;
  if (G > 0)
    Kokkos::parallel_for(
        "mlip_nodes_back", Range(0, std::size_t(G) * D),
        KOKKOS_LAMBDA(std::size_t k) { out(k / D, k % D) = f(gh(k / D), k % D); });
  exchange_rows(out.data(), in.data(), D * sizeof(mlip::Net), gh_sc, gh_sd, srv_sc, srv_sd);
  if (nlocal > 0)
    Kokkos::parallel_for(
        "mlip_nodes_sum", Range(0, std::size_t(nlocal) * D), KOKKOS_LAMBDA(std::size_t k) {
          const int i = static_cast<int>(k / D);
          const int d = static_cast<int>(k % D);
          mlip::Net s = mlip::Net(0);
          for (int p = off(i); p < off(i + 1); ++p) s += in(pos(p), d);
          f(i, d) += s;
        });
  if (nall > nlocal)
    Kokkos::parallel_for(
        "mlip_nodes_zgh", Range(0, std::size_t(nall - nlocal) * D),
        KOKKOS_LAMBDA(std::size_t k) { f(nlocal + static_cast<int>(k / D), k % D) = mlip::Net(0); });
}

template <class DeviceType>
int PairMLIPKokkos<DeviceType>::pack_forward_comm_kokkos(int n, DAT::tdual_int_1d k_list, CommBuf &buf,
                                                         int, int *)
{
  auto list = k_list.view<DeviceType>();
  auto b = buf.template view<DeviceType>();
  auto a = d_atom;
  Kokkos::parallel_for(
      "mlip_pack_forward", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(int i) { b(i) = a(list(i)); });
  return n;
}

template <class DeviceType>
void PairMLIPKokkos<DeviceType>::unpack_forward_comm_kokkos(int n, int first, CommBuf &buf)
{
  auto b = buf.template view<DeviceType>();
  auto a = d_atom;
  Kokkos::parallel_for(
      "mlip_unpack_forward", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(int i) { a(first + i) = b(i); });
}

template <class DeviceType>
int PairMLIPKokkos<DeviceType>::pack_reverse_comm_kokkos(int n, int first, CommBuf &buf)
{
  auto b = buf.template view<DeviceType>();
  auto a = d_atom;
  Kokkos::parallel_for(
      "mlip_pack_reverse", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(int i) { b(i) = a(first + i); });
  return n;
}

template <class DeviceType>
void PairMLIPKokkos<DeviceType>::unpack_reverse_comm_kokkos(int n, DAT::tdual_int_1d k_list, CommBuf &buf)
{
  auto list = k_list.view<DeviceType>();
  auto b = buf.template view<DeviceType>();
  auto a = d_atom;
  Kokkos::parallel_for(
      "mlip_unpack_reverse", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(int i) { a(list(i)) += b(i); });
}

namespace LAMMPS_NS {
template class PairMLIPKokkos<LMPDeviceType>;
}
