/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Peter Spackman
------------------------------------------------------------------------- */

// Unified pair_style mlip (and alias pair_style pet) for mlip-kk:
//   pair_style mlip MODEL [mode auto|images|exchange|ghosts]
//                         [gpu_aware auto|yes|no]
//                         [charge Q] [spin S] [efield Ex Ey Ez]
//                         [gemm native|tf32|bf16|fp16|tf32x3|fp8|ozaki]
//                         [attn native|tf32|tf32x3|fp16]
//                         [skin R]
//                         [d3 FUNCTIONAL [d3_damping bj|zero] [d3_atm yes|no]
//                          [d3_cutoff R] [d3_cn_cutoff R] [d3_atm_cutoff R]
//                          [d3_taper W] [d3_tail yes|no] [d3_precision double|mixed|float]]
//   pair_coeff * * ELEMENT...
//
// MODEL is a path prefix to MODEL.json and MODEL.safetensors (or a named PET
// model on PET_MODEL_DIR). Architecture (PET, MACE, or MACE-POLAR) is
// auto-detected from the model JSON. Units metal, newton pair on.
//
// Domain-decomposition modes:
//   images   : single-rank periodic images of owned atoms (default on 1 rank;
//              works for PET, MACE, and MACE-POLAR).
//   exchange : multi-rank 1-cutoff ghosts + edge/atom MPI exchange (default on
//              >1 ranks for PET).
//   ghosts   : multi-rank deep ghost shell, no edge exchange (default on >1
//              ranks for MACE and MACE-POLAR; also supported for PET).

#include "pair_mlip.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"

#include "mlip/calculator.hpp"
#include "mlip/io.hpp"

#include <Kokkos_Core.hpp>

#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>  // Open MPI's MPIX_Query_cuda_support
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace LAMMPS_NS;

namespace {

// Kokkos belongs to the application; without LAMMPS's KOKKOS package there is
// none, so the first mlip pair style initializes it (one GPU per node-local
// rank) and finalizes it at exit, after every Calculator is gone.
void ensure_kokkos()
{
  if (Kokkos::is_initialized()) return;
  Kokkos::initialize(Kokkos::InitializationSettings().set_map_device_id_by("mpi_rank"));
  std::atexit([] {
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
  });
}

mlip::GemmMode parse_gemm_mode(const std::string &val, LAMMPS *lmp, Error *error)
{
  if (val == "native") return mlip::GemmMode::Native;
  if (val == "tf32") return mlip::GemmMode::TF32;
  if (val == "bf16") return mlip::GemmMode::BF16;
  if (val == "fp16") return mlip::GemmMode::FP16;
  if (val == "tf32x3" || val == "3xtf32") return mlip::GemmMode::TF32x3;
  if (val == "fp8") return mlip::GemmMode::FP8;
  if (val == "ozaki") return mlip::GemmMode::Ozaki;
  (void) lmp;
  error->all(FLERR, "Illegal pair_style mlip gemm mode: {}", val);
  return mlip::GemmMode::Native;
}

mlip::AttentionMode parse_attn_mode(const std::string &val, Error *error)
{
  if (val == "native") return mlip::AttentionMode::Native;
  if (val == "tf32") return mlip::AttentionMode::TF32;
  if (val == "tf32x3" || val == "3xtf32") return mlip::AttentionMode::TF32x3;
  if (val == "fp16") return mlip::AttentionMode::FP16;
  error->all(FLERR, "Illegal pair_style mlip attn mode: {}", val);
  return mlip::AttentionMode::Native;
}

}    // namespace

/* ---------------------------------------------------------------------- */

PairMLIP::PairMLIP(LAMMPS *lmp) : Pair(lmp)
{
  if (const char *e = std::getenv("PET_EXCHANGE_TIMING")) ex_timing = e[0] == '1';
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  ghostneigh = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
}

PairMLIP::~PairMLIP()
{
  if (ex_timing)
    fprintf(stderr, "mlip exchange rank %d: %ld calls, %.3f s in exchange_rows, %.3f s fence, %.3f s MPI, %.1f MB sent\n",
            comm->me, ex_calls, ex_all, ex_fence, ex_mpi, ex_bytes / 1e6);
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cutghost);
  }
}

/* ---------------------------------------------------------------------- */

void PairMLIP::log_memory_plan()
{
  const std::string s = calc->memory_plan_summary(logged_tier);
  if (!s.empty() && comm->me == 0)
    utils::logmesg(lmp, "pair_style {}: {}\n", force->pair_style, s);
}

void PairMLIP::mlip_error(const char *file, int line, const std::exception &e)
{
  if (!screen)
    std::fputs(fmt::format("ERROR on proc {}: pair_style {}: {}\n", comm->me, force->pair_style, e.what()).c_str(), stderr);
  error->one(file, line, "pair_style {}: {}", force->pair_style, e.what());
}

void PairMLIP::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);

  // Hand LAMMPS's neighbour list over at rebuilds; intermediate steps move
  // positions (and cell) only.
  if (neighbor->ago == 0 || !listed) {
    List l;
    l.n = list->inum + (mode == Mode::Ghosts ? list->gnum : 0);
    l.ilist = list->ilist, l.numneigh = list->numneigh;
    l.neighbor = [this](int i, int k) { return list->firstneigh[i][k] & NEIGHMASK; };
    if (mode == Mode::Images) set_images(l, true);
    else if (mode == Mode::Exchange) set_exchange(l);
    else set_ghosts(l);
    listed = true;
  }
  const int n = mode == Mode::Images ? atom->nlocal : atom->nlocal + atom->nghost;
  const int nlocal = atom->nlocal;
  double **x = atom->x, **f = atom->f;
  double cell[9];
  cell_rows(cell);
  const bool forces = !energy_only(0);
  mlip::Results r;
  try {
    r = calc->compute_step(n ? &x[0][0] : nullptr, cell, forces, forces && vflag_atom);
  } catch (std::exception &e) {
    mlip_error(FLERR, e);
  }
  log_memory_plan();

  if (eflag_global && !r.energy.empty()) eng_vdwl += r.energy[0];
  if (eflag_atom && static_cast<int>(r.per_atom_energy.size()) >= nlocal)
    for (int i = 0; i < nlocal; ++i) eatom[i] += r.per_atom_energy[i];
  if (!forces) return;

  for (int i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c) f[i][c] += r.forces[3 * i + c];

  // mlip::Results::virial is already in LAMMPS's sign (-V * stress = -dE/d(strain)).
  if (vflag_global && r.virial.size() >= 6)
    for (int k = 0; k < 6; ++k) virial[k] += r.virial[k];

  // Per-atom virial:
  //   - r.atom_virial (in dEdstrain sign, +0.5 sym(v (x) g)): complete for MACE+D3,
  //     or D3's share for PET+D3. Subtracted to convert to LAMMPS sign.
  //   - r.edge_gradient (in dEdstrain sign, dE/dv): PET's share, folded here.
  if (vflag_atom) {
    if (r.atom_virial.size() >= 6 * std::size_t(n))
      for (int i = 0; i < n; ++i)
        for (int k = 0; k < 6; ++k) vatom[i][k] -= r.atom_virial[6 * i + k];
    if (!r.edge_gradient.empty())
      for (int i = 0; i < n; ++i)
        for (int e = off[i]; e < off[i + 1]; ++e) {
          const int j = nbr[e];
          const int *s = mode == Mode::Images ? &shift[3 * e] : nullptr;
          double d[3];
          for (int c = 0; c < 3; ++c)
            d[c] = x[j][c] - x[i][c] + (s ? s[0] * cell[c] + s[1] * cell[3 + c] + s[2] * cell[6 + c] : 0.0);
          const double *g = &r.edge_gradient[3 * e];
          const double w[6] = {-d[0] * g[0], -d[1] * g[1], -d[2] * g[2],
                               -0.5 * (d[0] * g[1] + d[1] * g[0]),
                               -0.5 * (d[0] * g[2] + d[2] * g[0]),
                               -0.5 * (d[1] * g[2] + d[2] * g[1])};
          for (int k = 0; k < 6; ++k) vatom[i][k] += 0.5 * w[k], vatom[j][k] += 0.5 * w[k];
        }
  }
}

int PairMLIP::periodic_axes() const
{
  return domain->xperiodic | (domain->yperiodic << 1) | (domain->zperiodic << 2);
}

// LAMMPS's h is xx yy zz yz xz xy; mlip-kk wants the lattice vectors as rows.
void PairMLIP::cell_rows(double cell[9]) const
{
  const double *h = domain->h;
  const double c[9] = {h[0], 0.0, 0.0, h[5], h[1], 0.0, h[4], h[3], h[2]};
  std::copy(c, c + 9, cell);
}

void PairMLIP::set_images(const List &l, bool half)
{
  const int nlocal = atom->nlocal;
  double **x = atom->x;
  const tagint *tag = atom->tag;
  const double *hi = domain->h_inv;
  std::unordered_map<tagint, int> owner;
  owner.reserve(nlocal);
  for (int i = 0; i < nlocal; ++i) owner[tag[i]] = i;

  off.assign(nlocal + 1, 0);
  for (int ii = 0; ii < l.n; ++ii) off[l.ilist[ii] + 1] = l.numneigh[l.ilist[ii]];
  for (int i = 0; i < nlocal; ++i) off[i + 1] += off[i];
  nbr.resize(off[nlocal]), shift.resize(3 * off[nlocal]);
  for (int ii = 0; ii < l.n; ++ii) {
    const int i = l.ilist[ii];
    for (int k = 0; k < l.numneigh[i]; ++k) {
      const int j = l.neighbor(i, k), e = off[i] + k;
      const auto it = owner.find(tag[j]);
      if (it == owner.end())
        error->one(FLERR, "pair_style {} mode images: atom {} is not an image of an owned atom", force->pair_style, tag[j]);
      const int o = it->second;
      const double s[3] = {x[j][0] - x[o][0], x[j][1] - x[o][1], x[j][2] - x[o][2]};
      const double f[3] = {hi[0] * s[0] + hi[5] * s[1] + hi[4] * s[2], hi[1] * s[1] + hi[3] * s[2], hi[2] * s[2]};
      nbr[e] = o;
      for (int c = 0; c < 3; ++c) shift[3 * e + c] = (int) std::lround(f[c]);
    }
  }
  set(nlocal, half);
}

void PairMLIP::set_ghosts(const List &l)
{
  const int nall = atom->nlocal + atom->nghost;
  off.assign(nall + 1, 0);
  for (int ii = 0; ii < l.n; ++ii) off[l.ilist[ii] + 1] = l.numneigh[l.ilist[ii]];
  for (int i = 0; i < nall; ++i) off[i + 1] += off[i];
  nbr.resize(off[nall]);
  shift.clear();
  for (int ii = 0; ii < l.n; ++ii) {
    const int i = l.ilist[ii];
    for (int k = 0; k < l.numneigh[i]; ++k) nbr[off[i] + k] = l.neighbor(i, k);
  }
  set(nall, false);
}

void PairMLIP::set_exchange(const List &l)
{
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost, nprocs = comm->nprocs;
  double **x = atom->x;
  const tagint *tag = atom->tag;
  off.assign(nall + 1, 0);
  for (int ii = 0; ii < l.n; ++ii) off[l.ilist[ii] + 1] = l.numneigh[l.ilist[ii]];
  for (int i = 0; i < nall; ++i) off[i + 1] += off[i];
  nbr.resize(off[nall]);
  shift.clear();
  for (int ii = 0; ii < l.n; ++ii) {
    const int i = l.ilist[ii];
    for (int k = 0; k < l.numneigh[i]; ++k) nbr[off[i] + k] = l.neighbor(i, k);
  }
  // MACE / PolarMACE exchange node features (not edges), so skip edge-partner matching.
  if (calc->architecture() != mlip::Architecture::PET) {
    set(nall, false);
    return;
  }

  atom_buf.assign(nall, comm->me);
  forward_atoms();
  std::vector<int> remote_of(off[nall], -1);
  std::vector<std::vector<int>> to_rank(nprocs);
  std::vector<double> key;
  n_remote = 0;
  for (int i = 0; i < nlocal; ++i)
    for (int e = off[i]; e < off[i + 1]; ++e) {
      const int j = nbr[e];
      if (j < nlocal) continue;
      to_rank[(int) atom_buf[j]].push_back(remote_of[e] = n_remote++);
      key.insert(key.end(), {double(tag[j]), double(tag[i]), x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]});
    }
  send_order.clear(), send_counts.assign(nprocs, 0), recv_counts.assign(nprocs, 0);
  for (int p = 0; p < nprocs; ++p) {
    send_counts[p] = to_rank[p].size();
    send_order.insert(send_order.end(), to_rank[p].begin(), to_rank[p].end());
  }
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, world);
  send_displs.assign(nprocs, 0), recv_displs.assign(nprocs, 0);
  for (int p = 1; p < nprocs; ++p)
    send_displs[p] = send_displs[p - 1] + send_counts[p - 1], recv_displs[p] = recv_displs[p - 1] + recv_counts[p - 1];
  const int n_recv = recv_displs[nprocs - 1] + recv_counts[nprocs - 1];
  set_peers();

  std::vector<double> keys_out(5 * n_remote), keys_in(5 * n_recv);
  for (int q = 0; q < n_remote; ++q) std::copy_n(&key[5 * send_order[q]], 5, &keys_out[5 * q]);
  alltoall_rows((const char *) keys_out.data(), 5 * sizeof(double), (char *) keys_in.data());

  std::unordered_map<tagint, int> local;
  for (int i = 0; i < nlocal; ++i) local[tag[i]] = i;
  std::vector<int> by_tag, by_off(nlocal + 1, 0);
  by_tag.reserve(n_remote);
  for (int i = 0; i < nlocal; ++i) {
    by_off[i] = by_tag.size();
    for (int e = off[i]; e < off[i + 1]; ++e)
      if (nbr[e] >= nlocal) by_tag.push_back(e);
    std::sort(by_tag.begin() + by_off[i], by_tag.end(), [&](int a, int b) { return tag[nbr[a]] < tag[nbr[b]]; });
  }
  by_off[nlocal] = by_tag.size();
  recv_map.assign(n_recv, -1);
  int unmatched = 0;
  for (int q = 0; q < n_recv; ++q) {
    const double *k = &keys_in[5 * q];
    const auto it = local.find((tagint) k[0]);
    const int o = it == local.end() ? -1 : it->second;
    const tagint th = (tagint) k[1];
    auto e = o < 0 ? by_tag.end() : std::lower_bound(by_tag.begin() + by_off[o], by_tag.begin() + by_off[o + 1], th,
                                                     [&](int a, tagint t) { return tag[nbr[a]] < t; });
    for (; o >= 0 && e != by_tag.begin() + by_off[o + 1] && tag[nbr[*e]] == th && recv_map[q] < 0; ++e) {
      const int h = nbr[*e];
      if (std::fabs(x[h][0] - x[o][0] + k[2]) + std::fabs(x[h][1] - x[o][1] + k[3]) + std::fabs(x[h][2] - x[o][2] + k[4]) < 1e-6)
        recv_map[q] = remote_of[*e];
    }
    unmatched += recv_map[q] < 0;
  }
  int all = 0;
  MPI_Allreduce(&unmatched, &all, 1, MPI_INT, MPI_SUM, world);
  if (all && comm->me == 0)
    error->warning(FLERR, "pair_style {} mode exchange: {} edge rows found no partner edge", force->pair_style, all);
  using HostI = Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  d_send_order = mlip::IView1D("mlip:send_order", n_remote), d_recv_map = mlip::IView1D("mlip:recv_map", n_recv);
  Kokkos::deep_copy(d_send_order, HostI(send_order.data(), n_remote));
  Kokkos::deep_copy(d_recv_map, HostI(recv_map.data(), n_recv));
  std::vector<int> block(n_remote), sdisp(send_displs);
  sdisp.push_back(n_remote);
  for (int p = 0; p < nprocs; ++p)
    for (int q = send_displs[p]; q < send_displs[p] + send_counts[p]; ++q) block[q] = send_displs[p];
  d_send_block = mlip::IView1D("mlip:send_block", n_remote), d_send_displs = mlip::IView1D("mlip:send_displs", nprocs + 1);
  d_recv_displs = mlip::IView1D("mlip:recv_displs", nprocs);
  Kokkos::deep_copy(d_send_block, HostI(block.data(), n_remote));
  Kokkos::deep_copy(d_send_displs, HostI(sdisp.data(), nprocs + 1));
  Kokkos::deep_copy(d_recv_displs, HostI(recv_displs.data(), nprocs));
  exchange_views();
  set(nall, false);
}

void PairMLIP::exchange_views()
{
  const int nprocs = comm->nprocs;
  d_row = mlip::IView1D("mlip:row", n_remote), d_live_at = mlip::IView1D("mlip:live_at", n_remote + 1);
  d_live_counts = mlip::IView1D("mlip:live_counts", nprocs), d_arrive = mlip::IView1D("mlip:arrive", nprocs + 1);
  h_arrive = decltype(h_arrive)("mlip:h_arrive", nprocs + 1);
}

void PairMLIP::alltoall_rows(const char *out, int width, char *in)
{
  const int nprocs = comm->nprocs;
  std::vector<int> sc(nprocs), sd(nprocs), rc(nprocs), rd(nprocs);
  for (int p = 0; p < nprocs; ++p)
    sc[p] = send_counts[p] * width, sd[p] = send_displs[p] * width, rc[p] = recv_counts[p] * width,
    rd[p] = recv_displs[p] * width;
  MPI_Alltoallv(const_cast<char *>(out), sc.data(), sd.data(), MPI_BYTE, in, rc.data(), rd.data(), MPI_BYTE, world);
}

void PairMLIP::set_peers()
{
  peers.clear();
  for (int p = 0; p < comm->nprocs; ++p)
    if (p != comm->me && (send_counts[p] > 0 || recv_counts[p] > 0)) peers.push_back(p);
}

void PairMLIP::exchange_rows(const void *out, void *in, int width, const std::vector<int> &sc,
                             const std::vector<int> &sd, const std::vector<int> &rc,
                             const std::vector<int> &rd, std::vector<int> *got)
{
  using Bytes = Kokkos::View<char *, mlip::MemSpace, Kokkos::MemoryUnmanaged>;
  const int me = comm->me, tag = 0x9e7;
  char *o = (char *) out, *i = (char *) in;
  const auto bytes = [width](int rows) { return std::size_t(rows) * width; };
  if (got) got->assign(comm->nprocs, 0);
  const mlip::ExecSpace exec;
  const double t0 = ex_timing ? MPI_Wtime() : 0;
  if (sc[me] > 0)
    Kokkos::deep_copy(exec, Bytes(i + bytes(rd[me]), bytes(sc[me])), Bytes(o + bytes(sd[me]), bytes(sc[me])));
  if (got) (*got)[me] = sc[me];
  if (peers.empty()) return;
  if (ex_timing) {
    exec.fence();
    ex_fence += MPI_Wtime() - t0;
  }

  std::size_t n_out = 0, n_in = 0;
  for (int p : peers) n_out = std::max(n_out, bytes(sd[p] + sc[p])), n_in = std::max(n_in, bytes(rd[p] + rc[p]));
  const auto grow = [](auto &v, std::size_t n, const std::string &label) {
    if (v.extent(0) < n) v = std::decay_t<decltype(v)>(label, n + n / 2);
  };
  char *so, *si;
  if (gpu_aware) {
    exec.fence("mlip: rows ready for MPI");
    so = o, si = i;
  } else {
    grow(h_send, n_out, "mlip:h_send"), grow(h_recv, n_in, "mlip:h_recv");
    Kokkos::deep_copy(exec, Kokkos::subview(h_send, std::make_pair(std::size_t(0), n_out)), Bytes(o, n_out));
    exec.fence("mlip: rows staged for MPI");
    so = h_send.data(), si = h_recv.data();
  }
  const int np = peers.size();
  const double t1 = ex_timing ? MPI_Wtime() : 0;
  std::vector<MPI_Request> req(2 * np, MPI_REQUEST_NULL);
  for (int k = 0; k < np; ++k) {
    const int p = peers[k];
    const int nb = (int) bytes(rc[p]);
    if (got || nb > 0) MPI_Irecv(si + bytes(rd[p]), nb, MPI_BYTE, p, tag, world, &req[k]);
  }
  for (int k = 0; k < np; ++k) {
    const int p = peers[k];
    const int nb = (int) bytes(sc[p]);
    if (got || nb > 0) MPI_Isend(so + bytes(sd[p]), nb, MPI_BYTE, p, tag, world, &req[np + k]);
  }
  std::vector<MPI_Status> st(2 * np);
  MPI_Waitall(2 * np, req.data(), st.data());
  if (ex_timing) {
    ex_mpi += MPI_Wtime() - t1;
    for (int p : peers) ex_bytes += bytes(sc[p]);
  }
  if (got) {
    for (int k = 0; k < np; ++k) {
      const int p = peers[k];
      int n = 0;
      MPI_Get_count(&st[k], MPI_BYTE, &n);
      (*got)[p] = n / width;
      if (!gpu_aware && n > 0) {
        const auto at = std::make_pair(bytes(rd[p]), bytes(rd[p]) + n);
        Kokkos::deep_copy(exec, Bytes(i + bytes(rd[p]), n), Kokkos::subview(h_recv, at));
      }
    }
  } else if (!gpu_aware && n_in > 0) {
    // Coalesce all peer receives into one H2D transfer (preserving own self-copy slice if disjoint).
    if (sc[me] == 0) {
      Kokkos::deep_copy(exec, Bytes(i, n_in), Kokkos::subview(h_recv, std::make_pair(std::size_t(0), n_in)));
    } else {
      for (int k = 0; k < np; ++k) {
        const int p = peers[k];
        const std::size_t n = bytes(rc[p]);
        if (n == 0) continue;
        const auto at = std::make_pair(bytes(rd[p]), bytes(rd[p]) + n);
        Kokkos::deep_copy(exec, Bytes(i + bytes(rd[p]), n), Kokkos::subview(h_recv, at));
      }
    }
  }
  if (ex_timing) {
    exec.fence();
    ex_all += MPI_Wtime() - t0, ++ex_calls;
  }
}

void PairMLIP::set_live(mlip::IView1D live)
{
  using Range = Kokkos::RangePolicy<mlip::ExecSpace>;
  const int nprocs = comm->nprocs, n_send = n_remote, n_live = live.extent(0);
  const mlip::ExecSpace exec;
  auto row = d_row, order = d_send_order, at = d_live_at, displs = d_send_displs, counts = d_live_counts;
  Kokkos::deep_copy(exec, row, -1);
  Kokkos::parallel_for(
      "mlip_live_rows", Range(0, n_live), KOKKOS_LAMBDA(int l) {
        if (live(l) >= 0) row(live(l)) = l;
      });
  Kokkos::parallel_scan(
      "mlip_live_scan", Range(0, n_send + 1), KOKKOS_LAMBDA(int q, int &c, bool final) {
        if (final) at(q) = c;
        if (q < n_send) c += row(order(q)) >= 0;
      });
  Kokkos::parallel_for(
      "mlip_live_counts", Range(0, nprocs), KOKKOS_LAMBDA(int p) { counts(p) = at(displs(p + 1)) - at(displs(p)); });
  live_sc.resize(nprocs), live_sd.assign(nprocs, 0), live_rd.assign(nprocs + 1, 0);
  if (h_counts.extent(0) < (size_t) nprocs + 1) h_counts = decltype(h_counts)("mlip:h_counts", nprocs + 1);
  Kokkos::deep_copy(exec, Kokkos::subview(h_counts, std::make_pair(0, nprocs)), counts);
  exec.fence("mlip: live counts");
  for (int p = 0; p < nprocs; ++p) live_sc[p] = h_counts(p);
  for (int p = 1; p < nprocs; ++p) live_sd[p] = live_sd[p - 1] + live_sc[p - 1];
  n_live_send = live_sd[nprocs - 1] + live_sc[nprocs - 1];

  if (d_send_row.extent(0) < (size_t) n_live_send)
    d_send_row = mlip::IView1D("mlip:send_row", n_live_send), d_send_tag = mlip::IView1D("mlip:send_tag", n_live_send);
  auto block = d_send_block, send_row = d_send_row, send_tag = d_send_tag;
  Kokkos::parallel_for(
      "mlip_live_send", Range(0, n_send), KOKKOS_LAMBDA(int q) {
        const int l = row(order(q));
        if (l >= 0) send_row(at(q)) = l, send_tag(at(q)) = q - block(q);
      });
  const std::size_t n_recv = d_recv_map.extent(0);
  if (d_recv_tag_all.extent(0) < std::max<std::size_t>(n_recv, 1))
    d_recv_tag_all = mlip::IView1D("mlip:recv_tag", std::max<std::size_t>(n_recv, 1));
  exchange_rows(send_tag.data(), d_recv_tag_all.data(), sizeof(int), live_sc, live_sd, recv_counts, recv_displs, &live_rc);
  for (int p = 0; p < nprocs; ++p) live_rd[p + 1] = live_rd[p] + live_rc[p];
  n_live_arrive = live_rd[nprocs];

  if (d_arrive_row.extent(0) < (size_t) n_live_arrive) d_arrive_row = mlip::IView1D("mlip:arrive_row", n_live_arrive);
  for (int p = 0; p <= nprocs; ++p) h_arrive(p) = live_rd[p];
  Kokkos::deep_copy(exec, d_arrive, Kokkos::subview(h_arrive, std::make_pair(0, nprocs + 1)));
  auto map = d_recv_map, rdisp = d_recv_displs, arrive = d_arrive, tag = d_recv_tag_all, arrive_row = d_arrive_row;
  Kokkos::parallel_for(
      "mlip_live_arrive", Range(0, n_live_arrive), KOKKOS_LAMBDA(int a) {
        int p = 0;
        while (arrive(p + 1) <= a) ++p;
        const int r = map(rdisp(p) + tag(rdisp(p) + a - arrive(p)));
        arrive_row(a) = r >= 0 ? row(r) : -1;
      });
}

void PairMLIP::edges(mlip::View2D out, mlip::View2D in)
{
  using Range = Kokkos::RangePolicy<mlip::ExecSpace>;
  const int D = out.extent(1);
  if (d_send.extent(0) < (size_t) n_live_send || d_send.extent(1) != (size_t) D)
    d_send = mlip::View2D("mlip:send", n_live_send, D);
  if (d_recv.extent(0) < (size_t) n_live_arrive || d_recv.extent(1) != (size_t) D)
    d_recv = mlip::View2D("mlip:recv", n_live_arrive, D);
  auto send = d_send, recv = d_recv;
  auto send_row = d_send_row, arrive_row = d_arrive_row;
  Kokkos::parallel_for(
      "mlip_send_rows", Range(0, std::size_t(n_live_send) * D),
      KOKKOS_LAMBDA(std::size_t i) { send(i / D, i % D) = out(send_row(i / D), i % D); });
  exchange_rows(send.data(), recv.data(), D * sizeof(mlip::Net), live_sc, live_sd, live_rc, live_rd);
  Kokkos::deep_copy(mlip::ExecSpace(), in, mlip::Net(0));
  Kokkos::parallel_for(
      "mlip_recv_rows", Range(0, std::size_t(n_live_arrive) * D), KOKKOS_LAMBDA(std::size_t i) {
        const int r = arrive_row(i / D);
        if (r >= 0) in(r, i % D) = recv(i / D, i % D);
      });
}

void PairMLIP::atoms_forward(mlip::RView1D a)
{
  const int nall = atom->nlocal + atom->nghost;
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  atom_buf.assign(h.data(), h.data() + nall);
  forward_atoms();
  std::copy_n(atom_buf.data(), nall, h.data());
  Kokkos::deep_copy(a, h);
}

void PairMLIP::forward_atoms()
{
  const ExecutionSpace space = execution_space;
  execution_space = Host;
  comm->forward_comm(this);
  execution_space = space;
}

void PairMLIP::atoms_reverse(mlip::RView1D a)
{
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  atom_buf.assign(h.data(), h.data() + nall);
  const ExecutionSpace space = execution_space;
  execution_space = Host;
  comm->reverse_comm(this);
  execution_space = space;
  for (int i = 0; i < nall; ++i) h(i) = i < nlocal ? atom_buf[i] : 0.0;
  Kokkos::deep_copy(a, h);
}

void PairMLIP::nodes_forward(mlip::View2D f)
{
  const int nall = atom->nlocal + atom->nghost;
  const int D = static_cast<int>(f.extent(1));
  if (D <= 0) return;
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
  node_buf.resize(std::size_t(nall) * D);
  for (int i = 0; i < nall; ++i)
    for (int d = 0; d < D; ++d) node_buf[std::size_t(i) * D + d] = static_cast<double>(h(i, d));
  node_comm_width = D;
  const ExecutionSpace space = execution_space;
  execution_space = Host;
  comm->forward_comm(this, D);
  execution_space = space;
  node_comm_width = 0;
  for (int i = 0; i < nall; ++i)
    for (int d = 0; d < D; ++d) h(i, d) = static_cast<mlip::Net>(node_buf[std::size_t(i) * D + d]);
  Kokkos::deep_copy(f, h);
}

void PairMLIP::nodes_reverse(mlip::View2D f)
{
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  const int D = static_cast<int>(f.extent(1));
  if (D <= 0) return;
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
  node_buf.resize(std::size_t(nall) * D);
  for (int i = 0; i < nall; ++i)
    for (int d = 0; d < D; ++d) node_buf[std::size_t(i) * D + d] = static_cast<double>(h(i, d));
  node_comm_width = D;
  const ExecutionSpace space = execution_space;
  execution_space = Host;
  comm->reverse_comm(this, D);
  execution_space = space;
  node_comm_width = 0;
  for (int i = 0; i < nall; ++i)
    for (int d = 0; d < D; ++d)
      h(i, d) = (i < nlocal) ? static_cast<mlip::Net>(node_buf[std::size_t(i) * D + d]) : mlip::Net(0);
  Kokkos::deep_copy(f, h);
}

int PairMLIP::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  if (node_comm_width > 0) {
    const int W = node_comm_width;
    for (int k = 0; k < n; ++k)
      std::memcpy(&buf[std::size_t(k) * W], &node_buf[std::size_t(list[k]) * W], W * sizeof(double));
    return n * W;
  }
  for (int k = 0; k < n; ++k) buf[k] = atom_buf[list[k]];
  return n;
}

void PairMLIP::unpack_forward_comm(int n, int first, double *buf)
{
  if (node_comm_width > 0) {
    const int W = node_comm_width;
    for (int k = 0; k < n; ++k)
      std::memcpy(&node_buf[std::size_t(first + k) * W], &buf[std::size_t(k) * W], W * sizeof(double));
    return;
  }
  for (int k = 0; k < n; ++k) atom_buf[first + k] = buf[k];
}

int PairMLIP::pack_reverse_comm(int n, int first, double *buf)
{
  if (node_comm_width > 0) {
    const int W = node_comm_width;
    for (int k = 0; k < n; ++k)
      std::memcpy(&buf[std::size_t(k) * W], &node_buf[std::size_t(first + k) * W], W * sizeof(double));
    return n * W;
  }
  for (int k = 0; k < n; ++k) buf[k] = atom_buf[first + k];
  return n;
}

void PairMLIP::unpack_reverse_comm(int n, int *list, double *buf)
{
  if (node_comm_width > 0) {
    const int W = node_comm_width;
    for (int k = 0; k < n; ++k)
      for (int d = 0; d < W; ++d)
        node_buf[std::size_t(list[k]) * W + d] += buf[std::size_t(k) * W + d];
    return;
  }
  for (int k = 0; k < n; ++k) atom_buf[list[k]] += buf[k];
}

int PairMLIP::polar_num_ranks() const { return comm->nprocs; }
int PairMLIP::polar_rank() const { return comm->me; }
int PairMLIP::polar_global_natoms() const { return static_cast<int>(atom->natoms); }

void PairMLIP::polar_allreduce_host(double *data, std::size_t count)
{
  if (count == 0 || comm->nprocs <= 1) return;
  MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, world);
}

void PairMLIP::polar_allreduce_device(double *data, std::size_t count)
{
  if (count == 0 || comm->nprocs <= 1) return;
  if constexpr (std::is_same_v<mlip::MemSpace, Kokkos::HostSpace>) {
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, world);
    return;
  }
  if (gpu_aware) {
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, world);
    return;
  }
  if (h_polar_buf.extent(0) < count)
    h_polar_buf =
        Kokkos::View<double *, Kokkos::SharedHostPinnedSpace>("mlip:h_polar", count + count / 2);
  using DevView = Kokkos::View<double *, mlip::MemSpace, Kokkos::MemoryUnmanaged>;
  const mlip::ExecSpace exec;
  auto hsub = Kokkos::subview(h_polar_buf, std::make_pair(std::size_t(0), count));
  Kokkos::deep_copy(exec, hsub, DevView(data, count));
  exec.fence("mlip: polar allreduce D2H");
  MPI_Allreduce(MPI_IN_PLACE, h_polar_buf.data(), static_cast<int>(count), MPI_DOUBLE, MPI_SUM,
                world);
  Kokkos::deep_copy(exec, DevView(data, count), hsub);
}

void PairMLIP::set(int n, bool half)
{
  z.resize(n);
  for (int i = 0; i < n; ++i) z[i] = type_z[atom->type[i]];
  const bool polar_dist =
      ((mode == Mode::Ghosts || mode == Mode::Exchange) &&
       calc->architecture() == mlip::Architecture::PolarMACE);
  mlip::EngineEdgeListView v;
  v.n_atoms = n, v.n_local = atom->nlocal, v.half = half;
  v.exchange = mode == Mode::Exchange ? &link : nullptr;
  v.polar_comm = (polar_dist && comm->nprocs > 1) ? &polar_link : nullptr;
  v.atomic_numbers = z.data(), v.offsets = off.data(), v.neighbors = nbr.data();
  v.shifts = shift.empty() ? nullptr : shift.data();
  v.periodic = (mode == Mode::Images || polar_dist) ? periodic_axes() : 0;
  v.total_charge = total_charge;
  v.total_spin = total_spin;
  v.external_field = external_field;
  try {
    calc->set_neighbors(v);
  } catch (std::exception &e) {
    mlip_error(FLERR, e);
  }
}

/* ---------------------------------------------------------------------- */

void PairMLIP::allocate()
{
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  memory->create(cutghost, n + 1, n + 1, "pair:cutghost");
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 0;
}

void PairMLIP::settings(int narg, char **arg)
{
  if (narg < 1)
    error->all(FLERR,
               "Illegal pair_style {} command: pair_style {} MODEL [mode auto|images|exchange|ghosts] "
               "[gpu_aware auto|yes|no] [charge Q] [spin S] [efield Ex Ey Ez] [gemm MODE] [attn MODE] "
               "[skin R] [d3 FUNC ...]",
               force->pair_style, force->pair_style);

  enum class ModeOpt { Auto, Images, Exchange, Ghosts } mode_opt = ModeOpt::Auto;
  mlip::Options opts;
  total_charge = 0.0;
  total_spin = 1.0;
  external_field = {0.0, 0.0, 0.0};
  aware = Aware::Auto;

  std::string d3_functional, d3_damping = "bj", d3_precision;
  bool d3_atm = false, d3_tail = true;
  double d3_cut = -1, d3_cn = -1, d3_atm_cut = -1, d3_taper = -1;

  auto need = [&](int k, int count, const char *kw) {
    if (k + count >= narg)
      error->all(FLERR, "Illegal pair_style {} command: keyword '{}' requires {} argument(s)",
                 force->pair_style, kw, count);
  };
  auto yes = [&](const std::string &key, const std::string &val) {
    if (val == "yes") return true;
    if (val == "no") return false;
    error->all(FLERR, "Illegal pair_style {} keyword: {} {} (expected yes or no)", force->pair_style, key, val);
    return false;
  };

  for (int k = 1; k < narg;) {
    const std::string key = arg[k];
    if (key == "efield") {
      need(k, 3, "efield");
      external_field[0] = utils::numeric(FLERR, arg[k + 1], false, lmp);
      external_field[1] = utils::numeric(FLERR, arg[k + 2], false, lmp);
      external_field[2] = utils::numeric(FLERR, arg[k + 3], false, lmp);
      k += 4;
      continue;
    }
    need(k, 1, key.c_str());
    const std::string val = arg[k + 1];
    if (key == "d3") d3_functional = val;
    else if (key == "d3_damping") d3_damping = val;
    else if (key == "d3_atm") d3_atm = yes(key, val);
    else if (key == "d3_tail") d3_tail = yes(key, val);
    else if (key == "d3_precision") d3_precision = val;
    else if (key == "d3_cutoff") d3_cut = utils::numeric(FLERR, val, false, lmp);
    else if (key == "d3_cn_cutoff") d3_cn = utils::numeric(FLERR, val, false, lmp);
    else if (key == "d3_atm_cutoff") d3_atm_cut = utils::numeric(FLERR, val, false, lmp);
    else if (key == "d3_taper") d3_taper = utils::numeric(FLERR, val, false, lmp);
    else if (key == "charge") total_charge = utils::numeric(FLERR, val, false, lmp);
    else if (key == "spin") total_spin = utils::numeric(FLERR, val, false, lmp);
    else if (key == "skin") opts.neighbor_skin = utils::numeric(FLERR, val, false, lmp);
    else if (key == "gemm") opts.gemm = parse_gemm_mode(val, lmp, error);
    else if (key == "attn") opts.attention = parse_attn_mode(val, error);
    else if (key == "mode" && val == "auto") mode_opt = ModeOpt::Auto;
    else if (key == "mode" && val == "images") mode_opt = ModeOpt::Images;
    else if (key == "mode" && val == "exchange") mode_opt = ModeOpt::Exchange;
    else if (key == "mode" && val == "ghosts") mode_opt = ModeOpt::Ghosts;
    else if (key == "gpu_aware" && val == "auto") aware = Aware::Auto;
    else if (key == "gpu_aware" && val == "yes") aware = Aware::Yes;
    else if (key == "gpu_aware" && val == "no") aware = Aware::No;
    else error->all(FLERR, "Illegal pair_style {} keyword: {} {}", force->pair_style, key, val);
    k += 2;
  }

  ensure_kokkos();

  // Compute how many node-local ranks share the same physical GPU.
  int node_ranks = 1;
  char mine[64] = {0};
  std::strncpy(mine, mlip::device_identity().c_str(), sizeof(mine) - 1);
  std::vector<char> ids(64 * std::size_t(node_ranks));
#ifdef MPI_STUBS
  std::memcpy(ids.data(), mine, 64);
#else
  MPI_Comm node;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_size(node, &node_ranks);
  ids.resize(64 * std::size_t(node_ranks));
  MPI_Allgather(mine, 64, MPI_CHAR, ids.data(), 64, MPI_CHAR, node);
  MPI_Comm_free(&node);
#endif
  opts.device_share = 0;
  for (int r = 0; r < node_ranks; ++r) opts.device_share += std::strncmp(&ids[64 * std::size_t(r)], mine, 64) == 0;
  if (!mine[0]) opts.device_share = node_ranks;

  const bool will_be_images =
      (mode_opt == ModeOpt::Images) || (mode_opt == ModeOpt::Auto && comm->nprocs == 1);
  opts.md_fixed_shapes = will_be_images && atom->natoms <= 2000;

  if (!d3_functional.empty()) {
    mlip::D3Options d3;
    d3.functional = d3_functional;
    d3.damping = d3_damping;
    d3.atm = d3_atm;
    d3.tail = d3_tail;
    if (d3_cut > 0) d3.pair_cutoff = d3_cut;
    if (d3_cn > 0) d3.cn_cutoff = d3_cn;
    if (d3_atm_cut > 0) d3.atm_cutoff = d3_atm_cut;
    if (d3_taper >= 0) d3.taper = d3_taper;
    d3.precision = d3_precision;
    opts.d3 = d3;
  }

  try {
    calc = std::make_unique<mlip::Calculator>(arg[0], opts);
  } catch (std::exception &e) {
    error->all(FLERR, "pair_style {}: {}", force->pair_style, e.what());
  }

  // Resolve and validate domain-decomposition mode for this architecture.
  if (mode_opt == ModeOpt::Auto) {
    if (comm->nprocs == 1) mode = Mode::Images;
    else if (calc->supports_exchange()) mode = Mode::Exchange;
    else if (calc->supports_ghosts()) mode = Mode::Ghosts;
    else
      error->all(FLERR, "pair_style {}: {} models require 1 MPI rank (mode images)",
                 force->pair_style, mlip::architecture_name(calc->architecture()));
  } else if (mode_opt == ModeOpt::Images) {
    mode = Mode::Images;
  } else if (mode_opt == ModeOpt::Exchange) {
    mode = Mode::Exchange;
  } else {
    mode = Mode::Ghosts;
  }

  if (mode == Mode::Images && comm->nprocs > 1)
    error->all(FLERR, "pair_style {} mode images needs one MPI rank: other ranks' atoms are not images",
               force->pair_style);
  if (mode == Mode::Exchange && !calc->supports_exchange())
    error->all(FLERR, "pair_style {} mode exchange is only supported for PET models; use mode ghosts for multi-rank MACE",
               force->pair_style);
  if (mode == Mode::Ghosts && !calc->supports_ghosts())
    error->all(FLERR, "pair_style {} mode ghosts is not supported for {} models; use mode images on 1 MPI rank",
               force->pair_style, mlip::architecture_name(calc->architecture()));

  ghostneigh = mode == Mode::Ghosts;
  comm_forward = comm_reverse =
      (mode == Mode::Exchange) ? std::max(1, calc->max_node_comm_width()) : 1;
  no_virial_fdotr_compute = 1;
  cutoff = calc->cutoff();

  if (comm->me == 0) {
    const char *mname = mode == Mode::Images ? "images" : (mode == Mode::Exchange ? "exchange" : "ghosts");
    utils::logmesg(lmp, "pair_style {}: loaded {} ({}), mode {}, cutoff {:.4g} A{}\n",
                   force->pair_style, arg[0], mlip::architecture_name(calc->architecture()),
                   mname, cutoff, calc->has_d3() ? " + D3" : "");
  }
}

void PairMLIP::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  const int n = atom->ntypes;
  if (narg != 2 + n)
    error->all(FLERR, "Incorrect args for pair coefficients: pair_coeff * * followed by {} elements", n);
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "Incorrect args for pair coefficients: pair_style {} takes pair_coeff * *", force->pair_style);
  type_z.assign(n + 1, 0);
  for (int t = 1; t <= n; ++t) {
    const int zt = mlip::element_number(arg[1 + t]);
    if (!calc->supports(zt))
      error->all(FLERR, "pair_style {}: the model does not support element {}", force->pair_style, arg[1 + t]);
    type_z[t] = zt;
  }
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 1;
}

bool PairMLIP::mpi_gpu_aware() const
{
  const char *cray = getenv("MPICH_GPU_SUPPORT_ENABLED");
  if (cray && atoi(cray) == 1) return true;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  if (MPIX_Query_cuda_support()) return true;
#endif
#if defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
  if (MPIX_Query_rocm_support()) return true;
#endif
  return false;
}

void PairMLIP::init_style()
{
  // Resolve md_fixed_shapes after atoms have been created (atom->natoms == 0 during settings()).
  calc->set_md_fixed_shapes(mode == Mode::Images && atom->natoms <= 2000);
  gpu_aware = aware == Aware::Yes || (aware == Aware::Auto && mpi_gpu_aware());
  if (mode == Mode::Exchange && comm->nprocs > 1 && comm->me == 0)
    utils::logmesg(lmp, "pair_style {}: {} halo crosses {}\n", force->pair_style,
                   calc->architecture() == mlip::Architecture::PET ? "edge" : "node-feature",
                   gpu_aware ? "from device memory (GPU-aware MPI)" : "through pinned host memory");
  if ((mode == Mode::Ghosts || mode == Mode::Exchange) &&
      calc->architecture() == mlip::Architecture::PolarMACE && comm->nprocs > 1) {
    if (periodic_axes() != 7)
      error->all(FLERR, "pair_style {}: multi-rank MACE-POLAR requires 3D periodic boundaries (boundary p p p)",
                 force->pair_style);
    if (comm->me == 0)
      utils::logmesg(lmp, "pair_style {}: distributed MACE-POLAR electrostatics via {}\n",
                     force->pair_style, gpu_aware ? "GPU-aware MPI" : "pinned host MPI");
  }
  if (strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "Pair style {} requires metal units", force->pair_style);
  if (force->newton_pair == 0 && !(mode == Mode::Images && full_list))
    error->all(FLERR, "Pair style {} requires newton pair on{}", force->pair_style,
               full_list ? " in mode ghosts/exchange" : "");

  listed = false;
  if (mode == Mode::Images) {
    if (full_list) neighbor->add_request(this, NeighConst::REQ_FULL);
    else neighbor->add_request(this);
    return;
  }
  if (mode == Mode::Exchange) {
    neighbor->add_request(this, NeighConst::REQ_FULL);
    const double ghost = calc->exchange_ghost_cutoff() + neighbor->skin;
    if (calc->has_d3() && comm->cutghostuser < ghost) {
      comm->cutghostuser = ghost;
      if (comm->me == 0)
        utils::logmesg(lmp, "pair_style {}: ghost cutoff raised to {:.4g} A for D3\n", force->pair_style, ghost);
    }
    return;
  }
  // Mode::Ghosts: neighbours of ghosts too, for multi-layer message passing (and D3 if enabled).
  neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_GHOST);
  const double ghost = calc->ghost_cutoff() + neighbor->skin;
  if (comm->cutghostuser < ghost) {
    comm->cutghostuser = ghost;
    if (comm->me == 0)
      utils::logmesg(lmp, "pair_style {}: ghost cutoff raised to {:.4g} A\n", force->pair_style, ghost);
  }
}

double PairMLIP::init_one(int i, int j)
{
  cutghost[i][j] = cutghost[j][i] = cutoff;
  return cutoff;
}
