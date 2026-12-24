/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mlip,PairMLIP);
PairStyle(pet,PairMLIP);
// clang-format on
#else

#ifndef LMP_PAIR_MLIP_H
#define LMP_PAIR_MLIP_H

#include "pair.h"

#include "mlip/exchange.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace mlip {
class Calculator;
}

namespace LAMMPS_NS {

// Unified machine-learning interatomic potentials (PET, MACE, and MACE-POLAR)
// through mlip-kk, driven directly by LAMMPS's own neighbour list:
//   - pair_style mlip / pet       (host interface, Kokkos device execution)
//   - pair_style mlip/kk / pet/kk (KOKKOS package, zero-copy device stepping)
//
// Three domain-decomposition modes (see pair_mlip.cpp):
//   images   : single-rank periodic images of owned atoms (PET, MACE, PolarMACE)
//   exchange : multi-rank 1-cutoff ghosts + edge/atom MPI exchange (PET)
//   ghosts   : multi-rank deep ghost shell, no edge exchange (PET, MACE, PolarMACE)
class PairMLIP : public Pair {
 public:
  PairMLIP(class LAMMPS *);
  ~PairMLIP() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

  // Mode exchange: mlip::Exchange's moves over LAMMPS's comm, and its hooks.
  virtual void atoms_forward(mlip::RView1D a);
  virtual void atoms_reverse(mlip::RView1D a);
  virtual void nodes_forward(mlip::View2D f);
  virtual void nodes_reverse(mlip::View2D f);
  void set_live(mlip::IView1D live);
  void edges(mlip::View2D out, mlip::View2D in);
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

 protected:
  enum class Mode { Images, Ghosts, Exchange };
  Mode mode = Mode::Images;
  std::unique_ptr<mlip::Calculator> calc;
  double cutoff = 0.0;                   // the model's short-range cutoff
  double total_charge = 0.0;             // global charge (PET / MACE-POLAR)
  double total_spin = 1.0;               // spin multiplicity 2S + 1 (PET / MACE-POLAR)
  std::array<double, 3> external_field{0.0, 0.0, 0.0};  // V/A (MACE-POLAR)
  std::vector<int> type_z;               // atomic number of each LAMMPS type
  std::vector<int> off, nbr, z, shift;   // host CSR list at the last rebuild
  bool listed = false;
  bool full_list = false;                // images mode on a full list (mlip/kk)
  int logged_tier = -1;
  void log_memory_plan();
  void mlip_error(const char *file, int line, const std::exception &e);

  enum class Aware { Auto, Yes, No } aware = Aware::Auto;
  bool gpu_aware = false;
  virtual bool mpi_gpu_aware() const;

  // A neighbour list view: centre ilist[ii] has numneigh[i] neighbours, neighbor(i, k).
  struct List {
    int n = 0;
    const int *ilist = nullptr, *numneigh = nullptr;
    std::function<int(int, int)> neighbor;
  };
  // Energy only, no forces: LAMMPS versions that pass ENERGY_ONLY set Pair::eflag_only.
  template <class T = Pair>
  auto energy_only(int) -> decltype(bool(static_cast<T *>(this)->eflag_only))
  {
    return static_cast<T *>(this)->eflag_only;
  }
  bool energy_only(long) { return false; }

  int periodic_axes() const;
  void set_images(const List &l, bool half);
  void set_ghosts(const List &l);
  void set_exchange(const List &l);
  void cell_rows(double cell[9]) const;

  // Mode exchange state (PET multi-rank 1-cutoff domain decomposition).
  int n_remote = 0;
  std::vector<int> send_order, recv_map;
  std::vector<int> send_counts, send_displs, recv_counts, recv_displs;
  mlip::IView1D d_send_order, d_recv_map;
  mlip::IView1D d_send_block, d_send_displs;
  mlip::IView1D d_recv_displs;
  std::vector<int> live_sc, live_sd, live_rc, live_rd;
  int n_live_send = 0, n_live_arrive = 0;
  mlip::IView1D d_row, d_live_at, d_live_counts;
  mlip::IView1D d_send_row, d_send_tag, d_recv_tag;
  mlip::IView1D d_arrive, d_arrive_row;
  mlip::View2D d_send, d_recv;
  Kokkos::View<char *, Kokkos::SharedHostPinnedSpace> h_send, h_recv;
  bool ex_timing = false;
  double ex_all = 0, ex_fence = 0, ex_mpi = 0, ex_bytes = 0;
  long ex_calls = 0;
  Kokkos::View<char *, mlip::MemSpace> d_mpi_send, d_mpi_recv;
  Kokkos::View<int *, Kokkos::SharedHostPinnedSpace> h_counts, h_arrive;
  std::vector<double> atom_buf;
  std::vector<double> node_buf;
  int node_comm_width = 0;
  struct Link : mlip::Exchange {
    PairMLIP *p;
    explicit Link(PairMLIP *pair) : p(pair) {}
    void atoms_forward(mlip::RView1D a) override { p->atoms_forward(a); }
    void atoms_reverse(mlip::RView1D a) override { p->atoms_reverse(a); }
    void set_live(mlip::IView1D live) override { p->set_live(live); }
    void edges(mlip::View2D out, mlip::View2D in) override { p->edges(out, in); }
    void nodes_forward(mlip::View2D f) override { p->nodes_forward(f); }
    void nodes_reverse(mlip::View2D f) override { p->nodes_reverse(f); }
  } link{this};

  // Mode ghosts collective bridge for distributed MACE-POLAR electrostatics / Fukui.
  Kokkos::View<double *, Kokkos::SharedHostPinnedSpace> h_polar_buf;
  void polar_allreduce_device(double *data, std::size_t count);
  void polar_allreduce_host(double *data, std::size_t count);
  int polar_num_ranks() const;
  int polar_rank() const;
  int polar_global_natoms() const;
  struct PolarLink : mlip::PolarComm {
    PairMLIP *p;
    explicit PolarLink(PairMLIP *pair) : p(pair) {}
    int num_ranks() const override { return p->polar_num_ranks(); }
    int rank() const override { return p->polar_rank(); }
    int global_n_atoms() const override { return p->polar_global_natoms(); }
    void allreduce_sum_host(double *data, std::size_t count) override {
      p->polar_allreduce_host(data, count);
    }
    void allreduce_sum_device(double *data, std::size_t count) override {
      p->polar_allreduce_device(data, count);
    }
  } polar_link{this};
  std::vector<int> peers;
  void set_peers();
  void exchange_rows(const void *out, void *in, int width, const std::vector<int> &sc,
                     const std::vector<int> &sd, const std::vector<int> &rc,
                     const std::vector<int> &rd, std::vector<int> *got = nullptr);
  mlip::IView1D d_recv_tag_all;
  void exchange_views();
  void alltoall_rows(const char *out, int width, char *in);
  void forward_atoms();

  void allocate();

 private:
  void set(int n, bool half);
};

}    // namespace LAMMPS_NS

#endif
#endif
