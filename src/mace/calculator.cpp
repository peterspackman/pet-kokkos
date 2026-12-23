#include "mace_polar/calculator.hpp"
#include "mace_polar/electrostatics.hpp"
#include "mace_polar/gemm.hpp"
#include "mace_polar/neighbors.hpp"
#include "mace_polar/ops.hpp"
#include "mace_polar/spherical_harmonics.hpp"
#include "mlip/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace mace_polar {

namespace {

// Zero-copy slice of the first n_sub nodes of an IrrepTensor.
IrrepTensor slice_nodes(const IrrepTensor& t, int n_sub) {
  if (n_sub == t.n_nodes) return t;
  IrrepTensor s;
  s.n_nodes = n_sub;
  s.spec = t.spec;
  s.groups.resize(t.groups.size());
  for (std::size_t i = 0; i < t.groups.size(); ++i) {
    const int dim = t.spec.groups[i].dim();
    s.groups[i] = Kokkos::subview(t.groups[i], Kokkos::make_pair(0, n_sub * dim), Kokkos::ALL);
  }
  return s;
}

int irrep_total_width(const IrrepsSpec& spec) {
  int d = 0;
  for (const auto& g : spec.groups) d += g.dim() * g.mul;
  return d;
}

// Forward halo exchange of an IrrepTensor [N]: owned [0, n_own) -> ghosts [n_own, N).
void irrep_nodes_forward(Workspace& ws, IrrepTensor& t, int n_own, mlip::Exchange* ex) {
  const int N = t.n_nodes;
  const int D = irrep_total_width(t.spec);
  View2D buf = ws.n2("mp:ex_nf", N, D);
  if (n_own > 0) {
    int col_off = 0;
    for (int grp = 0; grp < t.spec.num_groups(); ++grp) {
      auto src = t.groups[grp];
      const int dim = t.spec.groups[grp].dim();
      const int mul = t.spec.groups[grp].mul;
      const int dm = dim * mul;
      const int off = col_off;
      Kokkos::parallel_for(
          "mp::ex_pack_f", RangePolicy(0, n_own * dm), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / dm;
            const int rem = idx - n * dm;
            const int m = rem / mul;
            const int c = rem - m * mul;
            buf(n, off + rem) = src(n * dim + m, c);
          });
      col_off += dm;
    }
  }
  ex->nodes_forward(buf);
  const int n_gh = N - n_own;
  if (n_gh > 0) {
    int col_off = 0;
    for (int grp = 0; grp < t.spec.num_groups(); ++grp) {
      auto dst = t.groups[grp];
      const int dim = t.spec.groups[grp].dim();
      const int mul = t.spec.groups[grp].mul;
      const int dm = dim * mul;
      const int off = col_off;
      Kokkos::parallel_for(
          "mp::ex_unpack_f", RangePolicy(0, n_gh * dm), KOKKOS_LAMBDA(const int idx) {
            const int g = idx / dm;
            const int n = n_own + g;
            const int rem = idx - g * dm;
            const int m = rem / mul;
            const int c = rem - m * mul;
            dst(n * dim + m, c) = buf(n, off + rem);
          });
      col_off += dm;
    }
  }
}

// Reverse halo exchange of an IrrepTensor [N]: reverse-sum ghosts [n_own, N) -> owners [0, n_own).
void irrep_nodes_reverse(Workspace& ws, IrrepTensor& t, int n_own, mlip::Exchange* ex) {
  const int N = t.n_nodes;
  const int D = irrep_total_width(t.spec);
  View2D buf = ws.n2("mp:ex_nb", N, D);
  if (N > 0) {
    int col_off = 0;
    for (int grp = 0; grp < t.spec.num_groups(); ++grp) {
      auto src = t.groups[grp];
      const int dim = t.spec.groups[grp].dim();
      const int mul = t.spec.groups[grp].mul;
      const int dm = dim * mul;
      const int off = col_off;
      Kokkos::parallel_for(
          "mp::ex_pack_r", RangePolicy(0, N * dm), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / dm;
            const int rem = idx - n * dm;
            const int m = rem / mul;
            const int c = rem - m * mul;
            buf(n, off + rem) = src(n * dim + m, c);
          });
      col_off += dm;
    }
  }
  ex->nodes_reverse(buf);
  if (n_own > 0) {
    int col_off = 0;
    for (int grp = 0; grp < t.spec.num_groups(); ++grp) {
      auto dst = t.groups[grp];
      const int dim = t.spec.groups[grp].dim();
      const int mul = t.spec.groups[grp].mul;
      const int dm = dim * mul;
      const int off = col_off;
      Kokkos::parallel_for(
          "mp::ex_unpack_r", RangePolicy(0, n_own * dm), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / dm;
            const int rem = idx - n * dm;
            const int m = rem / mul;
            const int c = rem - m * mul;
            dst(n * dim + m, c) = buf(n, off + rem);
          });
      col_off += dm;
    }
  }
}

// Pack flat spin_charge_density [N, 2, 4] (Real) -> IrrepTensor (charges_irreps: 1x0e+1x1o+1x0e+1x1o)
void pack_charges_to_ir(IrrepTensor& ir, RView2D q_a, RView2D q_b) {
  const int N = ir.n_nodes;
  auto g0 = ir.groups[0];  // [N, 1]
  auto g1 = ir.groups[1];  // [3N, 1]
  auto g2 = ir.groups[2];  // [N, 1]
  auto g3 = ir.groups[3];  // [3N, 1]
  Kokkos::parallel_for(
      "mp::pack_q", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        g0(n, 0) = static_cast<Net>(q_a(n, 0));
        g1(n * 3 + 0, 0) = static_cast<Net>(q_a(n, 1));
        g1(n * 3 + 1, 0) = static_cast<Net>(q_a(n, 2));
        g1(n * 3 + 2, 0) = static_cast<Net>(q_a(n, 3));
        g2(n, 0) = static_cast<Net>(q_b(n, 0));
        g3(n * 3 + 0, 0) = static_cast<Net>(q_b(n, 1));
        g3(n * 3 + 1, 0) = static_cast<Net>(q_b(n, 2));
        g3(n * 3 + 2, 0) = static_cast<Net>(q_b(n, 3));
      });
}

// Accumulate gradient from IrrepTensor (charges_irreps) -> (d_qa, d_qb) [N, 4]
void unpack_charges_grad_acc(RView2D d_qa, RView2D d_qb, const IrrepTensor& d_ir) {
  const int N = d_ir.n_nodes;
  auto g0 = d_ir.groups[0];
  auto g1 = d_ir.groups[1];
  auto g2 = d_ir.groups[2];
  auto g3 = d_ir.groups[3];
  Kokkos::parallel_for(
      "mp::unpack_dq", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        d_qa(n, 0) += static_cast<Real>(g0(n, 0));
        d_qa(n, 1) += static_cast<Real>(g1(n * 3 + 0, 0));
        d_qa(n, 2) += static_cast<Real>(g1(n * 3 + 1, 0));
        d_qa(n, 3) += static_cast<Real>(g1(n * 3 + 2, 0));
        d_qb(n, 0) += static_cast<Real>(g2(n, 0));
        d_qb(n, 1) += static_cast<Real>(g3(n * 3 + 0, 0));
        d_qb(n, 2) += static_cast<Real>(g3(n * 3 + 1, 0));
        d_qb(n, 3) += static_cast<Real>(g3(n * 3 + 2, 0));
      });
}

// Pack field features [N, n_sig*4] (mul_ir: [l0(0..n_sig-1), l1(s*3+m)]) -> IrrepTensor (potential_irreps)
void pack_pot_to_ir(IrrepTensor& ir, RView2D fa, RView2D fb, int n_sig) {
  const int N = ir.n_nodes;
  auto g0 = ir.groups[0];  // [N, n_sig]
  auto g1 = ir.groups[1];  // [3N, n_sig]
  auto g2 = ir.groups[2];  // [N, n_sig]
  auto g3 = ir.groups[3];  // [3N, n_sig]
  Kokkos::parallel_for(
      "mp::pack_pot", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        for (int s = 0; s < n_sig; ++s) {
          g0(n, s) = static_cast<Net>(fa(n, s));
          g2(n, s) = static_cast<Net>(fb(n, s));
          for (int m = 0; m < 3; ++m) {
            g1(n * 3 + m, s) = static_cast<Net>(fa(n, n_sig + s * 3 + m));
            g3(n * 3 + m, s) = static_cast<Net>(fb(n, n_sig + s * 3 + m));
          }
        }
      });
}

void unpack_pot_grad(RView2D d_fa, RView2D d_fb, const IrrepTensor& d_ir, int n_sig,
                     bool accumulate) {
  const int N = d_ir.n_nodes;
  auto g0 = d_ir.groups[0];
  auto g1 = d_ir.groups[1];
  auto g2 = d_ir.groups[2];
  auto g3 = d_ir.groups[3];
  Kokkos::parallel_for(
      "mp::unpack_dpot", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        for (int s = 0; s < n_sig; ++s) {
          const Real a0 = static_cast<Real>(g0(n, s));
          const Real b0 = static_cast<Real>(g2(n, s));
          if (accumulate) {
            d_fa(n, s) += a0;
            d_fb(n, s) += b0;
          } else {
            d_fa(n, s) = a0;
            d_fb(n, s) = b0;
          }
          for (int m = 0; m < 3; ++m) {
            const Real a1 = static_cast<Real>(g1(n * 3 + m, s));
            const Real b1 = static_cast<Real>(g3(n * 3 + m, s));
            if (accumulate) {
              d_fa(n, n_sig + s * 3 + m) += a1;
              d_fb(n, n_sig + s * 3 + m) += b1;
            } else {
              d_fa(n, n_sig + s * 3 + m) = a1;
              d_fb(n, n_sig + s * 3 + m) = b1;
            }
          }
        }
      });
}

struct EquilCache {
  RView2D f_norm;      // [N, 2] normalized Fukui weights
  RView2D f_sum;       // [B, 2] raw Fukui sums
  RView2D delta_q;     // [B, 2] target - sum(q_in)
  double sf_host[2] = {0.0, 0.0};
  double dq_host[2] = {0.0, 0.0};
};

struct Sum4D {
  double v[4];
  KOKKOS_INLINE_FUNCTION Sum4D() { v[0] = v[1] = v[2] = v[3] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum4D& o) {
    v[0] += o.v[0]; v[1] += o.v[1]; v[2] += o.v[2]; v[3] += o.v[3];
  }
};

struct Sum3D {
  double v[3];
  KOKKOS_INLINE_FUNCTION Sum3D() { v[0] = v[1] = v[2] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum3D& o) {
    v[0] += o.v[0]; v[1] += o.v[1]; v[2] += o.v[2];
  }
};

struct Sum2D {
  double v[2];
  KOKKOS_INLINE_FUNCTION Sum2D() { v[0] = v[1] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum2D& o) {
    v[0] += o.v[0]; v[1] += o.v[1];
  }
};

struct Sum6D {
  double v[6];
  KOKKOS_INLINE_FUNCTION Sum6D() { for (int i = 0; i < 6; ++i) v[i] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum6D& o) {
    for (int i = 0; i < 6; ++i) v[i] += o.v[i];
  }
};

// Team size for per-graph reductions: 256 on GPU; on CPU clamp to Kokkos's 64-thread host team limit
// and split concurrency across B graphs to avoid starving cores on small batches.
inline int graph_team_size(int B) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  (void)B;
  return 256;
#else
  const int conc = std::max(1, ExecSpace().concurrency());
  const int per_graph = std::max(1, conc / std::max(1, B));
  return std::min(64, per_graph);
#endif
}

// Fukui charge & spin equilibration (forward, team-parallel over atoms in each graph):
void fukui_equilibrate_fwd(Workspace& ws, const std::string& pfx,
                           RView2D q_a_out, RView2D q_b_out,
                           RView2D q_a_in, RView2D q_b_in,
                           View2D fukui_raw,
                           const BatchedGraph& g, IView1D aoff,
                           RView1D target_a, RView1D target_b,
                           EquilCache& cache) {
  const int B = g.n_graphs;
  const int NP = static_cast<int>(q_a_in.extent(0));
  cache.f_norm = ws.r2(pfx + ".fn", NP, 2);
  cache.f_sum = ws.r2(pfx + ".fs", B, 2);
  cache.delta_q = ws.r2(pfx + ".dq", B, 2);

  auto fn = cache.f_norm;
  auto fs = cache.f_sum;
  auto dq = cache.delta_q;

  const bool dist = (g.polar_comm != nullptr && g.polar_comm->num_ranks() > 1);
  const int n_own = (B == 1 && g.n_local >= 0 && g.n_local < NP) ? g.n_local : NP;

  if (dist) {
    RView1D d_red = ws.r1("mp:fk_red", 6);
    const int tsz = graph_team_size(1);
    Kokkos::parallel_for(
        "mp::fukui_fwd_red", TeamPolicy(1, tsz),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          Sum4D s;
          if (n_own > 0) {
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, 0, n_own),
                [&](const int i, Sum4D& loc) {
                  loc.v[0] += static_cast<double>(fukui_raw(i, 0));
                  loc.v[1] += static_cast<double>(fukui_raw(i, 1));
                  loc.v[2] += q_a_in(i, 0);
                  loc.v[3] += q_b_in(i, 0);
                },
                s);
          }
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            d_red(0) = s.v[0];
            d_red(1) = s.v[1];
            d_red(2) = s.v[2];
            d_red(3) = s.v[3];
            d_red(4) = target_a(0);
            d_red(5) = target_b(0);
          });
        });
    double h[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    Kokkos::deep_copy(Kokkos::View<double*, HostSpace, Kokkos::MemoryUnmanaged>(h, 6), d_red);
    g.polar_comm->allreduce_sum_host(h, 4);

    const double sf0 = h[0], sf1 = h[1];
    const double d0 = (sf0 == 0.0) ? 1.0 : sf0;
    const double d1 = (sf1 == 0.0) ? 1.0 : sf1;
    const double del0 = h[4] - h[2];
    const double del1 = h[5] - h[3];
    cache.sf_host[0] = sf0;
    cache.sf_host[1] = sf1;
    cache.dq_host[0] = del0;
    cache.dq_host[1] = del1;

    if (NP > 0) {
      Kokkos::parallel_for(
          "mp::fukui_fwd_dist", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
            if (i < n_own) {
              const double w0 = static_cast<double>(fukui_raw(i, 0)) / d0;
              const double w1 = static_cast<double>(fukui_raw(i, 1)) / d1;
              fn(i, 0) = w0;
              fn(i, 1) = w1;
              q_a_out(i, 0) = q_a_in(i, 0) + w0 * del0;
              q_b_out(i, 0) = q_b_in(i, 0) + w1 * del1;
              for (int m = 1; m < 4; ++m) {
                q_a_out(i, m) = q_a_in(i, m);
                q_b_out(i, m) = q_b_in(i, m);
              }
            } else {
              fn(i, 0) = Real(0);
              fn(i, 1) = Real(0);
              for (int m = 0; m < 4; ++m) {
                q_a_out(i, m) = Real(0);
                q_b_out(i, m) = Real(0);
              }
            }
          });
    }
    return;
  }

  const int tsz = graph_team_size(B);
  Kokkos::parallel_for(
      "mp::fukui_fwd", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int b = team.league_rank();
        const int a0 = aoff(b), a1 = aoff(b + 1);
        Sum4D s;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, a0, a1),
            [&](const int i, Sum4D& loc) {
              loc.v[0] += static_cast<double>(fukui_raw(i, 0));
              loc.v[1] += static_cast<double>(fukui_raw(i, 1));
              loc.v[2] += q_a_in(i, 0);
              loc.v[3] += q_b_in(i, 0);
            },
            s);
        const double sf0 = s.v[0], sf1 = s.v[1];
        const double d0 = (sf0 == 0.0) ? 1.0 : sf0;
        const double d1 = (sf1 == 0.0) ? 1.0 : sf1;
        const double del0 = target_a(b) - s.v[2];
        const double del1 = target_b(b) - s.v[3];
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
          fs(b, 0) = sf0; fs(b, 1) = sf1;
          dq(b, 0) = del0; dq(b, 1) = del1;
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, a0, a1), [&](const int i) {
          const double w0 = static_cast<double>(fukui_raw(i, 0)) / d0;
          const double w1 = static_cast<double>(fukui_raw(i, 1)) / d1;
          fn(i, 0) = w0;
          fn(i, 1) = w1;
          q_a_out(i, 0) = q_a_in(i, 0) + w0 * del0;
          q_b_out(i, 0) = q_b_in(i, 0) + w1 * del1;
          for (int m = 1; m < 4; ++m) {
            q_a_out(i, m) = q_a_in(i, m);
            q_b_out(i, m) = q_b_in(i, m);
          }
        });
      });
  if (n_own < NP) {
    Kokkos::parallel_for(
        "mp::fukui_fwd_zgh", RangePolicy(n_own, NP), KOKKOS_LAMBDA(const int i) {
          fn(i, 0) = Real(0);
          fn(i, 1) = Real(0);
          for (int m = 0; m < 4; ++m) {
            q_a_out(i, m) = Real(0);
            q_b_out(i, m) = Real(0);
          }
        });
  }
}

// Exact VJP of fukui_equilibrate_fwd (team-parallel over atoms in each graph):
void fukui_equilibrate_bwd(Workspace& ws, RView2D d_qa_in, RView2D d_qb_in, View2D d_fukui_raw,
                           RView2D d_qa_out, RView2D d_qb_out,
                           const BatchedGraph& g, IView1D aoff, const EquilCache& cache) {
  const int B = g.n_graphs;
  const int NP = static_cast<int>(d_qa_in.extent(0));
  auto fn = cache.f_norm;
  auto fs = cache.f_sum;
  auto dq = cache.delta_q;

  const bool dist = (g.polar_comm != nullptr && g.polar_comm->num_ranks() > 1);
  const int n_own = (B == 1 && g.n_local >= 0 && g.n_local < NP) ? g.n_local : NP;

  if (dist) {
    double gf_h[2] = {0.0, 0.0};
    if (n_own > 0) {
      RView1D d_red = ws.r1("mp:fkb_red", 2);
      const int tsz = graph_team_size(1);
      Kokkos::parallel_for(
          "mp::fukui_bwd_red", TeamPolicy(1, tsz),
          KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            Sum2D gf;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, 0, n_own),
                [&](const int i, Sum2D& loc) {
                  loc.v[0] += d_qa_out(i, 0) * fn(i, 0);
                  loc.v[1] += d_qb_out(i, 0) * fn(i, 1);
                },
                gf);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
              d_red(0) = gf.v[0];
              d_red(1) = gf.v[1];
            });
          });
      Kokkos::deep_copy(Kokkos::View<double*, HostSpace, Kokkos::MemoryUnmanaged>(gf_h, 2), d_red);
    }
    g.polar_comm->allreduce_sum_host(gf_h, 2);

    const double gf0 = gf_h[0], gf1 = gf_h[1];
    const double sf0 = cache.sf_host[0], sf1 = cache.sf_host[1];
    const double del0 = cache.dq_host[0], del1 = cache.dq_host[1];
    if (NP > 0) {
      Kokkos::parallel_for(
          "mp::fukui_bwd_dist", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
            if (i < n_own) {
              const double g0 = d_qa_out(i, 0) - gf0;
              const double g1 = d_qb_out(i, 0) - gf1;
              d_qa_in(i, 0) = g0;
              d_qb_in(i, 0) = g1;
              for (int m = 1; m < 4; ++m) {
                d_qa_in(i, m) = d_qa_out(i, m);
                d_qb_in(i, m) = d_qb_out(i, m);
              }
              d_fukui_raw(i, 0) = static_cast<Net>((sf0 == 0.0) ? (d_qa_out(i, 0) * del0) : (g0 * del0 / sf0));
              d_fukui_raw(i, 1) = static_cast<Net>((sf1 == 0.0) ? (d_qb_out(i, 0) * del1) : (g1 * del1 / sf1));
            } else {
              for (int m = 0; m < 4; ++m) {
                d_qa_in(i, m) = Real(0);
                d_qb_in(i, m) = Real(0);
              }
              d_fukui_raw(i, 0) = Net(0);
              d_fukui_raw(i, 1) = Net(0);
            }
          });
    }
    return;
  }

  const int tsz = graph_team_size(B);
  Kokkos::parallel_for(
      "mp::fukui_bwd", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int b = team.league_rank();
        const int a0 = aoff(b), a1 = aoff(b + 1);
        Sum2D gf;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, a0, a1),
            [&](const int i, Sum2D& loc) {
              loc.v[0] += d_qa_out(i, 0) * fn(i, 0);
              loc.v[1] += d_qb_out(i, 0) * fn(i, 1);
            },
            gf);
        const double sf0 = fs(b, 0), sf1 = fs(b, 1);
        const double del0 = dq(b, 0), del1 = dq(b, 1);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, a0, a1), [&](const int i) {
          const double g0 = d_qa_out(i, 0) - gf.v[0];
          const double g1 = d_qb_out(i, 0) - gf.v[1];
          d_qa_in(i, 0) = g0;
          d_qb_in(i, 0) = g1;
          for (int m = 1; m < 4; ++m) {
            d_qa_in(i, m) = d_qa_out(i, m);
            d_qb_in(i, m) = d_qb_out(i, m);
          }
          d_fukui_raw(i, 0) = static_cast<Net>((sf0 == 0.0) ? (d_qa_out(i, 0) * del0) : (g0 * del0 / sf0));
          d_fukui_raw(i, 1) = static_cast<Net>((sf1 == 0.0) ? (d_qb_out(i, 0) * del1) : (g1 * del1 / sf1));
        });
      });
  if (n_own < NP) {
    Kokkos::parallel_for(
        "mp::fukui_bwd_zgh", RangePolicy(n_own, NP), KOKKOS_LAMBDA(const int i) {
          for (int m = 0; m < 4; ++m) {
            d_qa_in(i, m) = Real(0);
            d_qb_in(i, m) = Real(0);
          }
          d_fukui_raw(i, 0) = Net(0);
          d_fukui_raw(i, 1) = Net(0);
        });
  }
}

// Helper: polynomial cutoff envelope and derivative on distance r with cutoff r_max and order p.
KOKKOS_INLINE_FUNCTION double poly_cutoff_val(double r, double r_max, int p) {
  if (r >= r_max) return 0.0;
  const double u = r / r_max;
  const double up = Kokkos::pow(u, p);
  const double p1 = static_cast<double>(p);
  return 1.0 - 0.5 * (p1 + 1.0) * (p1 + 2.0) * up +
         p1 * (p1 + 2.0) * up * u -
         0.5 * p1 * (p1 + 1.0) * up * u * u;
}

[[maybe_unused]] KOKKOS_INLINE_FUNCTION double poly_cutoff_deriv(double r, double r_max, int p) {
  if (r >= r_max) return 0.0;
  const double u = r / r_max;
  const double p1 = static_cast<double>(p);
  const double upm1 = Kokkos::pow(u, p - 1);
  const double omu = 1.0 - u;
  return -0.5 * p1 * (p1 + 1.0) * (p1 + 2.0) * upm1 * omu * omu / r_max;
}

// Compute radial basis, polynomial cutoff, spherical harmonics, optional edge_pair, and optional ZBL node energy on edges.
void eval_edge_geometry(View2D bessel, View1D cutoff, View2D sh, RView1D node_es_acc,
                        IView1D edge_pair, IView2D pair_lut,
                        const BatchedGraph& g, const Model& m, bool need_bessel,
                        bool need_pair_idx) {
  const int E = g.n_edges;
  if (E == 0) return;
  const int n_local = g.n_local;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double pref = m.bessel_prefactor;
  const double g_coeff = m.gaussian_coeff;
  const int p = m.cutoff_p;
  const bool apply_cut = m.apply_cutoff;
  const auto rtype = m.radial_type;
  const auto dt = m.distance_transform;
  const double dt_a = m.dt_a, dt_q = m.dt_q, dt_p = m.dt_p, dt_alpha = m.dt_alpha;
  auto dt_cov = m.dt_covalent_radii;
  auto z_dev = m.atomic_numbers_dev;
  auto spec = g.species;
  auto esrc = g.edge_src;
  auto edst = g.edge_dst;
  auto bw = m.bessel_weights;
  auto vec = g.edge_vec;
  auto dist = g.edge_dist;

  const bool do_zbl = m.zbl.enabled;
  const int zbl_p = m.zbl.p;
  const double zbl_c0 = m.zbl.c[0], zbl_c1 = m.zbl.c[1], zbl_c2 = m.zbl.c[2], zbl_c3 = m.zbl.c[3];
  const double zbl_aexp = m.zbl.a_exp, zbl_apref = m.zbl.a_prefactor;
  auto zbl_cov = m.zbl.covalent_radii;

  Kokkos::parallel_for(
      "mp::edge_geom", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
        const double r = dist(e);
        const double inv_r = 1.0 / r;
        if (need_pair_idx) {
          edge_pair(e) = pair_lut(spec(esrc(e)), spec(edst(e)));
        }
        if (need_bessel) {
          const double env = poly_cutoff_val(r, r_max, p);
          cutoff(e) = static_cast<Net>(env);

          double x = r;
          if (dt == Model::DistanceTransform::Agnesi) {
            const int Zu = z_dev(spec(esrc(e)));
            const int Zv = z_dev(spec(edst(e)));
            const double r0 = 0.5 * (dt_cov(Zu) + dt_cov(Zv));
            const double t = Kokkos::fmax(r / r0, 1e-6);
            const double f = dt_a * Kokkos::pow(t, dt_q) / (1.0 + Kokkos::pow(t, dt_q - dt_p));
            x = 1.0 / (1.0 + f);
          } else if (dt == Model::DistanceTransform::Soft) {
            const int Zu = z_dev(spec(esrc(e)));
            const int Zv = z_dev(spec(edst(e)));
            const double r0 = dt_cov(Zu) + dt_cov(Zv);
            const double p0 = 0.75 * r0;
            const double p1 = (4.0 / 3.0) * r0;
            const double mid = 0.5 * (p0 + p1);
            const double al = dt_alpha / (p1 - p0);
            const double s = 0.5 * (1.0 + Kokkos::tanh(al * (r - mid)));
            x = p0 + (r - p0) * s;
          }

          const double cut_mul = apply_cut ? env : 1.0;
          if (rtype == Model::RadialType::Bessel) {
            const double p_cut = pref * cut_mul;
            if (x > 1e-8) {
              const double mul = p_cut / x;
              for (int k = 0; k < nb; ++k) {
                bessel(e, k) = static_cast<Net>(mul * Kokkos::sin(bw(k) * x));
              }
            } else {
              for (int k = 0; k < nb; ++k) {
                const double w = bw(k);
                const double wx = w * x;
                bessel(e, k) = static_cast<Net>(p_cut * w * (1.0 - wx * wx / 6.0));
              }
            }
          } else if (rtype == Model::RadialType::Gaussian) {
            for (int k = 0; k < nb; ++k) {
              const double d = x - bw(k);
              bessel(e, k) = static_cast<Net>(cut_mul * Kokkos::exp(g_coeff * d * d));
            }
          } else {
            double t_prev2 = 1.0;
            double t_prev1 = x;
            if (nb >= 1) bessel(e, 0) = static_cast<Net>(cut_mul * t_prev1);
            for (int k = 1; k < nb; ++k) {
              const double t_cur = 2.0 * x * t_prev1 - t_prev2;
              bessel(e, k) = static_cast<Net>(cut_mul * t_cur);
              t_prev2 = t_prev1;
              t_prev1 = t_cur;
            }
          }
        }

        if (do_zbl && (n_local < 0 || edst(e) < n_local)) {
          const int Zu = z_dev(spec(esrc(e)));
          const int Zv = z_dev(spec(edst(e)));
          const double r_max_z = zbl_cov(Zu) + zbl_cov(Zv);
          if (r < r_max_z) {
            const double a = zbl_apref * 0.529 /
                             (Kokkos::pow(static_cast<double>(Zu), zbl_aexp) +
                              Kokkos::pow(static_cast<double>(Zv), zbl_aexp));
            const double u = r / a;
            const double phi = zbl_c0 * Kokkos::exp(-3.2 * u) +
                               zbl_c1 * Kokkos::exp(-0.9423 * u) +
                               zbl_c2 * Kokkos::exp(-0.4028 * u) +
                               zbl_c3 * Kokkos::exp(-0.2016 * u);
            const double v_edge = (14.3996 * static_cast<double>(Zu * Zv)) * (phi * inv_r);
            const double e_zbl = 0.5 * v_edge * poly_cutoff_val(r, r_max_z, zbl_p);
            Kokkos::atomic_add(&node_es_acc(edst(e)), static_cast<Real>(e_zbl));
          }
        }

        Net Y[16];
        eval_sh_l3(static_cast<Net>(vec(e, 0)), static_cast<Net>(vec(e, 1)),
                   static_cast<Net>(vec(e, 2)), static_cast<Net>(inv_r), Y);
        for (int j = 0; j < 16; ++j) sh(e, j) = Y[j];
      });
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
[[maybe_unused]] KOKKOS_INLINE_FUNCTION double warp_reduce_sum_d(double v) {
#if defined(__CUDA_ARCH__)
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
#elif defined(__HIP_DEVICE_COMPILE__)
  for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
#endif
  return v;
}

using EdgeBwdTeam128 =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<128, 4>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

template <bool NeedBessel, bool DoZBL>
struct EdgeGeomBwdGpuFunctor {
  static constexpr int kBlk = 128;
  int E, B, nb, p, zbl_p, n_local;
  bool apply_cut, force_virial;
  Model::RadialType rtype;
  Model::DistanceTransform dt;
  double r_max, pref, g_coeff, dt_a, dt_q, dt_p, dt_alpha;
  double zbl_c0, zbl_c1, zbl_c2, zbl_c3, zbl_aexp, zbl_apref;
  RView1D dt_cov, zbl_cov, scale_sp, bw, dist, d_edge_dr;
  IView1D z_dev, spec, esrc, edst, batch, is_pbc;
  View2D d_bessel, d_sh;
  View1D d_cutoff;
  RView2D vec, edge_grad, d_strain;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int tid = team.team_rank();
    const int e = team.league_rank() * kBlk + tid;
    double st0 = 0.0, st1 = 0.0, st2 = 0.0, st3 = 0.0, st4 = 0.0, st5 = 0.0;

    if (e < E) {
      const double r = dist(e);
      const double inv_r = 1.0 / r;
      const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
      double dE_dr = d_edge_dr(e);

      if constexpr (NeedBessel) {
        const double env = poly_cutoff_val(r, r_max, p);
        const double d_env_dr = poly_cutoff_deriv(r, r_max, p);
        dE_dr += static_cast<double>(d_cutoff(e)) * d_env_dr;

        double x = r;
        double dx_dr = 1.0;
        if (dt == Model::DistanceTransform::Agnesi) {
          const int Zu = z_dev(spec(esrc(e)));
          const int Zv = z_dev(spec(edst(e)));
          const double r0 = 0.5 * (dt_cov(Zu) + dt_cov(Zv));
          const double t = Kokkos::fmax(r / r0, 1e-6);
          const double tq = Kokkos::pow(t, dt_q);
          const double tqp = Kokkos::pow(t, dt_q - dt_p);
          const double denom = 1.0 + tqp;
          const double f = dt_a * tq / denom;
          x = 1.0 / (1.0 + f);
          const double df_dt = dt_a * (tq / t) * (dt_q + dt_p * tqp) / (denom * denom);
          dx_dr = -(x * x) * df_dt / r0;
        } else if (dt == Model::DistanceTransform::Soft) {
          const int Zu = z_dev(spec(esrc(e)));
          const int Zv = z_dev(spec(edst(e)));
          const double r0 = dt_cov(Zu) + dt_cov(Zv);
          const double p0 = 0.75 * r0;
          const double p1 = (4.0 / 3.0) * r0;
          const double mid = 0.5 * (p0 + p1);
          const double al = dt_alpha / (p1 - p0);
          const double th = Kokkos::tanh(al * (r - mid));
          const double s = 0.5 * (1.0 + th);
          const double ds_dr = 0.5 * al * (1.0 - th * th);
          x = p0 + (r - p0) * s;
          dx_dr = s + (r - p0) * ds_dr;
        }

        if (rtype == Model::RadialType::Bessel) {
          if (x > 1e-8) {
            const double inv_x = 1.0 / x;
            const double inv_x2 = inv_x * inv_x;
            for (int k = 0; k < nb; ++k) {
              const double w = bw(k);
              const double s = Kokkos::sin(w * x);
              const double c = Kokkos::cos(w * x);
              const double b_val = pref * s * inv_x;
              const double db_dr = pref * (w * c * x - s) * inv_x2 * dx_dr;
              const double g_b = static_cast<double>(d_bessel(e, k));
              dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
            }
          } else {
            for (int k = 0; k < nb; ++k) {
              const double w = bw(k);
              const double wx = w * x;
              const double b_val = pref * w * (1.0 - wx * wx / 6.0);
              const double db_dr = pref * (-w * w * w * x / 3.0) * dx_dr;
              const double g_b = static_cast<double>(d_bessel(e, k));
              dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
            }
          }
        } else if (rtype == Model::RadialType::Gaussian) {
          for (int k = 0; k < nb; ++k) {
            const double d = x - bw(k);
            const double b_val = Kokkos::exp(g_coeff * d * d);
            const double db_dr = b_val * (2.0 * g_coeff * d) * dx_dr;
            const double g_b = static_cast<double>(d_bessel(e, k));
            dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
          }
        } else {
          double t_prev2 = 1.0, dt_prev2 = 0.0;
          double t_prev1 = x, dt_prev1 = 1.0;
          for (int k = 0; k < nb; ++k) {
            double b_val, db_dx;
            if (k == 0) {
              b_val = t_prev1; db_dx = dt_prev1;
            } else {
              b_val = 2.0 * x * t_prev1 - t_prev2;
              db_dx = 2.0 * t_prev1 + 2.0 * x * dt_prev1 - dt_prev2;
              t_prev2 = t_prev1; dt_prev2 = dt_prev1;
              t_prev1 = b_val; dt_prev1 = db_dx;
            }
            const double db_dr = db_dx * dx_dr;
            const double g_b = static_cast<double>(d_bessel(e, k));
            dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
          }
        }
      }

      if constexpr (DoZBL) {
        if (n_local < 0 || edst(e) < n_local) {
          const int Zu = z_dev(spec(esrc(e)));
          const int Zv = z_dev(spec(edst(e)));
          const double r_max_z = zbl_cov(Zu) + zbl_cov(Zv);
          if (r < r_max_z) {
            const double a = zbl_apref * 0.529 /
                             (Kokkos::pow(static_cast<double>(Zu), zbl_aexp) +
                              Kokkos::pow(static_cast<double>(Zv), zbl_aexp));
            const double inv_a = 1.0 / a;
            const double u = r * inv_a;
            const double e0 = zbl_c0 * Kokkos::exp(-3.2 * u);
            const double e1 = zbl_c1 * Kokkos::exp(-0.9423 * u);
            const double e2 = zbl_c2 * Kokkos::exp(-0.4028 * u);
            const double e3 = zbl_c3 * Kokkos::exp(-0.2016 * u);
            const double phi = e0 + e1 + e2 + e3;
            const double dphi_dr = -(3.2 * e0 + 0.9423 * e1 + 0.4028 * e2 + 0.2016 * e3) * inv_a;
            const double zfac = 14.3996 * static_cast<double>(Zu * Zv);
            const double v = zfac * phi * inv_r;
            const double dv_dr = zfac * (dphi_dr * r - phi) * inv_r * inv_r;
            const double env_z = poly_cutoff_val(r, r_max_z, zbl_p);
            const double denv_z = poly_cutoff_deriv(r, r_max_z, zbl_p);
            const double de_zbl_dr = 0.5 * (dv_dr * env_z + v * denv_z);
            dE_dr += scale_sp(spec(edst(e))) * de_zbl_dr;
          }
        }
      }

      Net gY[16];
      for (int j = 0; j < 16; ++j) gY[j] = d_sh(e, j);
      Net dv[3];
      vjp_sh_l3(static_cast<Net>(vx), static_cast<Net>(vy), static_cast<Net>(vz),
                static_cast<Net>(inv_r), gY, dv);

      const double rad_fac = dE_dr * inv_r;
      const double gx = static_cast<double>(dv[0]) + rad_fac * vx;
      const double gy = static_cast<double>(dv[1]) + rad_fac * vy;
      const double gz = static_cast<double>(dv[2]) + rad_fac * vz;
      edge_grad(e, 0) = gx;
      edge_grad(e, 1) = gy;
      edge_grad(e, 2) = gz;

      const int b = (B == 1) ? 0 : batch(esrc(e));
      if (force_virial || is_pbc(b)) {
        st0 = gx * vx;
        st1 = gy * vy;
        st2 = gz * vz;
        st3 = 0.5 * (gx * vy + gy * vx);
        st4 = 0.5 * (gx * vz + gz * vx);
        st5 = 0.5 * (gy * vz + gz * vy);
        if (B > 1) {
          Kokkos::atomic_add(&d_strain(b, 0), static_cast<Real>(st0));
          Kokkos::atomic_add(&d_strain(b, 1), static_cast<Real>(st1));
          Kokkos::atomic_add(&d_strain(b, 2), static_cast<Real>(st2));
          Kokkos::atomic_add(&d_strain(b, 3), static_cast<Real>(st3));
          Kokkos::atomic_add(&d_strain(b, 4), static_cast<Real>(st4));
          Kokkos::atomic_add(&d_strain(b, 5), static_cast<Real>(st5));
        }
      }
    }

    if (B == 1 && (force_virial || is_pbc(0))) {
      st0 = warp_reduce_sum_d(st0); st1 = warp_reduce_sum_d(st1); st2 = warp_reduce_sum_d(st2);
      st3 = warp_reduce_sum_d(st3); st4 = warp_reduce_sum_d(st4); st5 = warp_reduce_sum_d(st5);
      constexpr int n_warps = kBlk / kWarpSize;
      const int warp = tid / kWarpSize;
      const int lane = tid % kWarpSize;
      __shared__ double sw[6][n_warps];
      if (lane == 0) {
        sw[0][warp] = st0; sw[1][warp] = st1; sw[2][warp] = st2;
        sw[3][warp] = st3; sw[4][warp] = st4; sw[5][warp] = st5;
      }
      team.team_barrier();
      if (tid < 6) {
        double sum = 0.0;
        for (int w = 0; w < n_warps; ++w) sum += sw[tid][w];
        Kokkos::atomic_add(&d_strain(0, tid), static_cast<Real>(sum));
      }
    }
#else
    (void)team;
#endif
  }
};

template <bool DoAtomVirial>
struct EdgePosFoldWarpFunctor {
  IView1D dst_off, dst_edges, src_off;
  RView2D vec, edge_grad, d_pos, atom_virial;
  KOKKOS_INLINE_FUNCTION void operator()(const int gtid) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int n = gtid / kWarpSize;
    const int lane = gtid % kWarpSize;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
    const int d0 = dst_off(n), d1 = dst_off(n + 1);
    for (int k = d0 + lane; k < d1; k += kWarpSize) {
      const int e = dst_edges(k);
      const double egx = edge_grad(e, 0), egy = edge_grad(e, 1), egz = edge_grad(e, 2);
      gx += egx;
      gy += egy;
      gz += egz;
      if constexpr (DoAtomVirial) {
        const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
        v0 += egx * vx;
        v1 += egy * vy;
        v2 += egz * vz;
        v3 += 0.5 * (egx * vy + egy * vx);
        v4 += 0.5 * (egx * vz + egz * vx);
        v5 += 0.5 * (egy * vz + egz * vy);
      }
    }
    const int s0 = src_off(n), s1 = src_off(n + 1);
    for (int e = s0 + lane; e < s1; e += kWarpSize) {
      const double egx = edge_grad(e, 0), egy = edge_grad(e, 1), egz = edge_grad(e, 2);
      gx -= egx;
      gy -= egy;
      gz -= egz;
      if constexpr (DoAtomVirial) {
        const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
        v0 += egx * vx;
        v1 += egy * vy;
        v2 += egz * vz;
        v3 += 0.5 * (egx * vy + egy * vx);
        v4 += 0.5 * (egx * vz + egz * vx);
        v5 += 0.5 * (egy * vz + egz * vy);
      }
    }
    gx = warp_reduce_sum_d(gx);
    gy = warp_reduce_sum_d(gy);
    gz = warp_reduce_sum_d(gz);
    if constexpr (DoAtomVirial) {
      v0 = warp_reduce_sum_d(v0);
      v1 = warp_reduce_sum_d(v1);
      v2 = warp_reduce_sum_d(v2);
      v3 = warp_reduce_sum_d(v3);
      v4 = warp_reduce_sum_d(v4);
      v5 = warp_reduce_sum_d(v5);
    }
    if (lane == 0) {
      d_pos(n, 0) += gx;
      d_pos(n, 1) += gy;
      d_pos(n, 2) += gz;
      if constexpr (DoAtomVirial) {
        atom_virial(n, 0) = static_cast<Real>(0.5 * v0);
        atom_virial(n, 1) = static_cast<Real>(0.5 * v1);
        atom_virial(n, 2) = static_cast<Real>(0.5 * v2);
        atom_virial(n, 3) = static_cast<Real>(0.5 * v3);
        atom_virial(n, 4) = static_cast<Real>(0.5 * v4);
        atom_virial(n, 5) = static_cast<Real>(0.5 * v5);
      }
    }
#else
    (void)gtid;
#endif
  }
};
#endif

// Backprop d_bessel [E, nb], d_cutoff [E], d_edge_dr [E], d_sh [E, 16] (+ ZBL) -> d_pos [N, 3], d_strain [B, 6],
// and optional atom_virial [N, 6] (dEdstrain sign, +0.5 * sym(v (x) g) to each end of every edge).
void bwd_edge_geometry(Workspace& ws, RView2D d_pos, RView2D d_strain, RView2D atom_virial,
                       View2D d_bessel, View1D d_cutoff, RView1D d_edge_dr, View2D d_sh,
                       const BatchedGraph& g, const KSpaceGeometry& kg, const Model& m,
                       bool need_bessel) {
  const int E = g.n_edges;
  const int N = g.n_atoms;
  const int B = g.n_graphs;
  const int n_local = g.n_local;
  const bool force_virial = g.force_virial;
  const bool do_atom_virial = (static_cast<int>(atom_virial.extent(0)) >= N && N > 0);
  if (E == 0) return;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double pref = m.bessel_prefactor;
  const double g_coeff = m.gaussian_coeff;
  const int p = m.cutoff_p;
  const bool apply_cut = m.apply_cutoff;
  const auto rtype = m.radial_type;
  const auto dt = m.distance_transform;
  const double dt_a = m.dt_a, dt_q = m.dt_q, dt_p = m.dt_p, dt_alpha = m.dt_alpha;
  auto dt_cov = m.dt_covalent_radii;
  auto z_dev = m.atomic_numbers_dev;
  auto spec = g.species;
  auto esrc = g.edge_src;
  auto edst = g.edge_dst;
  auto scale_sp = m.scale_per_species;
  auto bw = m.bessel_weights;
  auto vec = g.edge_vec;
  auto dist = g.edge_dist;
  auto src_off = g.src_offsets;
  auto dst_off = g.dst_offsets;
  auto dst_edges = g.dst_edges;
  auto aoff = kg.atom_offsets;
  auto is_pbc = kg.graph_is_pbc;

  const bool do_zbl = m.zbl.enabled;
  const int zbl_p = m.zbl.p;
  const double zbl_c0 = m.zbl.c[0], zbl_c1 = m.zbl.c[1], zbl_c2 = m.zbl.c[2], zbl_c3 = m.zbl.c[3];
  const double zbl_aexp = m.zbl.a_exp, zbl_apref = m.zbl.a_prefactor;
  auto zbl_cov = m.zbl.covalent_radii;

  RView2D edge_grad = ws.r2("mp:egrad", E, 3);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  // Pass 1 (GPU): templated edge_geom_bwd + fused block-reduced strain accumulation!
  const int n_blks = (E + EdgeGeomBwdGpuFunctor<false, false>::kBlk - 1) /
                     EdgeGeomBwdGpuFunctor<false, false>::kBlk;
  auto launch_gpu_bwd = [&](auto nb_tag, auto zbl_tag) {
    constexpr bool kNB = decltype(nb_tag)::value;
    constexpr bool kZBL = decltype(zbl_tag)::value;
    EdgeGeomBwdGpuFunctor<kNB, kZBL> fn{
        E, B, nb, p, zbl_p, n_local, apply_cut, force_virial, rtype, dt, r_max, pref, g_coeff,
        dt_a, dt_q, dt_p, dt_alpha, zbl_c0, zbl_c1, zbl_c2, zbl_c3, zbl_aexp, zbl_apref,
        dt_cov, zbl_cov, scale_sp, bw, dist, d_edge_dr,
        z_dev, spec, esrc, edst, g.batch, is_pbc,
        d_bessel, d_sh, d_cutoff, vec, edge_grad, d_strain};
    Kokkos::parallel_for("mp::edge_geom_bwd_gpu",
                         EdgeBwdTeam128(n_blks, EdgeGeomBwdGpuFunctor<kNB, kZBL>::kBlk), fn);
  };
  if (!need_bessel && !do_zbl)      launch_gpu_bwd(std::false_type{}, std::false_type{});
  else if (!need_bessel && do_zbl)  launch_gpu_bwd(std::false_type{}, std::true_type{});
  else if (need_bessel && !do_zbl)  launch_gpu_bwd(std::true_type{}, std::false_type{});
  else                              launch_gpu_bwd(std::true_type{}, std::true_type{});

  // Pass 2 (GPU): warp-parallel coalesced fold into d_pos[N, 3] (+ optional atom_virial[N, 6], zero atomics!)
  if (do_atom_virial) {
    Kokkos::parallel_for("mp::edge_pos_fold_gpu_v", RangePolicy(0, N * kWarpSize),
                         EdgePosFoldWarpFunctor<true>{dst_off, dst_edges, src_off, vec, edge_grad,
                                                      d_pos, atom_virial});
  } else {
    Kokkos::parallel_for("mp::edge_pos_fold_gpu", RangePolicy(0, N * kWarpSize),
                         EdgePosFoldWarpFunctor<false>{dst_off, dst_edges, src_off, vec, edge_grad,
                                                       d_pos, atom_virial});
  }
#else
  // Pass 1 (CPU): per-edge dE/d(edge_vec) (zero atomics!)
  Kokkos::parallel_for(
      "mp::edge_geom_bwd", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
        const double r = dist(e);
        const double inv_r = 1.0 / r;
        const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);

        double dE_dr = d_edge_dr(e);
        if (need_bessel) {
          const double env = poly_cutoff_val(r, r_max, p);
          const double d_env_dr = poly_cutoff_deriv(r, r_max, p);
          dE_dr += static_cast<double>(d_cutoff(e)) * d_env_dr;

          double x = r;
          double dx_dr = 1.0;
          if (dt == Model::DistanceTransform::Agnesi) {
            const int Zu = z_dev(spec(esrc(e)));
            const int Zv = z_dev(spec(edst(e)));
            const double r0 = 0.5 * (dt_cov(Zu) + dt_cov(Zv));
            const double t = Kokkos::fmax(r / r0, 1e-6);
            const double tq = Kokkos::pow(t, dt_q);
            const double tqp = Kokkos::pow(t, dt_q - dt_p);
            const double denom = 1.0 + tqp;
            const double f = dt_a * tq / denom;
            x = 1.0 / (1.0 + f);
            const double df_dt = dt_a * (tq / t) * (dt_q + dt_p * tqp) / (denom * denom);
            dx_dr = -(x * x) * df_dt / r0;
          } else if (dt == Model::DistanceTransform::Soft) {
            const int Zu = z_dev(spec(esrc(e)));
            const int Zv = z_dev(spec(edst(e)));
            const double r0 = dt_cov(Zu) + dt_cov(Zv);
            const double p0 = 0.75 * r0;
            const double p1 = (4.0 / 3.0) * r0;
            const double mid = 0.5 * (p0 + p1);
            const double al = dt_alpha / (p1 - p0);
            const double th = Kokkos::tanh(al * (r - mid));
            const double s = 0.5 * (1.0 + th);
            const double ds_dr = 0.5 * al * (1.0 - th * th);
            x = p0 + (r - p0) * s;
            dx_dr = s + (r - p0) * ds_dr;
          }

          if (rtype == Model::RadialType::Bessel) {
            if (x > 1e-8) {
              const double inv_x = 1.0 / x;
              const double inv_x2 = inv_x * inv_x;
              for (int k = 0; k < nb; ++k) {
                const double w = bw(k);
                const double s = Kokkos::sin(w * x);
                const double c = Kokkos::cos(w * x);
                const double b_val = pref * s * inv_x;
                const double db_dr = pref * (w * c * x - s) * inv_x2 * dx_dr;
                const double g_b = static_cast<double>(d_bessel(e, k));
                dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
              }
            } else {
              for (int k = 0; k < nb; ++k) {
                const double w = bw(k);
                const double wx = w * x;
                const double b_val = pref * w * (1.0 - wx * wx / 6.0);
                const double db_dr = pref * (-w * w * w * x / 3.0) * dx_dr;
                const double g_b = static_cast<double>(d_bessel(e, k));
                dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
              }
            }
          } else if (rtype == Model::RadialType::Gaussian) {
            for (int k = 0; k < nb; ++k) {
              const double d = x - bw(k);
              const double b_val = Kokkos::exp(g_coeff * d * d);
              const double db_dr = b_val * (2.0 * g_coeff * d) * dx_dr;
              const double g_b = static_cast<double>(d_bessel(e, k));
              dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
            }
          } else {
            double t_prev2 = 1.0, dt_prev2 = 0.0;
            double t_prev1 = x, dt_prev1 = 1.0;
            for (int k = 0; k < nb; ++k) {
              double b_val, db_dx;
              if (k == 0) {
                b_val = t_prev1; db_dx = dt_prev1;
              } else {
                b_val = 2.0 * x * t_prev1 - t_prev2;
                db_dx = 2.0 * t_prev1 + 2.0 * x * dt_prev1 - dt_prev2;
                t_prev2 = t_prev1; dt_prev2 = dt_prev1;
                t_prev1 = b_val; dt_prev1 = db_dx;
              }
              const double db_dr = db_dx * dx_dr;
              const double g_b = static_cast<double>(d_bessel(e, k));
              dE_dr += apply_cut ? (g_b * (db_dr * env + b_val * d_env_dr)) : (g_b * db_dr);
            }
          }
        }

        if (do_zbl && (n_local < 0 || edst(e) < n_local)) {
          const int Zu = z_dev(spec(esrc(e)));
          const int Zv = z_dev(spec(edst(e)));
          const double r_max_z = zbl_cov(Zu) + zbl_cov(Zv);
          if (r < r_max_z) {
            const double a = zbl_apref * 0.529 /
                             (Kokkos::pow(static_cast<double>(Zu), zbl_aexp) +
                              Kokkos::pow(static_cast<double>(Zv), zbl_aexp));
            const double inv_a = 1.0 / a;
            const double u = r * inv_a;
            const double e0 = zbl_c0 * Kokkos::exp(-3.2 * u);
            const double e1 = zbl_c1 * Kokkos::exp(-0.9423 * u);
            const double e2 = zbl_c2 * Kokkos::exp(-0.4028 * u);
            const double e3 = zbl_c3 * Kokkos::exp(-0.2016 * u);
            const double phi = e0 + e1 + e2 + e3;
            const double dphi_dr = -(3.2 * e0 + 0.9423 * e1 + 0.4028 * e2 + 0.2016 * e3) * inv_a;
            const double zfac = 14.3996 * static_cast<double>(Zu * Zv);
            const double v = zfac * phi * inv_r;
            const double dv_dr = zfac * (dphi_dr * r - phi) * inv_r * inv_r;
            const double env_z = poly_cutoff_val(r, r_max_z, zbl_p);
            const double denv_z = poly_cutoff_deriv(r, r_max_z, zbl_p);
            const double de_zbl_dr = 0.5 * (dv_dr * env_z + v * denv_z);
            dE_dr += scale_sp(spec(edst(e))) * de_zbl_dr;
          }
        }

        Net gY[16];
        for (int j = 0; j < 16; ++j) gY[j] = d_sh(e, j);
        Net dv[3];
        vjp_sh_l3(static_cast<Net>(vx), static_cast<Net>(vy), static_cast<Net>(vz),
                  static_cast<Net>(inv_r), gY, dv);

        const double rad_fac = dE_dr * inv_r;
        edge_grad(e, 0) = static_cast<double>(dv[0]) + rad_fac * vx;
        edge_grad(e, 1) = static_cast<double>(dv[1]) + rad_fac * vy;
        edge_grad(e, 2) = static_cast<double>(dv[2]) + rad_fac * vz;
      });

  // Pass 2 (CPU): zero-atomic CSR fold into d_pos[N, 3] (+ optional atom_virial[N, 6])
  Kokkos::parallel_for(
      "mp::edge_pos_fold", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        double gx = 0.0, gy = 0.0, gz = 0.0;
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
        const int d0 = dst_off(n), d1 = dst_off(n + 1);
        for (int k = d0; k < d1; ++k) {
          const int e = dst_edges(k);
          const double egx = edge_grad(e, 0), egy = edge_grad(e, 1), egz = edge_grad(e, 2);
          gx += egx;
          gy += egy;
          gz += egz;
          if (do_atom_virial) {
            const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
            v0 += egx * vx;
            v1 += egy * vy;
            v2 += egz * vz;
            v3 += 0.5 * (egx * vy + egy * vx);
            v4 += 0.5 * (egx * vz + egz * vx);
            v5 += 0.5 * (egy * vz + egz * vy);
          }
        }
        const int s0 = src_off(n), s1 = src_off(n + 1);
        for (int e = s0; e < s1; ++e) {
          const double egx = edge_grad(e, 0), egy = edge_grad(e, 1), egz = edge_grad(e, 2);
          gx -= egx;
          gy -= egy;
          gz -= egz;
          if (do_atom_virial) {
            const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
            v0 += egx * vx;
            v1 += egy * vy;
            v2 += egz * vz;
            v3 += 0.5 * (egx * vy + egy * vx);
            v4 += 0.5 * (egx * vz + egz * vx);
            v5 += 0.5 * (egy * vz + egz * vy);
          }
        }
        d_pos(n, 0) += gx;
        d_pos(n, 1) += gy;
        d_pos(n, 2) += gz;
        if (do_atom_virial) {
          atom_virial(n, 0) = static_cast<Real>(0.5 * v0);
          atom_virial(n, 1) = static_cast<Real>(0.5 * v1);
          atom_virial(n, 2) = static_cast<Real>(0.5 * v2);
          atom_virial(n, 3) = static_cast<Real>(0.5 * v3);
          atom_virial(n, 4) = static_cast<Real>(0.5 * v4);
          atom_virial(n, 5) = static_cast<Real>(0.5 * v5);
        }
      });

  // Pass 3 (CPU): parallel fold into d_strain[B, 6] (parallel over edges even when B == 1!)
  for (int b = 0; b < B; ++b) {
    if (!force_virial && !is_pbc(b)) continue;
    // When B == 1 (including ghost/exchange modes where kg.atom_offsets = {0, n_local}),
    // sum ALL edges [0, E) so ghost-sender edges contribute to short-range virial.
    const int e0 = (B == 1) ? 0 : src_off(aoff(b));
    const int e1 = (B == 1) ? E : src_off(aoff(b + 1));
    Sum6D st;
    Kokkos::parallel_reduce(
        "mp::edge_strain_fold_cpu", RangePolicy(e0, e1),
        KOKKOS_LAMBDA(const int e, Sum6D& loc) {
          const double gx = edge_grad(e, 0), gy = edge_grad(e, 1), gz = edge_grad(e, 2);
          const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
          loc.v[0] += gx * vx;
          loc.v[1] += gy * vy;
          loc.v[2] += gz * vz;
          loc.v[3] += 0.5 * (gx * vy + gy * vx);
          loc.v[4] += 0.5 * (gx * vz + gz * vx);
          loc.v[5] += 0.5 * (gy * vz + gz * vy);
        },
        st);
    for (int k = 0; k < 6; ++k) d_strain(b, k) += st.v[k];
  }
#endif
}

struct LayerForwardCache {
  IrrepTensor node_in;
  IrrepTensor node_up;
  View2D tp_w_raw;
  View2D tp_w;
  MLPCache tp_w_mlp;
  View2D dens_raw;
  MLPCache dens_mlp;
  View1D denom;
  IrrepTensor msg_lin1;
  IrrepTensor msg_pre_gate;
  IrrepTensor msg_for_sym;
  ReadoutCache ro_cache;
};

struct StepForwardCache {
  RView2D q_a_in;
  RView2D q_b_in;
  IrrepTensor pot_ir;
  IrrepTensor q_ir;
  IrrepTensor mixed_feats;
  View2D nonlin_out;
  SparseUvuCache dot_cache;
  SparseUvuCache tpo_cache;
  MLPCache nonlin_mlp;
  ReadoutCache ro_cache;
  EquilCache equil;
};

struct PairSplineCache {
  std::vector<int> active_species;     // sorted unique species indices cached
  int n_pairs = 0;                     // S*(S+1)/2
  IView2D species_pair_lut;            // [num_elements, num_elements] -> pair index in [0, n_pairs)
  std::vector<RadialSpline> tp_w_splines;
  std::vector<RadialSpline> dens_splines;
};

struct KSpaceCache {
  bool valid = false;
  bool distributed = false;
  int n_graphs = 0;
  std::vector<int> owned_counts;
  std::vector<std::array<int, 3>> pbcs;
  std::vector<std::array<double, 9>> cells;
  KSpaceGeometry kg;
};

struct CoreOutputs {
  RView1D total_e_graph;
  RView1D per_atom_energy;
  RView1D inter_e_graph;
  RView1D elec_e_graph;
  RView1D le_graph;
  RView2D dipole_graph;
  RView2D q_tot;
  RView2D s_tot;
  RView2D final_fukui;
  RView2D d_pos;
  RView2D d_strain;
  RView2D atom_virial;
};

bool device_spec_matches(IView1D spec, IView1D cached, int N) {
  if (static_cast<int>(cached.extent(0)) != N) return false;
  if (N == 0) return true;
  int diff = 0;
  Kokkos::parallel_reduce(
      "mp::spec_eq", RangePolicy(0, N),
      KOKKOS_LAMBDA(const int i, int& d) {
        if (spec(i) != cached(i)) d = 1;
      },
      Kokkos::BOr<int>(diff));
  return (diff == 0);
}

CoreOutputs compute_core_impl(const Model& m, Workspace& ws, const PairSplineCache& pair_splines,
                              const BatchedGraph& g, const KSpaceGeometry& kg,
                              RView1D d_ta, RView1D d_tb, RView2D d_ef,
                              const SpeciesBuckets* sp_buckets, bool use_pair_splines,
                              bool compute_forces, bool compute_atom_virial,
                              double ms_neigh, double ms_kgeom);

}  // namespace

struct Calculator::Impl {
  Model model;
  Options opts;
  mutable std::mutex mtx;
  mutable Workspace ws;
  mutable NeighborCache ncache;
  mutable KSpaceCache kcache;
  mutable PairSplineCache pair_splines;
  mutable SpeciesBuckets sp_buckets;
  mutable std::vector<int> sp_buckets_spec;  // cached species indices [N]
  mutable IView1D dev_spec_cache;            // device mirror of cached species [N]
  mutable bool dev_spec_pair_ok = false;

  Impl(const std::string& json_path, const std::string& st_path, Options o)
      : model(load_model(json_path, st_path)), opts(o) {}

  void build_species_buckets_from_spec(const std::vector<int>& spec_vec, int N) const {
    if (N < 32) {
      sp_buckets.n_nodes = 0;
      sp_buckets.active_species.clear();
      return;
    }
    bool need = false;
    for (const auto& l : model.layers) {
      if (l.has_species_skip_tp) need = true;
    }
    if (!need) {
      sp_buckets.n_nodes = 0;
      sp_buckets.active_species.clear();
      return;
    }

    std::vector<int> counts(static_cast<std::size_t>(model.num_elements), 0);
    for (int i = 0; i < N; ++i) counts[static_cast<std::size_t>(spec_vec[i])]++;

    sp_buckets.n_nodes = N;
    sp_buckets.active_species.clear();
    sp_buckets.offsets.clear();
    std::vector<int> cursor(static_cast<std::size_t>(model.num_elements), 0);
    int off = 0;
    for (int s = 0; s < model.num_elements; ++s) {
      const int c = counts[static_cast<std::size_t>(s)];
      if (c > 0) {
        sp_buckets.active_species.push_back(s);
        sp_buckets.offsets.push_back(off);
        cursor[static_cast<std::size_t>(s)] = off;
        off += c;
      }
    }
    sp_buckets.offsets.push_back(off);

    if (static_cast<int>(sp_buckets.perm.extent(0)) < N) {
      sp_buckets.perm = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mp:sp_perm"), N);
    }
    auto h_perm = Kokkos::create_mirror_view(sp_buckets.perm);
    for (int i = 0; i < N; ++i) {
      h_perm(cursor[static_cast<std::size_t>(spec_vec[i])]++) = i;
    }
    Kokkos::deep_copy(sp_buckets.perm, h_perm);
  }

  bool build_pair_splines_from_spec(const std::vector<int>& spec_vec, int N) const {
    static const bool env_ok = [] {
      const char* e = std::getenv("MACE_POLAR_RADIAL_SPLINE");
      return !(e && e[0] == '0');
    }();
    if (!env_ok) return false;

    bool any_factored = false;
    bool any_plain_dt = false;
    std::size_t total_w_factored = 0;
    for (const auto& l : model.layers) {
      if (l.has_factored_edge_mlp) {
        any_factored = true;
        total_w_factored += static_cast<std::size_t>(l.conv_tp_weights.out_dim);
        if (l.has_density) total_w_factored += 1;
      } else if (model.distance_transform != Model::DistanceTransform::None) {
        any_plain_dt = true;
      }
    }
    if (!any_factored && !any_plain_dt) return false;

    std::vector<uint8_t> seen(static_cast<std::size_t>(model.num_elements), 0);
    std::vector<int> active;
    active.reserve(8);
    for (int i = 0; i < N; ++i) {
      const int sp = spec_vec[i];
      if (sp >= 0 && sp < model.num_elements && !seen[static_cast<std::size_t>(sp)]) {
        seen[static_cast<std::size_t>(sp)] = 1;
        active.push_back(sp);
      }
    }
    if (active.empty()) return false;
    if (any_plain_dt && active.size() > 7) return false;
    std::sort(active.begin(), active.end());

    const int S = static_cast<int>(active.size());
    if (any_factored) {
      static const std::size_t max_bytes = [] {
        const char* e = std::getenv("MACE_POLAR_SPLINE_MAX_MB");
        const int mb = e ? std::max(0, std::atoi(e)) : 256;
        return static_cast<std::size_t>(mb) * 1024ull * 1024ull;
      }();
#if defined(MACE_POLAR_FP64)
      int est_K = 2048;
#else
      int est_K = (model.distance_transform != Model::DistanceTransform::None) ? 512 : 256;
#endif
      if (const char* env_k = std::getenv("MACE_POLAR_SPLINE_K")) {
        const int kv = std::atoi(env_k);
        if (kv >= 32 && kv <= 8192) est_K = kv;
      }
      const std::size_t est_bytes =
          std::size_t(S) * std::size_t(S) * std::size_t(est_K) * total_w_factored * 4 * sizeof(Net);
      if (est_bytes > max_bytes) return false;
    }

    auto& pc = pair_splines;
    if (pc.n_pairs > 0 && active.size() <= pc.active_species.size()) {
      bool subset = true;
      for (int sp : active) {
        if (!std::binary_search(pc.active_species.begin(), pc.active_species.end(), sp)) {
          subset = false;
          break;
        }
      }
      if (subset) return true;
    }

    pc.species_pair_lut = IView2D("mp:pair_lut", model.num_elements, model.num_elements);
    auto h_lut = Kokkos::create_mirror_view(pc.species_pair_lut);
    for (int i = 0; i < model.num_elements; ++i)
      for (int j = 0; j < model.num_elements; ++j) h_lut(i, j) = 0;

    std::vector<std::pair<int, int>> z_pairs;
    std::vector<std::pair<int, int>> sp_pairs;
    int pidx = 0;
    if (any_factored) {
      // Ordered pairs (s_src, s_dst): S * S pairs
      sp_pairs.reserve(static_cast<std::size_t>(S * S));
      for (int a = 0; a < S; ++a) {
        for (int b = 0; b < S; ++b) {
          const int sa = active[a], sb = active[b];
          h_lut(sa, sb) = pidx;
          sp_pairs.emplace_back(sa, sb);
          ++pidx;
        }
      }
    } else {
      // Symmetric pairs (Zu, Zv): S * (S + 1) / 2 pairs
      z_pairs.reserve(static_cast<std::size_t>(S * (S + 1) / 2));
      for (int a = 0; a < S; ++a) {
        for (int b = a; b < S; ++b) {
          const int sa = active[a], sb = active[b];
          h_lut(sa, sb) = pidx;
          h_lut(sb, sa) = pidx;
          z_pairs.emplace_back(model.atomic_numbers[sa], model.atomic_numbers[sb]);
          ++pidx;
        }
      }
    }
    Kokkos::deep_copy(pc.species_pair_lut, h_lut);

    pc.active_species = std::move(active);
    pc.n_pairs = pidx;
    pc.tp_w_splines.resize(static_cast<std::size_t>(model.num_interactions));
    pc.dens_splines.resize(static_cast<std::size_t>(model.num_interactions));
    for (int li = 0; li < model.num_interactions; ++li) {
      const auto& layer = model.layers[li];
      const std::string lp = "L" + std::to_string(li);
      if (layer.has_factored_edge_mlp) {
        pc.tp_w_splines[li] = build_factored_pair_radial_spline(
            model, layer.conv_tp_weights, sp_pairs, false, lp + ".ftpw");
        if (layer.has_density) {
          pc.dens_splines[li] = build_factored_pair_radial_spline(
              model, layer.density_fn, sp_pairs, true, lp + ".fdens");
        } else {
          pc.dens_splines[li] = RadialSpline{};
        }
      } else if (!layer.has_factored_edge_mlp && any_plain_dt) {
        pc.tp_w_splines[li] =
            build_pair_radial_spline(model, layer.plain_tp_weights, z_pairs, false, lp + ".ptpw");
        if (layer.has_density) {
          pc.dens_splines[li] =
              build_pair_radial_spline(model, layer.plain_density_fn, z_pairs, true, lp + ".pdens");
        } else {
          pc.dens_splines[li] = RadialSpline{};
        }
      } else {
        pc.tp_w_splines[li] = RadialSpline{};
        pc.dens_splines[li] = RadialSpline{};
      }
    }
    return true;
  }

  void prepare_host_species_caches(const std::vector<System>& systems, int N,
                                   const SpeciesBuckets*& out_buckets,
                                   bool& out_pair_splines) const {
    bool match = (static_cast<int>(sp_buckets_spec.size()) == N);
    if (match) {
      int idx = 0;
      for (const auto& s : systems) {
        for (int i = 0; i < s.n_atoms; ++i) {
          const int z = s.atomic_numbers[i];
          const int sp = (z >= 0 && z < static_cast<int>(model.z_to_species.size()))
                             ? model.z_to_species[z]
                             : -1;
          if (sp_buckets_spec[idx++] != sp) {
            match = false;
            break;
          }
        }
        if (!match) break;
      }
    }
    if (!match) {
      sp_buckets_spec.resize(N);
      int idx = 0;
      for (const auto& s : systems) {
        for (int i = 0; i < s.n_atoms; ++i) {
          const int z = s.atomic_numbers[i];
          const int sp = (z >= 0 && z < static_cast<int>(model.z_to_species.size()))
                             ? model.z_to_species[z]
                             : -1;
          if (sp < 0) throw std::runtime_error("Unsupported atomic number Z=" + std::to_string(z));
          sp_buckets_spec[idx++] = sp;
        }
      }
      build_species_buckets_from_spec(sp_buckets_spec, N);
      dev_spec_pair_ok = build_pair_splines_from_spec(sp_buckets_spec, N);
      dev_spec_cache = IView1D();  // invalidate device mirror
    }
    out_buckets = (sp_buckets.n_nodes == N && !sp_buckets.active_species.empty()) ? &sp_buckets : nullptr;
    out_pair_splines = dev_spec_pair_ok;
  }

  // Zero-D2H-copy species cache preparation for compute_device() when species unchanged.
  void prepare_device_species_caches(IView1D spec, int N, int N_buckets,
                                     const SpeciesBuckets*& out_buckets,
                                     bool& out_pair_splines) const {
    bool match = (static_cast<int>(sp_buckets_spec.size()) == N) &&
                 device_spec_matches(spec, dev_spec_cache, N);
    if (!match) {
      IView1D spec_sub = spec;
      if (static_cast<int>(spec.extent(0)) > N)
        spec_sub = Kokkos::subview(spec, std::make_pair(0, N));
      auto h_spec = Kokkos::create_mirror_view_and_copy(HostSpace(), spec_sub);
      sp_buckets_spec.resize(N);
      for (int i = 0; i < N; ++i) sp_buckets_spec[i] = h_spec(i);
      build_species_buckets_from_spec(sp_buckets_spec, N_buckets);
      dev_spec_pair_ok = build_pair_splines_from_spec(sp_buckets_spec, N);
      if (static_cast<int>(dev_spec_cache.extent(0)) != N) {
        dev_spec_cache = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mp:dev_spec"), N);
      }
      Kokkos::deep_copy(ExecSpace(), dev_spec_cache, spec_sub);
    } else if (sp_buckets.n_nodes != N_buckets) {
      build_species_buckets_from_spec(sp_buckets_spec, N_buckets);
    }
    out_buckets = (sp_buckets.n_nodes == N_buckets && !sp_buckets.active_species.empty())
                      ? &sp_buckets
                      : nullptr;
    out_pair_splines = dev_spec_pair_ok;
  }

  KSpaceGeometry get_or_build_kspace(const BatchedGraph& g) const {
    const bool dist = (g.polar_comm != nullptr && g.polar_comm->num_ranks() > 1);
    std::vector<int> owned(static_cast<std::size_t>(g.n_graphs), 0);
    for (int b = 0; b < g.n_graphs; ++b) {
      if (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < g.n_atoms)
        owned[0] = g.n_local;
      else
        owned[b] = g.n_atoms_per_graph[b];
    }
    bool exact_hit = (kcache.valid && kcache.distributed == dist && kcache.n_graphs == g.n_graphs &&
                      kcache.pbcs == g.pbcs && kcache.owned_counts == owned &&
                      kcache.cells == g.cells);
    if (dist) {
      double miss = exact_hit ? 0.0 : 1.0;
      g.polar_comm->allreduce_sum_host(&miss, 1);
      exact_hit = (miss < 0.5);
    }
    if (exact_hit) {
      update_kspace_trig(kcache.kg, g);
      return kcache.kg;
    }
    bool can_update = (kcache.valid && kcache.distributed == dist && kcache.n_graphs == g.n_graphs &&
                       kcache.pbcs == g.pbcs);
    if (dist) {
      double bad = can_update ? 0.0 : 1.0;
      g.polar_comm->allreduce_sum_host(&bad, 1);
      can_update = (bad < 0.5);
    }
    if (can_update && try_update_kspace_cell(kcache.kg, g, model.polar)) {
      kcache.owned_counts = std::move(owned);
      kcache.cells = g.cells;
      return kcache.kg;
    }
    kcache.kg = build_kspace_geometry(ws, g, model.polar);
    kcache.valid = true;
    kcache.distributed = dist;
    kcache.n_graphs = g.n_graphs;
    kcache.owned_counts = std::move(owned);
    kcache.pbcs = g.pbcs;
    kcache.cells = g.cells;
    return kcache.kg;
  }
};

Calculator::Calculator(const std::string& json_path, const std::string& safetensors_path,
                       Options opts)
    : impl_(std::make_unique<Impl>(json_path, safetensors_path, opts)) {}

DeviceGeom Calculator::stage(const std::vector<System>& systems) const {
  const auto& m = impl_->model;
  DeviceGeom dg;
  dg.B = static_cast<int>(systems.size());
  int ntot = 0;
  for (const auto& s : systems) {
    if (static_cast<int>(s.atomic_numbers.size()) != s.n_atoms ||
        static_cast<int>(s.positions.size()) != 3 * s.n_atoms)
      throw std::invalid_argument("stage: atomic_numbers/positions length mismatch with n_atoms");
    ntot += s.n_atoms;
  }
  dg.Ntot = ntot;
  dg.staged = true;

  // Allocate standalone owned Kokkos views (never aliasing Calculator::ws!).
  dg.pos = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:pos"), ntot, 3);
  dg.sid = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:sid"), ntot);
  dg.spec = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:spec"), ntot);
  dg.soff = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:soff"), dg.B);
  dg.scnt = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:scnt"), dg.B);
  dg.sper = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:sper"), dg.B);
  dg.scell = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:scell"), dg.B, 9);
  dg.charge = RView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:charge"), dg.B);
  dg.spin = RView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:spin"), dg.B);
  dg.ext_field = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "dg:efield"), dg.B, 3);

  auto h_pos = Kokkos::create_mirror_view(dg.pos);
  auto h_sid = Kokkos::create_mirror_view(dg.sid);
  auto h_spec = Kokkos::create_mirror_view(dg.spec);
  auto h_soff = Kokkos::create_mirror_view(dg.soff);
  auto h_scnt = Kokkos::create_mirror_view(dg.scnt);
  auto h_sper = Kokkos::create_mirror_view(dg.sper);
  auto h_scell = Kokkos::create_mirror_view(dg.scell);
  auto h_chg = Kokkos::create_mirror_view(dg.charge);
  auto h_spn = Kokkos::create_mirror_view(dg.spin);
  auto h_ef = Kokkos::create_mirror_view(dg.ext_field);

  int off = 0;
  for (int b = 0; b < dg.B; ++b) {
    const auto& s = systems[b];
    h_soff(b) = off;
    h_scnt(b) = s.n_atoms;
    h_sper(b) = (s.pbc[0] ? 1 : 0) | (s.pbc[1] ? 2 : 0) | (s.pbc[2] ? 4 : 0);
    for (int k = 0; k < 9; ++k) h_scell(b, k) = s.cell[k];
    h_chg(b) = s.total_charge;
    h_spn(b) = s.total_spin;
    for (int d = 0; d < 3; ++d) h_ef(b, d) = s.external_field[d];
    for (int i = 0; i < s.n_atoms; ++i) {
      const int z = s.atomic_numbers.at(i);
      if (z < 0 || z >= static_cast<int>(m.z_to_species.size()) || m.z_to_species[z] < 0)
        throw std::runtime_error("Unsupported atomic number Z=" + std::to_string(z));
      h_sid(off + i) = b;
      h_spec(off + i) = m.z_to_species[z];
      for (int d = 0; d < 3; ++d) h_pos(off + i, d) = s.positions[3 * i + d];
    }
    off += s.n_atoms;
  }
  Kokkos::deep_copy(dg.pos, h_pos);
  Kokkos::deep_copy(dg.sid, h_sid);
  Kokkos::deep_copy(dg.spec, h_spec);
  Kokkos::deep_copy(dg.soff, h_soff);
  Kokkos::deep_copy(dg.scnt, h_scnt);
  Kokkos::deep_copy(dg.sper, h_sper);
  Kokkos::deep_copy(dg.scell, h_scell);
  Kokkos::deep_copy(dg.charge, h_chg);
  Kokkos::deep_copy(dg.spin, h_spn);
  Kokkos::deep_copy(dg.ext_field, h_ef);
  return dg;
}

DeviceResults Calculator::compute_device(const DeviceGeom& geom, bool compute_forces) const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  ScopedGemmMode gemm_guard(impl_->opts.gemm);
  const auto& m = impl_->model;
  auto& ws = impl_->ws;
  const int B = geom.B;
  const int N = geom.Ntot;

  NeighborCache* ncache_ptr = impl_->opts.cache_neighbors ? &impl_->ncache : nullptr;
  const double skin = impl_->opts.cache_neighbors ? impl_->opts.neighbor_skin : 0.0;

  BatchedGraph g;
  if (geom.edges.provided) {
    g.n_graphs = B;
    g.n_atoms = N;
    g.n_edges = geom.edges.n_edges;
    g.n_local = geom.n_local;
    g.force_virial = geom.force_virial;
    g.polar_comm = geom.polar_comm;
    g.node_exchange = geom.node_exchange;
    g.positions = geom.pos;
    g.species = geom.spec;
    g.batch = geom.sid;
    g.edge_src = geom.edges.edge_src;
    g.edge_dst = geom.edges.edge_dst;
    g.edge_vec = geom.edges.edge_vec;
    g.edge_dist = geom.edges.edge_dist;
    g.src_offsets = geom.edges.src_offsets;
    if (static_cast<int>(geom.edges.dst_offsets.extent(0)) >= N + 1 &&
        static_cast<int>(geom.edges.dst_edges.extent(0)) >= g.n_edges) {
      g.dst_offsets = geom.edges.dst_offsets;
      g.dst_edges = geom.edges.dst_edges;
    } else {
      // Build receiver CSR from injected edge_dst
      g.dst_offsets = ws.i1("ng:inj_doff", N + 1, true);
      g.dst_edges = ws.i1("ng:inj_de", g.n_edges);
      if (g.n_edges > 0) {
        IView1D d_cnt = ws.i1("ng:inj_dcnt", N, true);
        IView1D d_cur = ws.i1("ng:inj_dcur", N);
        auto edst = g.edge_dst;
        auto doff = g.dst_offsets;
        auto de = g.dst_edges;
        const int E = g.n_edges;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        Kokkos::parallel_for(
            "mp::inj_dcnt", RangePolicy(0, E),
            KOKKOS_LAMBDA(const int e) { Kokkos::atomic_add(&d_cnt(edst(e)), 1); });
        Kokkos::parallel_scan(
            "mp::inj_dscan", RangePolicy(0, N),
            KOKKOS_LAMBDA(const int i, int& upd, const bool fin) {
              const int c = d_cnt(i);
              if (fin) doff(i) = upd;
              upd += c;
            });
        Kokkos::parallel_for(
            "mp::inj_dend", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) { doff(N) = E; });
        Kokkos::parallel_for(
            "mp::inj_dcur", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) { d_cur(i) = doff(i); });
        Kokkos::parallel_for(
            "mp::inj_dfill", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
              const int idx = Kokkos::atomic_fetch_add(&d_cur(edst(e)), 1);
              de(idx) = e;
            });
#else
        Kokkos::fence();
        int* __restrict__ cnt = d_cnt.data();
        const int* __restrict__ ed = edst.data();
        for (int e = 0; e < E; ++e) ++cnt[ed[e]];
        int* __restrict__ po = doff.data();
        int* __restrict__ cur = d_cur.data();
        int acc = 0;
        for (int i = 0; i < N; ++i) {
          po[i] = acc;
          cur[i] = acc;
          acc += cnt[i];
        }
        po[N] = acc;
        int* __restrict__ out_de = de.data();
        for (int e = 0; e < E; ++e) out_de[cur[ed[e]]++] = e;
#endif
      }
    }
    if (m.has_polar) {
      auto h_soff = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.soff);
      auto h_scnt = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.scnt);
      auto h_sper = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.sper);
      auto h_scell = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.scell);
      g.atom_offsets.resize(B + 1, 0);
      g.n_atoms_per_graph.resize(B, 0);
      g.cells.resize(B);
      g.rcells.resize(B);
      g.volumes.resize(B, 0.0);
      g.pbcs.resize(B);
      for (int b = 0; b < B; ++b) {
        g.atom_offsets[b] = h_soff(b);
        g.n_atoms_per_graph[b] = h_scnt(b);
        const int pm = h_sper(b);
        g.pbcs[b] = {(pm & 1) ? 1 : 0, (pm & 2) ? 1 : 0, (pm & 4) ? 1 : 0};
        for (int k = 0; k < 9; ++k) g.cells[b][k] = h_scell(b, k);
        const auto& c = g.cells[b];
        const double cx0 = c[4] * c[8] - c[5] * c[7];
        const double cx1 = c[5] * c[6] - c[3] * c[8];
        const double cx2 = c[3] * c[7] - c[4] * c[6];
        const double det = c[0] * cx0 + c[1] * cx1 + c[2] * cx2;
        g.volumes[b] = std::fabs(det);
        g.rcells[b].fill(0.0);
        if (g.volumes[b] > 1e-12) {
          const double s = (2.0 * M_PI) / det;
          g.rcells[b][0] = cx0 * s;
          g.rcells[b][1] = cx1 * s;
          g.rcells[b][2] = cx2 * s;
          g.rcells[b][3] = (c[7] * c[2] - c[8] * c[1]) * s;
          g.rcells[b][4] = (c[8] * c[0] - c[6] * c[2]) * s;
          g.rcells[b][5] = (c[6] * c[1] - c[7] * c[0]) * s;
          g.rcells[b][6] = (c[1] * c[5] - c[2] * c[4]) * s;
          g.rcells[b][7] = (c[2] * c[3] - c[0] * c[5]) * s;
          g.rcells[b][8] = (c[0] * c[4] - c[1] * c[3]) * s;
        }
      }
      g.atom_offsets[B] = N;
    }
  } else {
    g = build_batched_graph_device(
        ws, B, N, geom.pos, geom.sid, geom.spec, geom.soff, geom.scnt, geom.sper, geom.scell,
        m.r_max, ncache_ptr, skin, m.has_polar);
    g.n_local = geom.n_local;
    g.force_virial = geom.force_virial;
    g.polar_comm = geom.polar_comm;
    g.node_exchange = geom.node_exchange;
  }

  KSpaceGeometry kg;
  RView1D d_ta, d_tb;
  RView2D d_ef;
  if (m.has_polar) {
    kg = impl_->get_or_build_kspace(g);
    d_ta = ws.r1("mp:ta", B);
    d_tb = ws.r1("mp:tb", B);
    d_ef = geom.ext_field;
    auto chg = geom.charge;
    auto spn = geom.spin;
    Kokkos::parallel_for(
        "mp::dev_targets", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
          d_ta(b) = 0.5 * (chg(b) + (spn(b) - 1.0));
          d_tb(b) = 0.5 * (chg(b) - (spn(b) - 1.0));
        });
  } else {
    kg.atom_offsets = ws.i1("mp:aoff_np", B + 1);
    kg.graph_is_pbc = ws.i1("mp:pbc_np", B);
    auto aoff = kg.atom_offsets;
    auto pbc = kg.graph_is_pbc;
    auto soff = geom.soff;
    auto sper = geom.sper;
    Kokkos::parallel_for(
        "mp::dev_kg_np", RangePolicy(0, B + 1), KOKKOS_LAMBDA(const int b) {
          if (b < B) {
            aoff(b) = soff(b);
            pbc(b) = (sper(b) != 0) ? 1 : 0;
          } else {
            aoff(B) = N;
          }
        });
  }

  const SpeciesBuckets* sp_buckets = nullptr;
  bool use_pair_splines = false;
  const int N_buckets =
      (geom.node_exchange != nullptr && B == 1 && geom.n_local >= 0 && geom.n_local < N)
          ? geom.n_local
          : N;
  impl_->prepare_device_species_caches(geom.spec, N, N_buckets, sp_buckets, use_pair_splines);

  const CoreOutputs out = compute_core_impl(
      m, ws, impl_->pair_splines, g, kg, d_ta, d_tb, d_ef, sp_buckets, use_pair_splines,
      compute_forces, geom.compute_atom_virial, 0.0, 0.0);

  DeviceResults dr;
  dr.energy = out.total_e_graph;
  dr.per_atom_energy = out.per_atom_energy;
  dr.atom_virial = out.atom_virial;
  if (m.has_polar) {
    dr.charges = ws.r1("dr:q", N, true);
    auto dq = dr.charges;
    auto qt = out.q_tot;
    const int nq = static_cast<int>(qt.extent(0));
    if (nq > 0) Kokkos::parallel_for(
        "mp::dr_q", RangePolicy(0, nq), KOKKOS_LAMBDA(const int i) { dq(i) = qt(i, 0); });
    dr.dipole = out.dipole_graph;
  } else {
    dr.charges = ws.r1("dr:q", N, true);
    dr.dipole = ws.r2("dr:dip", B, 3, true);
  }
  if (compute_forces) {
    dr.forces = ws.r2("dr:f", N, 3);
    dr.dEdstrain = out.d_strain;
    dr.virial = ws.r2("dr:v", B, 6);
    auto f = dr.forces;
    auto dp = out.d_pos;
    if (N > 0) Kokkos::parallel_for(
        "mp::dr_f", RangePolicy(0, N * 3), KOKKOS_LAMBDA(const int idx) {
          const int i = idx / 3, d = idx % 3;
          f(i, d) = -dp(i, d);
        });
    auto v = dr.virial;
    auto ds = out.d_strain;
    Kokkos::parallel_for(
        "mp::dr_v", RangePolicy(0, B * 6), KOKKOS_LAMBDA(const int idx) {
          const int b = idx / 6, k = idx % 6;
          v(b, k) = -ds(b, k);
        });
  }
  return dr;
}

std::size_t Calculator::workspace_bytes() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return impl_->ws.allocated_bytes();
}

std::vector<std::pair<std::string, std::size_t>> Calculator::workspace_breakdown() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  return impl_->ws.capacity_breakdown();
}

void Calculator::release_workspace() const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  impl_->ws.release();
  impl_->ncache = NeighborCache{};
  impl_->kcache = KSpaceCache{};
  impl_->pair_splines = PairSplineCache{};
  impl_->sp_buckets = SpeciesBuckets{};
  impl_->sp_buckets_spec.clear();
  impl_->dev_spec_cache = IView1D();
  impl_->dev_spec_pair_ok = false;
}

Calculator::~Calculator() = default;
Calculator::Calculator(Calculator&&) noexcept = default;
Calculator& Calculator::operator=(Calculator&&) noexcept = default;

const Model& Calculator::model() const { return impl_->model; }
double Calculator::cutoff() const { return impl_->model.r_max; }

Results Calculator::compute(const System& system, bool compute_forces) const {
  return compute(std::vector<System>{system}, compute_forces);
}

Results Calculator::compute(const std::vector<System>& systems, bool compute_forces) const {
  std::lock_guard<std::mutex> lk(impl_->mtx);
  ScopedGemmMode gemm_guard(impl_->opts.gemm);
  const auto& m = impl_->model;
  auto& ws = impl_->ws;

  static const int prof_lvl = [] {
    const char* e = std::getenv("MACE_POLAR_PROFILE");
    return e ? std::atoi(e) : 0;
  }();
  const bool do_prof = (prof_lvl >= 1);
  using Clock = std::chrono::steady_clock;
  auto tic = [&]() {
    if (do_prof) Kokkos::fence();
    return Clock::now();
  };
  auto toc_ms = [&](Clock::time_point t0) {
    if (do_prof) Kokkos::fence();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  auto t0 = tic();

  NeighborCache* ncache_ptr = impl_->opts.cache_neighbors ? &impl_->ncache : nullptr;
  const double skin = impl_->opts.cache_neighbors ? impl_->opts.neighbor_skin : 0.0;
  const BatchedGraph g = build_batched_graph(ws, systems, m.z_to_species, m.r_max, ncache_ptr, skin);
  const double ms_neigh = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();

  KSpaceGeometry kg;
  if (m.has_polar) {
    kg = impl_->get_or_build_kspace(g);
  } else {
    kg.atom_offsets = ws.i1("mp:aoff_np", g.n_graphs + 1);
    kg.graph_is_pbc = ws.i1("mp:pbc_np", g.n_graphs);
    auto h_aoff = Kokkos::create_mirror_view(kg.atom_offsets);
    auto h_pbc = Kokkos::create_mirror_view(kg.graph_is_pbc);
    int off = 0;
    for (int b = 0; b < g.n_graphs; ++b) {
      h_aoff(b) = off;
      off += g.n_atoms_per_graph[b];
      h_pbc(b) = (g.pbcs[b][0] || g.pbcs[b][1] || g.pbcs[b][2]) ? 1 : 0;
    }
    h_aoff(g.n_graphs) = off;
    Kokkos::deep_copy(kg.atom_offsets, h_aoff);
    Kokkos::deep_copy(kg.graph_is_pbc, h_pbc);
  }
  const double ms_kgeom = do_prof ? toc_ms(t0) : 0.0;
  const int B = g.n_graphs;
  const int N = g.n_atoms;

  RView1D d_ta, d_tb;
  RView2D d_ef;
  if (m.has_polar) {
    d_ta = ws.r1("mp:ta", B);
    d_tb = ws.r1("mp:tb", B);
    d_ef = ws.r2("mp:ef", B, 3);
    auto h_ta = Kokkos::create_mirror_view(d_ta);
    auto h_tb = Kokkos::create_mirror_view(d_tb);
    auto h_ef = Kokkos::create_mirror_view(d_ef);
    for (int b = 0; b < B; ++b) {
      h_ta(b) = 0.5 * (g.total_charges[b] + (g.total_spins[b] - 1.0));
      h_tb(b) = 0.5 * (g.total_charges[b] - (g.total_spins[b] - 1.0));
      h_ef(b, 0) = g.external_fields[b][0];
      h_ef(b, 1) = g.external_fields[b][1];
      h_ef(b, 2) = g.external_fields[b][2];
    }
    Kokkos::deep_copy(d_ta, h_ta);
    Kokkos::deep_copy(d_tb, h_tb);
    Kokkos::deep_copy(d_ef, h_ef);
  }

  const SpeciesBuckets* sp_buckets = nullptr;
  bool use_pair_splines = false;
  impl_->prepare_host_species_caches(systems, N, sp_buckets, use_pair_splines);

  const CoreOutputs out = compute_core_impl(
      m, ws, impl_->pair_splines, g, kg, d_ta, d_tb, d_ef, sp_buckets, use_pair_splines,
      compute_forces, false, ms_neigh, ms_kgeom);

  // Copy Results to Host
  Kokkos::fence();
  auto h_tot_e = Kokkos::create_mirror_view_and_copy(HostSpace(), out.total_e_graph);
  auto h_int_e = Kokkos::create_mirror_view_and_copy(HostSpace(), out.inter_e_graph);
  auto h_pa_e = Kokkos::create_mirror_view_and_copy(HostSpace(), out.per_atom_energy);

  Results res;
  res.n_atoms = g.n_atoms_per_graph;
  res.energy.resize(B);
  res.per_atom_energy.resize(N);
  res.interaction_energy.resize(B);
  res.electrostatic_energy.assign(B, 0.0);
  res.electron_energy.assign(B, 0.0);
  res.dipole.assign(B * 3, 0.0);
  res.charges.assign(N, 0.0);
  res.spins.assign(N, 0.0);
  res.density_coefficients.assign(N * 4, 0.0);
  res.fukui_functions.assign(N * 2, 0.0);

  for (int b = 0; b < B; ++b) {
    res.energy[b] = h_tot_e(b);
    res.interaction_energy[b] = h_int_e(b);
  }
  for (int i = 0; i < N; ++i) res.per_atom_energy[i] = h_pa_e(i);

  if (m.has_polar) {
    auto h_el_e = Kokkos::create_mirror_view_and_copy(HostSpace(), out.elec_e_graph);
    auto h_le_e = Kokkos::create_mirror_view_and_copy(HostSpace(), out.le_graph);
    auto h_dip = Kokkos::create_mirror_view_and_copy(HostSpace(), out.dipole_graph);
    auto h_qt = Kokkos::create_mirror_view_and_copy(HostSpace(), out.q_tot);
    auto h_st = Kokkos::create_mirror_view_and_copy(HostSpace(), out.s_tot);
    auto h_fk = Kokkos::create_mirror_view_and_copy(HostSpace(), out.final_fukui);
    for (int b = 0; b < B; ++b) {
      res.electrostatic_energy[b] = h_el_e(b);
      res.electron_energy[b] = h_le_e(b);
      for (int d = 0; d < 3; ++d) res.dipole[3 * b + d] = h_dip(b, d);
    }
    for (int i = 0; i < N; ++i) {
      res.charges[i] = h_qt(i, 0);
      res.spins[i] = h_st(i, 0);
      for (int k = 0; k < 4; ++k) res.density_coefficients[4 * i + k] = h_qt(i, k);
      res.fukui_functions[2 * i + 0] = h_fk(i, 0);
      res.fukui_functions[2 * i + 1] = h_fk(i, 1);
    }
  }

  if (compute_forces) {
    auto h_dp = Kokkos::create_mirror_view_and_copy(HostSpace(), out.d_pos);
    auto h_ds = Kokkos::create_mirror_view_and_copy(HostSpace(), out.d_strain);
    res.forces.resize(N * 3);
    res.dEdstrain.resize(B * 6);
    res.virial.resize(B * 6);
    res.stress_ase_voigt.resize(B * 6, 0.0);
    for (int i = 0; i < N; ++i) {
      res.forces[3 * i + 0] = -h_dp(i, 0);
      res.forces[3 * i + 1] = -h_dp(i, 1);
      res.forces[3 * i + 2] = -h_dp(i, 2);
    }
    for (int b = 0; b < B; ++b) {
      for (int k = 0; k < 6; ++k) {
        res.dEdstrain[6 * b + k] = h_ds(b, k);
        res.virial[6 * b + k] = -h_ds(b, k);
      }
      const bool is_pbc = (g.pbcs[b][0] || g.pbcs[b][1] || g.pbcs[b][2]);
      if (is_pbc && g.volumes[b] > 1e-12) {
        const double inv_v = 1.0 / g.volumes[b];
        // ASE Voigt order: [xx, yy, zz, yz, xz, xy]
        res.stress_ase_voigt[6 * b + 0] = h_ds(b, 0) * inv_v;
        res.stress_ase_voigt[6 * b + 1] = h_ds(b, 1) * inv_v;
        res.stress_ase_voigt[6 * b + 2] = h_ds(b, 2) * inv_v;
        res.stress_ase_voigt[6 * b + 3] = h_ds(b, 5) * inv_v;
        res.stress_ase_voigt[6 * b + 4] = h_ds(b, 4) * inv_v;
        res.stress_ase_voigt[6 * b + 5] = h_ds(b, 3) * inv_v;
      }
    }
  }
  return res;
}

namespace {

CoreOutputs compute_core_impl(const Model& m, Workspace& ws, const PairSplineCache& pair_splines,
                              const BatchedGraph& g, const KSpaceGeometry& kg,
                              RView1D d_ta, RView1D d_tb, RView2D d_ef,
                              const SpeciesBuckets* sp_buckets, bool use_pair_splines,
                              bool compute_forces, bool compute_atom_virial,
                              double ms_neigh, double ms_kgeom) {
  const auto& pol = m.polar;

  static const int prof_lvl = [] {
    const char* e = std::getenv("MACE_POLAR_PROFILE");
    return e ? std::atoi(e) : 0;
  }();
  const bool do_prof = (prof_lvl >= 1);
  const bool do_prof2 = (prof_lvl >= 2);
  using Clock = std::chrono::steady_clock;
  auto tic = [&]() {
    if (do_prof) Kokkos::fence();
    return Clock::now();
  };
  auto toc_ms = [&](Clock::time_point t0) {
    if (do_prof) Kokkos::fence();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  auto t_all = tic();
  auto t0 = t_all;

  const int B = g.n_graphs;
  const int N = g.n_atoms;
  const int E = g.n_edges;
  const int n_local = g.n_local;
  const int n_own = (B == 1 && n_local >= 0 && n_local < N) ? n_local : N;
  const bool dist = (g.polar_comm != nullptr && g.polar_comm->num_ranks() > 1);
  const bool has_exch = (g.node_exchange != nullptr);
  const int N_out = has_exch ? n_own : N;
  const int NP = n_own;
  const int n_sig = m.has_polar ? static_cast<int>(pol.field_feature_widths.size()) : 0;
  const int field_dim = n_sig * 4;

  // Check whether an external electric field is active in distributed mode (consensus across all ranks)
  bool dist_has_efield = false;
  if (m.has_polar && dist && B > 0) {
    double ef_h[3] = {0.0, 0.0, 0.0};
    auto ef0 = Kokkos::subview(d_ef, 0, Kokkos::ALL);
    Kokkos::deep_copy(Kokkos::View<double*, HostSpace, Kokkos::MemoryUnmanaged>(ef_h, 3), ef0);
    double ef_norm2 = ef_h[0] * ef_h[0] + ef_h[1] * ef_h[1] + ef_h[2] * ef_h[2];
    g.polar_comm->allreduce_sum_host(&ef_norm2, 1);
    dist_has_efield = (ef_norm2 > 0.0);
  }

  // Empty-rank fast path: skip all node/edge kernels (N == 0) while still participating in
  // every exchange / PolarComm collective in exact lockstep so vacuum/slab runs never deadlock.
  if (N == 0) {
    CoreOutputs out;
    out.total_e_graph = ws.r1("mp:tot_e", B, true);
    out.per_atom_energy = ws.r1("mp:pa_e", 0, true);
    out.inter_e_graph = ws.r1("mp:inter_e", B, true);
    if (m.has_polar) {
      out.elec_e_graph = ws.r1("mp:elec_e", B, true);
      out.le_graph = ws.r1("mp:le_g", B, true);
      out.dipole_graph = ws.r2("mp:dip", B, 3, true);
      out.q_tot = ws.r2("mp:q_tot", 0, 4, true);
      out.s_tot = ws.r2("mp:s_tot", 0, 4, true);
      out.final_fukui = ws.r2("mp:fn_empty", 0, 2, true);
    }
    if (compute_forces) {
      out.d_pos = ws.r2("mp:d_pos", 0, 3, true);
      out.d_strain = ws.r2("mp:d_strain", B, 6, true);
      if (compute_atom_virial) out.atom_virial = ws.r2("mp:atom_v", 0, 6, true);
    }
    if (has_exch) {
      for (int li = 0; li < m.num_interactions - 1; ++li) {
        const int D = irrep_total_width(m.layers[li].product.linear.out);
        g.node_exchange->nodes_forward(ws.n2("mp:ex_z", 0, D));
      }
    }
    if (m.has_polar && dist) {
      double fk0[4] = {0.0, 0.0, 0.0, 0.0};
      g.polar_comm->allreduce_sum_host(fk0, 4);
      if (dist_has_efield) {
        double bary0[3] = {0.0, 0.0, 0.0};
        g.polar_comm->allreduce_sum_host(bary0, 3);
      }
      const int n_steps = pol.num_recursion_steps;
      for (int st = 0; st < n_steps; ++st) {
        gto_features_fwd(ws, RView2D(), RView2D(), g, kg, pol, compute_forces ? (st * 2 + 0) : -1);
        gto_features_fwd(ws, RView2D(), RView2D(), g, kg, pol, compute_forces ? (st * 2 + 1) : -1);
        double fks[4] = {0.0, 0.0, 0.0, 0.0};
        g.polar_comm->allreduce_sum_host(fks, 4);
      }
      gto_energy_fwd(ws, out.elec_e_graph, RView2D(), g, kg, pol);
      if (compute_forces) {
        gto_energy_bwd(ws, RView2D(), RView2D(), out.d_strain, RView2D(), g, kg, pol,
                       /*reuse_fwd_spec=*/true);
        for (int st = n_steps - 1; st >= 0; --st) {
          double gfs[2] = {0.0, 0.0};
          g.polar_comm->allreduce_sum_host(gfs, 2);
          if (dist_has_efield) {
            double dv0 = 0.0;
            g.polar_comm->allreduce_sum_host(&dv0, 1);
          }
          gto_features_bwd(ws, RView2D(), RView2D(), out.d_strain, RView2D(), RView2D(), g, kg, pol,
                           st * 2 + 0);
          gto_features_bwd(ws, RView2D(), RView2D(), out.d_strain, RView2D(), RView2D(), g, kg, pol,
                           st * 2 + 1);
        }
        double gf0[2] = {0.0, 0.0};
        g.polar_comm->allreduce_sum_host(gf0, 2);
      }
    }
    if (compute_forces && has_exch) {
      for (int li = m.num_interactions - 1; li >= 1; --li) {
        const int D = irrep_total_width(m.layers[li - 1].product.linear.out);
        g.node_exchange->nodes_reverse(ws.n2("mp:ex_z", 0, D));
      }
    }
    return out;
  }

  // =========================================================================
  // 1. Atomic energies + Initial node embedding + Edge geometry
  // =========================================================================
  RView1D e0_graph = ws.r1("mp:e0_g", B);
  {
    auto ae = m.atomic_energies;
    auto spec = g.species;
    auto aoff = kg.atom_offsets;
    const int tsz = graph_team_size(B);
    Kokkos::parallel_for(
        "mp::e0_sum", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int b = team.league_rank();
          const int a0 = aoff(b);
          const int a1 = aoff(b + 1);
          const int a1_own = (n_local >= 0 && a1 > n_local) ? n_local : a1;
          double s = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, a0, a1_own),
              [&](const int i, double& acc) { acc += ae(spec(i)); }, s);
          Kokkos::single(Kokkos::PerTeam(team), [&]() { e0_graph(b) = s; });
        });
  }

  IrrepsSpec init_spec;
  init_spec.groups.push_back({m.node_emb_dim, 0, 1});
  IrrepTensor node_feats = IrrepTensor::alloc(ws, "mp:nf_init", N, init_spec);
  {
    auto tbl = m.node_emb_table;
    auto spec = g.species;
    auto dst = node_feats.groups[0];
    const int C0 = m.node_emb_dim;
    Kokkos::parallel_for(
        "mp::node_emb", RangePolicy(0, N * C0), KOKKOS_LAMBDA(const int idx) {
          const int i = idx / C0;
          const int c = idx % C0;
          dst(i, c) = tbl(spec(i), c);
        });
  }

  RView1D node_es_acc = ws.r1("mp:node_es", N, true);
  auto active_tp_spline = [&](int li) -> const RadialSpline* {
    if (use_pair_splines && pair_splines.tp_w_splines[li].enabled) {
      return &pair_splines.tp_w_splines[li];
    }
    if (m.layers[li].tp_w_spline.enabled) return &m.layers[li].tp_w_spline;
    return nullptr;
  };
  auto active_dens_spline = [&](int li) -> const RadialSpline* {
    if (use_pair_splines && pair_splines.dens_splines[li].enabled) {
      return &pair_splines.dens_splines[li];
    }
    return nullptr;
  };

  bool need_bessel = false;
  for (int li = 0; li < m.num_interactions; ++li) {
    const auto& layer = m.layers[li];
    if (!active_tp_spline(li)) need_bessel = true;
    if (layer.has_density && !active_dens_spline(li)) need_bessel = true;
  }
  View2D bessel = need_bessel ? ws.n2("mp:bessel", E, m.num_bessel) : View2D();
  View1D cutoff = need_bessel ? ws.n1("mp:cutoff", E) : View1D();
  IView1D edge_pair = use_pair_splines ? ws.i1("mp:epair", E) : IView1D();
  IView2D pair_lut = use_pair_splines ? pair_splines.species_pair_lut : IView2D();
  View2D sh = ws.n2("mp:sh", E, 16);
  eval_edge_geometry(bessel, cutoff, sh, node_es_acc, edge_pair, pair_lut, g, m, need_bessel,
                     use_pair_splines);

  // =========================================================================
  // 2. MACE Backbone Interaction Layers
  // =========================================================================
  std::vector<IrrepTensor> node_feats_list;
  node_feats_list.reserve(m.num_interactions);
  std::vector<LayerForwardCache> layer_caches(m.num_interactions);

  RView2D q_a_raw, q_b_raw;
  if (m.has_polar) {
    q_a_raw = ws.r2("mp:qa_raw", NP, 4, true);
    q_b_raw = ws.r2("mp:qb_raw", NP, 4, true);
  }
  const bool post_cut = !m.apply_cutoff;
  const SpeciesBuckets* lbuckets = (sp_buckets && sp_buckets->n_nodes == N_out) ? sp_buckets : nullptr;

  for (int li = 0; li < m.num_interactions; ++li) {
    const auto& layer = m.layers[li];
    auto& lc = layer_caches[li];
    const std::string lp = "L" + std::to_string(li);
    lc.node_in = node_feats;

    const bool is_residual =
        (layer.kind == InteractionLayer::Kind::AgnosticResidual ||
         layer.kind == InteractionLayer::Kind::AgnosticDensityResidual ||
         layer.kind == InteractionLayer::Kind::AgnosticResidualNonLinear);
    const bool has_post_skip = !is_residual;

    // Residual skip connection sc = skip_tp(node_feats[0..N_out))
    IrrepTensor sc;
    if (is_residual && N_out > 0) {
      auto nf_sub = slice_nodes(node_feats, N_out);
      if (layer.has_species_skip_tp) {
        sc = IrrepTensor::alloc(ws, lp + ".sc", N_out, layer.species_skip_tp.out);
        species_equiv_linear_fwd(ws, sc, nf_sub, g.species, layer.species_skip_tp, false,
                                 lbuckets);
      } else {
        sc = IrrepTensor::alloc(ws, lp + ".sc", N_out, layer.skip_tp.out);
        equiv_linear_fwd(sc, nf_sub, layer.skip_tp, false);
      }
    }

    // node_up = linear_up(node_feats) (all N nodes so 1-hop ghost senders are available)
    auto node_up = IrrepTensor::alloc(ws, lp + ".up", N, layer.linear_up.out);
    equiv_linear_fwd(node_up, node_feats, layer.linear_up, false);
    lc.node_up = node_up;

    // node_res = linear_res(node_up[0..N_out)) (only for AgnosticResidualNonLinear)
    IrrepTensor node_res;
    if (layer.has_gate && N_out > 0) {
      node_res = IrrepTensor::alloc(ws, lp + ".res", N_out, layer.linear_res.out);
      equiv_linear_fwd(node_res, slice_nodes(node_up, N_out), layer.linear_res, false);
    }

    // Edge MLP: conv_tp_weights (skipped completely when 1D cubic Hermite spline is enabled!)
    const RadialSpline* tp_sp = active_tp_spline(li);
    if (!tp_sp && E > 0) {
      View2D tp_w_raw =
          layer.has_factored_edge_mlp
              ? factored_edge_mlp_fwd(ws, lp + ".tpw", bessel, g.edge_src, g.edge_dst, g.species,
                                      layer.conv_tp_weights, compute_forces ? &lc.tp_w_mlp : nullptr)
              : radial_mlp_fwd(ws, lp + ".tpw", bessel, layer.plain_tp_weights,
                               compute_forces ? &lc.tp_w_mlp : nullptr);
      View2D tp_w = tp_w_raw;
      if (post_cut) {
        tp_w = ws.n2(lp + ".tpw_c", E, layer.conv_tp.weight_numel);
        const int W = layer.conv_tp.weight_numel;
        Kokkos::parallel_for(
            "mp::tpw_cut", RangePolicy(0, E * W), KOKKOS_LAMBDA(const int idx) {
              const int e = idx / W;
              const int c = idx % W;
              tp_w(e, c) = tp_w_raw(e, c) * cutoff(e);
            });
      }
      lc.tp_w_raw = tp_w_raw;
      lc.tp_w = tp_w;
    }

    // Optional density_fn -> denom (only on N_out output nodes!)
    View1D denom;
    if (layer.has_density && N_out > 0) {
      const RadialSpline* dn_sp = active_dens_spline(li);
      View1D density = ws.n1(lp + ".rho", N_out);
      if (dn_sp) {
        auto dst_off = g.dst_offsets;
        auto dst_edges = g.dst_edges;
        auto edist = g.edge_dist;
        auto sp_c = dn_sp->coeff;
        const int sp_K = dn_sp->K;
        const double sp_inv_h = dn_sp->inv_h;
        const double sp_r_max = dn_sp->r_max;
        const bool sp_sqrt = dn_sp->sqrt_grid;
        const bool has_p = (dn_sp->n_pairs > 1);
        Kokkos::parallel_for(
            "mp::dens_scat_sp", RangePolicy(0, N_out), KOKKOS_LAMBDA(const int n) {
              Net acc = Net(0);
              const int k0 = dst_off(n), k1 = dst_off(n + 1);
              for (int k = k0; k < k1; ++k) {
                const int e = dst_edges(k);
                const double r = edist(e);
                const double u = sp_sqrt ? (Kokkos::sqrt(r > 0.0 ? (r / sp_r_max) : 0.0) * sp_inv_h)
                                         : (r * sp_inv_h);
                int ki = static_cast<int>(u);
                if (ki < 0) ki = 0;
                if (ki >= sp_K) ki = sp_K - 1;
                const int pidx = has_p ? edge_pair(e) : 0;
                const int row = pidx * sp_K + ki;
                const Net t = static_cast<Net>(u - static_cast<double>(ki));
                const Net c0 = sp_c(row, 0), c1 = sp_c(row, 1),
                          c2 = sp_c(row, 2), c3 = sp_c(row, 3);
                acc += ((c3 * t + c2) * t + c1) * t + c0;
              }
              density(n) = acc;
            });
      } else {
        View2D dens_raw =
            (E > 0)
                ? (layer.has_factored_edge_mlp
                       ? factored_edge_mlp_fwd(ws, lp + ".dens", bessel, g.edge_src, g.edge_dst,
                                               g.species, layer.density_fn,
                                               compute_forces ? &lc.dens_mlp : nullptr)
                       : radial_mlp_fwd(ws, lp + ".dens", bessel, layer.plain_density_fn,
                                        compute_forces ? &lc.dens_mlp : nullptr))
                : View2D();
        lc.dens_raw = dens_raw;

        auto dst_off = g.dst_offsets;
        auto dst_edges = g.dst_edges;
        Kokkos::parallel_for(
            "mp::dens_scat", RangePolicy(0, N_out), KOKKOS_LAMBDA(const int n) {
              Net acc = Net(0);
              const int k0 = dst_off(n), k1 = dst_off(n + 1);
              for (int k = k0; k < k1; ++k) {
                const int e = dst_edges(k);
                const Net z = dens_raw(e, 0);
                const Net th = Kokkos::tanh(z * z);
                acc += post_cut ? (th * cutoff(e)) : th;
              }
              density(n) = acc;
            });
      }
      denom = ws.n1(lp + ".denom", N_out);
      {
        const Net alpha = static_cast<Net>(layer.alpha);
        const Net beta = static_cast<Net>(layer.beta);
        Kokkos::parallel_for(
            "mp::denom", RangePolicy(0, N_out), KOKKOS_LAMBDA(const int n) {
              denom(n) = density(n) * beta + alpha;
            });
      }
      lc.denom = denom;
    }

    // conv_tp + scatter -> msg_for_sym -> sym_contraction -> product.linear (ONLY on N_out nodes!)
    const bool need_halo = (has_exch && li < m.num_interactions - 1);
    auto nf_next = IrrepTensor::alloc(ws, lp + ".nf", need_halo ? N : N_out, layer.product.linear.out);
    auto nf_out = slice_nodes(nf_next, N_out);

    if (N_out > 0) {
      auto tp0 = do_prof2 ? tic() : t0;
      auto msg_conv = IrrepTensor::alloc(ws, lp + ".mconv", N_out, layer.conv_tp.out);
      if (tp_sp) {
        conv_tp_scatter_fwd_spline(msg_conv, node_up, sh, g.edge_dist, g.edge_src, g.dst_offsets,
                                   g.dst_edges, layer.conv_tp, *tp_sp, edge_pair);
      } else {
        conv_tp_scatter_fwd(msg_conv, node_up, sh, lc.tp_w, g.edge_src, g.dst_offsets, g.dst_edges,
                            layer.conv_tp);
      }
      if (do_prof2) std::cerr << "  [P2] L" << li << " conv_fwd=" << toc_ms(tp0) << " ms\n";

      IrrepTensor msg_for_sym;
      if (layer.fused_lin1_into_skip) {
        if (layer.has_species_skip_tp) {
          msg_for_sym = IrrepTensor::alloc(ws, lp + ".mskip", N_out, layer.species_skip_tp.out);
          species_equiv_linear_fwd(ws, msg_for_sym, msg_conv, g.species, layer.species_skip_tp,
                                   false, lbuckets);
        } else {
          msg_for_sym = IrrepTensor::alloc(ws, lp + ".mskip", N_out, layer.skip_tp.out);
          equiv_linear_fwd(msg_for_sym, msg_conv, layer.skip_tp, false);
        }
      } else {
        const bool fuse_inv_avg =
            (!layer.has_gate && !layer.has_density && layer.linear_1.biases.empty());
        const Net lin1_alpha =
            fuse_inv_avg ? static_cast<Net>(1.0 / layer.avg_num_neighbors) : Net(1);
        auto msg_lin1 = IrrepTensor::alloc(ws, lp + ".mlin1", N_out, layer.linear_1.out);
        equiv_linear_fwd(msg_lin1, msg_conv, layer.linear_1, false, lin1_alpha);
        lc.msg_lin1 = msg_lin1;

        if (layer.has_gate) {
          auto msg_pre_gate = IrrepTensor::alloc(ws, lp + ".mpg", N_out, layer.linear_1.out);
          for (int grp = 0; grp < msg_lin1.spec.num_groups(); ++grp) {
            auto ml = msg_lin1.groups[grp];
            auto nr = node_res.groups[grp];
            auto mp = msg_pre_gate.groups[grp];
            const int dim = msg_lin1.spec.groups[grp].dim();
            const int mul = msg_lin1.spec.groups[grp].mul;
            Kokkos::parallel_for(
                "mp::norm_res", RangePolicy(0, N_out * dim * mul), KOKKOS_LAMBDA(const int idx) {
                  const int c = idx % mul;
                  const int row = idx / mul;
                  const int n = row / dim;
                  mp(row, c) = ml(row, c) / denom(n) + nr(row, c);
                });
          }
          lc.msg_pre_gate = msg_pre_gate;

          auto msg_gated = IrrepTensor::alloc(ws, lp + ".mgate", N_out, layer.gate.out);
          gate_fwd(msg_gated, msg_pre_gate, layer.gate);

          msg_for_sym = IrrepTensor::alloc(ws, lp + ".mlin2", N_out, layer.linear_2.out);
          equiv_linear_fwd(msg_for_sym, msg_gated, layer.linear_2, false);
        } else {
          IrrepTensor msg_norm = msg_lin1;
          if (layer.has_density) {
            msg_norm = IrrepTensor::alloc(ws, lp + ".mnorm", N_out, layer.linear_1.out);
            for (int grp = 0; grp < msg_lin1.spec.num_groups(); ++grp) {
              auto ml = msg_lin1.groups[grp];
              auto mn = msg_norm.groups[grp];
              const int dim = msg_lin1.spec.groups[grp].dim();
              const int mul = msg_lin1.spec.groups[grp].mul;
              Kokkos::parallel_for(
                  "mp::norm_dens", RangePolicy(0, N_out * dim * mul), KOKKOS_LAMBDA(const int idx) {
                    const int c = idx % mul;
                    const int row = idx / mul;
                    const int n = row / dim;
                    mn(row, c) = ml(row, c) / denom(n);
                  });
            }
          } else if (!fuse_inv_avg) {
            msg_norm = IrrepTensor::alloc(ws, lp + ".mnorm", N_out, layer.linear_1.out);
            const Net inv_avg = static_cast<Net>(1.0 / layer.avg_num_neighbors);
            for (int grp = 0; grp < msg_lin1.spec.num_groups(); ++grp) {
              auto ml = msg_lin1.groups[grp];
              auto mn = msg_norm.groups[grp];
              const int R = static_cast<int>(ml.extent(0));
              const int C = static_cast<int>(ml.extent(1));
              Kokkos::parallel_for(
                  "mp::norm_avg", RangePolicy(0, R * C), KOKKOS_LAMBDA(const int idx) {
                    const int r = idx / C;
                    const int c = idx % C;
                    mn(r, c) = ml(r, c) * inv_avg;
                  });
            }
          }

          if (has_post_skip) {
            if (layer.has_species_skip_tp) {
              msg_for_sym = IrrepTensor::alloc(ws, lp + ".mskip", N_out, layer.species_skip_tp.out);
              species_equiv_linear_fwd(ws, msg_for_sym, msg_norm, g.species, layer.species_skip_tp,
                                       false, lbuckets);
            } else {
              msg_for_sym = IrrepTensor::alloc(ws, lp + ".mskip", N_out, layer.skip_tp.out);
              equiv_linear_fwd(msg_for_sym, msg_norm, layer.skip_tp, false);
            }
          } else {
            msg_for_sym = msg_norm;
          }
        }
      }
      lc.msg_for_sym = msg_for_sym;

      // Product basis: sym_contraction + linear + sc
      auto ts0 = do_prof2 ? tic() : t0;
      auto sc_out = IrrepTensor::alloc(ws, lp + ".scout", N_out, layer.product.irreps_out);
      sym_contraction_fwd(sc_out, msg_for_sym, g.species, layer.product);
      if (do_prof2) std::cerr << "  [P2] L" << li << " sym_fwd=" << toc_ms(ts0) << " ms\n";

      equiv_linear_fwd(nf_out, sc_out, layer.product.linear, false);
      if (layer.product.use_sc && is_residual) add_irrep_tensors(nf_out, sc);

      // Energy readout (only on N_out nodes)
      auto ro_out = readout_fwd(ws, lp + ".ro", nf_out, layer.readout,
                                compute_forces ? &lc.ro_cache : nullptr);
      {
        auto re = ro_out.groups[0];
        Kokkos::parallel_for(
            "mp::acc_es", RangePolicy(0, N_out), KOKKOS_LAMBDA(const int n) {
              node_es_acc(n) += static_cast<Real>(re(n, 0));
            });
      }

      // Spin-charge density source head (PolarMACE only; strictly on NP = n_own owned nodes!)
      if (layer.has_lr_source && NP > 0) {
        auto lr_out = IrrepTensor::alloc(ws, lp + ".lrs", NP, layer.lr_source.out);
        equiv_linear_fwd(lr_out, slice_nodes(nf_out, NP), layer.lr_source, false);
        auto g0 = lr_out.groups[0];
        auto g1 = lr_out.groups[1];
        auto g2 = lr_out.groups[2];
        auto g3 = lr_out.groups[3];
        const bool zc = layer.lr_zero_charges;
        Kokkos::parallel_for(
            "mp::acc_q", RangePolicy(0, NP), KOKKOS_LAMBDA(const int n) {
              if (!zc) q_a_raw(n, 0) += static_cast<Real>(g0(n, 0));
              q_a_raw(n, 1) += static_cast<Real>(g1(n * 3 + 0, 0));
              q_a_raw(n, 2) += static_cast<Real>(g1(n * 3 + 1, 0));
              q_a_raw(n, 3) += static_cast<Real>(g1(n * 3 + 2, 0));
              q_b_raw(n, 0) += static_cast<Real>(g2(n, 0));
              q_b_raw(n, 1) += static_cast<Real>(g3(n * 3 + 0, 0));
              q_b_raw(n, 2) += static_cast<Real>(g3(n * 3 + 1, 0));
              q_b_raw(n, 3) += static_cast<Real>(g3(n * 3 + 2, 0));
            });
      }
    }

    // 1-cutoff mode exchange: halo-exchange owned node_feats -> 1-hop ghosts before next layer!
    if (need_halo) {
      irrep_nodes_forward(ws, nf_next, n_own, g.node_exchange);
    }

    node_feats = nf_next;
    node_feats_list.push_back(nf_out);
  }

  // Scale-shift interaction energy per graph + per-atom short-range energy (zero-atomic!)
  RView1D inter_e_graph = ws.r1("mp:inter_e", B);
  RView1D per_atom_energy = ws.r1("mp:pa_e", N, m.has_polar && n_own < N);
  {
    auto ae = m.atomic_energies;
    auto scale_sp = m.scale_per_species;
    auto shift_sp = m.shift_per_species;
    auto spec = g.species;
    auto aoff = kg.atom_offsets;
    const int tsz = graph_team_size(B);
    Kokkos::parallel_for(
        "mp::inter_e", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int b = team.league_rank();
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const int a1_own = (n_local >= 0 && a1 > n_local) ? n_local : a1;
          double s = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, a0, a1),
              [&](const int n, double& acc) {
                if (n < a1_own) {
                  const int sp = spec(n);
                  const double ie = scale_sp(sp) * node_es_acc(n) + shift_sp(sp);
                  per_atom_energy(n) = static_cast<Real>(ae(sp) + ie);
                  acc += ie;
                } else {
                  per_atom_energy(n) = Real(0);
                }
              },
              s);
          Kokkos::single(Kokkos::PerTeam(team), [&]() { inter_e_graph(b) = s; });
        });
  }

  const double ms_bb_fwd = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();

  // =========================================================================
  // 3..6. Polar Block (only when m.has_polar)
  // =========================================================================
  IrrepTensor features_mixed;
  ReadoutCache fukui0_ro_cache;
  EquilCache equil0;
  RView2D q_a, q_b, q_a_0, q_b_0, q_tot, s_tot, final_fukui, dipole_graph;
  RView1D le_graph, elec_e_graph;
  IrrepTensor pot_ir, le_q_up, le_v_up;
  SparseUvuCache le_dotq_cache, le_dotv_cache;
  MLPCache le_mlp_cache;
  std::vector<StepForwardCache> step_caches;

  RView1D total_e_graph = ws.r1("mp:tot_e", B);

  if (!m.has_polar) {
    Kokkos::parallel_for(
        "mp::tot_e_np", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
          total_e_graph(b) = e0_graph(b) + inter_e_graph(b);
        });
  } else {
    // Polar Block runs strictly on NP = n_own owned atoms (ZERO ghost compute!)
    features_mixed = IrrepTensor::alloc(ws, "mp:fmix", NP, pol.feature_mixer[0].out, true);
    if (NP > 0) {
      for (int li = 0; li < m.num_interactions; ++li) {
        equiv_linear_fwd(features_mixed, slice_nodes(node_feats_list[li], NP),
                         pol.feature_mixer[li], true);
      }
    }

    auto fukui0_ir =
        (NP > 0) ? readout_fwd(ws, "mp:fukui0", slice_nodes(node_feats_list.back(), NP),
                               pol.fukui_source_map, compute_forces ? &fukui0_ro_cache : nullptr)
                 : IrrepTensor::alloc(ws, "mp:fukui0", 0, pol.fukui_source_map.linear_2.out);

    q_a = ws.r2("mp:qa_0", NP, 4);
    q_b = ws.r2("mp:qb_0", NP, 4);
    fukui_equilibrate_fwd(ws, "mp:eq0", q_a, q_b, q_a_raw, q_b_raw, fukui0_ir.groups[0], g,
                          kg.atom_offsets, d_ta, d_tb, equil0);

    q_a_0 = q_a;
    q_b_0 = q_b;

    RView2D barycenter = ws.r2("mp:bary", B, 3, true);
    if (dist) {
      if (dist_has_efield) {
        double b_h[3] = {0.0, 0.0, 0.0};
        if (n_own > 0) {
          RView1D d_b3 = ws.r1("mp:bary_red", 3);
          auto pos = g.positions;
          const int tsz = graph_team_size(1);
          Kokkos::parallel_for(
              "mp::bary_red", TeamPolicy(1, tsz),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                Sum3D s;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, 0, n_own),
                    [&](const int i, Sum3D& loc) {
                      loc.v[0] += pos(i, 0);
                      loc.v[1] += pos(i, 1);
                      loc.v[2] += pos(i, 2);
                    },
                    s);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  d_b3(0) = s.v[0];
                  d_b3(1) = s.v[1];
                  d_b3(2) = s.v[2];
                });
              });
          Kokkos::deep_copy(Kokkos::View<double*, HostSpace, Kokkos::MemoryUnmanaged>(b_h, 3), d_b3);
        }
        g.polar_comm->allreduce_sum_host(b_h, 3);
        const int ng = g.polar_comm->global_n_atoms();
        const double inv = (ng > 0) ? (1.0 / static_cast<double>(ng)) : 0.0;
        const double bx = b_h[0] * inv, by = b_h[1] * inv, bz = b_h[2] * inv;
        Kokkos::parallel_for(
            "mp::bary_set", RangePolicy(0, 1), KOKKOS_LAMBDA(int) {
              barycenter(0, 0) = bx;
              barycenter(0, 1) = by;
              barycenter(0, 2) = bz;
            });
      }
    } else {
      auto aoff = kg.atom_offsets;
      auto pos = g.positions;
      const int tsz = graph_team_size(B);
      Kokkos::parallel_for(
          "mp::bary", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const int b = team.league_rank();
            const int a0 = aoff(b), a1 = aoff(b + 1);
            Sum3D s;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, a0, a1),
                [&](const int i, Sum3D& loc) {
                  loc.v[0] += pos(i, 0);
                  loc.v[1] += pos(i, 1);
                  loc.v[2] += pos(i, 2);
                },
                s);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
              const double inv = (a1 > a0) ? (1.0 / static_cast<double>(a1 - a0)) : 0.0;
              barycenter(b, 0) = s.v[0] * inv;
              barycenter(b, 1) = s.v[1] * inv;
              barycenter(b, 2) = s.v[2] * inv;
            });
          });
    }

    const int n_steps = pol.num_recursion_steps;
    step_caches.resize(n_steps);
    pot_ir = IrrepTensor::alloc(ws, "mp:pot_init", NP, pol.potential_irreps, true);
    final_fukui = equil0.f_norm;

    for (int st = 0; st < n_steps; ++st) {
      const auto& fu = pol.field_updates[st];
      auto& sc = step_caches[st];
      const std::string sp = "S" + std::to_string(st);
      sc.q_a_in = q_a;
      sc.q_b_in = q_b;

      RView2D fa = ws.r2(sp + ".fa", NP, field_dim);
      RView2D fb = ws.r2(sp + ".fb", NP, field_dim);
      gto_features_fwd(ws, fa, q_a, g, kg, pol, compute_forces ? (st * 2 + 0) : -1);
      gto_features_fwd(ws, fb, q_b, g, kg, pol, compute_forces ? (st * 2 + 1) : -1);

      RView2D qa_pre = ws.r2(sp + ".qa_pre", NP, 4);
      RView2D qb_pre = ws.r2(sp + ".qb_pre", NP, 4);
      View2D upd_fk;

      if (NP > 0) {
        {
          auto pos = g.positions;
          auto batch = g.batch;
          auto ext_m = pol.d_external_field_matrix;
          auto norms = pol.d_field_feature_norms;
          Kokkos::parallel_for(
              "mp::ext_norm", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
                const int b = batch(i);
                const double ex = d_ef(b, 0), ey = d_ef(b, 1), ez = d_ef(b, 2);
                const double v_disp = (pos(i, 0) - barycenter(b, 0)) * ex +
                                      (pos(i, 1) - barycenter(b, 1)) * ey +
                                      (pos(i, 2) - barycenter(b, 2)) * ez;
                const double nf[4] = {v_disp, ez, ex, ey};
                for (int d = 0; d < field_dim; ++d) {
                  double he = 0.0;
                  for (int f = 0; f < 4; ++f) he += ext_m(d, f) * nf[f];
                  he *= 0.5;
                  const double inv_n = 1.0 / norms(d);
                  fa(i, d) = (fa(i, d) + he) * inv_n;
                  fb(i, d) = (fb(i, d) + he) * inv_n;
                }
              });
        }

        pot_ir = IrrepTensor::alloc(ws, sp + ".pot_ir", NP, pol.potential_irreps);
        pack_pot_to_ir(pot_ir, fa, fb, n_sig);
        sc.pot_ir = pot_ir;

        auto q_ir = IrrepTensor::alloc(ws, sp + ".q_ir", NP, pol.charges_irreps);
        pack_charges_to_ir(q_ir, q_a, q_b);
        sc.q_ir = q_ir;

        auto mixed = IrrepTensor::alloc(ws, sp + ".mix", NP, fu.pe_node_feats.out);
        equiv_linear_fwd(mixed, pot_ir, fu.pe_potential, false);
        equiv_linear_fwd(mixed, features_mixed, fu.pe_node_feats, true);
        equiv_linear_fwd(mixed, q_ir, fu.pe_charge, true);
        sc.mixed_feats = mixed;

        auto invar_ir = IrrepTensor::alloc(ws, sp + ".invar", NP, fu.dot_products.out);
        sparse_uvu_tp_fwd(ws, sp + ".dot", invar_ir, features_mixed, mixed, fu.dot_products,
                          compute_forces ? &sc.dot_cache : nullptr);

        const int C = fu.dot_products.out.groups[0].mul;
        View2D cat_in = ws.n2(sp + ".cat", NP, 2 * C);
        {
          auto inv_g = invar_ir.groups[0];
          auto stbl = fu.source_emb_table;
          auto spec = g.species;
          Kokkos::parallel_for(
              "mp::fu_cat", RangePolicy(0, NP * C), KOKKOS_LAMBDA(const int idx) {
                const int n = idx / C;
                const int c = idx % C;
                cat_in(n, c) = inv_g(n, c);
                cat_in(n, C + c) = stbl(spec(n), c);
              });
        }

        View2D nonlin_out = radial_mlp_fwd(ws, sp + ".mlp", cat_in, fu.nonlinearity,
                                           compute_forces ? &sc.nonlin_mlp : nullptr);
        sc.nonlin_out = nonlin_out;

        IrrepTensor nonlin_ir;
        nonlin_ir.n_nodes = NP;
        nonlin_ir.spec = fu.tp_out.in2;
        nonlin_ir.groups = {nonlin_out};

        auto new_feats = IrrepTensor::alloc(ws, sp + ".newf", NP, fu.tp_out.out);
        sparse_uvu_tp_fwd(ws, sp + ".tpo", new_feats, features_mixed, nonlin_ir, fu.tp_out,
                          compute_forces ? &sc.tpo_cache : nullptr);

        auto upd_out = readout_fwd(ws, sp + ".ro", new_feats, fu.readout,
                                   compute_forces ? &sc.ro_cache : nullptr);
        upd_fk = upd_out.groups[4];
        {
          auto g0 = upd_out.groups[0];
          auto g1 = upd_out.groups[1];
          auto g2 = upd_out.groups[2];
          auto g3 = upd_out.groups[3];
          Kokkos::parallel_for(
              "mp::add_dq", RangePolicy(0, NP), KOKKOS_LAMBDA(const int n) {
                qa_pre(n, 0) = q_a(n, 0) + static_cast<Real>(g0(n, 0));
                qa_pre(n, 1) = q_a(n, 1) + static_cast<Real>(g1(n * 3 + 0, 0));
                qa_pre(n, 2) = q_a(n, 2) + static_cast<Real>(g1(n * 3 + 1, 0));
                qa_pre(n, 3) = q_a(n, 3) + static_cast<Real>(g1(n * 3 + 2, 0));
                qb_pre(n, 0) = q_b(n, 0) + static_cast<Real>(g2(n, 0));
                qb_pre(n, 1) = q_b(n, 1) + static_cast<Real>(g3(n * 3 + 0, 0));
                qb_pre(n, 2) = q_b(n, 2) + static_cast<Real>(g3(n * 3 + 1, 0));
                qb_pre(n, 3) = q_b(n, 3) + static_cast<Real>(g3(n * 3 + 2, 0));
              });
        }
      } else {
        upd_fk = ws.n2(sp + ".updfk", 0, 2);
      }

      RView2D qa_next = ws.r2(sp + ".qa_out", NP, 4);
      RView2D qb_next = ws.r2(sp + ".qb_out", NP, 4);
      fukui_equilibrate_fwd(ws, sp + ".eq", qa_next, qb_next, qa_pre, qb_pre, upd_fk,
                            g, kg.atom_offsets, d_ta, d_tb, sc.equil);
      q_a = qa_next;
      q_b = qb_next;
      final_fukui = sc.equil.f_norm;
    }

    le_graph = ws.r1("mp:le_g", B, true);
    View2D le_node;
    if (pol.add_local_electron_energy && NP > 0) {
      const auto& le = pol.local_electron_energy;
      RView2D qa_sum = ws.r2("mp:le_qas", NP, 4);
      RView2D qb_sum = ws.r2("mp:le_qbs", NP, 4);
      Kokkos::parallel_for(
          "mp::le_qsum", RangePolicy(0, NP * 4), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / 4, k = idx % 4;
            qa_sum(n, k) = q_a(n, k) + q_a_0(n, k);
            qb_sum(n, k) = q_b(n, k) + q_b_0(n, k);
          });
      auto q_sum_ir = IrrepTensor::alloc(ws, "mp:le_qir", NP, pol.charges_irreps);
      pack_charges_to_ir(q_sum_ir, qa_sum, qb_sum);

      le_q_up = IrrepTensor::alloc(ws, "mp:le_qup", NP, le.linear_up_q.out);
      equiv_linear_fwd(le_q_up, q_sum_ir, le.linear_up_q, false);

      le_v_up = IrrepTensor::alloc(ws, "mp:le_vup", NP, le.linear_up_v.out);
      equiv_linear_fwd(le_v_up, pot_ir, le.linear_up_v, false);

      auto nf_last_p = slice_nodes(node_feats_list.back(), NP);
      auto dq_ir = IrrepTensor::alloc(ws, "mp:le_dq", NP, le.dot_products_q.out);
      sparse_uvu_tp_fwd(ws, "mp:le_dotq", dq_ir, nf_last_p, le_q_up, le.dot_products_q,
                        compute_forces ? &le_dotq_cache : nullptr);

      auto dv_ir = IrrepTensor::alloc(ws, "mp:le_dv", NP, le.dot_products_v.out);
      sparse_uvu_tp_fwd(ws, "mp:le_dotv", dv_ir, nf_last_p, le_v_up, le.dot_products_v,
                        compute_forces ? &le_dotv_cache : nullptr);

      const int C = le.dot_products_q.out.groups[0].mul;
      View2D le_cat = ws.n2("mp:le_cat", NP, 2 * C);
      {
        auto gq = dq_ir.groups[0];
        auto gv = dv_ir.groups[0];
        Kokkos::parallel_for(
            "mp::le_cat", RangePolicy(0, NP * C), KOKKOS_LAMBDA(const int idx) {
              const int n = idx / C, c = idx % C;
              le_cat(n, c) = gq(n, c);
              le_cat(n, C + c) = gv(n, c);
            });
      }
      le_node = radial_mlp_fwd(ws, "mp:le_mlp", le_cat, le.mlp,
                               compute_forces ? &le_mlp_cache : nullptr);
      auto aoff = kg.atom_offsets;
      const int tsz = graph_team_size(B);
      Kokkos::parallel_for(
          "mp::le_sum", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const int b = team.league_rank();
            const int a0 = aoff(b), a1 = aoff(b + 1);
            double s = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, a0, a1),
                [&](const int n, double& acc) { acc += static_cast<Real>(le_node(n, 0)); }, s);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { le_graph(b) = s; });
          });
    }

    q_tot = ws.r2("mp:q_tot", NP, 4);
    s_tot = ws.r2("mp:s_tot", NP, 4);
    if (NP > 0) Kokkos::parallel_for(
        "mp::qs_tot", RangePolicy(0, NP * 4), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / 4, k = idx % 4;
          q_tot(n, k) = q_a(n, k) + q_b(n, k);
          s_tot(n, k) = q_a(n, k) - q_b(n, k);
        });

    elec_e_graph = ws.r1("mp:elec_e", B, true);
    gto_energy_fwd(ws, elec_e_graph, q_tot, g, kg, pol, per_atom_energy);

    dipole_graph = ws.r2("mp:dip", B, 3, true);
    if (NP > 0) {
      auto pos = g.positions;
      auto aoff = kg.atom_offsets;
      const int tsz = graph_team_size(B);
      Kokkos::parallel_for(
          "mp::dipole", TeamPolicy(B * 3, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const int lr = team.league_rank();
            const int b = lr / 3;
            const int d = lr % 3;
            const int qk = (d == 0) ? 3 : ((d == 1) ? 1 : 2);
            const int a0 = aoff(b), a1 = aoff(b + 1);
            double s = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, a0, a1),
                [&](const int i, double& acc) { acc += q_tot(i, 0) * pos(i, d) + q_tot(i, qk); }, s);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { dipole_graph(b, d) = s; });
          });
    }

    Kokkos::parallel_for(
        "mp::tot_e", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
          const double ext_e = d_ef(b, 0) * dipole_graph(b, 0) +
                               d_ef(b, 1) * dipole_graph(b, 1) +
                               d_ef(b, 2) * dipole_graph(b, 2);
          total_e_graph(b) = e0_graph(b) + inter_e_graph(b) + le_graph(b) + elec_e_graph(b) + ext_e;
        });

    // Fold local electron + external-field dipole energy into owned per_atom_energy
    // (electrostatic per-atom share E_kspace/N_global - E_self_i was folded in gto_energy_fwd).
    if (NP > 0) {
      auto pos = g.positions;
      auto batch = g.batch;
      const bool has_le = pol.add_local_electron_energy;
      Kokkos::parallel_for(
          "mp::pa_e_pol", RangePolicy(0, NP), KOKKOS_LAMBDA(const int n) {
            const int b = batch(n);
            double de = has_le ? static_cast<double>(le_node(n, 0)) : 0.0;
            de += d_ef(b, 0) * (q_tot(n, 0) * pos(n, 0) + q_tot(n, 3)) +
                  d_ef(b, 1) * (q_tot(n, 0) * pos(n, 1) + q_tot(n, 1)) +
                  d_ef(b, 2) * (q_tot(n, 0) * pos(n, 2) + q_tot(n, 2));
            per_atom_energy(n) += static_cast<Real>(de);
          });
    }
  }

  // =========================================================================
  // 7. Complete Exact Analytic Backward Pass (if compute_forces)
  // =========================================================================
  const double ms_pol_fwd = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();
  double ms_pol_bwd = 0.0, ms_bb_bwd = 0.0;
  RView2D d_pos, d_strain, atom_virial;

  if (compute_forces) {
    d_pos = ws.r2("mp:d_pos", N, 3, true);
    d_strain = ws.r2("mp:d_strain", B, 6, true);
    if (compute_atom_virial) atom_virial = ws.r2("mp:atom_v", N, 6, E == 0);
    // Allocate accumulated gradients on node_feats_list[li] (N_out nodes!)
    std::vector<IrrepTensor> d_nf_list(m.num_interactions);
    for (int li = 0; li < m.num_interactions; ++li) {
      d_nf_list[li] = IrrepTensor::alloc(ws, "mp:dnf_" + std::to_string(li), N_out,
                                         node_feats_list[li].spec, true);
    }

    RView2D d_qa_raw, d_qb_raw;
    IrrepTensor d_lrs_ir;

    if (m.has_polar) {
      RView2D d_qa = ws.r2("mp:d_qa", NP, 4, true);
      RView2D d_qb = ws.r2("mp:d_qb", NP, 4, true);
      RView2D d_qa_0 = ws.r2("mp:d_qa_0", NP, 4, true);
      RView2D d_qb_0 = ws.r2("mp:d_qb_0", NP, 4, true);
      RView2D d_qtot = ws.r2("mp:d_qtot", NP, 4, true);

      // 7.1 Coulomb energy backward (reuses global spec_q from gto_energy_fwd in smooth-PME!)
      gto_energy_bwd(ws, d_qtot, d_pos, d_strain, q_tot, g, kg, pol, /*reuse_fwd_spec=*/true);

      // 7.2 External field . dipole backward (owned atoms only)
      if (NP > 0) {
        auto pos = g.positions;
        auto batch = g.batch;
        auto is_pbc = kg.graph_is_pbc;
        Kokkos::parallel_for(
            "mp::ext_dip_bwd", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
              const int b = batch(i);
              const double ex = d_ef(b, 0), ey = d_ef(b, 1), ez = d_ef(b, 2);
              d_qtot(i, 0) += ex * pos(i, 0) + ey * pos(i, 1) + ez * pos(i, 2);
              d_qtot(i, 1) += ey;
              d_qtot(i, 2) += ez;
              d_qtot(i, 3) += ex;
              const double qi = q_tot(i, 0);
              const double fx = qi * ex, fy = qi * ey, fz = qi * ez;
              d_pos(i, 0) += fx;
              d_pos(i, 1) += fy;
              d_pos(i, 2) += fz;
              if (is_pbc(b) && (ex != 0.0 || ey != 0.0 || ez != 0.0)) {
                Kokkos::atomic_add(&d_strain(b, 0), static_cast<Real>(fx * pos(i, 0)));
                Kokkos::atomic_add(&d_strain(b, 1), static_cast<Real>(fy * pos(i, 1)));
                Kokkos::atomic_add(&d_strain(b, 2), static_cast<Real>(fz * pos(i, 2)));
                Kokkos::atomic_add(&d_strain(b, 3), static_cast<Real>(0.5 * (fx * pos(i, 1) + fy * pos(i, 0))));
                Kokkos::atomic_add(&d_strain(b, 4), static_cast<Real>(0.5 * (fx * pos(i, 2) + fz * pos(i, 0))));
                Kokkos::atomic_add(&d_strain(b, 5), static_cast<Real>(0.5 * (fy * pos(i, 2) + fz * pos(i, 1))));
              }
            });
      }

      if (NP > 0) Kokkos::parallel_for(
          "mp::split_dqtot", RangePolicy(0, NP * 4), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / 4, k = idx % 4;
            d_qa(n, k) = d_qtot(n, k);
            d_qb(n, k) = d_qtot(n, k);
          });

      auto d_fmix = IrrepTensor::alloc(ws, "mp:dfmix", NP, features_mixed.spec, true);

      // 7.3 Local electron energy backward (strictly on NP owned atoms)
      auto d_pot_last = IrrepTensor::alloc(ws, "mp:dpot_last", NP, pol.potential_irreps, true);
      if (pol.add_local_electron_energy && NP > 0) {
        const auto& le = pol.local_electron_energy;
        View2D d_le_node = ws.n2("mp:dle_node", NP, 1);
        Kokkos::deep_copy(ExecSpace(), d_le_node, Net(1));
        View2D d_le_cat = radial_mlp_bwd(ws, "mp:dle_mlp", d_le_node, le.mlp, le_mlp_cache);

        const int C = le.dot_products_q.out.groups[0].mul;
        auto d_dq_ir = IrrepTensor::alloc(ws, "mp:dle_dq", NP, le.dot_products_q.out);
        auto d_dv_ir = IrrepTensor::alloc(ws, "mp:dle_dv", NP, le.dot_products_v.out);
        {
          auto gq = d_dq_ir.groups[0];
          auto gv = d_dv_ir.groups[0];
          Kokkos::parallel_for(
              "mp::le_uncat", RangePolicy(0, NP * C), KOKKOS_LAMBDA(const int idx) {
                const int n = idx / C, c = idx % C;
                gq(n, c) = d_le_cat(n, c);
                gv(n, c) = d_le_cat(n, C + c);
              });
        }

        auto d_nf_last_p = slice_nodes(d_nf_list.back(), NP);
        auto nf_last_p = slice_nodes(node_feats_list.back(), NP);

        auto d_q_up = IrrepTensor::alloc(ws, "mp:dle_dqup", NP, le_q_up.spec, true);
        sparse_uvu_tp_bwd(ws, "mp:dle_dotq", d_nf_last_p, d_q_up, d_dq_ir,
                          nf_last_p, le_q_up, le.dot_products_q, true, false,
                          &le_dotq_cache);

        auto d_v_up = IrrepTensor::alloc(ws, "mp:dle_dvup", NP, le_v_up.spec, true);
        sparse_uvu_tp_bwd(ws, "mp:dle_dotv", d_nf_last_p, d_v_up, d_dv_ir,
                          nf_last_p, le_v_up, le.dot_products_v, true, false,
                          &le_dotv_cache);

        auto d_qsum_ir = IrrepTensor::alloc(ws, "mp:dle_dqsum", NP, pol.charges_irreps);
        equiv_linear_bwd(d_qsum_ir, d_q_up, le.linear_up_q, false);
        unpack_charges_grad_acc(d_qa, d_qb, d_qsum_ir);
        unpack_charges_grad_acc(d_qa_0, d_qb_0, d_qsum_ir);

        equiv_linear_bwd(d_pot_last, d_v_up, le.linear_up_v, true);
      }

      // 7.4 Polar recursion backward (shared Workspace prefix "BS" across steps!)
      const int n_steps = pol.num_recursion_steps;
      for (int st = n_steps - 1; st >= 0; --st) {
        const auto& fu = pol.field_updates[st];
        const auto& sc = step_caches[st];
        const std::string sp = "BS";

        RView2D d_qa_pre = ws.r2(sp + ".dqa_pre", NP, 4);
        RView2D d_qb_pre = ws.r2(sp + ".dqb_pre", NP, 4);
        auto d_upd_out = IrrepTensor::alloc(ws, sp + ".dupd", NP, fu.readout.linear_2.out);
        fukui_equilibrate_bwd(ws, d_qa_pre, d_qb_pre, d_upd_out.groups[4], d_qa, d_qb, g,
                              kg.atom_offsets, sc.equil);

        RView2D d_fa = ws.r2(sp + ".dfa", NP, field_dim);
        RView2D d_fb = ws.r2(sp + ".dfb", NP, field_dim);
        RView1D d_vdisp = ws.r1(sp + ".dvdisp", NP);
        IrrepTensor d_q_ir;

        if (NP > 0) {
          pack_charges_to_ir(d_upd_out, d_qa_pre, d_qb_pre);

          auto d_new_feats = IrrepTensor::alloc(ws, sp + ".dnewf", NP, fu.tp_out.out);
          readout_bwd(ws, sp + ".ro", d_new_feats, d_upd_out, fu.readout, sc.ro_cache, false);

          IrrepTensor nonlin_ir;
          nonlin_ir.n_nodes = NP;
          nonlin_ir.spec = fu.tp_out.in2;
          nonlin_ir.groups = {sc.nonlin_out};
          auto d_nonlin_ir = IrrepTensor::alloc(ws, sp + ".dnonl", NP, fu.tp_out.in2);
          sparse_uvu_tp_bwd(ws, sp + ".tpo", d_fmix, d_nonlin_ir, d_new_feats, features_mixed,
                            nonlin_ir, fu.tp_out, true, false, &sc.tpo_cache);

          View2D d_cat = radial_mlp_bwd(ws, sp + ".mlp", d_nonlin_ir.groups[0], fu.nonlinearity,
                                        sc.nonlin_mlp);
          const int C = fu.dot_products.out.groups[0].mul;
          auto d_invar_ir = IrrepTensor::alloc(ws, sp + ".dinvar", NP, fu.dot_products.out);
          {
            auto dst = d_invar_ir.groups[0];
            Kokkos::parallel_for(
                "mp::fu_uncat", RangePolicy(0, NP * C), KOKKOS_LAMBDA(const int idx) {
                  const int n = idx / C, c = idx % C;
                  dst(n, c) = d_cat(n, c);
                });
          }

          auto d_mixed = IrrepTensor::alloc(ws, sp + ".dmix", NP, sc.mixed_feats.spec);
          sparse_uvu_tp_bwd(ws, sp + ".dot", d_fmix, d_mixed, d_invar_ir, features_mixed,
                            sc.mixed_feats, fu.dot_products, true, false, &sc.dot_cache);

          equiv_linear_bwd(d_fmix, d_mixed, fu.pe_node_feats, true);

          d_q_ir = IrrepTensor::alloc(ws, sp + ".dqir", NP, pol.charges_irreps);
          equiv_linear_bwd(d_q_ir, d_mixed, fu.pe_charge, false);

          auto d_pot_ir = IrrepTensor::alloc(ws, sp + ".dpot", NP, pol.potential_irreps);
          equiv_linear_bwd(d_pot_ir, d_mixed, fu.pe_potential, false);
          if (st == n_steps - 1) {
            add_irrep_tensors(d_pot_ir, d_pot_last);
          }

          unpack_pot_grad(d_fa, d_fb, d_pot_ir, n_sig, false);

          {
            auto norms = pol.d_field_feature_norms;
            auto ext_m = pol.d_external_field_matrix;
            Kokkos::parallel_for(
                "mp::ext_unnorm", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
                  double dv = 0.0;
                  for (int d = 0; d < field_dim; ++d) {
                    const double inv_n = 1.0 / norms(d);
                    d_fa(i, d) *= inv_n;
                    d_fb(i, d) *= inv_n;
                    dv += 0.5 * (d_fa(i, d) + d_fb(i, d)) * ext_m(d, 0);
                  }
                  d_vdisp(i) = dv;
                });
          }
        }
        if (dist) {
          if (dist_has_efield) {
            double sum_dv_h = 0.0;
            const int tsz = graph_team_size(1);
            if (n_own > 0) {
              RView1D d_sdv = ws.r1("mp:sdv_red", 1);
              Kokkos::parallel_for(
                  "mp::ext_bary_red", TeamPolicy(1, tsz),
                  KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                    double s = 0.0;
                    Kokkos::parallel_reduce(
                        Kokkos::TeamThreadRange(team, 0, n_own),
                        [&](const int i, double& acc) { acc += d_vdisp(i); }, s);
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { d_sdv(0) = s; });
                  });
              Kokkos::deep_copy(Kokkos::View<double*, HostSpace, Kokkos::MemoryUnmanaged>(&sum_dv_h, 1), d_sdv);
            }
            g.polar_comm->allreduce_sum_host(&sum_dv_h, 1);
            const int ng = g.polar_comm->global_n_atoms();
            const double mean_dv = (ng > 0) ? (sum_dv_h / static_cast<double>(ng)) : 0.0;
            if (n_own > 0) {
              auto pos = g.positions;
              auto is_pbc = kg.graph_is_pbc;
              Kokkos::parallel_for(
                  "mp::ext_bary_bwd_dist", TeamPolicy(1, tsz),
                  KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                    const double ex = d_ef(0, 0), ey = d_ef(0, 1), ez = d_ef(0, 2);
                    const bool pbc_b = (is_pbc(0) != 0);
                    Sum6D st;
                    Kokkos::parallel_reduce(
                        Kokkos::TeamThreadRange(team, 0, n_own),
                        [&](const int i, Sum6D& loc) {
                          const double c = d_vdisp(i) - mean_dv;
                          const double fx = c * ex, fy = c * ey, fz = c * ez;
                          d_pos(i, 0) += fx;
                          d_pos(i, 1) += fy;
                          d_pos(i, 2) += fz;
                          if (pbc_b) {
                            loc.v[0] += fx * pos(i, 0);
                            loc.v[1] += fy * pos(i, 1);
                            loc.v[2] += fz * pos(i, 2);
                            loc.v[3] += 0.5 * (fx * pos(i, 1) + fy * pos(i, 0));
                            loc.v[4] += 0.5 * (fx * pos(i, 2) + fz * pos(i, 0));
                            loc.v[5] += 0.5 * (fy * pos(i, 2) + fz * pos(i, 1));
                          }
                        },
                        st);
                    if (pbc_b) {
                      Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        for (int k = 0; k < 6; ++k) d_strain(0, k) += st.v[k];
                      });
                    }
                  });
            }
          }
        } else if (NP > 0) {
          auto aoff = kg.atom_offsets;
          auto pos = g.positions;
          auto is_pbc = kg.graph_is_pbc;
          const int tsz = graph_team_size(B);
          Kokkos::parallel_for(
              "mp::ext_bary_bwd", TeamPolicy(B, tsz), KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int b = team.league_rank();
                const double ex = d_ef(b, 0), ey = d_ef(b, 1), ez = d_ef(b, 2);
                if (ex == 0.0 && ey == 0.0 && ez == 0.0) return;
                const int a0 = aoff(b), a1 = aoff(b + 1);
                double sum_dv = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, a0, a1),
                    [&](const int i, double& acc) { acc += d_vdisp(i); }, sum_dv);
                const double mean_dv = (a1 > a0) ? (sum_dv / static_cast<double>(a1 - a0)) : 0.0;
                const bool pbc_b = (is_pbc(b) != 0);
                Sum6D st;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, a0, a1),
                    [&](const int i, Sum6D& loc) {
                      const double c = d_vdisp(i) - mean_dv;
                      const double fx = c * ex, fy = c * ey, fz = c * ez;
                      d_pos(i, 0) += fx;
                      d_pos(i, 1) += fy;
                      d_pos(i, 2) += fz;
                      if (pbc_b) {
                        loc.v[0] += fx * pos(i, 0);
                        loc.v[1] += fy * pos(i, 1);
                        loc.v[2] += fz * pos(i, 2);
                        loc.v[3] += 0.5 * (fx * pos(i, 1) + fy * pos(i, 0));
                        loc.v[4] += 0.5 * (fx * pos(i, 2) + fz * pos(i, 0));
                        loc.v[5] += 0.5 * (fy * pos(i, 2) + fz * pos(i, 1));
                      }
                    },
                    st);
                if (pbc_b) {
                  Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    for (int k = 0; k < 6; ++k) d_strain(b, k) += st.v[k];
                  });
                }
              });
        }

        if (NP > 0) unpack_charges_grad_acc(d_qa_pre, d_qb_pre, d_q_ir);
        gto_features_bwd(ws, d_qa_pre, d_pos, d_strain, d_fa, sc.q_a_in, g, kg, pol, st * 2 + 0);
        gto_features_bwd(ws, d_qb_pre, d_pos, d_strain, d_fb, sc.q_b_in, g, kg, pol, st * 2 + 1);

        d_qa = d_qa_pre;
        d_qb = d_qb_pre;
      }

      // 7.5 Initial Fukui equilibration & feature_mixer backward
      if (NP > 0) Kokkos::parallel_for(
          "mp::add_dq0", RangePolicy(0, NP * 4), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / 4, k = idx % 4;
            d_qa(n, k) += d_qa_0(n, k);
            d_qb(n, k) += d_qb_0(n, k);
          });

      d_qa_raw = ws.r2("mp:d_qa_raw", NP, 4);
      d_qb_raw = ws.r2("mp:d_qb_raw", NP, 4);
      auto d_fukui0_ir = IrrepTensor::alloc(ws, "mp:dfukui0", NP, pol.fukui_source_map.linear_2.out);
      fukui_equilibrate_bwd(ws, d_qa_raw, d_qb_raw, d_fukui0_ir.groups[0], d_qa, d_qb, g,
                            kg.atom_offsets, equil0);

      if (NP > 0) {
        auto d_nf_last_p = slice_nodes(d_nf_list.back(), NP);
        readout_bwd(ws, "mp:bfukui0", d_nf_last_p, d_fukui0_ir, pol.fukui_source_map,
                    fukui0_ro_cache, true);

        for (int li = 0; li < m.num_interactions; ++li) {
          auto d_nf_li_p = slice_nodes(d_nf_list[li], NP);
          equiv_linear_bwd(d_nf_li_p, d_fmix, pol.feature_mixer[li], true);
        }

        d_lrs_ir = IrrepTensor::alloc(ws, "mp:dlrs", NP, pol.charges_irreps);
        pack_charges_to_ir(d_lrs_ir, d_qa_raw, d_qb_raw);
      }
    }

    // 7.6 Backward through MACE Backbone layers (reverse order!)
    if (do_prof) { ms_pol_bwd = toc_ms(t0); t0 = tic(); }
    View2D d_bessel = need_bessel ? ws.n2("mp:d_bessel", E, m.num_bessel, true) : View2D();
    View1D d_cutoff = need_bessel ? ws.n1("mp:d_cutoff", E, true) : View1D();
    RView1D d_edge_dr = ws.r1("mp:d_edr", E, true);
    View2D d_sh = ws.n2("mp:d_sh", E, 16, true);

    IrrepTensor d_nf_carry;
    for (int li = m.num_interactions - 1; li >= 0; --li) {
      const auto& layer = m.layers[li];
      const auto& lc = layer_caches[li];
      const std::string lp = "BL";

      const bool is_residual =
          (layer.kind == InteractionLayer::Kind::AgnosticResidual ||
           layer.kind == InteractionLayer::Kind::AgnosticDensityResidual ||
           layer.kind == InteractionLayer::Kind::AgnosticResidualNonLinear);
      const bool has_post_skip = !is_residual;

      auto d_nf = d_nf_list[li];
      if (li < m.num_interactions - 1 && N_out > 0) {
        add_irrep_tensors(d_nf, slice_nodes(d_nf_carry, N_out));
      }

      const bool need_d_up = (li > 0);
      IrrepTensor d_node_up;
      if (need_d_up) d_node_up = IrrepTensor::alloc(ws, lp + ".dup", N, layer.linear_up.out, false);
      IrrepTensor d_msg_pg;

      if (N_out > 0) {
        // 1) Energy readout backward (dE/d(node_es_i) = scale_per_species[spec(n)])
        auto d_ro_out = IrrepTensor::alloc(
            ws, lp + ".dro", N_out,
            layer.readout.type == ReadoutBlock::Type::Linear ? layer.readout.linear.out
                                                             : layer.readout.linear_2.out);
        {
          auto dro0 = d_ro_out.groups[0];
          auto scale_sp = m.scale_per_species;
          auto spec = g.species;
          Kokkos::parallel_for(
              "mp::dro_scale", RangePolicy(0, N_out), KOKKOS_LAMBDA(const int n) {
                dro0(n, 0) = (n_local < 0 || n < n_local) ? static_cast<Net>(scale_sp(spec(n))) : Net(0);
              });
        }
        readout_bwd(ws, lp + ".ro", d_nf, d_ro_out, layer.readout, lc.ro_cache, true);

        // 2) lr_source backward (PolarMACE only; strictly on NP = n_own owned nodes!)
        if (layer.has_lr_source && NP > 0) {
          auto d_nf_p = slice_nodes(d_nf, NP);
          if (layer.lr_zero_charges) {
            auto d_lrs_mod = IrrepTensor::alloc(ws, lp + ".dlrsm", NP, pol.charges_irreps);
            pack_charges_to_ir(d_lrs_mod, d_qa_raw, d_qb_raw);
            Kokkos::deep_copy(ExecSpace(), d_lrs_mod.groups[0], Net(0));
            equiv_linear_bwd(d_nf_p, d_lrs_mod, layer.lr_source, true);
          } else {
            equiv_linear_bwd(d_nf_p, d_lrs_ir, layer.lr_source, true);
          }
        }

        // 3) Product basis backward: nf = prod.linear(sc_out) + (sc if use_sc)
        auto d_sc_out = IrrepTensor::alloc(ws, lp + ".dscout", N_out, layer.product.linear.in);
        equiv_linear_bwd(d_sc_out, d_nf, layer.product.linear, false);

        auto d_msg_for_sym = IrrepTensor::alloc(ws, lp + ".dmsym", N_out, lc.msg_for_sym.spec);
        auto tsb = do_prof2 ? tic() : t0;
        sym_contraction_bwd(d_msg_for_sym, d_sc_out, lc.msg_for_sym, g.species, layer.product);
        if (do_prof2) std::cerr << "  [P2] L" << li << " sym_bwd=" << toc_ms(tsb) << " ms\n";

        // 4) Interaction post-conv backward -> d_msg_lin1 (and d_msg_pg if has_gate)
        IrrepTensor d_msg_lin1 = IrrepTensor::alloc(ws, lp + ".dmlin1", N_out, layer.linear_1.out);

        auto run_density_bwd = [&](const IrrepTensor& d_norm_out) {
          View1D d_denom = ws.n1(lp + ".ddenom", N_out, true);
          auto denom = lc.denom;
          for (int grp = 0; grp < d_norm_out.spec.num_groups(); ++grp) {
            auto dpg = d_norm_out.groups[grp];
            auto dml = d_msg_lin1.groups[grp];
            auto ml = lc.msg_lin1.groups[grp];
            const int dim = d_norm_out.spec.groups[grp].dim();
            const int mul = d_norm_out.spec.groups[grp].mul;
            const int total_c = dim * mul;
            Kokkos::parallel_for(
                "mp::norm_bwd", TeamPolicy(N_out, kWarpSize),
                KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                  const int n = team.league_rank();
                  const Net inv_d = Net(1) / denom(n);
                  const Net inv_d2 = inv_d * inv_d;
                  Net acc = Net(0);
                  Kokkos::parallel_reduce(
                      Kokkos::TeamThreadRange(team, total_c),
                      [&](const int idx, Net& loc) {
                        const int m_i = idx / mul;
                        const int c = idx % mul;
                        const int row = n * dim + m_i;
                        const Net g_val = dpg(row, c);
                        dml(row, c) = g_val * inv_d;
                        loc -= g_val * ml(row, c) * inv_d2;
                      },
                      acc);
                  Kokkos::single(Kokkos::PerTeam(team), [&]() { d_denom(n) += acc; });
                });
          }

          if (E == 0) return;
          const RadialSpline* dn_sp = active_dens_spline(li);
          if (dn_sp) {
            const Net beta = static_cast<Net>(layer.beta);
            auto dst = g.edge_dst;
            auto edist = g.edge_dist;
            auto sp_c = dn_sp->coeff;
            const int sp_K = dn_sp->K;
            const double sp_inv_h = dn_sp->inv_h;
            const double sp_r_max = dn_sp->r_max;
            const bool sp_sqrt = dn_sp->sqrt_grid;
            const bool has_p = (dn_sp->n_pairs > 1);
            Kokkos::parallel_for(
                "mp::dens_bwd_sp", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
                  const int d_i = dst(e);
                  if (d_i >= N_out) return;
                  const Net g_rho = d_denom(d_i) * beta;
                  const double r = edist(e);
                  double u;
                  Net inv_h_eff;
                  if (sp_sqrt) {
                    const double u_sqrt = Kokkos::sqrt(r > 0.0 ? (r / sp_r_max) : 0.0);
                    u = u_sqrt * sp_inv_h;
                    const double u_safe = (u_sqrt > 1e-12) ? u_sqrt : 1e-12;
                    inv_h_eff = static_cast<Net>(sp_inv_h * 0.5 / (sp_r_max * u_safe));
                  } else {
                    u = r * sp_inv_h;
                    inv_h_eff = static_cast<Net>(sp_inv_h);
                  }
                  int ki = static_cast<int>(u);
                  if (ki < 0) ki = 0;
                  if (ki >= sp_K) ki = sp_K - 1;
                  const int pidx = has_p ? edge_pair(e) : 0;
                  const int row = pidx * sp_K + ki;
                  const Net t = static_cast<Net>(u - static_cast<double>(ki));
                  const Net c1 = sp_c(row, 1), c2 = sp_c(row, 2), c3 = sp_c(row, 3);
                  const Net df_dr = ((Net(3) * c3 * t + Net(2) * c2) * t + c1) * inv_h_eff;
                  d_edge_dr(e) += static_cast<Real>(g_rho * df_dr);
                });
          } else {
            View2D d_dens_raw = ws.n2(lp + ".ddraw", E, 1);
            {
              const Net beta = static_cast<Net>(layer.beta);
              auto dst = g.edge_dst;
              auto draw = lc.dens_raw;
              Kokkos::parallel_for(
                  "mp::dens_bwd", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
                    const int d_i = dst(e);
                    if (d_i >= N_out) {
                      d_dens_raw(e, 0) = Net(0);
                      return;
                    }
                    const Net g_rho = d_denom(d_i) * beta;
                    const Net z = draw(e, 0);
                    const Net th = Kokkos::tanh(z * z);
                    if (post_cut) d_cutoff(e) += g_rho * th;
                    const Net cfac = post_cut ? cutoff(e) : Net(1);
                    d_dens_raw(e, 0) = g_rho * cfac * (Net(1) - th * th) * Net(2) * z;
                  });
            }
            View2D d_bes_dens =
                layer.has_factored_edge_mlp
                    ? factored_edge_mlp_bwd(ws, lp + ".bdens", d_dens_raw, layer.density_fn, lc.dens_mlp)
                    : radial_mlp_bwd(ws, lp + ".bdens", d_dens_raw, layer.plain_density_fn, lc.dens_mlp);
            const int nb = m.num_bessel;
            Kokkos::parallel_for(
                "mp::acc_dbes1", RangePolicy(0, E * nb), KOKKOS_LAMBDA(const int idx) {
                  const int e = idx / nb, k = idx % nb;
                  d_bessel(e, k) += d_bes_dens(e, k);
                });
          }
        };

        auto d_msg_conv = IrrepTensor::alloc(ws, lp + ".dmconv", N_out, layer.linear_1.in);
        if (layer.fused_lin1_into_skip) {
          if (layer.has_species_skip_tp) {
            species_equiv_linear_bwd(ws, d_msg_conv, d_msg_for_sym, g.species,
                                     layer.species_skip_tp, false, lbuckets);
          } else {
            equiv_linear_bwd(d_msg_conv, d_msg_for_sym, layer.skip_tp, false);
          }
        } else {
          const bool fuse_inv_avg =
              (!layer.has_gate && !layer.has_density && layer.linear_1.biases.empty());
          const Net lin1_alpha =
              fuse_inv_avg ? static_cast<Net>(1.0 / layer.avg_num_neighbors) : Net(1);

          if (layer.has_gate) {
            auto d_msg_gated = IrrepTensor::alloc(ws, lp + ".dmgate", N_out, layer.linear_2.in);
            equiv_linear_bwd(d_msg_gated, d_msg_for_sym, layer.linear_2, false);

            d_msg_pg = IrrepTensor::alloc(ws, lp + ".dmpg", N_out, layer.gate.in);
            gate_bwd(d_msg_pg, d_msg_gated, lc.msg_pre_gate, layer.gate);

            run_density_bwd(d_msg_pg);
          } else {
            IrrepTensor d_msg_norm;
            if (has_post_skip) {
              d_msg_norm = IrrepTensor::alloc(ws, lp + ".dmnorm", N_out, layer.linear_1.out);
              if (layer.has_species_skip_tp) {
                species_equiv_linear_bwd(ws, d_msg_norm, d_msg_for_sym, g.species,
                                         layer.species_skip_tp, false, lbuckets);
              } else {
                equiv_linear_bwd(d_msg_norm, d_msg_for_sym, layer.skip_tp, false);
              }
            } else {
              d_msg_norm = d_msg_for_sym;
            }

            if (layer.has_density) {
              run_density_bwd(d_msg_norm);
            } else if (fuse_inv_avg) {
              d_msg_lin1 = d_msg_norm;
            } else {
              const Net inv_avg = static_cast<Net>(1.0 / layer.avg_num_neighbors);
              for (int grp = 0; grp < d_msg_norm.spec.num_groups(); ++grp) {
                auto dmn = d_msg_norm.groups[grp];
                auto dml = d_msg_lin1.groups[grp];
                const int R = static_cast<int>(dmn.extent(0));
                const int C = static_cast<int>(dmn.extent(1));
                Kokkos::parallel_for(
                    "mp::norm_avg_bwd", RangePolicy(0, R * C), KOKKOS_LAMBDA(const int idx) {
                      const int r = idx / C;
                      const int c = idx % C;
                      dml(r, c) = dmn(r, c) * inv_avg;
                    });
              }
            }
          }

          // linear_1 backward -> conv_tp_scatter backward
          equiv_linear_bwd(d_msg_conv, d_msg_lin1, layer.linear_1, false, lin1_alpha);
        }

        auto tcb = do_prof2 ? tic() : t0;
        const RadialSpline* tp_sp = active_tp_spline(li);
        if (tp_sp) {
          conv_tp_scatter_bwd_spline(d_node_up, d_sh, d_edge_dr, d_msg_conv, lc.node_up, sh,
                                     g.edge_dist, g.edge_src, g.edge_dst, g.src_offsets,
                                     g.dst_offsets, g.dst_edges,
                                     layer.conv_tp, *tp_sp, need_d_up, edge_pair);
        } else if (E > 0) {
          View2D d_tp_w = ws.n2(lp + ".dtpw", E, layer.conv_tp.weight_numel, N_out < N);
          conv_tp_scatter_bwd(d_node_up, d_sh, d_tp_w, d_msg_conv, lc.node_up, sh, lc.tp_w,
                              g.edge_src, g.edge_dst, g.src_offsets, g.dst_offsets, g.dst_edges,
                              layer.conv_tp, need_d_up);

          View2D d_tp_w_raw = d_tp_w;
          if (post_cut) {
            d_tp_w_raw = ws.n2(lp + ".dtpwr", E, layer.conv_tp.weight_numel);
            const int W = layer.conv_tp.weight_numel;
            auto tpw_r = lc.tp_w_raw;
            Kokkos::parallel_for(
                "mp::tpw_cut_bwd", TeamPolicy(E, kWarpSize),
                KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                  const int e = team.league_rank();
                  const Net cut = cutoff(e);
                  Net dc = Net(0);
                  Kokkos::parallel_reduce(
                      Kokkos::TeamThreadRange(team, W),
                      [&](const int c, Net& local) {
                        const Net gw = d_tp_w(e, c);
                        d_tp_w_raw(e, c) = gw * cut;
                        local += gw * tpw_r(e, c);
                      },
                      dc);
                  Kokkos::single(Kokkos::PerTeam(team), [&]() { d_cutoff(e) += dc; });
                });
          }
          View2D d_bes_tpw =
              layer.has_factored_edge_mlp
                  ? factored_edge_mlp_bwd(ws, lp + ".btpw", d_tp_w_raw, layer.conv_tp_weights,
                                          lc.tp_w_mlp)
                  : radial_mlp_bwd(ws, lp + ".btpw", d_tp_w_raw, layer.plain_tp_weights, lc.tp_w_mlp);
          const int nb = m.num_bessel;
          Kokkos::parallel_for(
              "mp::acc_dbes2", RangePolicy(0, E * nb), KOKKOS_LAMBDA(const int idx) {
                const int e = idx / nb, k = idx % nb;
                d_bessel(e, k) += d_bes_tpw(e, k);
              });
        }
        if (do_prof2) std::cerr << "  [P2] L" << li << " conv_bwd=" << toc_ms(tcb) << " ms\n";
      }

      // Propagate to previous layer's node_feats (only needed for li > 0)
      if (li > 0) {
        if (layer.has_gate && N_out > 0) {
          auto d_up_sub = slice_nodes(d_node_up, N_out);
          equiv_linear_bwd(d_up_sub, d_msg_pg, layer.linear_res, true);
        }
        d_nf_carry = IrrepTensor::alloc(ws, lp + ".dcarry", N, lc.node_in.spec);
        equiv_linear_bwd(d_nf_carry, d_node_up, layer.linear_up, false);
        if (layer.product.use_sc && is_residual && N_out > 0) {
          auto d_carry_sub = slice_nodes(d_nf_carry, N_out);
          if (layer.has_species_skip_tp) {
            species_equiv_linear_bwd(ws, d_carry_sub, d_nf, g.species, layer.species_skip_tp, true,
                                     lbuckets);
          } else {
            equiv_linear_bwd(d_carry_sub, d_nf, layer.skip_tp, true);
          }
        }
        // 1-cutoff mode exchange: reverse-sum ghost gradients back to owning ranks!
        if (has_exch) {
          irrep_nodes_reverse(ws, d_nf_carry, n_own, g.node_exchange);
        }
      }
    }

    // 7.7 Edge geometry backward (d_bessel, d_cutoff, d_edge_dr, d_sh, ZBL -> d_pos, d_strain, atom_virial)
    auto teg = do_prof2 ? tic() : t0;
    RView2D d_strain_pol;
    if (m.has_polar && compute_atom_virial && N > 0) {
      d_strain_pol = ws.r2("mp:ds_pol", B, 6);
      Kokkos::deep_copy(ExecSpace(), d_strain_pol, d_strain);
    }
    bwd_edge_geometry(ws, d_pos, d_strain, atom_virial, d_bessel, d_cutoff, d_edge_dr, d_sh, g, kg, m,
                      need_bessel);
    if (m.has_polar && compute_atom_virial && n_own > 0) {
      auto batch = g.batch;
      auto aoff = kg.atom_offsets;
      Kokkos::parallel_for(
          "mp::atom_v_pol", RangePolicy(0, n_own), KOKKOS_LAMBDA(const int n) {
            const int b = batch(n);
            const int na_b = aoff(b + 1) - aoff(b);
            if (na_b > 0) {
              const double inv_na = 1.0 / double(na_b);
              for (int k = 0; k < 6; ++k)
                atom_virial(n, k) += static_cast<Real>(static_cast<double>(d_strain_pol(b, k)) * inv_na);
            }
          });
    }
    if (do_prof2) std::cerr << "  [P2] edge_geom_bwd=" << toc_ms(teg) << " ms\n";
    if (do_prof) ms_bb_bwd = toc_ms(t0);
  }
  if (do_prof) {
    const double ms_tot = ms_neigh + ms_kgeom + toc_ms(t_all);
    std::cerr << std::fixed << std::setprecision(2)
              << "[PROFILE] N=" << N << " E=" << E << " K=" << kg.n_k
              << " | total=" << ms_tot << " ms"
              << " (neigh=" << ms_neigh << " kgeom=" << ms_kgeom
              << " bb_fwd=" << ms_bb_fwd << " pol_fwd=" << ms_pol_fwd
              << " pol_bwd=" << ms_pol_bwd << " bb_bwd=" << ms_bb_bwd << ")\n";
  }

  CoreOutputs out;
  out.total_e_graph = total_e_graph;
  out.per_atom_energy = per_atom_energy;
  out.inter_e_graph = inter_e_graph;
  out.elec_e_graph = elec_e_graph;
  out.le_graph = le_graph;
  out.dipole_graph = dipole_graph;
  out.q_tot = q_tot;
  out.s_tot = s_tot;
  out.final_fukui = final_fukui;
  out.d_pos = d_pos;
  out.d_strain = d_strain;
  out.atom_virial = atom_virial;
  return out;
}

}  // namespace

}  // namespace mace_polar
