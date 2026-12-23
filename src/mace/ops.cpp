#include "mace_polar/ops.hpp"
#include "sym_coupled_cg.hpp"
#include "mace_polar/gemm.hpp"

#include <cmath>
#include <stdexcept>

namespace mace_polar {

namespace {

KOKKOS_INLINE_FUNCTION Net sigmoid_fn(Net x) {
  return Net(1) / (Net(1) + Kokkos::exp(-x));
}

KOKKOS_INLINE_FUNCTION Net silu_fn(Net x) {
  return x * sigmoid_fn(x);
}

KOKKOS_INLINE_FUNCTION Net d_silu_fn(Net x) {
  const Net s = sigmoid_fn(x);
  return s * (Net(1) + x * (Net(1) - s));
}

KOKKOS_INLINE_FUNCTION Net d_sigmoid_fn(Net x) {
  const Net s = sigmoid_fn(x);
  return s * (Net(1) - s);
}

void layer_norm_fwd(View2D y, View1D mean_out, View1D invstd_out, View2D x, View1D gamma,
                    View1D beta, Net eps) {
  const int N = static_cast<int>(x.extent(0));
  const int D = static_cast<int>(x.extent(1));
  if (N == 0) return;
  Kokkos::parallel_for(
      "mp::ln_fwd", TeamPolicy(N, kWarpSize),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int i = team.league_rank();
        Net sum = Net(0);
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, D),
            [&](const int j, Net& acc) { acc += x(i, j); }, sum);
        const Net mean = sum / static_cast<Net>(D);
        Net vsum = Net(0);
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, D),
            [&](const int j, Net& acc) {
              const Net d = x(i, j) - mean;
              acc += d * d;
            },
            vsum);
        const Net invstd = Net(1) / Kokkos::sqrt(vsum / static_cast<Net>(D) + eps);
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
          if (mean_out.extent(0) > 0) mean_out(i) = mean;
          if (invstd_out.extent(0) > 0) invstd_out(i) = invstd;
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D), [&](const int j) {
          y(i, j) = (x(i, j) - mean) * invstd * gamma(j) + beta(j);
        });
      });
}

void layer_norm_bwd(View2D dx, View2D dy, View2D x, View1D mean_in, View1D invstd_in, View1D gamma) {
  const int N = static_cast<int>(x.extent(0));
  const int D = static_cast<int>(x.extent(1));
  if (N == 0) return;
  struct Pair2 {
    Net a = Net(0), b = Net(0);
    KOKKOS_INLINE_FUNCTION void operator+=(const Pair2& o) { a += o.a; b += o.b; }
  };
  Kokkos::parallel_for(
      "mp::ln_bwd", TeamPolicy(N, kWarpSize),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int i = team.league_rank();
        const Net mean = mean_in(i);
        const Net invstd = invstd_in(i);
        Pair2 sums;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, D),
            [&](const int j, Pair2& acc) {
              const Net g = dy(i, j) * gamma(j);
              const Net xhat = (x(i, j) - mean) * invstd;
              acc.a += g;
              acc.b += g * xhat;
            },
            sums);
        const Net invD = Net(1) / static_cast<Net>(D);
        const Net mg = sums.a * invD;
        const Net mgx = sums.b * invD;
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D), [&](const int j) {
          const Net g = dy(i, j) * gamma(j);
          const Net xhat = (x(i, j) - mean) * invstd;
          dx(i, j) = invstd * (g - mg - xhat * mgx);
        });
      });
}

void silu_fwd(View2D y, View2D x, Net cst = Net(1)) {
  const int N = static_cast<int>(x.extent(0));
  const int D = static_cast<int>(x.extent(1));
  if (N == 0 || D == 0) return;
  Kokkos::parallel_for(
      "mp::silu_fwd", RangePolicy(0, N * D), KOKKOS_LAMBDA(const int idx) {
        const int i = idx / D;
        const int j = idx % D;
        y(i, j) = cst * silu_fn(x(i, j));
      });
}

void silu_bwd(View2D dx, View2D dy, View2D x, Net cst = Net(1)) {
  const int N = static_cast<int>(x.extent(0));
  const int D = static_cast<int>(x.extent(1));
  if (N == 0 || D == 0) return;
  Kokkos::parallel_for(
      "mp::silu_bwd", RangePolicy(0, N * D), KOKKOS_LAMBDA(const int idx) {
        const int i = idx / D;
        const int j = idx % D;
        dx(i, j) = dy(i, j) * cst * d_silu_fn(x(i, j));
      });
}

View2D run_mlp_layers_fwd(Workspace& ws, const std::string& pfx, View2D cur,
                          const std::vector<MLPLayer>& layers, MLPCache* cache) {
  const int N = static_cast<int>(cur.extent(0));
  if (cache) {
    cache->pre_acts.assign(layers.size(), View2D());
    cache->ln_mean.assign(layers.size(), View1D());
    cache->ln_invstd.assign(layers.size(), View1D());
  }
  for (std::size_t li = 0; li < layers.size(); ++li) {
    const auto& layer = layers[li];
    const std::string tag = pfx + ".s" + std::to_string(li);
    if (layer.type == MLPLayer::Type::Linear) {
      View2D nxt = ws.n2(tag, N, layer.out_dim);
      linear_fwd(nxt, cur, layer.weight, Net(0));
      if (layer.has_bias) add_bias_rows(nxt, layer.bias);
      cur = nxt;
    } else if (layer.type == MLPLayer::Type::LayerNorm) {
      if (cache) {
        cache->pre_acts[li] = cur;
        cache->ln_mean[li] = ws.n1(tag + ".m", N);
        cache->ln_invstd[li] = ws.n1(tag + ".s", N);
      }
      View2D nxt = ws.n2(tag, N, layer.out_dim);
      layer_norm_fwd(nxt, cache ? cache->ln_mean[li] : View1D(),
                     cache ? cache->ln_invstd[li] : View1D(), cur, layer.gamma, layer.bias,
                     static_cast<Net>(layer.eps));
      cur = nxt;
    } else if (layer.type == MLPLayer::Type::SiLU) {
      if (cache) cache->pre_acts[li] = cur;
      View2D nxt = ws.n2(tag, N, static_cast<int>(cur.extent(1)));
      silu_fwd(nxt, cur, static_cast<Net>(layer.act_cst));
      cur = nxt;
    }
  }
  return cur;
}

View2D run_mlp_layers_bwd(Workspace& ws, const std::string& pfx, View2D d_cur,
                          const std::vector<MLPLayer>& layers, const MLPCache& cache) {
  const int N = static_cast<int>(d_cur.extent(0));
  for (int li = static_cast<int>(layers.size()) - 1; li >= 0; --li) {
    const auto& layer = layers[li];
    const std::string tag = pfx + ".b" + std::to_string(li);
    if (layer.type == MLPLayer::Type::Linear) {
      View2D d_prev = ws.n2(tag, N, layer.in_dim);
      linear_bwd_x(d_prev, d_cur, layer.weight, Net(0));
      d_cur = d_prev;
    } else if (layer.type == MLPLayer::Type::LayerNorm) {
      View2D d_prev = ws.n2(tag, N, layer.in_dim);
      layer_norm_bwd(d_prev, d_cur, cache.pre_acts[li], cache.ln_mean[li], cache.ln_invstd[li],
                     layer.gamma);
      d_cur = d_prev;
    } else if (layer.type == MLPLayer::Type::SiLU) {
      View2D d_prev = ws.n2(tag, N, static_cast<int>(d_cur.extent(1)));
      silu_bwd(d_prev, d_cur, cache.pre_acts[li], static_cast<Net>(layer.act_cst));
      d_cur = d_prev;
    }
  }
  return d_cur;
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using SymTileTeamPolicy =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<64, 4>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
struct SymFwdShmemFunctor {
  static constexpr int kTileC = 64;
  int n_tiles, C, m_dim, n_groups, n_ord, n1, n2, n3;
  bool agnostic;
  View2D g0, g1, g2, g3, out_g, w1, w2, w3;
  IView1D species, pk1, pk2, pk3;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int n = lr / n_tiles;
    const int tid = team.team_rank();
    const int c = (lr % n_tiles) * kTileC + tid;
    __shared__ Net sx[16][kTileC];
    __shared__ Net sacc[7][kTileC];
    if (c >= C) return;
    sx[0][tid] = g0(n, c);
    if (n_groups > 1) {
      sx[1][tid] = g1(n * 3 + 0, c);
      sx[2][tid] = g1(n * 3 + 1, c);
      sx[3][tid] = g1(n * 3 + 2, c);
    }
    if (n_groups > 2) {
      for (int m = 0; m < 5; ++m) sx[4 + m][tid] = g2(n * 5 + m, c);
    }
    if (n_groups > 3) {
      for (int m = 0; m < 7; ++m) sx[9 + m][tid] = g3(n * 7 + m, c);
    }
    for (int m = 0; m < m_dim; ++m) sacc[m][tid] = Net(0);
    const int s = agnostic ? 0 : species(n);
    const int off1 = s * n1;
    for (int t = 0; t < n1; ++t) {
      const int pk = pk1(t);
      sacc[pk & 0xFF][tid] += w1(off1 + t, c) * sx[(pk >> 8) & 0xFF][tid];
    }
    if (n_ord >= 2) {
      const int off2 = s * n2;
      for (int t = 0; t < n2; ++t) {
        const int pk = pk2(t);
        sacc[pk & 0xFF][tid] +=
            w2(off2 + t, c) * sx[(pk >> 8) & 0xFF][tid] * sx[(pk >> 16) & 0xFF][tid];
      }
    }
    if (n_ord >= 3) {
      const int off3 = s * n3;
      for (int t = 0; t < n3; ++t) {
        const int pk = pk3(t);
        sacc[pk & 0xFF][tid] += w3(off3 + t, c) * sx[(pk >> 8) & 0xFF][tid] *
                                sx[(pk >> 16) & 0xFF][tid] * sx[(pk >> 24) & 0xFF][tid];
      }
    }
    for (int m = 0; m < m_dim; ++m) out_g(n * m_dim + m, c) = sacc[m][tid];
#else
    (void)team;
#endif
  }
};

struct SymBwdShmemFunctor {
  static constexpr int kTileC = 64;
  int n_tiles, C, m_dim, n_groups, n_ord, n1, n2, n3;
  bool agnostic;
  View2D g0, g1, g2, g3, dg0, dg1, dg2, dg3, dout_g, w1, w2, w3;
  IView1D species, pk1, pk2, pk3;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int n = lr / n_tiles;
    const int tid = team.team_rank();
    const int c = (lr % n_tiles) * kTileC + tid;
    __shared__ Net sx[16][kTileC];
    __shared__ Net sdx[16][kTileC];
    __shared__ Net sgo[7][kTileC];
    if (c >= C) return;
    sx[0][tid] = g0(n, c);
    if (n_groups > 1) {
      sx[1][tid] = g1(n * 3 + 0, c);
      sx[2][tid] = g1(n * 3 + 1, c);
      sx[3][tid] = g1(n * 3 + 2, c);
    }
    if (n_groups > 2) {
      for (int m = 0; m < 5; ++m) sx[4 + m][tid] = g2(n * 5 + m, c);
    }
    if (n_groups > 3) {
      for (int m = 0; m < 7; ++m) sx[9 + m][tid] = g3(n * 7 + m, c);
    }
    for (int m = 0; m < m_dim; ++m) sgo[m][tid] = dout_g(n * m_dim + m, c);
    const int n_ell = (n_groups == 1) ? 1 : ((n_groups == 2) ? 4 : ((n_groups == 3) ? 9 : 16));
    for (int k = 0; k < n_ell; ++k) sdx[k][tid] = Net(0);

    const int s = agnostic ? 0 : species(n);
    const int off1 = s * n1;
    for (int t = 0; t < n1; ++t) {
      const int pk = pk1(t);
      sdx[(pk >> 8) & 0xFF][tid] += sgo[pk & 0xFF][tid] * w1(off1 + t, c);
    }
    if (n_ord >= 2) {
      const int off2 = s * n2;
      for (int t = 0; t < n2; ++t) {
        const int pk = pk2(t);
        const Net gw = sgo[pk & 0xFF][tid] * w2(off2 + t, c);
        const int a = (pk >> 8) & 0xFF;
        const int b = (pk >> 16) & 0xFF;
        sdx[a][tid] += gw * sx[b][tid];
        sdx[b][tid] += gw * sx[a][tid];
      }
    }
    if (n_ord >= 3) {
      const int off3 = s * n3;
      for (int t = 0; t < n3; ++t) {
        const int pk = pk3(t);
        const Net gw = sgo[pk & 0xFF][tid] * w3(off3 + t, c);
        const int a = (pk >> 8) & 0xFF;
        const int b = (pk >> 16) & 0xFF;
        const int d = (pk >> 24) & 0xFF;
        const Net xa = sx[a][tid], xb = sx[b][tid], xd = sx[d][tid];
        sdx[a][tid] += gw * xb * xd;
        sdx[b][tid] += gw * xa * xd;
        sdx[d][tid] += gw * xa * xb;
      }
    }

    dg0(n, c) += sdx[0][tid];
    if (n_groups > 1) {
      dg1(n * 3 + 0, c) += sdx[1][tid];
      dg1(n * 3 + 1, c) += sdx[2][tid];
      dg1(n * 3 + 2, c) += sdx[3][tid];
    }
    if (n_groups > 2) {
      for (int m = 0; m < 5; ++m) dg2(n * 5 + m, c) += sdx[4 + m][tid];
    }
    if (n_groups > 3) {
      for (int m = 0; m < 7; ++m) dg3(n * 7 + m, c) += sdx[9 + m][tid];
    }
#else
    (void)team;
#endif
  }
};
#endif

template <int Lmax>
struct SymCoupledFwdFunctor {
  static constexpr int kP = (Lmax == 0) ? 13 : ((Lmax == 1) ? 29 : 49);
  int C;
  bool agnostic;
  View2D g0, g1, g2, g3, o0, o1, o2, w;
  IView1D species;

  KOKKOS_INLINE_FUNCTION void eval(const int n, const int c, const int off) const {
    const Net x0 = g0(n, c);
    const Net x1[3] = {g1(n * 3 + 0, c), g1(n * 3 + 1, c), g1(n * 3 + 2, c)};
    const Net x2[5] = {g2(n * 5 + 0, c), g2(n * 5 + 1, c), g2(n * 5 + 2, c),
                       g2(n * 5 + 3, c), g2(n * 5 + 4, c)};
    const Net x3[7] = {g3(n * 7 + 0, c), g3(n * 7 + 1, c), g3(n * 7 + 2, c),
                       g3(n * 7 + 3, c), g3(n * 7 + 4, c), g3(n * 7 + 5, c), g3(n * 7 + 6, c)};

    const Net p00 = x0 * x0;
    const Net p11 = x1[0] * x1[0] + x1[1] * x1[1] + x1[2] * x1[2];
    const Net p22 = x2[0] * x2[0] + x2[1] * x2[1] + x2[2] * x2[2] + x2[3] * x2[3] + x2[4] * x2[4];
    const Net p33 = x3[0] * x3[0] + x3[1] * x3[1] + x3[2] * x3[2] + x3[3] * x3[3] +
                    x3[4] * x3[4] + x3[5] * x3[5] + x3[6] * x3[6];

    Net p11_2[5], p13_2[5], p22_2[5], p33_2[5];
    detail::cg_11_2(x1, x1, p11_2);
    detail::cg_13_2(x1, x3, p13_2);
    detail::cg_22_2(x2, x2, p22_2);
    detail::cg_33_2(x3, x3, p33_2);

    // l_out = 0 (13 weights)
    {
      const Net w0_0 = w(off + 0, c), w0_1 = w(off + 1, c), w0_2 = w(off + 2, c),
                w0_3 = w(off + 3, c), w0_4 = w(off + 4, c), w0_5 = w(off + 5, c),
                w0_6 = w(off + 6, c), w0_7 = w(off + 7, c), w0_8 = w(off + 8, c),
                w0_9 = w(off + 9, c), w0_10 = w(off + 10, c), w0_11 = w(off + 11, c),
                w0_12 = w(off + 12, c);
      Net acc = x0 * (w0_0 + w0_1 * x0 + w0_5 * p00 + w0_6 * p11 + w0_7 * p22 + w0_8 * p33) +
                w0_2 * p11 + w0_3 * p22 + w0_4 * p33;
      for (int m = 0; m < 5; ++m) {
        acc += x2[m] * (w0_9 * p11_2[m] + w0_10 * p13_2[m] + w0_11 * p22_2[m] + w0_12 * p33_2[m]);
      }
      o0(n, c) = acc;
    }

    if constexpr (Lmax >= 1) {
      Net p12_1[3], p23_1[3];
      detail::cg_12_1(x1, x2, p12_1);
      detail::cg_23_1(x2, x3, p23_1);

      // l_out = 1 (16 weights at off + 13..28)
      {
        const Net w1_0 = w(off + 13, c), w1_1 = w(off + 14, c), w1_2 = w(off + 15, c),
                  w1_3 = w(off + 16, c), w1_4 = w(off + 17, c), w1_5 = w(off + 18, c),
                  w1_6 = w(off + 19, c), w1_7 = w(off + 20, c), w1_8 = w(off + 21, c),
                  w1_9 = w(off + 22, c), w1_10 = w(off + 23, c), w1_11 = w(off + 24, c),
                  w1_12 = w(off + 25, c), w1_13 = w(off + 26, c), w1_14 = w(off + 27, c),
                  w1_15 = w(off + 28, c);
        const Net s_x1 = w1_0 + w1_1 * x0 + w1_4 * p00 + w1_7 * p11 + w1_9 * p22 + w1_11 * p33;
        const Net s_12 = w1_2 + w1_5 * x0;
        const Net s_23 = w1_3 + w1_6 * x0;
        Net u2[5], u1[3], t1a[3], t1b[3], t1c[3];
        for (int m = 0; m < 5; ++m) u2[m] = w1_8 * p11_2[m] + w1_13 * p22_2[m] + w1_15 * p33_2[m];
        for (int m = 0; m < 3; ++m) u1[m] = w1_10 * p12_1[m] + w1_14 * p23_1[m];
        detail::cg_23_1(u2, x3, t1a);
        detail::cg_12_1(u1, x2, t1b);
        detail::cg_12_1(x1, p33_2, t1c);
        for (int m = 0; m < 3; ++m) {
          o1(n * 3 + m, c) = s_x1 * x1[m] + s_12 * p12_1[m] + s_23 * p23_1[m] +
                             t1a[m] + t1b[m] + w1_12 * t1c[m];
        }
      }

      if constexpr (Lmax >= 2) {
        // l_out = 2 (20 weights at off + 29..48)
        const Net w2_0 = w(off + 29, c), w2_1 = w(off + 30, c), w2_2 = w(off + 31, c),
                  w2_3 = w(off + 32, c), w2_4 = w(off + 33, c), w2_5 = w(off + 34, c),
                  w2_6 = w(off + 35, c), w2_7 = w(off + 36, c), w2_8 = w(off + 37, c),
                  w2_9 = w(off + 38, c), w2_10 = w(off + 39, c), w2_11 = w(off + 40, c),
                  w2_12 = w(off + 41, c), w2_13 = w(off + 42, c), w2_14 = w(off + 43, c),
                  w2_15 = w(off + 44, c), w2_16 = w(off + 45, c), w2_17 = w(off + 46, c),
                  w2_18 = w(off + 47, c), w2_19 = w(off + 48, c);
        const Net s_x2 = w2_0 + w2_1 * x0 + w2_6 * p00 + w2_11 * p11 + w2_16 * p22 + w2_17 * p33;
        const Net s_11 = w2_2 + w2_7 * x0;
        const Net s_13 = w2_3 + w2_8 * x0;
        const Net s_22 = w2_4 + w2_9 * x0;
        const Net s_33 = w2_5 + w2_10 * x0;
        Net v1a[3], v1b[3], v2c[5], t2a[5], t2b[5], t2c[5];
        for (int m = 0; m < 3; ++m) {
          v1a[m] = w2_12 * p12_1[m] + w2_14 * p23_1[m];
          v1b[m] = w2_13 * p12_1[m] + w2_18 * p23_1[m];
        }
        for (int m = 0; m < 5; ++m) v2c[m] = w2_15 * p13_2[m] + w2_19 * p33_2[m];
        detail::cg_11_2(v1a, x1, t2a);
        detail::cg_13_2(v1b, x3, t2b);
        detail::cg_22_2(v2c, x2, t2c);
        for (int m = 0; m < 5; ++m) {
          o2(n * 5 + m, c) = s_x2 * x2[m] + s_11 * p11_2[m] + s_13 * p13_2[m] +
                             s_22 * p22_2[m] + s_33 * p33_2[m] + t2a[m] + t2b[m] + t2c[m];
        }
      }
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(const int idx) const {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n = idx / C;
    const int c = idx % C;
    const int off = (agnostic ? 0 : species(n)) * kP;
    eval(n, c, off);
#else
    const int n = idx;
    const int off = (agnostic ? 0 : species(n)) * kP;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int c = 0; c < C; ++c) eval(n, c, off);
#endif
  }
};

template <int Lmax>
struct SymCoupledBwdFunctor {
  static constexpr int kP = (Lmax == 0) ? 13 : ((Lmax == 1) ? 29 : 49);
  int C;
  bool agnostic;
  View2D g0, g1, g2, g3, dg0, dg1, dg2, dg3, do0, do1, do2, w;
  IView1D species;

  KOKKOS_INLINE_FUNCTION void eval(const int n, const int c, const int off) const {
    const Net x0 = g0(n, c);
    const Net x1[3] = {g1(n * 3 + 0, c), g1(n * 3 + 1, c), g1(n * 3 + 2, c)};
    const Net x2[5] = {g2(n * 5 + 0, c), g2(n * 5 + 1, c), g2(n * 5 + 2, c),
                       g2(n * 5 + 3, c), g2(n * 5 + 4, c)};
    const Net x3[7] = {g3(n * 7 + 0, c), g3(n * 7 + 1, c), g3(n * 7 + 2, c),
                       g3(n * 7 + 3, c), g3(n * 7 + 4, c), g3(n * 7 + 5, c), g3(n * 7 + 6, c)};

    const Net p00 = x0 * x0;
    const Net p11 = x1[0] * x1[0] + x1[1] * x1[1] + x1[2] * x1[2];
    const Net p22 = x2[0] * x2[0] + x2[1] * x2[1] + x2[2] * x2[2] + x2[3] * x2[3] + x2[4] * x2[4];
    const Net p33 = x3[0] * x3[0] + x3[1] * x3[1] + x3[2] * x3[2] + x3[3] * x3[3] +
                    x3[4] * x3[4] + x3[5] * x3[5] + x3[6] * x3[6];

    Net p11_2[5], p13_2[5], p22_2[5], p33_2[5];
    detail::cg_11_2(x1, x1, p11_2);
    detail::cg_13_2(x1, x3, p13_2);
    detail::cg_22_2(x2, x2, p22_2);
    detail::cg_33_2(x3, x3, p33_2);

    Net dx0 = Net(0);
    Net dx1[3] = {}, dx2[5] = {}, dx3[7] = {};
    Net dp00 = Net(0), dp11 = Net(0), dp22 = Net(0), dp33 = Net(0);
    Net dp11_2[5] = {}, dp13_2[5] = {}, dp22_2[5] = {}, dp33_2[5] = {};

    // Backprop from l_out = 0
    {
      const Net go0 = do0(n, c);
      const Net w0_0 = w(off + 0, c), w0_1 = w(off + 1, c), w0_2 = w(off + 2, c),
                w0_3 = w(off + 3, c), w0_4 = w(off + 4, c), w0_5 = w(off + 5, c),
                w0_6 = w(off + 6, c), w0_7 = w(off + 7, c), w0_8 = w(off + 8, c),
                w0_9 = w(off + 9, c), w0_10 = w(off + 10, c), w0_11 = w(off + 11, c),
                w0_12 = w(off + 12, c);
      dx0 += go0 * (w0_0 + w0_5 * p00 + w0_6 * p11 + w0_7 * p22 + w0_8 * p33);
      dp00 += go0 * (w0_1 + w0_5 * x0);
      dp11 += go0 * (w0_2 + w0_6 * x0);
      dp22 += go0 * (w0_3 + w0_7 * x0);
      dp33 += go0 * (w0_4 + w0_8 * x0);
      for (int m = 0; m < 5; ++m) {
        dx2[m] += go0 * (w0_9 * p11_2[m] + w0_10 * p13_2[m] + w0_11 * p22_2[m] + w0_12 * p33_2[m]);
        const Net gx2 = go0 * x2[m];
        dp11_2[m] += w0_9 * gx2;
        dp13_2[m] += w0_10 * gx2;
        dp22_2[m] += w0_11 * gx2;
        dp33_2[m] += w0_12 * gx2;
      }
    }

    if constexpr (Lmax >= 1) {
      Net p12_1[3], p23_1[3];
      detail::cg_12_1(x1, x2, p12_1);
      detail::cg_23_1(x2, x3, p23_1);
      Net dp12_1[3] = {}, dp23_1[3] = {};

      // Backprop from l_out = 1
      {
        const Net go1[3] = {do1(n * 3 + 0, c), do1(n * 3 + 1, c), do1(n * 3 + 2, c)};
        const Net w1_0 = w(off + 13, c), w1_1 = w(off + 14, c), w1_2 = w(off + 15, c),
                  w1_3 = w(off + 16, c), w1_4 = w(off + 17, c), w1_5 = w(off + 18, c),
                  w1_6 = w(off + 19, c), w1_7 = w(off + 20, c), w1_8 = w(off + 21, c),
                  w1_9 = w(off + 22, c), w1_10 = w(off + 23, c), w1_11 = w(off + 24, c),
                  w1_12 = w(off + 25, c), w1_13 = w(off + 26, c), w1_14 = w(off + 27, c),
                  w1_15 = w(off + 28, c);
        const Net s_x1 = w1_0 + w1_1 * x0 + w1_4 * p00 + w1_7 * p11 + w1_9 * p22 + w1_11 * p33;
        const Net s_12 = w1_2 + w1_5 * x0;
        const Net s_23 = w1_3 + w1_6 * x0;
        const Net d_sx1 = go1[0] * x1[0] + go1[1] * x1[1] + go1[2] * x1[2];
        const Net d_s12 = go1[0] * p12_1[0] + go1[1] * p12_1[1] + go1[2] * p12_1[2];
        const Net d_s23 = go1[0] * p23_1[0] + go1[1] * p23_1[1] + go1[2] * p23_1[2];
        dx0 += d_sx1 * w1_1 + d_s12 * w1_5 + d_s23 * w1_6;
        dp00 += d_sx1 * w1_4;
        dp11 += d_sx1 * w1_7;
        dp22 += d_sx1 * w1_9;
        dp33 += d_sx1 * w1_11;
        for (int m = 0; m < 3; ++m) {
          dx1[m] += s_x1 * go1[m];
          dp12_1[m] += s_12 * go1[m];
          dp23_1[m] += s_23 * go1[m];
        }
        Net u2[5], u1[3], du2[5] = {}, du1[3] = {};
        for (int m = 0; m < 5; ++m) u2[m] = w1_8 * p11_2[m] + w1_13 * p22_2[m] + w1_15 * p33_2[m];
        for (int m = 0; m < 3; ++m) u1[m] = w1_10 * p12_1[m] + w1_14 * p23_1[m];
        detail::cg_23_1_bwd(u2, x3, go1, du2, dx3);
        detail::cg_12_1_bwd(u1, x2, go1, du1, dx2);
        const Net g1w12[3] = {w1_12 * go1[0], w1_12 * go1[1], w1_12 * go1[2]};
        detail::cg_12_1_bwd(x1, p33_2, g1w12, dx1, dp33_2);
        for (int m = 0; m < 5; ++m) {
          dp11_2[m] += w1_8 * du2[m];
          dp22_2[m] += w1_13 * du2[m];
          dp33_2[m] += w1_15 * du2[m];
        }
        for (int m = 0; m < 3; ++m) {
          dp12_1[m] += w1_10 * du1[m];
          dp23_1[m] += w1_14 * du1[m];
        }
      }

      if constexpr (Lmax >= 2) {
        // Backprop from l_out = 2
        const Net go2[5] = {do2(n * 5 + 0, c), do2(n * 5 + 1, c), do2(n * 5 + 2, c),
                            do2(n * 5 + 3, c), do2(n * 5 + 4, c)};
        const Net w2_0 = w(off + 29, c), w2_1 = w(off + 30, c), w2_2 = w(off + 31, c),
                  w2_3 = w(off + 32, c), w2_4 = w(off + 33, c), w2_5 = w(off + 34, c),
                  w2_6 = w(off + 35, c), w2_7 = w(off + 36, c), w2_8 = w(off + 37, c),
                  w2_9 = w(off + 38, c), w2_10 = w(off + 39, c), w2_11 = w(off + 40, c),
                  w2_12 = w(off + 41, c), w2_13 = w(off + 42, c), w2_14 = w(off + 43, c),
                  w2_15 = w(off + 44, c), w2_16 = w(off + 45, c), w2_17 = w(off + 46, c),
                  w2_18 = w(off + 47, c), w2_19 = w(off + 48, c);
        const Net s_x2 = w2_0 + w2_1 * x0 + w2_6 * p00 + w2_11 * p11 + w2_16 * p22 + w2_17 * p33;
        const Net s_11 = w2_2 + w2_7 * x0;
        const Net s_13 = w2_3 + w2_8 * x0;
        const Net s_22 = w2_4 + w2_9 * x0;
        const Net s_33 = w2_5 + w2_10 * x0;
        Net d_sx2 = Net(0), d_s11 = Net(0), d_s13 = Net(0), d_s22 = Net(0), d_s33 = Net(0);
        for (int m = 0; m < 5; ++m) {
          d_sx2 += go2[m] * x2[m];
          d_s11 += go2[m] * p11_2[m];
          d_s13 += go2[m] * p13_2[m];
          d_s22 += go2[m] * p22_2[m];
          d_s33 += go2[m] * p33_2[m];
          dx2[m] += s_x2 * go2[m];
          dp11_2[m] += s_11 * go2[m];
          dp13_2[m] += s_13 * go2[m];
          dp22_2[m] += s_22 * go2[m];
          dp33_2[m] += s_33 * go2[m];
        }
        dx0 += d_sx2 * w2_1 + d_s11 * w2_7 + d_s13 * w2_8 + d_s22 * w2_9 + d_s33 * w2_10;
        dp00 += d_sx2 * w2_6;
        dp11 += d_sx2 * w2_11;
        dp22 += d_sx2 * w2_16;
        dp33 += d_sx2 * w2_17;

        Net v1a[3], v1b[3], v2c[5], dv1a[3] = {}, dv1b[3] = {}, dv2c[5] = {};
        for (int m = 0; m < 3; ++m) {
          v1a[m] = w2_12 * p12_1[m] + w2_14 * p23_1[m];
          v1b[m] = w2_13 * p12_1[m] + w2_18 * p23_1[m];
        }
        for (int m = 0; m < 5; ++m) v2c[m] = w2_15 * p13_2[m] + w2_19 * p33_2[m];
        detail::cg_11_2_bwd(v1a, x1, go2, dv1a, dx1);
        detail::cg_13_2_bwd(v1b, x3, go2, dv1b, dx3);
        detail::cg_22_2_bwd(v2c, x2, go2, dv2c, dx2);
        for (int m = 0; m < 3; ++m) {
          dp12_1[m] += w2_12 * dv1a[m] + w2_13 * dv1b[m];
          dp23_1[m] += w2_14 * dv1a[m] + w2_18 * dv1b[m];
        }
        for (int m = 0; m < 5; ++m) {
          dp13_2[m] += w2_15 * dv2c[m];
          dp33_2[m] += w2_19 * dv2c[m];
        }
      }

      detail::cg_12_1_bwd(x1, x2, dp12_1, dx1, dx2);
      detail::cg_23_1_bwd(x2, x3, dp23_1, dx2, dx3);
    }

    // Backprop through shared nu=2 intermediates
    dx0 += Net(2) * x0 * dp00;
    for (int m = 0; m < 3; ++m) dx1[m] += Net(2) * x1[m] * dp11;
    for (int m = 0; m < 5; ++m) dx2[m] += Net(2) * x2[m] * dp22;
    for (int m = 0; m < 7; ++m) dx3[m] += Net(2) * x3[m] * dp33;
    detail::cg_11_2_sym_bwd(x1, dp11_2, dx1);
    detail::cg_13_2_bwd(x1, x3, dp13_2, dx1, dx3);
    detail::cg_22_2_sym_bwd(x2, dp22_2, dx2);
    detail::cg_33_2_sym_bwd(x3, dp33_2, dx3);

    dg0(n, c) = dx0;
    for (int m = 0; m < 3; ++m) dg1(n * 3 + m, c) = dx1[m];
    for (int m = 0; m < 5; ++m) dg2(n * 5 + m, c) = dx2[m];
    for (int m = 0; m < 7; ++m) dg3(n * 7 + m, c) = dx3[m];
  }

  KOKKOS_INLINE_FUNCTION void operator()(const int idx) const {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n = idx / C;
    const int c = idx % C;
    const int off = (agnostic ? 0 : species(n)) * kP;
    eval(n, c, off);
#else
    const int n = idx;
    const int off = (agnostic ? 0 : species(n)) * kP;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int c = 0; c < C; ++c) eval(n, c, off);
#endif
  }
};

}  // namespace

// --- Equivariant Linear ------------------------------------------------------

void equiv_linear_fwd(IrrepTensor& out, const IrrepTensor& in, const EquivLinear& lin,
                      bool accumulate, Net alpha) {
  const int G_out = lin.out.num_groups();
  std::vector<bool> written(G_out, accumulate);
  for (const auto& ins : lin.instrs) {
    const Net beta = written[ins.i_out] ? Net(1) : Net(0);
    gemm(out.groups[ins.i_out], in.groups[ins.i_in], ins.weight, alpha, beta, false, true);
    written[ins.i_out] = true;
  }
  for (int g = 0; g < G_out; ++g) {
    if (!written[g]) Kokkos::deep_copy(ExecSpace(), out.groups[g], Net(0));
  }
  for (const auto& bi : lin.biases) {
    add_bias_rows(out.groups[bi.i_out], bi.bias);
  }
}

void equiv_linear_bwd(IrrepTensor& d_in, const IrrepTensor& d_out, const EquivLinear& lin,
                      bool accumulate, Net alpha) {
  const int G_in = lin.in.num_groups();
  std::vector<bool> written(G_in, accumulate);
  for (const auto& ins : lin.instrs) {
    const Net beta = written[ins.i_in] ? Net(1) : Net(0);
    gemm(d_in.groups[ins.i_in], d_out.groups[ins.i_out], ins.weight, alpha, beta, false, false);
    written[ins.i_in] = true;
  }
  for (int g = 0; g < G_in; ++g) {
    if (!written[g]) Kokkos::deep_copy(ExecSpace(), d_in.groups[g], Net(0));
  }
}

// --- Species-Indexed Equivariant Linear (Species-Bucketed BLAS GEMM) ---------

void species_equiv_linear_fwd(Workspace& ws, IrrepTensor& out, const IrrepTensor& in,
                              IView1D species, const SpeciesEquivLinear& lin, bool accumulate,
                              const SpeciesBuckets* buckets) {
  const int N = in.n_nodes;
  const int G_out = lin.out.num_groups();
  std::vector<bool> written(G_out, accumulate);
  const bool use_gemm =
      (buckets != nullptr && buckets->n_nodes == N && !buckets->active_species.empty() && N >= 32);
  if (use_gemm && N > 0) {
    int max_x = 0, max_y = 0;
    for (const auto& ins : lin.instrs) {
      const int dim = 2 * ins.l + 1;
      max_x = std::max(max_x, N * dim * ins.mul_in);
      max_y = std::max(max_y, N * dim * ins.mul_out);
    }
    if (max_x > 0) ws.n1("mp:sp_xb", max_x);
    if (max_y > 0) ws.n1("mp:sp_yb", max_y);
  }

  for (const auto& ins : lin.instrs) {
    const int dim = 2 * ins.l + 1;
    const int mi = ins.mul_in;
    const int mo = ins.mul_out;
    const bool acc = written[ins.i_out];
    auto x = in.groups[ins.i_in];
    auto y = out.groups[ins.i_out];
    if (N > 0) {
      if (use_gemm) {
        View2D x_b = ws.n2("mp:sp_xb", N * dim, mi);
        View2D y_b = ws.n2("mp:sp_yb", N * dim, mo);
        auto perm = buckets->perm;
        Kokkos::parallel_for(
            "mp::sp_gather_fwd", RangePolicy(0, N * dim * mi), KOKKOS_LAMBDA(const int idx) {
              const int i = idx % mi;
              const int row = idx / mi;
              const int p = row / dim;
              const int m = row % dim;
              x_b(row, i) = x(perm(p) * dim + m, i);
            });
        const int n_act = static_cast<int>(buckets->active_species.size());
        for (int bi = 0; bi < n_act; ++bi) {
          const int off = buckets->offsets[bi];
          const int cnt = buckets->offsets[bi + 1] - off;
          if (cnt == 0) continue;
          const int s = buckets->active_species[bi];
          auto x_sub = Kokkos::subview(x_b, Kokkos::make_pair(off * dim, (off + cnt) * dim), Kokkos::ALL);
          auto y_sub = Kokkos::subview(y_b, Kokkos::make_pair(off * dim, (off + cnt) * dim), Kokkos::ALL);
          auto w_sub = Kokkos::subview(ins.weight, Kokkos::make_pair(s * mo, (s + 1) * mo), Kokkos::ALL);
          linear_fwd(y_sub, x_sub, w_sub, Net(0));
        }
        Kokkos::parallel_for(
            "mp::sp_scatter_fwd", RangePolicy(0, N * dim * mo), KOKKOS_LAMBDA(const int idx) {
              const int o = idx % mo;
              const int row = idx / mo;
              const int p = row / dim;
              const int m = row % dim;
              if (acc) y(perm(p) * dim + m, o) += y_b(row, o);
              else y(perm(p) * dim + m, o) = y_b(row, o);
            });
      } else {
        auto wt = ins.weight_t;
        Kokkos::parallel_for(
            "mp::spec_lin_fwd", RangePolicy(0, N * dim * mo), KOKKOS_LAMBDA(const int idx) {
              const int o = idx % mo;
              const int row = idx / mo;
              const int n = row / dim;
              const int s_off = species(n) * mi;
              Net sum = Net(0);
              for (int i = 0; i < mi; ++i) sum += x(row, i) * wt(s_off + i, o);
              if (acc) y(row, o) += sum;
              else y(row, o) = sum;
            });
      }
    }
    written[ins.i_out] = true;
  }
  for (int g = 0; g < G_out; ++g) {
    if (!written[g]) Kokkos::deep_copy(ExecSpace(), out.groups[g], Net(0));
  }
}

void species_equiv_linear_bwd(Workspace& ws, IrrepTensor& d_in, const IrrepTensor& d_out,
                              IView1D species, const SpeciesEquivLinear& lin, bool accumulate,
                              const SpeciesBuckets* buckets) {
  const int N = d_in.n_nodes;
  const int G_in = lin.in.num_groups();
  std::vector<bool> written(G_in, accumulate);
  const bool use_gemm =
      (buckets != nullptr && buckets->n_nodes == N && !buckets->active_species.empty() && N >= 32);
  if (use_gemm && N > 0) {
    int max_dy = 0, max_dx = 0;
    for (const auto& ins : lin.instrs) {
      const int dim = 2 * ins.l + 1;
      max_dy = std::max(max_dy, N * dim * ins.mul_out);
      max_dx = std::max(max_dx, N * dim * ins.mul_in);
    }
    if (max_dy > 0) ws.n1("mp:sp_dyb", max_dy);
    if (max_dx > 0) ws.n1("mp:sp_dxb", max_dx);
  }

  for (const auto& ins : lin.instrs) {
    const int dim = 2 * ins.l + 1;
    const int mi = ins.mul_in;
    const int mo = ins.mul_out;
    const bool acc = written[ins.i_in];
    auto dy = d_out.groups[ins.i_out];
    auto dx = d_in.groups[ins.i_in];
    if (N > 0) {
      if (use_gemm) {
        View2D dy_b = ws.n2("mp:sp_dyb", N * dim, mo);
        View2D dx_b = ws.n2("mp:sp_dxb", N * dim, mi);
        auto perm = buckets->perm;
        Kokkos::parallel_for(
            "mp::sp_gather_bwd", RangePolicy(0, N * dim * mo), KOKKOS_LAMBDA(const int idx) {
              const int o = idx % mo;
              const int row = idx / mo;
              const int p = row / dim;
              const int m = row % dim;
              dy_b(row, o) = dy(perm(p) * dim + m, o);
            });
        const int n_act = static_cast<int>(buckets->active_species.size());
        for (int bi = 0; bi < n_act; ++bi) {
          const int off = buckets->offsets[bi];
          const int cnt = buckets->offsets[bi + 1] - off;
          if (cnt == 0) continue;
          const int s = buckets->active_species[bi];
          auto dy_sub = Kokkos::subview(dy_b, Kokkos::make_pair(off * dim, (off + cnt) * dim), Kokkos::ALL);
          auto dx_sub = Kokkos::subview(dx_b, Kokkos::make_pair(off * dim, (off + cnt) * dim), Kokkos::ALL);
          auto w_sub = Kokkos::subview(ins.weight, Kokkos::make_pair(s * mo, (s + 1) * mo), Kokkos::ALL);
          linear_bwd_x(dx_sub, dy_sub, w_sub, Net(0));
        }
        Kokkos::parallel_for(
            "mp::sp_scatter_bwd", RangePolicy(0, N * dim * mi), KOKKOS_LAMBDA(const int idx) {
              const int i = idx % mi;
              const int row = idx / mi;
              const int p = row / dim;
              const int m = row % dim;
              if (acc) dx(perm(p) * dim + m, i) += dx_b(row, i);
              else dx(perm(p) * dim + m, i) = dx_b(row, i);
            });
      } else {
        auto w = ins.weight;
        Kokkos::parallel_for(
            "mp::spec_lin_bwd", RangePolicy(0, N * dim * mi), KOKKOS_LAMBDA(const int idx) {
              const int i = idx % mi;
              const int row = idx / mi;
              const int n = row / dim;
              const int s_off = species(n) * mo;
              Net sum = Net(0);
              for (int o = 0; o < mo; ++o) sum += dy(row, o) * w(s_off + o, i);
              if (acc) dx(row, i) += sum;
              else dx(row, i) = sum;
            });
      }
    }
    written[ins.i_in] = true;
  }
  for (int g = 0; g < G_in; ++g) {
    if (!written[g]) Kokkos::deep_copy(ExecSpace(), d_in.groups[g], Net(0));
  }
}

// --- RadialMLP & FactoredEdgeMLP ---------------------------------------------

View2D radial_mlp_fwd(Workspace& ws, const std::string& pfx, View2D x, const RadialMLP& mlp,
                      MLPCache* cache) {
  return run_mlp_layers_fwd(ws, pfx, x, mlp.layers, cache);
}

View2D radial_mlp_bwd(Workspace& ws, const std::string& pfx, View2D d_out, const RadialMLP& mlp,
                      const MLPCache& cache) {
  return run_mlp_layers_bwd(ws, pfx, d_out, mlp.layers, cache);
}

View2D factored_edge_mlp_fwd(Workspace& ws, const std::string& pfx, View2D bessel,
                             IView1D edge_src, IView1D edge_dst, IView1D species,
                             const FactoredEdgeMLP& mlp, MLPCache* cache) {
  const int E = static_cast<int>(bessel.extent(0));
  const int H = mlp.hidden0;
  View2D h0 = ws.n2(pfx + ".h0", E, H);
  if (E > 0) {
    // h0 = bessel @ w_bessel^T
    linear_fwd(h0, bessel, mlp.w_bessel, Net(0));
    auto src_tbl = mlp.src_table;
    auto dst_tbl = mlp.dst_table;
    auto b0 = mlp.bias0;
    Kokkos::parallel_for(
        "mp::factored_h0", RangePolicy(0, E * H), KOKKOS_LAMBDA(const int idx) {
          const int e = idx / H;
          const int o = idx % H;
          const int s_src = species(edge_src(e));
          const int s_dst = species(edge_dst(e));
          h0(e, o) += src_tbl(s_src, o) + dst_tbl(s_dst, o) + b0(o);
        });
  }
  return run_mlp_layers_fwd(ws, pfx + ".tail", h0, mlp.tail, cache);
}

View2D factored_edge_mlp_bwd(Workspace& ws, const std::string& pfx, View2D d_out,
                             const FactoredEdgeMLP& mlp, const MLPCache& cache) {
  View2D d_h0 = run_mlp_layers_bwd(ws, pfx + ".tail", d_out, mlp.tail, cache);
  const int E = static_cast<int>(d_h0.extent(0));
  const int nb = static_cast<int>(mlp.w_bessel.extent(1));
  View2D d_bessel = ws.n2(pfx + ".dbessel", E, nb);
  linear_bwd_x(d_bessel, d_h0, mlp.w_bessel, Net(0));
  return d_bessel;
}

// --- Gate --------------------------------------------------------------------

void gate_fwd(IrrepTensor& out, const IrrepTensor& in, const GateSpec& g) {
  const int N = in.n_nodes;
  if (N == 0) return;

  // Scalars: group 0 cols [0 .. n_scalars)
  const int ns = g.n_scalars;
  const Net s_cst = static_cast<Net>(g.scalar_cst);
  const Net g_cst = static_cast<Net>(g.gate_cst);
  auto in0 = in.groups[0];
  auto out0 = out.groups[0];
  Kokkos::parallel_for(
      "mp::gate_s_fwd", RangePolicy(0, N * ns), KOKKOS_LAMBDA(const int idx) {
        const int n = idx / ns;
        const int c = idx % ns;
        out0(n, c) = s_cst * silu_fn(in0(n, c));
      });

  // Gated non-scalar groups
  int g_off = ns;
  for (std::size_t k = 0; k < g.gated.size(); ++k) {
    const int dim = g.gated[k].dim();
    const int mul = g.gated[k].mul;
    auto in_k = in.groups[k + 1];
    auto out_k = out.groups[k + 1];
    const int off = g_off;
    Kokkos::parallel_for(
        "mp::gate_v_fwd", RangePolicy(0, N * dim * mul), KOKKOS_LAMBDA(const int idx) {
          const int c = idx % mul;
          const int row = idx / mul;
          const int n = row / dim;
          const Net gv = g_cst * sigmoid_fn(in0(n, off + c));
          out_k(row, c) = in_k(row, c) * gv;
        });
    g_off += mul;
  }
}

void gate_bwd(IrrepTensor& d_in, const IrrepTensor& d_out, const IrrepTensor& in,
              const GateSpec& g) {
  const int N = in.n_nodes;
  if (N == 0) return;

  const int ns = g.n_scalars;
  const Net s_cst = static_cast<Net>(g.scalar_cst);
  const Net g_cst = static_cast<Net>(g.gate_cst);
  auto in0 = in.groups[0];
  auto din0 = d_in.groups[0];
  auto dout0 = d_out.groups[0];

  Kokkos::parallel_for(
      "mp::gate_s_bwd", RangePolicy(0, N * ns), KOKKOS_LAMBDA(const int idx) {
        const int n = idx / ns;
        const int c = idx % ns;
        din0(n, c) = dout0(n, c) * s_cst * d_silu_fn(in0(n, c));
      });

  int g_off = ns;
  for (std::size_t k = 0; k < g.gated.size(); ++k) {
    const int dim = g.gated[k].dim();
    const int mul = g.gated[k].mul;
    auto in_k = in.groups[k + 1];
    auto din_k = d_in.groups[k + 1];
    auto dout_k = d_out.groups[k + 1];
    const int off = g_off;
    Kokkos::parallel_for(
        "mp::gate_v_bwd", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / mul;
          const int c = idx % mul;
          const Net x = in0(n, off + c);
          const Net gv = g_cst * sigmoid_fn(x);
          const Net dgv = g_cst * d_sigmoid_fn(x);
          Net dot = Net(0);
          for (int m = 0; m < dim; ++m) {
            const int row = n * dim + m;
            const Net d_o = dout_k(row, c);
            din_k(row, c) = d_o * gv;
            dot += d_o * in_k(row, c);
          }
          din0(n, off + c) = dot * dgv;
        });
    g_off += mul;
  }
}

// --- SparseUvuTensorProduct --------------------------------------------------

void sparse_uvu_tp_fwd(Workspace& ws, const std::string& pfx, IrrepTensor& out,
                       const IrrepTensor& in1, const IrrepTensor& in2, const SparseUvuTP& tp,
                       SparseUvuCache* cache) {
  const int N = in1.n_nodes;
  for (auto& g : out.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));
  if (cache) cache->tmp.assign(tp.paths.size(), View2D());
  if (N == 0) return;

  for (std::size_t pi = 0; pi < tp.paths.size(); ++pi) {
    const auto& p = tp.paths[pi];
    const int dim = 2 * p.l + 1;
    const int mul1 = p.mul1;
    if (p.mode == SparseUvuPath::Mode::Dot) {
      View2D wx2 = ws.n2(pfx + ".dot_tmp" + std::to_string(pi), N * dim, mul1);
      linear_fwd(wx2, in2.groups[p.i_in2], p.weight, Net(0));
      if (cache) cache->tmp[pi] = wx2;
      auto x1 = in1.groups[p.i_in1];
      auto y = out.groups[p.i_out];
      Kokkos::parallel_for(
          "mp::suvu_dot_fwd", RangePolicy(0, N * mul1), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / mul1;
            const int u = idx % mul1;
            Net acc = Net(0);
            for (int m = 0; m < dim; ++m) acc += x1(n * dim + m, u) * wx2(n * dim + m, u);
            y(n, u) += acc;
          });
    } else {
      View2D mixed = ws.n2(pfx + ".sc_tmp" + std::to_string(pi), N, mul1);
      linear_fwd(mixed, in2.groups[p.i_in2], p.weight, Net(0));
      if (cache) cache->tmp[pi] = mixed;
      auto x1 = in1.groups[p.i_in1];
      auto y = out.groups[p.i_out];
      Kokkos::parallel_for(
          "mp::suvu_sc_fwd", RangePolicy(0, N * dim * mul1), KOKKOS_LAMBDA(const int idx) {
            const int u = idx % mul1;
            const int row = idx / mul1;
            const int n = row / dim;
            y(row, u) += x1(row, u) * mixed(n, u);
          });
    }
  }
}

void sparse_uvu_tp_bwd(Workspace& ws, const std::string& pfx, IrrepTensor& d_in1,
                       IrrepTensor& d_in2, const IrrepTensor& d_out, const IrrepTensor& in1,
                       const IrrepTensor& in2, const SparseUvuTP& tp, bool acc_in1, bool acc_in2,
                       const SparseUvuCache* cache) {
  const int N = in1.n_nodes;
  if (!acc_in1) {
    for (auto& g : d_in1.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));
  }
  if (!acc_in2) {
    for (auto& g : d_in2.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));
  }
  if (N == 0) return;

  for (std::size_t pi = 0; pi < tp.paths.size(); ++pi) {
    const auto& p = tp.paths[pi];
    const int dim = 2 * p.l + 1;
    const int mul1 = p.mul1;
    const bool has_cached = (cache != nullptr && pi < cache->tmp.size() && cache->tmp[pi].extent(0) > 0);
    if (p.mode == SparseUvuPath::Mode::Dot) {
      View2D wx2;
      if (has_cached) {
        wx2 = cache->tmp[pi];
      } else {
        wx2 = ws.n2(pfx + ".bdot_wx2_" + std::to_string(pi), N * dim, mul1);
        linear_fwd(wx2, in2.groups[p.i_in2], p.weight, Net(0));
      }
      View2D dwx2 = ws.n2(pfx + ".bdot_dwx2_" + std::to_string(pi), N * dim, mul1);
      auto x1 = in1.groups[p.i_in1];
      auto dx1 = d_in1.groups[p.i_in1];
      auto dy = d_out.groups[p.i_out];
      Kokkos::parallel_for(
          "mp::suvu_dot_bwd", RangePolicy(0, N * dim * mul1), KOKKOS_LAMBDA(const int idx) {
            const int u = idx % mul1;
            const int row = idx / mul1;
            const int n = row / dim;
            const Net g = dy(n, u);
            dx1(row, u) += g * wx2(row, u);
            dwx2(row, u) = g * x1(row, u);
          });
      linear_bwd_x(d_in2.groups[p.i_in2], dwx2, p.weight, Net(1));
    } else {
      View2D mixed;
      if (has_cached) {
        mixed = cache->tmp[pi];
      } else {
        mixed = ws.n2(pfx + ".bsc_m_" + std::to_string(pi), N, mul1);
        linear_fwd(mixed, in2.groups[p.i_in2], p.weight, Net(0));
      }
      View2D dmixed = ws.n2(pfx + ".bsc_dm_" + std::to_string(pi), N, mul1);
      auto x1 = in1.groups[p.i_in1];
      auto dx1 = d_in1.groups[p.i_in1];
      auto dy = d_out.groups[p.i_out];
      Kokkos::parallel_for(
          "mp::suvu_sc_bwd", RangePolicy(0, N * mul1), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / mul1;
            const int u = idx % mul1;
            const Net mv = mixed(n, u);
            Net acc = Net(0);
            for (int m = 0; m < dim; ++m) {
              const int row = n * dim + m;
              const Net g = dy(row, u);
              dx1(row, u) += g * mv;
              acc += g * x1(row, u);
            }
            dmixed(n, u) = acc;
          });
      linear_bwd_x(d_in2.groups[p.i_in2], dmixed, p.weight, Net(1));
    }
  }
}

// --- ReadoutBlock ------------------------------------------------------------

IrrepTensor readout_fwd(Workspace& ws, const std::string& pfx, const IrrepTensor& in,
                        const ReadoutBlock& ro, ReadoutCache* cache) {
  const int N = in.n_nodes;
  if (ro.type == ReadoutBlock::Type::Linear) {
    auto out = IrrepTensor::alloc(ws, pfx + ".out", N, ro.linear.out);
    equiv_linear_fwd(out, in, ro.linear, false);
    return out;
  }
  if (ro.type == ReadoutBlock::Type::NonLinear || ro.type == ReadoutBlock::Type::NonLinearBias) {
    auto h1 = IrrepTensor::alloc(ws, pfx + ".h1", N, ro.linear_1.out);
    equiv_linear_fwd(h1, in, ro.linear_1, false);
    auto a1 = IrrepTensor::alloc(ws, pfx + ".a1", N, ro.linear_1.out);
    silu_fwd(a1.groups[0], h1.groups[0], static_cast<Net>(ro.act_cst));
    IrrepTensor cur = a1;
    if (cache) {
      cache->h1 = h1;
      cache->a1 = a1;
    }
    if (ro.has_mid) {
      auto h2 = IrrepTensor::alloc(ws, pfx + ".h2", N, ro.linear_mid.out);
      equiv_linear_fwd(h2, cur, ro.linear_mid, false);
      auto a2 = IrrepTensor::alloc(ws, pfx + ".a2", N, ro.linear_mid.out);
      silu_fwd(a2.groups[0], h2.groups[0], static_cast<Net>(ro.act_cst));
      if (cache) {
        cache->h2 = h2;
        cache->a2 = a2;
      }
      cur = a2;
    }
    auto out = IrrepTensor::alloc(ws, pfx + ".out", N, ro.linear_2.out);
    equiv_linear_fwd(out, cur, ro.linear_2, false);
    return out;
  }
  // GeneralNonLinearBiasReadoutBlock
  auto h1 = IrrepTensor::alloc(ws, pfx + ".h1", N, ro.linear_1.out);
  equiv_linear_fwd(h1, in, ro.linear_1, false);
  auto a1 = IrrepTensor::alloc(ws, pfx + ".a1", N, ro.gate.out);
  gate_fwd(a1, h1, ro.gate);
  auto h2 = IrrepTensor::alloc(ws, pfx + ".h2", N, ro.linear_mid.out);
  equiv_linear_fwd(h2, a1, ro.linear_mid, false);
  auto a2 = IrrepTensor::alloc(ws, pfx + ".a2", N, ro.gate.out);
  gate_fwd(a2, h2, ro.gate);
  auto out = IrrepTensor::alloc(ws, pfx + ".out", N, ro.linear_2.out);
  equiv_linear_fwd(out, a2, ro.linear_2, false);
  if (cache) {
    cache->h1 = h1;
    cache->a1 = a1;
    cache->h2 = h2;
    cache->a2 = a2;
  }
  return out;
}

void readout_bwd(Workspace& ws, const std::string& pfx, IrrepTensor& d_in,
                 const IrrepTensor& d_out, const ReadoutBlock& ro, const ReadoutCache& cache,
                 bool accumulate) {
  const int N = d_in.n_nodes;
  if (ro.type == ReadoutBlock::Type::Linear) {
    equiv_linear_bwd(d_in, d_out, ro.linear, accumulate);
    return;
  }
  if (ro.type == ReadoutBlock::Type::NonLinear || ro.type == ReadoutBlock::Type::NonLinearBias) {
    auto d_cur = IrrepTensor::alloc(ws, pfx + ".b_l2", N, ro.linear_2.in);
    equiv_linear_bwd(d_cur, d_out, ro.linear_2, false);
    if (ro.has_mid) {
      auto d_h2 = IrrepTensor::alloc(ws, pfx + ".b_h2", N, ro.linear_mid.out);
      silu_bwd(d_h2.groups[0], d_cur.groups[0], cache.h2.groups[0], static_cast<Net>(ro.act_cst));
      auto d_a1 = IrrepTensor::alloc(ws, pfx + ".b_a1", N, ro.linear_mid.in);
      equiv_linear_bwd(d_a1, d_h2, ro.linear_mid, false);
      d_cur = d_a1;
    }
    auto d_h1 = IrrepTensor::alloc(ws, pfx + ".b_h1", N, ro.linear_1.out);
    silu_bwd(d_h1.groups[0], d_cur.groups[0], cache.h1.groups[0], static_cast<Net>(ro.act_cst));
    equiv_linear_bwd(d_in, d_h1, ro.linear_1, accumulate);
    return;
  }
  // GeneralNonLinearBiasReadoutBlock
  auto d_a2 = IrrepTensor::alloc(ws, pfx + ".b_a2", N, ro.linear_2.in);
  equiv_linear_bwd(d_a2, d_out, ro.linear_2, false);
  auto d_h2 = IrrepTensor::alloc(ws, pfx + ".b_h2", N, ro.linear_mid.out);
  gate_bwd(d_h2, d_a2, cache.h2, ro.gate);
  auto d_a1 = IrrepTensor::alloc(ws, pfx + ".b_a1", N, ro.linear_mid.in);
  equiv_linear_bwd(d_a1, d_h2, ro.linear_mid, false);
  auto d_h1 = IrrepTensor::alloc(ws, pfx + ".b_h1", N, ro.linear_1.out);
  gate_bwd(d_h1, d_a1, cache.h1, ro.gate);
  equiv_linear_bwd(d_in, d_h1, ro.linear_1, accumulate);
}

// --- Symmetric Contraction (Agnostic or Species-Indexed, Packed + Shmem) -----

void sym_contraction_fwd(IrrepTensor& out, const IrrepTensor& msg, IView1D species,
                         const ProductBasisBlock& pb) {
  const int N = msg.n_nodes;
  if (N == 0) return;

  if (pb.has_coupled_basis) {
    const int C = pb.coupled_C;
    auto g0 = msg.groups[0], g1 = msg.groups[1], g2 = msg.groups[2], g3 = msg.groups[3];
    auto o0 = out.groups[0];
    auto o1 = (pb.coupled_lmax_out >= 1) ? out.groups[1] : o0;
    auto o2 = (pb.coupled_lmax_out >= 2) ? out.groups[2] : o0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int work = N * C;
#else
    const int work = N;
#endif
    if (pb.coupled_lmax_out == 0) {
      Kokkos::parallel_for("mp::sym_cb_fwd0", RangePolicy(0, work),
                           SymCoupledFwdFunctor<0>{C, pb.coupled_agnostic, g0, g1, g2, g3, o0, o1, o2, pb.coupled_w, species});
    } else if (pb.coupled_lmax_out == 1) {
      Kokkos::parallel_for("mp::sym_cb_fwd1", RangePolicy(0, work),
                           SymCoupledFwdFunctor<1>{C, pb.coupled_agnostic, g0, g1, g2, g3, o0, o1, o2, pb.coupled_w, species});
    } else {
      Kokkos::parallel_for("mp::sym_cb_fwd2", RangePolicy(0, work),
                           SymCoupledFwdFunctor<2>{C, pb.coupled_agnostic, g0, g1, g2, g3, o0, o1, o2, pb.coupled_w, species});
    }
    return;
  }

  const int n_groups = msg.spec.num_groups();
  if (n_groups < 1 || n_groups > 4)
    throw std::runtime_error("sym_contraction supports lmax in 0..3 (1..4 groups)");
  auto g0 = msg.groups[0];
  auto g1 = (n_groups > 1) ? msg.groups[1] : g0;
  auto g2 = (n_groups > 2) ? msg.groups[2] : g0;
  auto g3 = (n_groups > 3) ? msg.groups[3] : g0;
  const bool agnostic = pb.use_agnostic_product;

  for (std::size_t ci = 0; ci < pb.contractions.size(); ++ci) {
    const auto& sc = pb.contractions[ci];
    const int C = sc.num_features;
    const int m_dim = sc.m_dim;
    const int n_ord = static_cast<int>(sc.orders.size());
    if (n_ord < 1 || n_ord > 3)
      throw std::runtime_error("sym_contraction supports correlation in 1..3");
    auto out_g = out.groups[ci];

    const auto& o1 = sc.orders[0];
    const auto& o2 = (n_ord >= 2) ? sc.orders[1] : o1;
    const auto& o3 = (n_ord >= 3) ? sc.orders[2] : o1;
    const int n1 = o1.n_terms;
    const int n2 = (n_ord >= 2) ? o2.n_terms : 0;
    const int n3 = (n_ord >= 3) ? o3.n_terms : 0;
    auto pk1 = o1.packed, pk2 = o2.packed, pk3 = o3.packed;
    auto w1 = o1.w_eff, w2 = o2.w_eff, w3 = o3.w_eff;

    const bool agn_ci =
        agnostic || (o1.num_elements == 1 && o2.num_elements == 1 && o3.num_elements == 1);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n_tiles = (C + SymFwdShmemFunctor::kTileC - 1) / SymFwdShmemFunctor::kTileC;
    SymFwdShmemFunctor fn{n_tiles, C, m_dim, n_groups, n_ord, n1, n2, n3, agn_ci,
                          g0, g1, g2, g3, out_g, w1, w2, w3, species, pk1, pk2, pk3};
    Kokkos::parallel_for("mp::sym_fwd_sm", SymTileTeamPolicy(N * n_tiles, SymFwdShmemFunctor::kTileC), fn);
    continue;
#endif
    Kokkos::parallel_for(
        "mp::sym_fwd", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / C;
          const int c = idx % C;
          const int s = agn_ci ? 0 : species(n);
          Net x[16];
          x[0] = g0(n, c);
          if (n_groups > 1) {
            x[1] = g1(n * 3 + 0, c);
            x[2] = g1(n * 3 + 1, c);
            x[3] = g1(n * 3 + 2, c);
          }
          if (n_groups > 2) {
            for (int m = 0; m < 5; ++m) x[4 + m] = g2(n * 5 + m, c);
          }
          if (n_groups > 3) {
            for (int m = 0; m < 7; ++m) x[9 + m] = g3(n * 7 + m, c);
          }

          Net acc[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};
          const int off1 = s * n1;
          for (int t = 0; t < n1; ++t) {
            const int pk = pk1(t);
            acc[pk & 0xFF] += w1(off1 + t, c) * x[(pk >> 8) & 0xFF];
          }
          if (n_ord >= 2) {
            const int off2 = s * n2;
            for (int t = 0; t < n2; ++t) {
              const int pk = pk2(t);
              acc[pk & 0xFF] += w2(off2 + t, c) * x[(pk >> 8) & 0xFF] * x[(pk >> 16) & 0xFF];
            }
          }
          if (n_ord >= 3) {
            const int off3 = s * n3;
            for (int t = 0; t < n3; ++t) {
              const int pk = pk3(t);
              acc[pk & 0xFF] += w3(off3 + t, c) * x[(pk >> 8) & 0xFF] * x[(pk >> 16) & 0xFF] *
                                x[(pk >> 24) & 0xFF];
            }
          }
          for (int m = 0; m < m_dim; ++m) out_g(n * m_dim + m, c) = acc[m];
        });
  }
}

void sym_contraction_bwd(IrrepTensor& d_msg, const IrrepTensor& d_out, const IrrepTensor& msg,
                         IView1D species, const ProductBasisBlock& pb) {
  const int N = msg.n_nodes;
  if (N == 0) return;

  if (pb.has_coupled_basis) {
    const int C = pb.coupled_C;
    auto g0 = msg.groups[0], g1 = msg.groups[1], g2 = msg.groups[2], g3 = msg.groups[3];
    auto dg0 = d_msg.groups[0], dg1 = d_msg.groups[1], dg2 = d_msg.groups[2], dg3 = d_msg.groups[3];
    auto do0 = d_out.groups[0];
    auto do1 = (pb.coupled_lmax_out >= 1) ? d_out.groups[1] : do0;
    auto do2 = (pb.coupled_lmax_out >= 2) ? d_out.groups[2] : do0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int work = N * C;
#else
    const int work = N;
#endif
    if (pb.coupled_lmax_out == 0) {
      Kokkos::parallel_for("mp::sym_cb_bwd0", RangePolicy(0, work),
                           SymCoupledBwdFunctor<0>{C, pb.coupled_agnostic, g0, g1, g2, g3, dg0, dg1, dg2, dg3, do0, do1, do2, pb.coupled_w, species});
    } else if (pb.coupled_lmax_out == 1) {
      Kokkos::parallel_for("mp::sym_cb_bwd1", RangePolicy(0, work),
                           SymCoupledBwdFunctor<1>{C, pb.coupled_agnostic, g0, g1, g2, g3, dg0, dg1, dg2, dg3, do0, do1, do2, pb.coupled_w, species});
    } else {
      Kokkos::parallel_for("mp::sym_cb_bwd2", RangePolicy(0, work),
                           SymCoupledBwdFunctor<2>{C, pb.coupled_agnostic, g0, g1, g2, g3, dg0, dg1, dg2, dg3, do0, do1, do2, pb.coupled_w, species});
    }
    return;
  }

  for (auto& g : d_msg.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));

  const int n_groups = msg.spec.num_groups();
  auto g0 = msg.groups[0];
  auto g1 = (n_groups > 1) ? msg.groups[1] : g0;
  auto g2 = (n_groups > 2) ? msg.groups[2] : g0;
  auto g3 = (n_groups > 3) ? msg.groups[3] : g0;
  auto dg0 = d_msg.groups[0];
  auto dg1 = (n_groups > 1) ? d_msg.groups[1] : dg0;
  auto dg2 = (n_groups > 2) ? d_msg.groups[2] : dg0;
  auto dg3 = (n_groups > 3) ? d_msg.groups[3] : dg0;
  const bool agnostic = pb.use_agnostic_product;

  for (std::size_t ci = 0; ci < pb.contractions.size(); ++ci) {
    const auto& sc = pb.contractions[ci];
    const int C = sc.num_features;
    const int m_dim = sc.m_dim;
    const int n_ord = static_cast<int>(sc.orders.size());
    auto dout_g = d_out.groups[ci];
    const auto& o1 = sc.orders[0];
    const auto& o2 = (n_ord >= 2) ? sc.orders[1] : o1;
    const auto& o3 = (n_ord >= 3) ? sc.orders[2] : o1;
    const int n1 = o1.n_terms;
    const int n2 = (n_ord >= 2) ? o2.n_terms : 0;
    const int n3 = (n_ord >= 3) ? o3.n_terms : 0;
    auto pk1 = o1.packed, pk2 = o2.packed, pk3 = o3.packed;
    auto w1 = o1.w_eff, w2 = o2.w_eff, w3 = o3.w_eff;

    const bool agn_ci =
        agnostic || (o1.num_elements == 1 && o2.num_elements == 1 && o3.num_elements == 1);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n_tiles = (C + SymBwdShmemFunctor::kTileC - 1) / SymBwdShmemFunctor::kTileC;
    SymBwdShmemFunctor fn{n_tiles, C, m_dim, n_groups, n_ord, n1, n2, n3, agn_ci,
                          g0, g1, g2, g3, dg0, dg1, dg2, dg3, dout_g, w1, w2, w3,
                          species, pk1, pk2, pk3};
    Kokkos::parallel_for("mp::sym_bwd_sm", SymTileTeamPolicy(N * n_tiles, SymBwdShmemFunctor::kTileC), fn);
    continue;
#endif
    Kokkos::parallel_for(
        "mp::sym_bwd", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / C;
          const int c = idx % C;
          const int s = agn_ci ? 0 : species(n);
          Net x[16];
          x[0] = g0(n, c);
          if (n_groups > 1) {
            x[1] = g1(n * 3 + 0, c);
            x[2] = g1(n * 3 + 1, c);
            x[3] = g1(n * 3 + 2, c);
          }
          if (n_groups > 2) {
            for (int m = 0; m < 5; ++m) x[4 + m] = g2(n * 5 + m, c);
          }
          if (n_groups > 3) {
            for (int m = 0; m < 7; ++m) x[9 + m] = g3(n * 7 + m, c);
          }

          Net go[7];
          for (int m = 0; m < m_dim; ++m) go[m] = dout_g(n * m_dim + m, c);

          Net dx[16];
          for (int k = 0; k < 16; ++k) dx[k] = Net(0);

          const int off1 = s * n1;
          for (int t = 0; t < n1; ++t) {
            const int pk = pk1(t);
            dx[(pk >> 8) & 0xFF] += go[pk & 0xFF] * w1(off1 + t, c);
          }
          if (n_ord >= 2) {
            const int off2 = s * n2;
            for (int t = 0; t < n2; ++t) {
              const int pk = pk2(t);
              const Net gw = go[pk & 0xFF] * w2(off2 + t, c);
              const int a = (pk >> 8) & 0xFF;
              const int b = (pk >> 16) & 0xFF;
              dx[a] += gw * x[b];
              dx[b] += gw * x[a];
            }
          }
          if (n_ord >= 3) {
            const int off3 = s * n3;
            for (int t = 0; t < n3; ++t) {
              const int pk = pk3(t);
              const Net gw = go[pk & 0xFF] * w3(off3 + t, c);
              const int a = (pk >> 8) & 0xFF;
              const int b = (pk >> 16) & 0xFF;
              const int d = (pk >> 24) & 0xFF;
              dx[a] += gw * x[b] * x[d];
              dx[b] += gw * x[a] * x[d];
              dx[d] += gw * x[a] * x[b];
            }
          }

          dg0(n, c) += dx[0];
          if (n_groups > 1) {
            dg1(n * 3 + 0, c) += dx[1];
            dg1(n * 3 + 1, c) += dx[2];
            dg1(n * 3 + 2, c) += dx[3];
          }
          if (n_groups > 2) {
            for (int m = 0; m < 5; ++m) dg2(n * 5 + m, c) += dx[4 + m];
          }
          if (n_groups > 3) {
            for (int m = 0; m < 7; ++m) dg3(n * 7 + m, c) += dx[9 + m];
          }
        });
  }
}

void add_irrep_tensors(IrrepTensor& dst, const IrrepTensor& src) {
  for (std::size_t g = 0; g < dst.groups.size(); ++g) {
    auto d = dst.groups[g];
    auto s = src.groups[g];
    const int R = static_cast<int>(d.extent(0));
    const int C = static_cast<int>(d.extent(1));
    if (R == 0 || C == 0) continue;
    Kokkos::parallel_for(
        "mp::add_ir", RangePolicy(0, R * C), KOKKOS_LAMBDA(const int idx) {
          const int r = idx / C;
          const int c = idx % C;
          d(r, c) += s(r, c);
        });
  }
}

template <int Lmax>
struct SymCoupledFwdFunctor {
  static constexpr int kP = (Lmax == 0) ? 13 : ((Lmax == 1) ? 29 : 49);
  int C;
  bool agnostic;
  View2D g0, g1, g2, g3, o0, o1, o2, w;
  IView1D species;

  KOKKOS_INLINE_FUNCTION void eval(const int n, const int c, const int off) const {
    const Net x0 = g0(n, c);
    const Net x1[3] = {g1(n * 3 + 0, c), g1(n * 3 + 1, c), g1(n * 3 + 2, c)};
    const Net x2[5] = {g2(n * 5 + 0, c), g2(n * 5 + 1, c), g2(n * 5 + 2, c),
                       g2(n * 5 + 3, c), g2(n * 5 + 4, c)};
    const Net x3[7] = {g3(n * 7 + 0, c), g3(n * 7 + 1, c), g3(n * 7 + 2, c),
                       g3(n * 7 + 3, c), g3(n * 7 + 4, c), g3(n * 7 + 5, c), g3(n * 7 + 6, c)};

    const Net p00 = x0 * x0;
    const Net p11 = x1[0] * x1[0] + x1[1] * x1[1] + x1[2] * x1[2];
    const Net p22 = x2[0] * x2[0] + x2[1] * x2[1] + x2[2] * x2[2] + x2[3] * x2[3] + x2[4] * x2[4];
    const Net p33 = x3[0] * x3[0] + x3[1] * x3[1] + x3[2] * x3[2] + x3[3] * x3[3] +
                    x3[4] * x3[4] + x3[5] * x3[5] + x3[6] * x3[6];

    Net p11_2[5], p13_2[5], p22_2[5], p33_2[5];
    detail::cg_11_2(x1, x1, p11_2);
    detail::cg_13_2(x1, x3, p13_2);
    detail::cg_22_2(x2, x2, p22_2);
    detail::cg_33_2(x3, x3, p33_2);

    // l_out = 0 (13 weights)
    {
      const Net w0_0 = w(off + 0, c), w0_1 = w(off + 1, c), w0_2 = w(off + 2, c),
                w0_3 = w(off + 3, c), w0_4 = w(off + 4, c), w0_5 = w(off + 5, c),
                w0_6 = w(off + 6, c), w0_7 = w(off + 7, c), w0_8 = w(off + 8, c),
                w0_9 = w(off + 9, c), w0_10 = w(off + 10, c), w0_11 = w(off + 11, c),
                w0_12 = w(off + 12, c);
      Net acc = x0 * (w0_0 + w0_1 * x0 + w0_5 * p00 + w0_6 * p11 + w0_7 * p22 + w0_8 * p33) +
                w0_2 * p11 + w0_3 * p22 + w0_4 * p33;
      for (int m = 0; m < 5; ++m) {
        acc += x2[m] * (w0_9 * p11_2[m] + w0_10 * p13_2[m] + w0_11 * p22_2[m] + w0_12 * p33_2[m]);
      }
      o0(n, c) = acc;
    }

    if constexpr (Lmax >= 1) {
      Net p12_1[3], p23_1[3];
      detail::cg_12_1(x1, x2, p12_1);
      detail::cg_23_1(x2, x3, p23_1);

      // l_out = 1 (16 weights at off + 13..28)
      {
        const Net w1_0 = w(off + 13, c), w1_1 = w(off + 14, c), w1_2 = w(off + 15, c),
                  w1_3 = w(off + 16, c), w1_4 = w(off + 17, c), w1_5 = w(off + 18, c),
                  w1_6 = w(off + 19, c), w1_7 = w(off + 20, c), w1_8 = w(off + 21, c),
                  w1_9 = w(off + 22, c), w1_10 = w(off + 23, c), w1_11 = w(off + 24, c),
                  w1_12 = w(off + 25, c), w1_13 = w(off + 26, c), w1_14 = w(off + 27, c),
                  w1_15 = w(off + 28, c);
        const Net s_x1 = w1_0 + w1_1 * x0 + w1_4 * p00 + w1_7 * p11 + w1_9 * p22 + w1_11 * p33;
        const Net s_12 = w1_2 + w1_5 * x0;
        const Net s_23 = w1_3 + w1_6 * x0;
        Net u2[5], u1[3], t1a[3], t1b[3], t1c[3];
        for (int m = 0; m < 5; ++m) u2[m] = w1_8 * p11_2[m] + w1_13 * p22_2[m] + w1_15 * p33_2[m];
        for (int m = 0; m < 3; ++m) u1[m] = w1_10 * p12_1[m] + w1_14 * p23_1[m];
        detail::cg_23_1(u2, x3, t1a);
        detail::cg_12_1(u1, x2, t1b);
        detail::cg_12_1(x1, p33_2, t1c);
        for (int m = 0; m < 3; ++m) {
          o1(n * 3 + m, c) = s_x1 * x1[m] + s_12 * p12_1[m] + s_23 * p23_1[m] +
                             t1a[m] + t1b[m] + w1_12 * t1c[m];
        }
      }

      if constexpr (Lmax >= 2) {
        // l_out = 2 (20 weights at off + 29..48)
        const Net w2_0 = w(off + 29, c), w2_1 = w(off + 30, c), w2_2 = w(off + 31, c),
                  w2_3 = w(off + 32, c), w2_4 = w(off + 33, c), w2_5 = w(off + 34, c),
                  w2_6 = w(off + 35, c), w2_7 = w(off + 36, c), w2_8 = w(off + 37, c),
                  w2_9 = w(off + 38, c), w2_10 = w(off + 39, c), w2_11 = w(off + 40, c),
                  w2_12 = w(off + 41, c), w2_13 = w(off + 42, c), w2_14 = w(off + 43, c),
                  w2_15 = w(off + 44, c), w2_16 = w(off + 45, c), w2_17 = w(off + 46, c),
                  w2_18 = w(off + 47, c), w2_19 = w(off + 48, c);
        const Net s_x2 = w2_0 + w2_1 * x0 + w2_6 * p00 + w2_11 * p11 + w2_16 * p22 + w2_17 * p33;
        const Net s_11 = w2_2 + w2_7 * x0;
        const Net s_13 = w2_3 + w2_8 * x0;
        const Net s_22 = w2_4 + w2_9 * x0;
        const Net s_33 = w2_5 + w2_10 * x0;
        Net v1a[3], v1b[3], v2c[5], t2a[5], t2b[5], t2c[5];
        for (int m = 0; m < 3; ++m) {
          v1a[m] = w2_12 * p12_1[m] + w2_14 * p23_1[m];
          v1b[m] = w2_13 * p12_1[m] + w2_18 * p23_1[m];
        }
        for (int m = 0; m < 5; ++m) v2c[m] = w2_15 * p13_2[m] + w2_19 * p33_2[m];
        detail::cg_11_2(v1a, x1, t2a);
        detail::cg_13_2(v1b, x3, t2b);
        detail::cg_22_2(v2c, x2, t2c);
        for (int m = 0; m < 5; ++m) {
          o2(n * 5 + m, c) = s_x2 * x2[m] + s_11 * p11_2[m] + s_13 * p13_2[m] +
                             s_22 * p22_2[m] + s_33 * p33_2[m] + t2a[m] + t2b[m] + t2c[m];
        }
      }
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(const int idx) const {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n = idx / C;
    const int c = idx % C;
    const int off = (agnostic ? 0 : species(n)) * kP;
    eval(n, c, off);
#else
    const int n = idx;
    const int off = (agnostic ? 0 : species(n)) * kP;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int c = 0; c < C; ++c) eval(n, c, off);
#endif
  }
};

template <int Lmax>
struct SymCoupledBwdFunctor {
  static constexpr int kP = (Lmax == 0) ? 13 : ((Lmax == 1) ? 29 : 49);
  int C;
  bool agnostic;
  View2D g0, g1, g2, g3, dg0, dg1, dg2, dg3, do0, do1, do2, w;
  IView1D species;

  KOKKOS_INLINE_FUNCTION void eval(const int n, const int c, const int off) const {
    const Net x0 = g0(n, c);
    const Net x1[3] = {g1(n * 3 + 0, c), g1(n * 3 + 1, c), g1(n * 3 + 2, c)};
    const Net x2[5] = {g2(n * 5 + 0, c), g2(n * 5 + 1, c), g2(n * 5 + 2, c),
                       g2(n * 5 + 3, c), g2(n * 5 + 4, c)};
    const Net x3[7] = {g3(n * 7 + 0, c), g3(n * 7 + 1, c), g3(n * 7 + 2, c),
                       g3(n * 7 + 3, c), g3(n * 7 + 4, c), g3(n * 7 + 5, c), g3(n * 7 + 6, c)};

    const Net p00 = x0 * x0;
    const Net p11 = x1[0] * x1[0] + x1[1] * x1[1] + x1[2] * x1[2];
    const Net p22 = x2[0] * x2[0] + x2[1] * x2[1] + x2[2] * x2[2] + x2[3] * x2[3] + x2[4] * x2[4];
    const Net p33 = x3[0] * x3[0] + x3[1] * x3[1] + x3[2] * x3[2] + x3[3] * x3[3] +
                    x3[4] * x3[4] + x3[5] * x3[5] + x3[6] * x3[6];

    Net p11_2[5], p13_2[5], p22_2[5], p33_2[5];
    detail::cg_11_2(x1, x1, p11_2);
    detail::cg_13_2(x1, x3, p13_2);
    detail::cg_22_2(x2, x2, p22_2);
    detail::cg_33_2(x3, x3, p33_2);

    Net dx0 = Net(0);
    Net dx1[3] = {}, dx2[5] = {}, dx3[7] = {};
    Net dp00 = Net(0), dp11 = Net(0), dp22 = Net(0), dp33 = Net(0);
    Net dp11_2[5] = {}, dp13_2[5] = {}, dp22_2[5] = {}, dp33_2[5] = {};

    // Backprop from l_out = 0
    {
      const Net go0 = do0(n, c);
      const Net w0_0 = w(off + 0, c), w0_1 = w(off + 1, c), w0_2 = w(off + 2, c),
                w0_3 = w(off + 3, c), w0_4 = w(off + 4, c), w0_5 = w(off + 5, c),
                w0_6 = w(off + 6, c), w0_7 = w(off + 7, c), w0_8 = w(off + 8, c),
                w0_9 = w(off + 9, c), w0_10 = w(off + 10, c), w0_11 = w(off + 11, c),
                w0_12 = w(off + 12, c);
      dx0 += go0 * (w0_0 + w0_5 * p00 + w0_6 * p11 + w0_7 * p22 + w0_8 * p33);
      dp00 += go0 * (w0_1 + w0_5 * x0);
      dp11 += go0 * (w0_2 + w0_6 * x0);
      dp22 += go0 * (w0_3 + w0_7 * x0);
      dp33 += go0 * (w0_4 + w0_8 * x0);
      for (int m = 0; m < 5; ++m) {
        dx2[m] += go0 * (w0_9 * p11_2[m] + w0_10 * p13_2[m] + w0_11 * p22_2[m] + w0_12 * p33_2[m]);
        const Net gx2 = go0 * x2[m];
        dp11_2[m] += w0_9 * gx2;
        dp13_2[m] += w0_10 * gx2;
        dp22_2[m] += w0_11 * gx2;
        dp33_2[m] += w0_12 * gx2;
      }
    }

    if constexpr (Lmax >= 1) {
      Net p12_1[3], p23_1[3];
      detail::cg_12_1(x1, x2, p12_1);
      detail::cg_23_1(x2, x3, p23_1);
      Net dp12_1[3] = {}, dp23_1[3] = {};

      // Backprop from l_out = 1
      {
        const Net go1[3] = {do1(n * 3 + 0, c), do1(n * 3 + 1, c), do1(n * 3 + 2, c)};
        const Net w1_0 = w(off + 13, c), w1_1 = w(off + 14, c), w1_2 = w(off + 15, c),
                  w1_3 = w(off + 16, c), w1_4 = w(off + 17, c), w1_5 = w(off + 18, c),
                  w1_6 = w(off + 19, c), w1_7 = w(off + 20, c), w1_8 = w(off + 21, c),
                  w1_9 = w(off + 22, c), w1_10 = w(off + 23, c), w1_11 = w(off + 24, c),
                  w1_12 = w(off + 25, c), w1_13 = w(off + 26, c), w1_14 = w(off + 27, c),
                  w1_15 = w(off + 28, c);
        const Net s_x1 = w1_0 + w1_1 * x0 + w1_4 * p00 + w1_7 * p11 + w1_9 * p22 + w1_11 * p33;
        const Net s_12 = w1_2 + w1_5 * x0;
        const Net s_23 = w1_3 + w1_6 * x0;
        const Net d_sx1 = go1[0] * x1[0] + go1[1] * x1[1] + go1[2] * x1[2];
        const Net d_s12 = go1[0] * p12_1[0] + go1[1] * p12_1[1] + go1[2] * p12_1[2];
        const Net d_s23 = go1[0] * p23_1[0] + go1[1] * p23_1[1] + go1[2] * p23_1[2];
        dx0 += d_sx1 * w1_1 + d_s12 * w1_5 + d_s23 * w1_6;
        dp00 += d_sx1 * w1_4;
        dp11 += d_sx1 * w1_7;
        dp22 += d_sx1 * w1_9;
        dp33 += d_sx1 * w1_11;
        for (int m = 0; m < 3; ++m) {
          dx1[m] += s_x1 * go1[m];
          dp12_1[m] += s_12 * go1[m];
          dp23_1[m] += s_23 * go1[m];
        }
        Net u2[5], u1[3], du2[5] = {}, du1[3] = {};
        for (int m = 0; m < 5; ++m) u2[m] = w1_8 * p11_2[m] + w1_13 * p22_2[m] + w1_15 * p33_2[m];
        for (int m = 0; m < 3; ++m) u1[m] = w1_10 * p12_1[m] + w1_14 * p23_1[m];
        detail::cg_23_1_bwd(u2, x3, go1, du2, dx3);
        detail::cg_12_1_bwd(u1, x2, go1, du1, dx2);
        const Net g1w12[3] = {w1_12 * go1[0], w1_12 * go1[1], w1_12 * go1[2]};
        detail::cg_12_1_bwd(x1, p33_2, g1w12, dx1, dp33_2);
        for (int m = 0; m < 5; ++m) {
          dp11_2[m] += w1_8 * du2[m];
          dp22_2[m] += w1_13 * du2[m];
          dp33_2[m] += w1_15 * du2[m];
        }
        for (int m = 0; m < 3; ++m) {
          dp12_1[m] += w1_10 * du1[m];
          dp23_1[m] += w1_14 * du1[m];
        }
      }

      if constexpr (Lmax >= 2) {
        // Backprop from l_out = 2
        const Net go2[5] = {do2(n * 5 + 0, c), do2(n * 5 + 1, c), do2(n * 5 + 2, c),
                            do2(n * 5 + 3, c), do2(n * 5 + 4, c)};
        const Net w2_0 = w(off + 29, c), w2_1 = w(off + 30, c), w2_2 = w(off + 31, c),
                  w2_3 = w(off + 32, c), w2_4 = w(off + 33, c), w2_5 = w(off + 34, c),
                  w2_6 = w(off + 35, c), w2_7 = w(off + 36, c), w2_8 = w(off + 37, c),
                  w2_9 = w(off + 38, c), w2_10 = w(off + 39, c), w2_11 = w(off + 40, c),
                  w2_12 = w(off + 41, c), w2_13 = w(off + 42, c), w2_14 = w(off + 43, c),
                  w2_15 = w(off + 44, c), w2_16 = w(off + 45, c), w2_17 = w(off + 46, c),
                  w2_18 = w(off + 47, c), w2_19 = w(off + 48, c);
        const Net s_x2 = w2_0 + w2_1 * x0 + w2_6 * p00 + w2_11 * p11 + w2_16 * p22 + w2_17 * p33;
        const Net s_11 = w2_2 + w2_7 * x0;
        const Net s_13 = w2_3 + w2_8 * x0;
        const Net s_22 = w2_4 + w2_9 * x0;
        const Net s_33 = w2_5 + w2_10 * x0;
        Net d_sx2 = Net(0), d_s11 = Net(0), d_s13 = Net(0), d_s22 = Net(0), d_s33 = Net(0);
        for (int m = 0; m < 5; ++m) {
          d_sx2 += go2[m] * x2[m];
          d_s11 += go2[m] * p11_2[m];
          d_s13 += go2[m] * p13_2[m];
          d_s22 += go2[m] * p22_2[m];
          d_s33 += go2[m] * p33_2[m];
          dx2[m] += s_x2 * go2[m];
          dp11_2[m] += s_11 * go2[m];
          dp13_2[m] += s_13 * go2[m];
          dp22_2[m] += s_22 * go2[m];
          dp33_2[m] += s_33 * go2[m];
        }
        dx0 += d_sx2 * w2_1 + d_s11 * w2_7 + d_s13 * w2_8 + d_s22 * w2_9 + d_s33 * w2_10;
        dp00 += d_sx2 * w2_6;
        dp11 += d_sx2 * w2_11;
        dp22 += d_sx2 * w2_16;
        dp33 += d_sx2 * w2_17;

        Net v1a[3], v1b[3], v2c[5], dv1a[3] = {}, dv1b[3] = {}, dv2c[5] = {};
        for (int m = 0; m < 3; ++m) {
          v1a[m] = w2_12 * p12_1[m] + w2_14 * p23_1[m];
          v1b[m] = w2_13 * p12_1[m] + w2_18 * p23_1[m];
        }
        for (int m = 0; m < 5; ++m) v2c[m] = w2_15 * p13_2[m] + w2_19 * p33_2[m];
        detail::cg_11_2_bwd(v1a, x1, go2, dv1a, dx1);
        detail::cg_13_2_bwd(v1b, x3, go2, dv1b, dx3);
        detail::cg_22_2_bwd(v2c, x2, go2, dv2c, dx2);
        for (int m = 0; m < 3; ++m) {
          dp12_1[m] += w2_12 * dv1a[m] + w2_13 * dv1b[m];
          dp23_1[m] += w2_14 * dv1a[m] + w2_18 * dv1b[m];
        }
        for (int m = 0; m < 5; ++m) {
          dp13_2[m] += w2_15 * dv2c[m];
          dp33_2[m] += w2_19 * dv2c[m];
        }
      }

      detail::cg_12_1_bwd(x1, x2, dp12_1, dx1, dx2);
      detail::cg_23_1_bwd(x2, x3, dp23_1, dx2, dx3);
    }

    // Backprop through shared nu=2 intermediates
    dx0 += Net(2) * x0 * dp00;
    for (int m = 0; m < 3; ++m) dx1[m] += Net(2) * x1[m] * dp11;
    for (int m = 0; m < 5; ++m) dx2[m] += Net(2) * x2[m] * dp22;
    for (int m = 0; m < 7; ++m) dx3[m] += Net(2) * x3[m] * dp33;
    detail::cg_11_2_sym_bwd(x1, dp11_2, dx1);
    detail::cg_13_2_bwd(x1, x3, dp13_2, dx1, dx3);
    detail::cg_22_2_sym_bwd(x2, dp22_2, dx2);
    detail::cg_33_2_sym_bwd(x3, dp33_2, dx3);

    dg0(n, c) = dx0;
    for (int m = 0; m < 3; ++m) dg1(n * 3 + m, c) = dx1[m];
    for (int m = 0; m < 5; ++m) dg2(n * 5 + m, c) = dx2[m];
    for (int m = 0; m < 7; ++m) dg3(n * 7 + m, c) = dx3[m];
  }

  KOKKOS_INLINE_FUNCTION void operator()(const int idx) const {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const int n = idx / C;
    const int c = idx % C;
    const int off = (agnostic ? 0 : species(n)) * kP;
    eval(n, c, off);
#else
    const int n = idx;
    const int off = (agnostic ? 0 : species(n)) * kP;
#if defined(_OPENMP)
#pragma omp simd
#endif
    for (int c = 0; c < C; ++c) eval(n, c, off);
#endif
  }
};

}  // namespace mace_polar
