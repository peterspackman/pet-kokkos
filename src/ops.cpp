#include "mace_polar/ops.hpp"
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
      add_bias_rows(nxt, layer.bias);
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
      silu_fwd(nxt, cur, Net(1));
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
      silu_bwd(d_prev, d_cur, cache.pre_acts[li], Net(1));
      d_cur = d_prev;
    }
  }
  return d_cur;
}

}  // namespace

// --- Equivariant Linear ------------------------------------------------------

void equiv_linear_fwd(IrrepTensor& out, const IrrepTensor& in, const EquivLinear& lin,
                      bool accumulate) {
  const int G_out = lin.out.num_groups();
  std::vector<bool> written(G_out, accumulate);
  for (const auto& ins : lin.instrs) {
    const Net beta = written[ins.i_out] ? Net(1) : Net(0);
    linear_fwd(out.groups[ins.i_out], in.groups[ins.i_in], ins.weight, beta);
    written[ins.i_out] = true;
  }
  for (int g = 0; g < G_out; ++g) {
    if (!written[g]) Kokkos::deep_copy(out.groups[g], Net(0));
  }
  for (const auto& bi : lin.biases) {
    add_bias_rows(out.groups[bi.i_out], bi.bias);
  }
}

void equiv_linear_bwd(IrrepTensor& d_in, const IrrepTensor& d_out, const EquivLinear& lin,
                      bool accumulate) {
  const int G_in = lin.in.num_groups();
  std::vector<bool> written(G_in, accumulate);
  for (const auto& ins : lin.instrs) {
    const Net beta = written[ins.i_in] ? Net(1) : Net(0);
    linear_bwd_x(d_in.groups[ins.i_in], d_out.groups[ins.i_out], ins.weight, beta);
    written[ins.i_in] = true;
  }
  for (int g = 0; g < G_in; ++g) {
    if (!written[g]) Kokkos::deep_copy(d_in.groups[g], Net(0));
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
                       const IrrepTensor& in1, const IrrepTensor& in2, const SparseUvuTP& tp) {
  const int N = in1.n_nodes;
  for (auto& g : out.groups) Kokkos::deep_copy(g, Net(0));
  if (N == 0) return;

  for (std::size_t pi = 0; pi < tp.paths.size(); ++pi) {
    const auto& p = tp.paths[pi];
    const int dim = 2 * p.l + 1;
    const int mul1 = p.mul1;
    if (p.mode == SparseUvuPath::Mode::Dot) {
      // weighted_x2[n*dim+m, u] = sum_v W[u, v] * in2[n*dim+m, v]
      View2D wx2 = ws.n2(pfx + ".dot_tmp" + std::to_string(pi), N * dim, mul1);
      linear_fwd(wx2, in2.groups[p.i_in2], p.weight, Net(0));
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
      // Scale: mixed[n, u] = sum_v W[u, v] * in2[n, v]; out[n*dim+m, u] += in1[n*dim+m, u] * mixed[n, u]
      View2D mixed = ws.n2(pfx + ".sc_tmp" + std::to_string(pi), N, mul1);
      linear_fwd(mixed, in2.groups[p.i_in2], p.weight, Net(0));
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
                       const IrrepTensor& in2, const SparseUvuTP& tp, bool acc_in1, bool acc_in2) {
  const int N = in1.n_nodes;
  if (!acc_in1) {
    for (auto& g : d_in1.groups) Kokkos::deep_copy(g, Net(0));
  }
  if (!acc_in2) {
    for (auto& g : d_in2.groups) Kokkos::deep_copy(g, Net(0));
  }
  if (N == 0) return;

  for (std::size_t pi = 0; pi < tp.paths.size(); ++pi) {
    const auto& p = tp.paths[pi];
    const int dim = 2 * p.l + 1;
    const int mul1 = p.mul1;
    if (p.mode == SparseUvuPath::Mode::Dot) {
      // Forward: wx2 = in2 @ W^T; y[n, u] += sum_m in1[n*dim+m, u] * wx2[n*dim+m, u]
      // Backward:
      //   d_in1[n*dim+m, u] += d_y[n, u] * wx2[n*dim+m, u]
      //   d_wx2[n*dim+m, u]  = d_y[n, u] * in1[n*dim+m, u]
      //   d_in2 += d_wx2 @ W
      View2D wx2 = ws.n2(pfx + ".bdot_wx2_" + std::to_string(pi), N * dim, mul1);
      View2D dwx2 = ws.n2(pfx + ".bdot_dwx2_" + std::to_string(pi), N * dim, mul1);
      linear_fwd(wx2, in2.groups[p.i_in2], p.weight, Net(0));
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
      // Forward: mixed = in2 @ W^T; y[n*dim+m, u] += in1[n*dim+m, u] * mixed[n, u]
      // Backward:
      //   d_in1[n*dim+m, u] += d_y[n*dim+m, u] * mixed[n, u]
      //   d_mixed[n, u]      = sum_m d_y[n*dim+m, u] * in1[n*dim+m, u]
      //   d_in2 += d_mixed @ W
      View2D mixed = ws.n2(pfx + ".bsc_m_" + std::to_string(pi), N, mul1);
      View2D dmixed = ws.n2(pfx + ".bsc_dm_" + std::to_string(pi), N, mul1);
      linear_fwd(mixed, in2.groups[p.i_in2], p.weight, Net(0));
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

// --- Edge Convolution Tensor Product + Scatter (Zero-Atomic CSR) -------------

void conv_tp_scatter_fwd(IrrepTensor& msg, const IrrepTensor& node_up, View2D sh, View2D tp_w,
                         IView1D edge_src, IView1D dst_offsets, IView1D dst_edges,
                         const ConvTP& tp) {
  const int N = msg.n_nodes;
  if (N == 0) return;

  auto cg_m1 = tp.cg_m1;
  auto cg_m2 = tp.cg_m2;
  auto cg_m3 = tp.cg_m3;
  auto cg_val = tp.cg_val;

  // Fast fused path for Layer 0 (all 4 instructions are 0e x l -> l with l=0,1,2,3 and same mul!)
  const bool is_layer0_scalar =
      (tp.instrs.size() == 4 &&
       tp.instrs[0].l1 == 0 && tp.instrs[0].l2 == 0 && tp.instrs[0].l3 == 0 &&
       tp.instrs[1].l1 == 0 && tp.instrs[1].l2 == 1 && tp.instrs[1].l3 == 1 &&
       tp.instrs[2].l1 == 0 && tp.instrs[2].l2 == 2 && tp.instrs[2].l3 == 2 &&
       tp.instrs[3].l1 == 0 && tp.instrs[3].l2 == 3 && tp.instrs[3].l3 == 3 &&
       tp.instrs[0].mul == tp.instrs[1].mul && tp.instrs[0].mul == tp.instrs[2].mul &&
       tp.instrs[0].mul == tp.instrs[3].mul);

  if (is_layer0_scalar) {
    const int mul = tp.instrs[0].mul;
    const int wo0 = tp.instrs[0].w_offset;
    const int wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset;
    const int wo3 = tp.instrs[3].w_offset;
    // Note: for 0 x l -> l, wigner_3j(0, l, l) * path_weight = 1.0 on diagonal m2==m3
    // Read exact diagonal factor from cg_val[cg_begin] for 100% fidelity!
    auto x0 = node_up.groups[0];
    auto o0 = msg.groups[0];
    auto o1 = msg.groups[1];
    auto o2 = msg.groups[2];
    auto o3 = msg.groups[3];
    const int cb0 = tp.instrs[0].cg_begin;
    const int cb1 = tp.instrs[1].cg_begin;
    const int cb2 = tp.instrs[2].cg_begin;
    const int cb3 = tp.instrs[3].cg_begin;

    Kokkos::parallel_for(
        "mp::conv_tp_l0_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul;
          const int c = idx % mul;
          const int k0 = dst_offsets(dst);
          const int k1 = dst_offsets(dst + 1);
          const Net f0 = cg_val(cb0);
          const Net f1 = cg_val(cb1);
          const Net f2 = cg_val(cb2);
          const Net f3 = cg_val(cb3);

          Net a0 = Net(0);
          Net a1[3] = {Net(0), Net(0), Net(0)};
          Net a2[5] = {Net(0), Net(0), Net(0), Net(0), Net(0)};
          Net a3[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};

          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k);
            const Net xv = x0(edge_src(e), c);
            const Net s0 = xv * tp_w(e, wo0 + c) * f0;
            const Net s1 = xv * tp_w(e, wo1 + c) * f1;
            const Net s2 = xv * tp_w(e, wo2 + c) * f2;
            const Net s3 = xv * tp_w(e, wo3 + c) * f3;
            a0 += s0 * sh(e, 0);
            for (int m = 0; m < 3; ++m) a1[m] += s1 * sh(e, 1 + m);
            for (int m = 0; m < 5; ++m) a2[m] += s2 * sh(e, 4 + m);
            for (int m = 0; m < 7; ++m) a3[m] += s3 * sh(e, 9 + m);
          }

          o0(dst, c) = a0;
          for (int m = 0; m < 3; ++m) o1(dst * 3 + m, c) = a1[m];
          for (int m = 0; m < 5; ++m) o2(dst * 5 + m, c) = a2[m];
          for (int m = 0; m < 7; ++m) o3(dst * 7 + m, c) = a3[m];
        });
    return;
  }

  // General zero-atomic CSR path: one thread per (dst, c) per instruction!
  for (const auto& ins : tp.instrs) {
    const int d1 = 2 * ins.l1 + 1;
    const int d3 = 2 * ins.l3 + 1;
    const int sh_off = ins.l2 * ins.l2;
    const int mul = ins.mul;
    const int w_off = ins.w_offset;
    const int cg_b = ins.cg_begin;
    const int cg_e = ins.cg_end;
    auto x1 = node_up.groups[ins.i_in1];
    auto out_g = msg.groups[ins.i_out];

    Kokkos::parallel_for(
        "mp::conv_tp_fwd_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul;
          const int c = idx % mul;
          const int k0 = dst_offsets(dst);
          const int k1 = dst_offsets(dst + 1);
          Net acc[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k);
            const int src = edge_src(e);
            const Net w = tp_w(e, w_off + c);
            for (int t = cg_b; t < cg_e; ++t) {
              acc[cg_m3(t)] += w * cg_val(t) * x1(src * d1 + cg_m1(t), c) *
                               sh(e, sh_off + cg_m2(t));
            }
          }
          for (int m3 = 0; m3 < d3; ++m3) out_g(dst * d3 + m3, c) = acc[m3];
        });
  }
}

void conv_tp_scatter_bwd(IrrepTensor& d_node_up, View2D d_sh, View2D d_tp_w,
                         const IrrepTensor& d_msg, const IrrepTensor& node_up, View2D sh,
                         View2D tp_w, IView1D edge_src, IView1D edge_dst, IView1D src_offsets,
                         const ConvTP& tp) {
  for (auto& g : d_node_up.groups) Kokkos::deep_copy(g, Net(0));
  Kokkos::deep_copy(d_sh, Net(0));
  const int N = d_node_up.n_nodes;
  const int E = static_cast<int>(edge_src.extent(0));
  if (E == 0) return;

  auto cg_m1 = tp.cg_m1;
  auto cg_m2 = tp.cg_m2;
  auto cg_m3 = tp.cg_m3;
  auto cg_val = tp.cg_val;

  // Fast fused path for Layer 0 (l1 == 0, 4 diagonal instructions; d_node_up is unused at layer 0,
  // but we still compute it cleanly if needed with zero atomics!)
  const bool is_layer0_scalar =
      (tp.instrs.size() == 4 &&
       tp.instrs[0].l1 == 0 && tp.instrs[0].l2 == 0 && tp.instrs[0].l3 == 0 &&
       tp.instrs[1].l1 == 0 && tp.instrs[1].l2 == 1 && tp.instrs[1].l3 == 1 &&
       tp.instrs[2].l1 == 0 && tp.instrs[2].l2 == 2 && tp.instrs[2].l3 == 2 &&
       tp.instrs[3].l1 == 0 && tp.instrs[3].l2 == 3 && tp.instrs[3].l3 == 3 &&
       tp.instrs[0].mul == tp.instrs[1].mul && tp.instrs[0].mul == tp.instrs[2].mul &&
       tp.instrs[0].mul == tp.instrs[3].mul);

  if (is_layer0_scalar) {
    const int mul = tp.instrs[0].mul;
    const int wo0 = tp.instrs[0].w_offset;
    const int wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset;
    const int wo3 = tp.instrs[3].w_offset;
    const int cb0 = tp.instrs[0].cg_begin;
    const int cb1 = tp.instrs[1].cg_begin;
    const int cb2 = tp.instrs[2].cg_begin;
    const int cb3 = tp.instrs[3].cg_begin;
    auto x0 = node_up.groups[0];
    auto dm0 = d_msg.groups[0];
    auto dm1 = d_msg.groups[1];
    auto dm2 = d_msg.groups[2];
    auto dm3 = d_msg.groups[3];

    // 1. d_tp_w for all 4 l=0..3 outputs in ONE coalesced launch (zero atomics!)
    Kokkos::parallel_for(
        "mp::conv_tp_l0_bwd_w", RangePolicy(0, E * mul), KOKKOS_LAMBDA(const int idx) {
          const int e = idx / mul;
          const int c = idx % mul;
          const int dst = edge_dst(e);
          const Net xv = x0(edge_src(e), c);

          d_tp_w(e, wo0 + c) = xv * cg_val(cb0) * sh(e, 0) * dm0(dst, c);
          Net g1 = Net(0);
          for (int m = 0; m < 3; ++m) g1 += sh(e, 1 + m) * dm1(dst * 3 + m, c);
          d_tp_w(e, wo1 + c) = xv * cg_val(cb1) * g1;
          Net g2 = Net(0);
          for (int m = 0; m < 5; ++m) g2 += sh(e, 4 + m) * dm2(dst * 5 + m, c);
          d_tp_w(e, wo2 + c) = xv * cg_val(cb2) * g2;
          Net g3 = Net(0);
          for (int m = 0; m < 7; ++m) g3 += sh(e, 9 + m) * dm3(dst * 7 + m, c);
          d_tp_w(e, wo3 + c) = xv * cg_val(cb3) * g3;
        });

    // 2. d_sh for all 16 spherical harmonics in ONE fused pass over mul per edge!
    // Reads x0(src, c) ONCE per channel instead of 16x -> ~10x less global memory traffic.
    struct Sum16 {
      Net v[16];
      KOKKOS_INLINE_FUNCTION Sum16() {
        for (int i = 0; i < 16; ++i) v[i] = Net(0);
      }
      KOKKOS_INLINE_FUNCTION void operator+=(const Sum16& o) {
        for (int i = 0; i < 16; ++i) v[i] += o.v[i];
      }
    };
    Kokkos::parallel_for(
        "mp::conv_tp_l0_bwd_sh", TeamPolicy(E, kWarpSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int e = team.league_rank();
          const int src = edge_src(e);
          const int dst = edge_dst(e);
          Sum16 acc;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, mul),
              [&](const int c, Sum16& loc) {
                const Net xv = x0(src, c);
                const Net w0x = tp_w(e, wo0 + c) * xv;
                const Net w1x = tp_w(e, wo1 + c) * xv;
                const Net w2x = tp_w(e, wo2 + c) * xv;
                const Net w3x = tp_w(e, wo3 + c) * xv;
                loc.v[0] += w0x * dm0(dst, c);
                for (int m = 0; m < 3; ++m) loc.v[1 + m] += w1x * dm1(dst * 3 + m, c);
                for (int m = 0; m < 5; ++m) loc.v[4 + m] += w2x * dm2(dst * 5 + m, c);
                for (int m = 0; m < 7; ++m) loc.v[9 + m] += w3x * dm3(dst * 7 + m, c);
              },
              acc);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const Net f0 = cg_val(cb0);
            const Net f1 = cg_val(cb1);
            const Net f2 = cg_val(cb2);
            const Net f3 = cg_val(cb3);
            d_sh(e, 0) = f0 * acc.v[0];
            for (int m = 0; m < 3; ++m) d_sh(e, 1 + m) = f1 * acc.v[1 + m];
            for (int m = 0; m < 5; ++m) d_sh(e, 4 + m) = f2 * acc.v[4 + m];
            for (int m = 0; m < 7; ++m) d_sh(e, 9 + m) = f3 * acc.v[9 + m];
          });
        });
    return;
  }

  for (const auto& ins : tp.instrs) {
    const int d1 = 2 * ins.l1 + 1;
    const int d2 = 2 * ins.l2 + 1;
    const int d3 = 2 * ins.l3 + 1;
    const int sh_off = ins.l2 * ins.l2;
    const int mul = ins.mul;
    const int w_off = ins.w_offset;
    const int cg_b = ins.cg_begin;
    const int cg_e = ins.cg_end;
    auto x1 = node_up.groups[ins.i_in1];
    auto dx1 = d_node_up.groups[ins.i_in1];
    auto dmsg_g = d_msg.groups[ins.i_out];

    // 1. d_tp_w (zero atomics!)
    Kokkos::parallel_for(
        "mp::conv_tp_bwd_w", RangePolicy(0, E * mul), KOKKOS_LAMBDA(const int idx) {
          const int e = idx / mul;
          const int c = idx % mul;
          const int src = edge_src(e);
          const int dst = edge_dst(e);
          Net gw = Net(0);
          for (int t = cg_b; t < cg_e; ++t) {
            gw += cg_val(t) * x1(src * d1 + cg_m1(t), c) * sh(e, sh_off + cg_m2(t)) *
                  dmsg_g(dst * d3 + cg_m3(t), c);
          }
          d_tp_w(e, w_off + c) = gw;
        });

    // 2. d_node_up via sender CSR (ZERO atomics! 1 thread per (src, c))
    Kokkos::parallel_for(
        "mp::conv_tp_bwd_x_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int src = idx / mul;
          const int c = idx % mul;
          const int e0 = src_offsets(src);
          const int e1 = src_offsets(src + 1);
          Net gx1[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};
          for (int e = e0; e < e1; ++e) {
            const int dst = edge_dst(e);
            const Net w = tp_w(e, w_off + c);
            for (int t = cg_b; t < cg_e; ++t) {
              gx1[cg_m1(t)] += w * cg_val(t) * sh(e, sh_off + cg_m2(t)) *
                               dmsg_g(dst * d3 + cg_m3(t), c);
            }
          }
          for (int m1 = 0; m1 < d1; ++m1) dx1(src * d1 + m1, c) += gx1[m1];
        });

    // 3. d_sh: team-parallel reduction over mul (no atomics!)
    Kokkos::parallel_for(
        "mp::conv_tp_bwd_sh", TeamPolicy(E * d2, kWarpSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int idx = team.league_rank();
          const int e = idx / d2;
          const int m2_target = idx % d2;
          const int src = edge_src(e);
          const int dst = edge_dst(e);
          Net acc = Net(0);
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, mul),
              [&](const int c, Net& local) {
                const Net w = tp_w(e, w_off + c);
                Net s = Net(0);
                for (int t = cg_b; t < cg_e; ++t) {
                  if (cg_m2(t) == m2_target) {
                    s += cg_val(t) * x1(src * d1 + cg_m1(t), c) *
                         dmsg_g(dst * d3 + cg_m3(t), c);
                  }
                }
                local += w * s;
              },
              acc);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            d_sh(e, sh_off + m2_target) += acc;
          });
        });
  }
}

// --- Symmetric Contraction (Agnostic, register-resident per (node, c)) -------

void sym_contraction_fwd(IrrepTensor& out, const IrrepTensor& msg, const ProductBasisBlock& pb) {
  const int N = msg.n_nodes;
  if (N == 0) return;

  // msg has groups 0..lmax (for MACE-POLAR-1: 4 groups, l = 0,1,2,3 -> 16 angular entries)
  const int n_groups = msg.spec.num_groups();
  if (n_groups != 4) throw std::runtime_error("sym_contraction expects lmax=3 (4 groups)");
  auto g0 = msg.groups[0];
  auto g1 = msg.groups[1];
  auto g2 = msg.groups[2];
  auto g3 = msg.groups[3];

  for (std::size_t ci = 0; ci < pb.contractions.size(); ++ci) {
    const auto& sc = pb.contractions[ci];
    const int C = sc.num_features;
    const int m_dim = sc.m_dim;
    auto out_g = out.groups[ci];

    // Expect orders nu=1, 2, 3
    if (sc.orders.size() != 3)
      throw std::runtime_error("sym_contraction expects correlation=3");
    const auto& o1 = sc.orders[0];
    const auto& o2 = sc.orders[1];
    const auto& o3 = sc.orders[2];

    Kokkos::parallel_for(
        "mp::sym_fwd", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / C;
          const int c = idx % C;
          Net x[16];
          x[0] = g0(n, c);
          x[1] = g1(n * 3 + 0, c);
          x[2] = g1(n * 3 + 1, c);
          x[3] = g1(n * 3 + 2, c);
          for (int m = 0; m < 5; ++m) x[4 + m] = g2(n * 5 + m, c);
          for (int m = 0; m < 7; ++m) x[9 + m] = g3(n * 7 + m, c);

          Net acc[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};
          for (int t = 0; t < o1.n_terms; ++t) {
            acc[o1.m(t)] += o1.w_eff(t, c) * x[o1.i0(t)];
          }
          for (int t = 0; t < o2.n_terms; ++t) {
            acc[o2.m(t)] += o2.w_eff(t, c) * x[o2.i0(t)] * x[o2.i1(t)];
          }
          for (int t = 0; t < o3.n_terms; ++t) {
            acc[o3.m(t)] += o3.w_eff(t, c) * x[o3.i0(t)] * x[o3.i1(t)] * x[o3.i2(t)];
          }
          for (int m = 0; m < m_dim; ++m) out_g(n * m_dim + m, c) = acc[m];
        });
  }
}

void sym_contraction_bwd(IrrepTensor& d_msg, const IrrepTensor& d_out, const IrrepTensor& msg,
                         const ProductBasisBlock& pb) {
  const int N = msg.n_nodes;
  for (auto& g : d_msg.groups) Kokkos::deep_copy(g, Net(0));
  if (N == 0) return;

  auto g0 = msg.groups[0];
  auto g1 = msg.groups[1];
  auto g2 = msg.groups[2];
  auto g3 = msg.groups[3];
  auto dg0 = d_msg.groups[0];
  auto dg1 = d_msg.groups[1];
  auto dg2 = d_msg.groups[2];
  auto dg3 = d_msg.groups[3];

  for (std::size_t ci = 0; ci < pb.contractions.size(); ++ci) {
    const auto& sc = pb.contractions[ci];
    const int C = sc.num_features;
    const int m_dim = sc.m_dim;
    auto dout_g = d_out.groups[ci];
    const auto& o1 = sc.orders[0];
    const auto& o2 = sc.orders[1];
    const auto& o3 = sc.orders[2];

    Kokkos::parallel_for(
        "mp::sym_bwd", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / C;
          const int c = idx % C;
          Net x[16];
          x[0] = g0(n, c);
          x[1] = g1(n * 3 + 0, c);
          x[2] = g1(n * 3 + 1, c);
          x[3] = g1(n * 3 + 2, c);
          for (int m = 0; m < 5; ++m) x[4 + m] = g2(n * 5 + m, c);
          for (int m = 0; m < 7; ++m) x[9 + m] = g3(n * 7 + m, c);

          Net go[7];
          for (int m = 0; m < m_dim; ++m) go[m] = dout_g(n * m_dim + m, c);

          Net dx[16];
          for (int k = 0; k < 16; ++k) dx[k] = Net(0);

          for (int t = 0; t < o1.n_terms; ++t) {
            dx[o1.i0(t)] += go[o1.m(t)] * o1.w_eff(t, c);
          }
          for (int t = 0; t < o2.n_terms; ++t) {
            const Net gw = go[o2.m(t)] * o2.w_eff(t, c);
            const int a = o2.i0(t);
            const int b = o2.i1(t);
            dx[a] += gw * x[b];
            dx[b] += gw * x[a];
          }
          for (int t = 0; t < o3.n_terms; ++t) {
            const Net gw = go[o3.m(t)] * o3.w_eff(t, c);
            const int a = o3.i0(t);
            const int b = o3.i1(t);
            const int d = o3.i2(t);
            dx[a] += gw * x[b] * x[d];
            dx[b] += gw * x[a] * x[d];
            dx[d] += gw * x[a] * x[b];
          }

          dg0(n, c) += dx[0];
          dg1(n * 3 + 0, c) += dx[1];
          dg1(n * 3 + 1, c) += dx[2];
          dg1(n * 3 + 2, c) += dx[3];
          for (int m = 0; m < 5; ++m) dg2(n * 5 + m, c) += dx[4 + m];
          for (int m = 0; m < 7; ++m) dg3(n * 7 + m, c) += dx[9 + m];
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

}  // namespace mace_polar
