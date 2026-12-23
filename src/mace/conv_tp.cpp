#include "mace_polar/ops.hpp"
#include "conv_tp_l1_cg.hpp"
#include "conv_tp_l2_cg.hpp"

#include <cstddef>
#include <cstdlib>

namespace mace_polar {

namespace {

struct OffArr32 {
  int v[32];
};

struct L1Meta {
  int wo[10];
  int co[10];
  Net pw[10];
};

struct L2Meta {
  int wo[17];
  int co[17];
  Net pw[17];
};

#if defined(KOKKOS_ENABLE_CUDA)
using EdgeWarpPolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<128, 6>>;
using FusedBwdTeam128 =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<128, 4>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
using FusedBwdTeam256 =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 2>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
KOKKOS_INLINE_FUNCTION Net warp_reduce_sum(Net v) {
#if defined(__CUDA_ARCH__)
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
#endif
  return v;
}
#elif defined(KOKKOS_ENABLE_HIP)
using EdgeWarpPolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<128, 4>>;
using FusedBwdTeam128 =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<128, 2>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
using FusedBwdTeam256 =
    Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<256, 1>,
                       Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
KOKKOS_INLINE_FUNCTION Net warp_reduce_sum(Net v) {
#if defined(__HIP_DEVICE_COMPILE__)
  for (int offset = 32; offset > 0; offset >>= 1) {
    v += __shfl_down(v, offset);
  }
#endif
  return v;
}
#endif

struct SplineTable {
  View2D coeff;
  View2D coeff_ym;
  int W = 1;
  bool compact_ym = false;
};

struct SplineIdx {
  int kw = 0;
  int kw_ym = 0;
};

KOKKOS_INLINE_FUNCTION void spline_locate_pair(double r, double inv_h, double r_max, bool sqrt_grid,
                                               int K, int W, int pair_idx, SplineIdx& idx_out,
                                               Net& t_out, Net& inv_h_eff_out) {
  double s;
  if (sqrt_grid) {
    const double u_sqrt = Kokkos::sqrt(r > 0.0 ? (r / r_max) : 0.0);
    s = u_sqrt * inv_h;
    const double u_safe = (u_sqrt > 1e-12) ? u_sqrt : 1e-12;
    inv_h_eff_out = static_cast<Net>(inv_h * 0.5 / (r_max * u_safe));
  } else {
    s = r * inv_h;
    inv_h_eff_out = static_cast<Net>(inv_h);
  }
  int k = static_cast<int>(s);
  if (k < 0) k = 0;
  if (k >= K) k = K - 1;
  idx_out.kw = (pair_idx * K + k) * W;
  idx_out.kw_ym = (pair_idx * (K + 1) + k) * W;
  t_out = static_cast<Net>(s - static_cast<double>(k));
}

KOKKOS_INLINE_FUNCTION void load_spline4(const SplineTable& sp, const SplineIdx& idx, int col,
                                         Net& c0, Net& c1, Net& c2, Net& c3) {
#if !defined(MACE_POLAR_FP64)
  if (sp.compact_ym) {
    Net y0, m0, y1, m1;
    const int r0 = idx.kw_ym + col;
    const int r1 = r0 + sp.W;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float2 v0 = *reinterpret_cast<const float2*>(&sp.coeff_ym(r0, 0));
    const float2 v1 = *reinterpret_cast<const float2*>(&sp.coeff_ym(r1, 0));
    y0 = v0.x; m0 = v0.y; y1 = v1.x; m1 = v1.y;
#else
    y0 = sp.coeff_ym(r0, 0); m0 = sp.coeff_ym(r0, 1);
    y1 = sp.coeff_ym(r1, 0); m1 = sp.coeff_ym(r1, 1);
#endif
    const Net dy = y1 - y0;
    c0 = y0;
    c1 = m0;
    c2 = Net(3) * dy - Net(2) * m0 - m1;
    c3 = Net(-2) * dy + m0 + m1;
    return;
  }
#endif
  const int row = idx.kw + col;
#if (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)) && !defined(MACE_POLAR_FP64)
  const float4 v = *reinterpret_cast<const float4*>(&sp.coeff(row, 0));
  c0 = v.x;
  c1 = v.y;
  c2 = v.z;
  c3 = v.w;
#else
  c0 = sp.coeff(row, 0);
  c1 = sp.coeff(row, 1);
  c2 = sp.coeff(row, 2);
  c3 = sp.coeff(row, 3);
#endif
}

KOKKOS_INLINE_FUNCTION Net spline_eval(const SplineTable& coeff, const SplineIdx& kw, int col, Net t) {
  Net c0, c1, c2, c3;
  load_spline4(coeff, kw, col, c0, c1, c2, c3);
  return ((c3 * t + c2) * t + c1) * t + c0;
}

KOKKOS_INLINE_FUNCTION void spline_eval_vd(const SplineTable& coeff, const SplineIdx& kw, int col,
                                           Net t, Net inv_h, Net& val, Net& dval_dr) {
  Net c0, c1, c2, c3;
  load_spline4(coeff, kw, col, c0, c1, c2, c3);
  val = ((c3 * t + c2) * t + c1) * t + c0;
  dval_dr = ((Net(3) * c3 * t + Net(2) * c2) * t + c1) * inv_h;
}

template <bool UseSpline>
KOKKOS_INLINE_FUNCTION Net l2_eval_w(const SplineTable& sp_coeff, const View2D& tp_w, const L2Meta& M,
                                     int i, int e, int c, const SplineIdx& k4, Net t_sp) {
  return (UseSpline ? spline_eval(sp_coeff, k4, M.wo[i] + c, t_sp) : tp_w(e, M.wo[i] + c)) * M.pw[i];
}

template <bool UseSpline>
KOKKOS_INLINE_FUNCTION void l1_eval_w_vd(const SplineTable& sp_coeff, const View2D& tp_w, const L1Meta& M,
                                         int i, int e, int c, const SplineIdx& kw, Net t_sp, Net sp_inv_h_n,
                                         Net& w, Net& dw) {
  if (UseSpline) {
    spline_eval_vd(sp_coeff, kw, M.wo[i] + c, t_sp, sp_inv_h_n, w, dw);
    w *= M.pw[i];
    dw *= M.pw[i];
  } else {
    w = tp_w(e, M.wo[i] + c) * M.pw[i];
    dw = Net(0);
  }
}

template <bool UseSpline>
KOKKOS_INLINE_FUNCTION void l2_eval_w_vd(const SplineTable& sp_coeff, const View2D& tp_w, const L2Meta& M,
                                         int i, int e, int c, const SplineIdx& k4, Net t_sp, Net sp_inv_h_n,
                                         Net& w, Net& dw) {
  if (UseSpline) {
    spline_eval_vd(sp_coeff, k4, M.wo[i] + c, t_sp, sp_inv_h_n, w, dw);
    w *= M.pw[i];
    dw *= M.pw[i];
  } else {
    w = tp_w(e, M.wo[i] + c) * M.pw[i];
    dw = Net(0);
  }
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)

[[maybe_unused]] KOKKOS_INLINE_FUNCTION void fast_atomic_add_net(Net* ptr, Net val) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(MACE_POLAR_FP64)
  unsafeAtomicAdd(ptr, val);
#elif defined(__CUDA_ARCH__)
  atomicAdd(ptr, val);
#else
  Kokkos::atomic_add(ptr, val);
#endif
}

template <bool AtomicEdge>
KOKKOS_INLINE_FUNCTION void flush_edge_grads_16(
    View2D d_sh, RView1D d_edge_dr, int e, int tid, int n_warps, bool use_spline,
    const Net sbuf_e[8][17]) {
  if (tid < 16) {
    Net sum = Net(0);
    for (int w = 0; w < n_warps; ++w) sum += sbuf_e[w][tid];
    if constexpr (AtomicEdge) fast_atomic_add_net(&d_sh(e, tid), sum);
    else d_sh(e, tid) += sum;
  } else if (use_spline && tid == 16) {
    Net sum = Net(0);
    for (int w = 0; w < n_warps; ++w) sum += sbuf_e[w][16];
    if constexpr (AtomicEdge) Kokkos::atomic_add(&d_edge_dr(e), static_cast<Real>(sum));
    else d_edge_dr(e) += static_cast<Real>(sum);
  }
}

// DST-centric zero-atomic-edge backward for Layer 0 (0e x l -> l, l=0..3, mul <= 256):
// Hoists dm(dst, c) ONCE per dst atom (54-68x reuse of 16 channels vs 1 x0!),
// sh[16] in double-buffered __shared__ (0 VGPRs), ZERO atomics on d_sh/d_edge_dr (single tile <= 256).
template <bool UseSpline, bool NeedDX>
struct ConvL0BwdDstFunctor {
  int mul, wo0, wo1, wo2, wo3, cb0, cb1, cb2, cb3, sp_K, sp_W;
  double sp_inv_h, sp_r_max;
  bool sp_sqrt_grid, has_pairs;
  View2D x0, dx0, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w;
  SplineTable sp_coeff;
  View1D cg_val;
  RView1D edge_dist, d_edge_dr;
  IView1D edge_src, dst_offsets, dst_edges, edge_pair;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int dst = team.league_rank();
    const int c = team.team_rank();
    const bool active = (c < mul);
    const int n_warps = team.team_size() / kWarpSize;
    const int warp = c / kWarpSize;
    const int lane = c % kWarpSize;

    const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
    if (k0 >= k1) return;

    const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
    const Net m0 = active ? dm0(dst, c) : Net(0);
    const Net m1_0 = active ? dm1(dst * 3 + 0, c) : Net(0), m1_1 = active ? dm1(dst * 3 + 1, c) : Net(0),
              m1_2 = active ? dm1(dst * 3 + 2, c) : Net(0);
    const Net m2_0 = active ? dm2(dst * 5 + 0, c) : Net(0), m2_1 = active ? dm2(dst * 5 + 1, c) : Net(0),
              m2_2 = active ? dm2(dst * 5 + 2, c) : Net(0), m2_3 = active ? dm2(dst * 5 + 3, c) : Net(0),
              m2_4 = active ? dm2(dst * 5 + 4, c) : Net(0);
    const Net m3_0 = active ? dm3(dst * 7 + 0, c) : Net(0), m3_1 = active ? dm3(dst * 7 + 1, c) : Net(0),
              m3_2 = active ? dm3(dst * 7 + 2, c) : Net(0), m3_3 = active ? dm3(dst * 7 + 3, c) : Net(0),
              m3_4 = active ? dm3(dst * 7 + 4, c) : Net(0), m3_5 = active ? dm3(dst * 7 + 5, c) : Net(0),
              m3_6 = active ? dm3(dst * 7 + 6, c) : Net(0);

    __shared__ Net sbuf[2][8][17];
    __shared__ Net s_sh[2][16];
    if (c < 16) s_sh[0][c] = sh(dst_edges(k0), c);
    team.team_barrier();

    for (int k = k0; k < k1; ++k) {
      const int bid = (k - k0) & 1;
      const int e = dst_edges(k);
      const int src = edge_src(e);

      Net d0 = Net(0), d1 = Net(0), d2 = Net(0), d3 = Net(0);
      Net d4 = Net(0), d5 = Net(0), d6 = Net(0), d7 = Net(0), d8 = Net(0);
      Net d9 = Net(0), d10 = Net(0), d11 = Net(0), d12 = Net(0), d13 = Net(0), d14 = Net(0), d15 = Net(0);
      Net loc_dr = Net(0);

      if (active) {
        const Net xv = x0(src, c);
        SplineIdx kw{}; Net t_sp = Net(0), inv_h_eff = Net(0);
        if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, kw, t_sp, inv_h_eff);
        Net w0, w1, w2, w3, dw0 = Net(0), dw1 = Net(0), dw2 = Net(0), dw3 = Net(0);
        if (UseSpline) {
          spline_eval_vd(sp_coeff, kw, wo0 + c, t_sp, inv_h_eff, w0, dw0);
          spline_eval_vd(sp_coeff, kw, wo1 + c, t_sp, inv_h_eff, w1, dw1);
          spline_eval_vd(sp_coeff, kw, wo2 + c, t_sp, inv_h_eff, w2, dw2);
          spline_eval_vd(sp_coeff, kw, wo3 + c, t_sp, inv_h_eff, w3, dw3);
        } else {
          w0 = tp_w(e, wo0 + c); w1 = tp_w(e, wo1 + c); w2 = tp_w(e, wo2 + c); w3 = tp_w(e, wo3 + c);
        }

        const Net s0 = f0 * s_sh[bid][0] * m0;
        const Net g0 = xv * s0;
        d0 = f0 * w0 * xv * m0;

        const Net f1w1x = f1 * w1 * xv;
        d1 = f1w1x * m1_0; d2 = f1w1x * m1_1; d3 = f1w1x * m1_2;
        const Net s1 = f1 * (s_sh[bid][1] * m1_0 + s_sh[bid][2] * m1_1 + s_sh[bid][3] * m1_2);
        const Net g1 = xv * s1;

        const Net f2w2x = f2 * w2 * xv;
        d4 = f2w2x * m2_0; d5 = f2w2x * m2_1; d6 = f2w2x * m2_2; d7 = f2w2x * m2_3; d8 = f2w2x * m2_4;
        const Net s2 = f2 * (s_sh[bid][4] * m2_0 + s_sh[bid][5] * m2_1 + s_sh[bid][6] * m2_2 +
                             s_sh[bid][7] * m2_3 + s_sh[bid][8] * m2_4);
        const Net g2 = xv * s2;

        const Net f3w3x = f3 * w3 * xv;
        d9 = f3w3x * m3_0; d10 = f3w3x * m3_1; d11 = f3w3x * m3_2; d12 = f3w3x * m3_3;
        d13 = f3w3x * m3_4; d14 = f3w3x * m3_5; d15 = f3w3x * m3_6;
        const Net s3 = f3 * (s_sh[bid][9] * m3_0 + s_sh[bid][10] * m3_1 + s_sh[bid][11] * m3_2 +
                             s_sh[bid][12] * m3_3 + s_sh[bid][13] * m3_4 + s_sh[bid][14] * m3_5 +
                             s_sh[bid][15] * m3_6);
        const Net g3 = xv * s3;

        if constexpr (NeedDX) {
          fast_atomic_add_net(&dx0(src, c), w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3);
        }
        if (UseSpline) loc_dr = g0 * dw0 + g1 * dw1 + g2 * dw2 + g3 * dw3;
        else { d_tp_w(e, wo0 + c) = g0; d_tp_w(e, wo1 + c) = g1; d_tp_w(e, wo2 + c) = g2; d_tp_w(e, wo3 + c) = g3; }
      }

      d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1); d2 = warp_reduce_sum(d2); d3 = warp_reduce_sum(d3);
      d4 = warp_reduce_sum(d4); d5 = warp_reduce_sum(d5); d6 = warp_reduce_sum(d6); d7 = warp_reduce_sum(d7); d8 = warp_reduce_sum(d8);
      d9 = warp_reduce_sum(d9); d10 = warp_reduce_sum(d10); d11 = warp_reduce_sum(d11); d12 = warp_reduce_sum(d12);
      d13 = warp_reduce_sum(d13); d14 = warp_reduce_sum(d14); d15 = warp_reduce_sum(d15);
      if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);

      if (lane == 0) {
        sbuf[bid][warp][0] = d0; sbuf[bid][warp][1] = d1; sbuf[bid][warp][2] = d2; sbuf[bid][warp][3] = d3;
        sbuf[bid][warp][4] = d4; sbuf[bid][warp][5] = d5; sbuf[bid][warp][6] = d6; sbuf[bid][warp][7] = d7; sbuf[bid][warp][8] = d8;
        sbuf[bid][warp][9] = d9; sbuf[bid][warp][10] = d10; sbuf[bid][warp][11] = d11; sbuf[bid][warp][12] = d12;
        sbuf[bid][warp][13] = d13; sbuf[bid][warp][14] = d14; sbuf[bid][warp][15] = d15;
        sbuf[bid][warp][16] = loc_dr;
      }
      if (k + 1 < k1 && c < 16) s_sh[bid ^ 1][c] = sh(dst_edges(k + 1), c);
      team.team_barrier();
      flush_edge_grads_16<false>(d_sh, d_edge_dr, e, c, n_warps, UseSpline, sbuf[bid]);
    }
#else
    (void)team;
#endif
  }
};

// DST-centric split 2-pass backward for canonical L=1 (Pass 01: paths 0..4, 11 dm regs; Pass 23: paths 5..9, 29 dm regs)
template <bool UseSpline, bool NeedDX, bool AtomicEdge>
struct ConvL1BwdDst01Functor {
  static constexpr int kTileC = 128;
  int n_tiles, mul, sp_K, sp_W;
  double sp_inv_h, sp_r_max;
  bool sp_sqrt_grid, has_pairs;
  L1Meta M;
  View2D x0_v, x1_v, dx0, dx1, dm0, dm1, sh, d_sh, tp_w, d_tp_w;
  SplineTable sp_coeff;
  RView1D edge_dist, d_edge_dr;
  IView1D edge_src, dst_offsets, dst_edges, edge_pair;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int dst = lr / n_tiles;
    const int tile = lr % n_tiles;
    const int tid = team.team_rank();
    const int c = tile * kTileC + tid;
    const bool active = (c < mul);
    const int n_warps = team.team_size() / kWarpSize;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
    if (k0 >= k1) return;

    // Load l3 in {0, 1} dm ONCE per dst (11 regs!)
    const Net m0_0 = active ? dm0(dst, M.co[0] + c) : Net(0);
    const Net m0_1 = active ? dm0(dst, M.co[1] + c) : Net(0);
    const Net m1_2_0 = active ? dm1(dst * 3 + 0, M.co[2] + c) : Net(0),
              m1_2_1 = active ? dm1(dst * 3 + 1, M.co[2] + c) : Net(0),
              m1_2_2 = active ? dm1(dst * 3 + 2, M.co[2] + c) : Net(0);
    const Net m1_3_0 = active ? dm1(dst * 3 + 0, M.co[3] + c) : Net(0),
              m1_3_1 = active ? dm1(dst * 3 + 1, M.co[3] + c) : Net(0),
              m1_3_2 = active ? dm1(dst * 3 + 2, M.co[3] + c) : Net(0);
    const Net m1_4_0 = active ? dm1(dst * 3 + 0, M.co[4] + c) : Net(0),
              m1_4_1 = active ? dm1(dst * 3 + 1, M.co[4] + c) : Net(0),
              m1_4_2 = active ? dm1(dst * 3 + 2, M.co[4] + c) : Net(0);

    __shared__ Net sbuf[2][8][10];
    __shared__ Net s_sh[2][9];
    if (tid < 9) s_sh[0][tid] = sh(dst_edges(k0), tid);
    team.team_barrier();

    for (int k = k0; k < k1; ++k) {
      const int bid = (k - k0) & 1;
      const int e = dst_edges(k);
      const int src = edge_src(e);
      Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
      Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
      Net loc_dr = Net(0);

      if (active) {
        const Net xv0 = x0_v(src, c);
        const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
        const Net sh0 = s_sh[bid][0], sh1 = s_sh[bid][1], sh2 = s_sh[bid][2], sh3 = s_sh[bid][3];
        const Net sh4 = s_sh[bid][4], sh5 = s_sh[bid][5], sh6 = s_sh[bid][6], sh7 = s_sh[bid][7], sh8 = s_sh[bid][8];
        SplineIdx kw{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
        if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, kw, t_sp, sp_inv_h_n);
        Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
        Net w, dw, gw;

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 0, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins0(xv0, w, m0_0, sh0, dsh0);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[0] + c) = gw * M.pw[0];
        if constexpr (NeedDX) detail::l1_bwd_x_ins0(w, m0_0, sh0, gx0);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 1, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, m0_1, sh1, sh2, sh3, dsh1, dsh2, dsh3);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[1] + c) = gw * M.pw[1];
        if constexpr (NeedDX) detail::l1_bwd_x_ins1(w, m0_1, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 2, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins2(xv0, w, m1_2_0, m1_2_1, m1_2_2, sh1, sh2, sh3, dsh1, dsh2, dsh3);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[2] + c) = gw * M.pw[2];
        if constexpr (NeedDX) detail::l1_bwd_x_ins2(w, m1_2_0, m1_2_1, m1_2_2, sh1, sh2, sh3, gx0);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 3, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins3(xv1_0, xv1_1, xv1_2, w, m1_3_0, m1_3_1, m1_3_2, sh0, dsh0);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[3] + c) = gw * M.pw[3];
        if constexpr (NeedDX) detail::l1_bwd_x_ins3(w, m1_3_0, m1_3_1, m1_3_2, sh0, gx1_0, gx1_1, gx1_2);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 4, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, m1_4_0, m1_4_1, m1_4_2, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[4] + c) = gw * M.pw[4];
        if constexpr (NeedDX) detail::l1_bwd_x_ins4(w, m1_4_0, m1_4_1, m1_4_2, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);

        if constexpr (NeedDX) {
          fast_atomic_add_net(&dx0(src, c), gx0);
          fast_atomic_add_net(&dx1(src * 3 + 0, c), gx1_0);
          fast_atomic_add_net(&dx1(src * 3 + 1, c), gx1_1);
          fast_atomic_add_net(&dx1(src * 3 + 2, c), gx1_2);
        }
      }

      dsh0 = warp_reduce_sum(dsh0); dsh1 = warp_reduce_sum(dsh1); dsh2 = warp_reduce_sum(dsh2); dsh3 = warp_reduce_sum(dsh3);
      dsh4 = warp_reduce_sum(dsh4); dsh5 = warp_reduce_sum(dsh5); dsh6 = warp_reduce_sum(dsh6); dsh7 = warp_reduce_sum(dsh7); dsh8 = warp_reduce_sum(dsh8);
      if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
      if (lane == 0) {
        sbuf[bid][warp][0] = dsh0; sbuf[bid][warp][1] = dsh1; sbuf[bid][warp][2] = dsh2; sbuf[bid][warp][3] = dsh3;
        sbuf[bid][warp][4] = dsh4; sbuf[bid][warp][5] = dsh5; sbuf[bid][warp][6] = dsh6; sbuf[bid][warp][7] = dsh7; sbuf[bid][warp][8] = dsh8;
        sbuf[bid][warp][9] = loc_dr;
      }
      if (k + 1 < k1 && tid < 9) s_sh[bid ^ 1][tid] = sh(dst_edges(k + 1), tid);
      team.team_barrier();
      if (tid < 9) {
        Net sum = Net(0);
        for (int w = 0; w < n_warps; ++w) sum += sbuf[bid][w][tid];
        if constexpr (AtomicEdge) fast_atomic_add_net(&d_sh(e, tid), sum);
        else d_sh(e, tid) += sum;
      } else if (UseSpline && tid == 9) {
        Net sum = Net(0);
        for (int w = 0; w < n_warps; ++w) sum += sbuf[bid][w][9];
        if constexpr (AtomicEdge) Kokkos::atomic_add(&d_edge_dr(e), static_cast<Real>(sum));
        else d_edge_dr(e) += static_cast<Real>(sum);
      }
    }
#else
    (void)team;
#endif
  }
};

template <bool UseSpline, bool NeedDX, bool AtomicEdge>
struct ConvL1BwdDst23Functor {
  static constexpr int kTileC = 128;
  int n_tiles, mul, sp_K, sp_W;
  double sp_inv_h, sp_r_max;
  bool sp_sqrt_grid, has_pairs;
  L1Meta M;
  View2D x0_v, x1_v, dx0, dx1, dm2, dm3, sh, d_sh, tp_w, d_tp_w;
  SplineTable sp_coeff;
  RView1D edge_dist, d_edge_dr;
  IView1D edge_src, dst_offsets, dst_edges, edge_pair;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int dst = lr / n_tiles;
    const int tile = lr % n_tiles;
    const int tid = team.team_rank();
    const int c = tile * kTileC + tid;
    const bool active = (c < mul);
    const int n_warps = team.team_size() / kWarpSize;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
    if (k0 >= k1) return;

    // Load l3 in {2, 3} dm ONCE per dst (29 regs!)
    const Net m2_5_0 = active ? dm2(dst * 5 + 0, M.co[5] + c) : Net(0), m2_5_1 = active ? dm2(dst * 5 + 1, M.co[5] + c) : Net(0),
              m2_5_2 = active ? dm2(dst * 5 + 2, M.co[5] + c) : Net(0), m2_5_3 = active ? dm2(dst * 5 + 3, M.co[5] + c) : Net(0),
              m2_5_4 = active ? dm2(dst * 5 + 4, M.co[5] + c) : Net(0);
    const Net m2_6_0 = active ? dm2(dst * 5 + 0, M.co[6] + c) : Net(0), m2_6_1 = active ? dm2(dst * 5 + 1, M.co[6] + c) : Net(0),
              m2_6_2 = active ? dm2(dst * 5 + 2, M.co[6] + c) : Net(0), m2_6_3 = active ? dm2(dst * 5 + 3, M.co[6] + c) : Net(0),
              m2_6_4 = active ? dm2(dst * 5 + 4, M.co[6] + c) : Net(0);
    const Net m2_7_0 = active ? dm2(dst * 5 + 0, M.co[7] + c) : Net(0), m2_7_1 = active ? dm2(dst * 5 + 1, M.co[7] + c) : Net(0),
              m2_7_2 = active ? dm2(dst * 5 + 2, M.co[7] + c) : Net(0), m2_7_3 = active ? dm2(dst * 5 + 3, M.co[7] + c) : Net(0),
              m2_7_4 = active ? dm2(dst * 5 + 4, M.co[7] + c) : Net(0);
    const Net m3_8_0 = active ? dm3(dst * 7 + 0, M.co[8] + c) : Net(0), m3_8_1 = active ? dm3(dst * 7 + 1, M.co[8] + c) : Net(0),
              m3_8_2 = active ? dm3(dst * 7 + 2, M.co[8] + c) : Net(0), m3_8_3 = active ? dm3(dst * 7 + 3, M.co[8] + c) : Net(0),
              m3_8_4 = active ? dm3(dst * 7 + 4, M.co[8] + c) : Net(0), m3_8_5 = active ? dm3(dst * 7 + 5, M.co[8] + c) : Net(0),
              m3_8_6 = active ? dm3(dst * 7 + 6, M.co[8] + c) : Net(0);
    const Net m3_9_0 = active ? dm3(dst * 7 + 0, M.co[9] + c) : Net(0), m3_9_1 = active ? dm3(dst * 7 + 1, M.co[9] + c) : Net(0),
              m3_9_2 = active ? dm3(dst * 7 + 2, M.co[9] + c) : Net(0), m3_9_3 = active ? dm3(dst * 7 + 3, M.co[9] + c) : Net(0),
              m3_9_4 = active ? dm3(dst * 7 + 4, M.co[9] + c) : Net(0), m3_9_5 = active ? dm3(dst * 7 + 5, M.co[9] + c) : Net(0),
              m3_9_6 = active ? dm3(dst * 7 + 6, M.co[9] + c) : Net(0);

    __shared__ Net sbuf[2][8][17];
    __shared__ Net s_sh[2][16];
    if (tid < 16) s_sh[0][tid] = sh(dst_edges(k0), tid);
    team.team_barrier();

    for (int k = k0; k < k1; ++k) {
      const int bid = (k - k0) & 1;
      const int e = dst_edges(k);
      const int src = edge_src(e);
      Net dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
      Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
      Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
          dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
      Net loc_dr = Net(0);

      if (active) {
        const Net xv0 = x0_v(src, c);
        const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
        const Net sh1 = s_sh[bid][1], sh2 = s_sh[bid][2], sh3 = s_sh[bid][3];
        const Net sh4 = s_sh[bid][4], sh5 = s_sh[bid][5], sh6 = s_sh[bid][6], sh7 = s_sh[bid][7], sh8 = s_sh[bid][8];
        const Net sh9 = s_sh[bid][9], sh10 = s_sh[bid][10], sh11 = s_sh[bid][11], sh12 = s_sh[bid][12],
                  sh13 = s_sh[bid][13], sh14 = s_sh[bid][14], sh15 = s_sh[bid][15];
        SplineIdx kw{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
        if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, kw, t_sp, sp_inv_h_n);
        Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
        Net w, dw, gw;

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 5, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins5(xv0, w, m2_5_0, m2_5_1, m2_5_2, m2_5_3, m2_5_4, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[5] + c) = gw * M.pw[5];
        if constexpr (NeedDX) detail::l1_bwd_x_ins5(w, m2_5_0, m2_5_1, m2_5_2, m2_5_3, m2_5_4, sh4, sh5, sh6, sh7, sh8, gx0);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 6, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins6(xv1_0, xv1_1, xv1_2, w, m2_6_0, m2_6_1, m2_6_2, m2_6_3, m2_6_4, sh1, sh2, sh3, dsh1, dsh2, dsh3);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[6] + c) = gw * M.pw[6];
        if constexpr (NeedDX) detail::l1_bwd_x_ins6(w, m2_6_0, m2_6_1, m2_6_2, m2_6_3, m2_6_4, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 7, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins7(xv1_0, xv1_1, xv1_2, w, m2_7_0, m2_7_1, m2_7_2, m2_7_3, m2_7_4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[7] + c) = gw * M.pw[7];
        if constexpr (NeedDX) detail::l1_bwd_x_ins7(w, m2_7_0, m2_7_1, m2_7_2, m2_7_3, m2_7_4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 8, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins8(xv0, w, m3_8_0, m3_8_1, m3_8_2, m3_8_3, m3_8_4, m3_8_5, m3_8_6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[8] + c) = gw * M.pw[8];
        if constexpr (NeedDX) detail::l1_bwd_x_ins8(w, m3_8_0, m3_8_1, m3_8_2, m3_8_3, m3_8_4, m3_8_5, m3_8_6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0);

        l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 9, e, c, kw, t_sp, sp_inv_h_n, w, dw);
        gw = detail::l1_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, m3_9_0, m3_9_1, m3_9_2, m3_9_3, m3_9_4, m3_9_5, m3_9_6, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8);
        if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[9] + c) = gw * M.pw[9];
        if constexpr (NeedDX) detail::l1_bwd_x_ins9(w, m3_9_0, m3_9_1, m3_9_2, m3_9_3, m3_9_4, m3_9_5, m3_9_6, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);

        if constexpr (NeedDX) {
          fast_atomic_add_net(&dx0(src, c), gx0);
          fast_atomic_add_net(&dx1(src * 3 + 0, c), gx1_0);
          fast_atomic_add_net(&dx1(src * 3 + 1, c), gx1_1);
          fast_atomic_add_net(&dx1(src * 3 + 2, c), gx1_2);
        }
      }

      dsh1 = warp_reduce_sum(dsh1); dsh2 = warp_reduce_sum(dsh2); dsh3 = warp_reduce_sum(dsh3);
      dsh4 = warp_reduce_sum(dsh4); dsh5 = warp_reduce_sum(dsh5); dsh6 = warp_reduce_sum(dsh6); dsh7 = warp_reduce_sum(dsh7); dsh8 = warp_reduce_sum(dsh8);
      dsh9 = warp_reduce_sum(dsh9); dsh10 = warp_reduce_sum(dsh10); dsh11 = warp_reduce_sum(dsh11); dsh12 = warp_reduce_sum(dsh12);
      dsh13 = warp_reduce_sum(dsh13); dsh14 = warp_reduce_sum(dsh14); dsh15 = warp_reduce_sum(dsh15);
      if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
      if (lane == 0) {
        sbuf[bid][warp][0] = Net(0); sbuf[bid][warp][1] = dsh1; sbuf[bid][warp][2] = dsh2; sbuf[bid][warp][3] = dsh3;
        sbuf[bid][warp][4] = dsh4; sbuf[bid][warp][5] = dsh5; sbuf[bid][warp][6] = dsh6; sbuf[bid][warp][7] = dsh7; sbuf[bid][warp][8] = dsh8;
        sbuf[bid][warp][9] = dsh9; sbuf[bid][warp][10] = dsh10; sbuf[bid][warp][11] = dsh11; sbuf[bid][warp][12] = dsh12;
        sbuf[bid][warp][13] = dsh13; sbuf[bid][warp][14] = dsh14; sbuf[bid][warp][15] = dsh15;
        sbuf[bid][warp][16] = loc_dr;
      }
      if (k + 1 < k1 && tid < 16) s_sh[bid ^ 1][tid] = sh(dst_edges(k + 1), tid);
      team.team_barrier();
      if (tid >= 1 && tid < 16) {
        Net sum = Net(0);
        for (int w = 0; w < n_warps; ++w) sum += sbuf[bid][w][tid];
        if constexpr (AtomicEdge) fast_atomic_add_net(&d_sh(e, tid), sum);
        else d_sh(e, tid) += sum;
      } else if (UseSpline && tid == 16) {
        Net sum = Net(0);
        for (int w = 0; w < n_warps; ++w) sum += sbuf[bid][w][16];
        if constexpr (AtomicEdge) Kokkos::atomic_add(&d_edge_dr(e), static_cast<Real>(sum));
        else d_edge_dr(e) += static_cast<Real>(sum);
      }
    }
#else
    (void)team;
#endif
  }
};

// SRC-centric tiled 1-pass backward for canonical L=1 (for mul > 128 or sqrt_grid: 1 pass, zero dx atomics!)
template <bool UseSpline, bool NeedDX, bool AtomicEdge>
struct ConvL1BwdSrcFunctor {
  static constexpr int kTileC = 256;
  int n_tiles, mul, N_dst, sp_K, sp_W;
  double sp_inv_h, sp_r_max;
  bool sp_sqrt_grid, has_pairs;
  L1Meta M;
  View2D x0_v, x1_v, dx0, dx1, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w;
  SplineTable sp_coeff;
  RView1D edge_dist, d_edge_dr;
  IView1D edge_dst, src_offsets, edge_pair;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int src = lr / n_tiles;
    const int tile = lr % n_tiles;
    const int tid = team.team_rank();
    const int c = tile * kTileC + tid;
    const bool active = (c < mul);
    const int n_warps = team.team_size() / kWarpSize;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
    const Net xv0 = active ? x0_v(src, c) : Net(0);
    const Net xv1_0 = active ? x1_v(src * 3 + 0, c) : Net(0),
              xv1_1 = active ? x1_v(src * 3 + 1, c) : Net(0),
              xv1_2 = active ? x1_v(src * 3 + 2, c) : Net(0);
    Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);

    if (e0 >= e1) {
      if constexpr (NeedDX) {
        if (active) {
          dx0(src, c) = Net(0);
          dx1(src * 3 + 0, c) = Net(0); dx1(src * 3 + 1, c) = Net(0); dx1(src * 3 + 2, c) = Net(0);
        }
      }
      return;
    }

    __shared__ Net sbuf[2][8][17];
    __shared__ Net s_sh[2][16];
    if (tid < 16) s_sh[0][tid] = sh(e0, tid);
    team.team_barrier();

    for (int e = e0; e < e1; ++e) {
      const int bid = (e - e0) & 1;
      const int dst = edge_dst(e);
      Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
      Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
      Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
          dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
      Net loc_dr = Net(0);

      if (active && dst < N_dst) {
        const Net sh0 = s_sh[bid][0], sh1 = s_sh[bid][1], sh2 = s_sh[bid][2], sh3 = s_sh[bid][3];
        const Net sh4 = s_sh[bid][4], sh5 = s_sh[bid][5], sh6 = s_sh[bid][6], sh7 = s_sh[bid][7], sh8 = s_sh[bid][8];
        const Net sh9 = s_sh[bid][9], sh10 = s_sh[bid][10], sh11 = s_sh[bid][11], sh12 = s_sh[bid][12],
                  sh13 = s_sh[bid][13], sh14 = s_sh[bid][14], sh15 = s_sh[bid][15];
        SplineIdx kw{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
        if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, kw, t_sp, sp_inv_h_n);
        Net w, dw, gw;

        { const Net m0 = dm0(dst, M.co[0] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 0, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins0(xv0, w, m0, sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[0] + c) = gw * M.pw[0]; if constexpr (NeedDX) detail::l1_bwd_x_ins0(w, m0, sh0, gx0); }
        { const Net m0 = dm0(dst, M.co[1] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 1, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, m0, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[1] + c) = gw * M.pw[1]; if constexpr (NeedDX) detail::l1_bwd_x_ins1(w, m0, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[2] + c), m1 = dm1(dst * 3 + 1, M.co[2] + c), m2 = dm1(dst * 3 + 2, M.co[2] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 2, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins2(xv0, w, m0, m1, m2, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[2] + c) = gw * M.pw[2]; if constexpr (NeedDX) detail::l1_bwd_x_ins2(w, m0, m1, m2, sh1, sh2, sh3, gx0); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[3] + c), m1 = dm1(dst * 3 + 1, M.co[3] + c), m2 = dm1(dst * 3 + 2, M.co[3] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 3, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins3(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[3] + c) = gw * M.pw[3]; if constexpr (NeedDX) detail::l1_bwd_x_ins3(w, m0, m1, m2, sh0, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[4] + c), m1 = dm1(dst * 3 + 1, M.co[4] + c), m2 = dm1(dst * 3 + 2, M.co[4] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 4, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[4] + c) = gw * M.pw[4]; if constexpr (NeedDX) detail::l1_bwd_x_ins4(w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[5] + c), m1 = dm2(dst * 5 + 1, M.co[5] + c), m2 = dm2(dst * 5 + 2, M.co[5] + c), m3 = dm2(dst * 5 + 3, M.co[5] + c), m4 = dm2(dst * 5 + 4, M.co[5] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 5, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins5(xv0, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[5] + c) = gw * M.pw[5]; if constexpr (NeedDX) detail::l1_bwd_x_ins5(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx0); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[6] + c), m1 = dm2(dst * 5 + 1, M.co[6] + c), m2 = dm2(dst * 5 + 2, M.co[6] + c), m3 = dm2(dst * 5 + 3, M.co[6] + c), m4 = dm2(dst * 5 + 4, M.co[6] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 6, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins6(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[6] + c) = gw * M.pw[6]; if constexpr (NeedDX) detail::l1_bwd_x_ins6(w, m0, m1, m2, m3, m4, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[7] + c), m1 = dm2(dst * 5 + 1, M.co[7] + c), m2 = dm2(dst * 5 + 2, M.co[7] + c), m3 = dm2(dst * 5 + 3, M.co[7] + c), m4 = dm2(dst * 5 + 4, M.co[7] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 7, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins7(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[7] + c) = gw * M.pw[7]; if constexpr (NeedDX) detail::l1_bwd_x_ins7(w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[8] + c), m1 = dm3(dst * 7 + 1, M.co[8] + c), m2 = dm3(dst * 7 + 2, M.co[8] + c), m3 = dm3(dst * 7 + 3, M.co[8] + c), m4 = dm3(dst * 7 + 4, M.co[8] + c), m5 = dm3(dst * 7 + 5, M.co[8] + c), m6 = dm3(dst * 7 + 6, M.co[8] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 8, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins8(xv0, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[8] + c) = gw * M.pw[8]; if constexpr (NeedDX) detail::l1_bwd_x_ins8(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[9] + c), m1 = dm3(dst * 7 + 1, M.co[9] + c), m2 = dm3(dst * 7 + 2, M.co[9] + c), m3 = dm3(dst * 7 + 3, M.co[9] + c), m4 = dm3(dst * 7 + 4, M.co[9] + c), m5 = dm3(dst * 7 + 5, M.co[9] + c), m6 = dm3(dst * 7 + 6, M.co[9] + c); l1_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 9, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l1_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[9] + c) = gw * M.pw[9]; if constexpr (NeedDX) detail::l1_bwd_x_ins9(w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
      }

      dsh0 = warp_reduce_sum(dsh0); dsh1 = warp_reduce_sum(dsh1); dsh2 = warp_reduce_sum(dsh2); dsh3 = warp_reduce_sum(dsh3);
      dsh4 = warp_reduce_sum(dsh4); dsh5 = warp_reduce_sum(dsh5); dsh6 = warp_reduce_sum(dsh6); dsh7 = warp_reduce_sum(dsh7); dsh8 = warp_reduce_sum(dsh8);
      dsh9 = warp_reduce_sum(dsh9); dsh10 = warp_reduce_sum(dsh10); dsh11 = warp_reduce_sum(dsh11); dsh12 = warp_reduce_sum(dsh12);
      dsh13 = warp_reduce_sum(dsh13); dsh14 = warp_reduce_sum(dsh14); dsh15 = warp_reduce_sum(dsh15);
      if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
      if (lane == 0) {
        sbuf[bid][warp][0] = dsh0; sbuf[bid][warp][1] = dsh1; sbuf[bid][warp][2] = dsh2; sbuf[bid][warp][3] = dsh3;
        sbuf[bid][warp][4] = dsh4; sbuf[bid][warp][5] = dsh5; sbuf[bid][warp][6] = dsh6; sbuf[bid][warp][7] = dsh7; sbuf[bid][warp][8] = dsh8;
        sbuf[bid][warp][9] = dsh9; sbuf[bid][warp][10] = dsh10; sbuf[bid][warp][11] = dsh11; sbuf[bid][warp][12] = dsh12;
        sbuf[bid][warp][13] = dsh13; sbuf[bid][warp][14] = dsh14; sbuf[bid][warp][15] = dsh15;
        sbuf[bid][warp][16] = loc_dr;
      }
      if (e + 1 < e1 && tid < 16) s_sh[bid ^ 1][tid] = sh(e + 1, tid);
      team.team_barrier();
      flush_edge_grads_16<AtomicEdge>(d_sh, d_edge_dr, e, tid, n_warps, UseSpline, sbuf[bid]);
    }
    if constexpr (NeedDX) {
      if (active) {
        dx0(src, c) = gx0;
        dx1(src * 3 + 0, c) = gx1_0; dx1(src * 3 + 1, c) = gx1_1; dx1(src * 3 + 2, c) = gx1_2;
      }
    }
#else
    (void)team;
#endif
  }
};

// SRC-centric tiled 1-pass backward for canonical L=2:
// Sequential e = src_offsets(src)..src_offsets(src+1), zero atomics on dx0/dx1/dx2,
// single spline_locate_pair per edge, double-buffered __shared__ s_sh[2][16] (saves 16 VGPRs),
// tiled kTileC=128 so mul=128/192/512 all stay in registers with zero spills!
template <bool UseSpline, bool NeedDX, bool AtomicEdge>
struct ConvL2BwdSrcFunctor {
  static constexpr int kTileC = 256;
  int n_tiles, mul, N_dst, sp_K, sp_W;
  double sp_inv_h, sp_r_max;
  bool sp_sqrt_grid, has_pairs;
  L2Meta M;
  View2D x0_v, x1_v, x2_v, dx0, dx1, dx2, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w;
  SplineTable sp_coeff;
  RView1D edge_dist, d_edge_dr;
  IView1D edge_dst, src_offsets, edge_pair;

  KOKKOS_INLINE_FUNCTION void operator()(const TeamPolicy::member_type& team) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const int lr = team.league_rank();
    const int src = lr / n_tiles;
    const int tile = lr % n_tiles;
    const int tid = team.team_rank();
    const int c = tile * kTileC + tid;
    const bool active = (c < mul);
    const int n_warps = team.team_size() / kWarpSize;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
    const Net xv0 = active ? x0_v(src, c) : Net(0);
    const Net xv1_0 = active ? x1_v(src * 3 + 0, c) : Net(0),
              xv1_1 = active ? x1_v(src * 3 + 1, c) : Net(0),
              xv1_2 = active ? x1_v(src * 3 + 2, c) : Net(0);
    const Net xv2_0 = active ? x2_v(src * 5 + 0, c) : Net(0),
              xv2_1 = active ? x2_v(src * 5 + 1, c) : Net(0),
              xv2_2 = active ? x2_v(src * 5 + 2, c) : Net(0),
              xv2_3 = active ? x2_v(src * 5 + 3, c) : Net(0),
              xv2_4 = active ? x2_v(src * 5 + 4, c) : Net(0);
    Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
    Net gx2_0 = Net(0), gx2_1 = Net(0), gx2_2 = Net(0), gx2_3 = Net(0), gx2_4 = Net(0);

    if (e0 >= e1) {
      if constexpr (NeedDX) {
        if (active) {
          dx0(src, c) = Net(0);
          dx1(src * 3 + 0, c) = Net(0); dx1(src * 3 + 1, c) = Net(0); dx1(src * 3 + 2, c) = Net(0);
          dx2(src * 5 + 0, c) = Net(0); dx2(src * 5 + 1, c) = Net(0); dx2(src * 5 + 2, c) = Net(0);
          dx2(src * 5 + 3, c) = Net(0); dx2(src * 5 + 4, c) = Net(0);
        }
      }
      return;
    }

    __shared__ Net sbuf[2][8][17];
    __shared__ Net s_sh[2][16];
    if (tid < 16) s_sh[0][tid] = sh(e0, tid);
    team.team_barrier();

    for (int e = e0; e < e1; ++e) {
      const int bid = (e - e0) & 1;
      const int dst = edge_dst(e);
      Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
      Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
      Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
          dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
      Net loc_dr = Net(0);

      if (active && dst < N_dst) {
        const Net sh0 = s_sh[bid][0], sh1 = s_sh[bid][1], sh2 = s_sh[bid][2], sh3 = s_sh[bid][3];
        const Net sh4 = s_sh[bid][4], sh5 = s_sh[bid][5], sh6 = s_sh[bid][6], sh7 = s_sh[bid][7], sh8 = s_sh[bid][8];
        const Net sh9 = s_sh[bid][9], sh10 = s_sh[bid][10], sh11 = s_sh[bid][11], sh12 = s_sh[bid][12],
                  sh13 = s_sh[bid][13], sh14 = s_sh[bid][14], sh15 = s_sh[bid][15];
        SplineIdx kw{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
        if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, kw, t_sp, sp_inv_h_n);
        Net w, dw, gw;

        { const Net m = dm0(dst, M.co[0] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 0, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins0(xv0, w, m, sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[0] + c) = gw * M.pw[0]; if constexpr (NeedDX) detail::l2_bwd_x_ins0(w, m, sh0, gx0); }
        { const Net m = dm0(dst, M.co[1] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 1, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, m, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[1] + c) = gw * M.pw[1]; if constexpr (NeedDX) detail::l2_bwd_x_ins1(w, m, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
        { const Net m = dm0(dst, M.co[2] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 2, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[2] + c) = gw * M.pw[2]; if constexpr (NeedDX) detail::l2_bwd_x_ins2(w, m, sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[3] + c), m1 = dm1(dst * 3 + 1, M.co[3] + c), m2 = dm1(dst * 3 + 2, M.co[3] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 3, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins3(xv0, w, m0, m1, m2, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[3] + c) = gw * M.pw[3]; if constexpr (NeedDX) detail::l2_bwd_x_ins3(w, m0, m1, m2, sh1, sh2, sh3, gx0); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[4] + c), m1 = dm1(dst * 3 + 1, M.co[4] + c), m2 = dm1(dst * 3 + 2, M.co[4] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 4, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[4] + c) = gw * M.pw[4]; if constexpr (NeedDX) detail::l2_bwd_x_ins4(w, m0, m1, m2, sh0, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[5] + c), m1 = dm1(dst * 3 + 1, M.co[5] + c), m2 = dm1(dst * 3 + 2, M.co[5] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 5, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins5(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[5] + c) = gw * M.pw[5]; if constexpr (NeedDX) detail::l2_bwd_x_ins5(w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[6] + c), m1 = dm1(dst * 3 + 1, M.co[6] + c), m2 = dm1(dst * 3 + 2, M.co[6] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 6, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[6] + c) = gw * M.pw[6]; if constexpr (NeedDX) detail::l2_bwd_x_ins6(w, m0, m1, m2, sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm1(dst * 3 + 0, M.co[7] + c), m1 = dm1(dst * 3 + 1, M.co[7] + c), m2 = dm1(dst * 3 + 2, M.co[7] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 7, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[7] + c) = gw * M.pw[7]; if constexpr (NeedDX) detail::l2_bwd_x_ins7(w, m0, m1, m2, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[8] + c), m1 = dm2(dst * 5 + 1, M.co[8] + c), m2 = dm2(dst * 5 + 2, M.co[8] + c), m3 = dm2(dst * 5 + 3, M.co[8] + c), m4 = dm2(dst * 5 + 4, M.co[8] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 8, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins8(xv0, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[8] + c) = gw * M.pw[8]; if constexpr (NeedDX) detail::l2_bwd_x_ins8(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx0); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[9] + c), m1 = dm2(dst * 5 + 1, M.co[9] + c), m2 = dm2(dst * 5 + 2, M.co[9] + c), m3 = dm2(dst * 5 + 3, M.co[9] + c), m4 = dm2(dst * 5 + 4, M.co[9] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 9, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[9] + c) = gw * M.pw[9]; if constexpr (NeedDX) detail::l2_bwd_x_ins9(w, m0, m1, m2, m3, m4, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[10] + c), m1 = dm2(dst * 5 + 1, M.co[10] + c), m2 = dm2(dst * 5 + 2, M.co[10] + c), m3 = dm2(dst * 5 + 3, M.co[10] + c), m4 = dm2(dst * 5 + 4, M.co[10] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 10, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins10(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[10] + c) = gw * M.pw[10]; if constexpr (NeedDX) detail::l2_bwd_x_ins10(w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[11] + c), m1 = dm2(dst * 5 + 1, M.co[11] + c), m2 = dm2(dst * 5 + 2, M.co[11] + c), m3 = dm2(dst * 5 + 3, M.co[11] + c), m4 = dm2(dst * 5 + 4, M.co[11] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 11, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[11] + c) = gw * M.pw[11]; if constexpr (NeedDX) detail::l2_bwd_x_ins11(w, m0, m1, m2, m3, m4, sh0, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm2(dst * 5 + 0, M.co[12] + c), m1 = dm2(dst * 5 + 1, M.co[12] + c), m2 = dm2(dst * 5 + 2, M.co[12] + c), m3 = dm2(dst * 5 + 3, M.co[12] + c), m4 = dm2(dst * 5 + 4, M.co[12] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 12, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[12] + c) = gw * M.pw[12]; if constexpr (NeedDX) detail::l2_bwd_x_ins12(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[13] + c), m1 = dm3(dst * 7 + 1, M.co[13] + c), m2 = dm3(dst * 7 + 2, M.co[13] + c), m3 = dm3(dst * 7 + 3, M.co[13] + c), m4 = dm3(dst * 7 + 4, M.co[13] + c), m5 = dm3(dst * 7 + 5, M.co[13] + c), m6 = dm3(dst * 7 + 6, M.co[13] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 13, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins13(xv0, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[13] + c) = gw * M.pw[13]; if constexpr (NeedDX) detail::l2_bwd_x_ins13(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[14] + c), m1 = dm3(dst * 7 + 1, M.co[14] + c), m2 = dm3(dst * 7 + 2, M.co[14] + c), m3 = dm3(dst * 7 + 3, M.co[14] + c), m4 = dm3(dst * 7 + 4, M.co[14] + c), m5 = dm3(dst * 7 + 5, M.co[14] + c), m6 = dm3(dst * 7 + 6, M.co[14] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 14, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins14(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[14] + c) = gw * M.pw[14]; if constexpr (NeedDX) detail::l2_bwd_x_ins14(w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[15] + c), m1 = dm3(dst * 7 + 1, M.co[15] + c), m2 = dm3(dst * 7 + 2, M.co[15] + c), m3 = dm3(dst * 7 + 3, M.co[15] + c), m4 = dm3(dst * 7 + 4, M.co[15] + c), m5 = dm3(dst * 7 + 5, M.co[15] + c), m6 = dm3(dst * 7 + 6, M.co[15] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 15, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, m5, m6, sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[15] + c) = gw * M.pw[15]; if constexpr (NeedDX) detail::l2_bwd_x_ins15(w, m0, m1, m2, m3, m4, m5, m6, sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
        { const Net m0 = dm3(dst * 7 + 0, M.co[16] + c), m1 = dm3(dst * 7 + 1, M.co[16] + c), m2 = dm3(dst * 7 + 2, M.co[16] + c), m3 = dm3(dst * 7 + 3, M.co[16] + c), m4 = dm3(dst * 7 + 4, M.co[16] + c), m5 = dm3(dst * 7 + 5, M.co[16] + c), m6 = dm3(dst * 7 + 6, M.co[16] + c); l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 16, e, c, kw, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[16] + c) = gw * M.pw[16]; if constexpr (NeedDX) detail::l2_bwd_x_ins16(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
      }

      dsh0 = warp_reduce_sum(dsh0); dsh1 = warp_reduce_sum(dsh1); dsh2 = warp_reduce_sum(dsh2); dsh3 = warp_reduce_sum(dsh3);
      dsh4 = warp_reduce_sum(dsh4); dsh5 = warp_reduce_sum(dsh5); dsh6 = warp_reduce_sum(dsh6); dsh7 = warp_reduce_sum(dsh7); dsh8 = warp_reduce_sum(dsh8);
      dsh9 = warp_reduce_sum(dsh9); dsh10 = warp_reduce_sum(dsh10); dsh11 = warp_reduce_sum(dsh11); dsh12 = warp_reduce_sum(dsh12);
      dsh13 = warp_reduce_sum(dsh13); dsh14 = warp_reduce_sum(dsh14); dsh15 = warp_reduce_sum(dsh15);
      if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
      if (lane == 0) {
        sbuf[bid][warp][0] = dsh0; sbuf[bid][warp][1] = dsh1; sbuf[bid][warp][2] = dsh2; sbuf[bid][warp][3] = dsh3;
        sbuf[bid][warp][4] = dsh4; sbuf[bid][warp][5] = dsh5; sbuf[bid][warp][6] = dsh6; sbuf[bid][warp][7] = dsh7; sbuf[bid][warp][8] = dsh8;
        sbuf[bid][warp][9] = dsh9; sbuf[bid][warp][10] = dsh10; sbuf[bid][warp][11] = dsh11; sbuf[bid][warp][12] = dsh12;
        sbuf[bid][warp][13] = dsh13; sbuf[bid][warp][14] = dsh14; sbuf[bid][warp][15] = dsh15;
        sbuf[bid][warp][16] = loc_dr;
      }
      if (e + 1 < e1 && tid < 16) s_sh[bid ^ 1][tid] = sh(e + 1, tid);
      team.team_barrier();
      flush_edge_grads_16<AtomicEdge>(d_sh, d_edge_dr, e, tid, n_warps, UseSpline, sbuf[bid]);
    }
    if constexpr (NeedDX) {
      if (active) {
        dx0(src, c) = gx0;
        dx1(src * 3 + 0, c) = gx1_0; dx1(src * 3 + 1, c) = gx1_1; dx1(src * 3 + 2, c) = gx1_2;
        dx2(src * 5 + 0, c) = gx2_0; dx2(src * 5 + 1, c) = gx2_1; dx2(src * 5 + 2, c) = gx2_2;
        dx2(src * 5 + 3, c) = gx2_3; dx2(src * 5 + 4, c) = gx2_4;
      }
    }
#else
    (void)team;
#endif
  }
};
#endif

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
inline void cpu_spline_locate(double r, double inv_h, double r_max, bool sqrt_grid,
                              int K, int pair_idx, int& r0_out, Net& t_out, Net& inv_h_eff_out) {
  double s;
  if (sqrt_grid) {
    const double u_sqrt = std::sqrt(r > 0.0 ? (r / r_max) : 0.0);
    s = u_sqrt * inv_h;
    const double u_safe = (u_sqrt > 1e-12) ? u_sqrt : 1e-12;
    inv_h_eff_out = static_cast<Net>(inv_h * 0.5 / (r_max * u_safe));
  } else {
    s = r * inv_h;
    inv_h_eff_out = static_cast<Net>(inv_h);
  }
  int k = static_cast<int>(s);
  if (k < 0) k = 0;
  if (k >= K) k = K - 1;
  r0_out = (pair_idx * K + k) * 4;
  t_out = static_cast<Net>(s - static_cast<double>(k));
}
#endif

template <bool UseSpline>
void conv_tp_scatter_fwd_impl(IrrepTensor& msg, const IrrepTensor& node_up, View2D sh, View2D tp_w,
                              RView1D edge_dist, IView1D edge_src, IView1D dst_offsets,
                              IView1D dst_edges, const ConvTP& tp, const RadialSpline* spline,
                              IView1D edge_pair) {
  const int N = msg.n_nodes;
  if (N == 0) return;

  auto cg_m1 = tp.cg_m1;
  auto cg_m2 = tp.cg_m2;
  auto cg_m3 = tp.cg_m3;
  auto cg_val = tp.cg_val;

  const int sp_K = UseSpline ? spline->K : 1;
  const int sp_W = UseSpline ? spline->W : 1;
  const double sp_inv_h = UseSpline ? spline->inv_h : 1.0;
  const double sp_r_max = UseSpline ? spline->r_max : 1.0;
  const bool sp_sqrt_grid = UseSpline ? spline->sqrt_grid : false;
  const bool has_pairs = (UseSpline && spline->n_pairs > 1);
  SplineTable sp_coeff = UseSpline
                             ? SplineTable{spline->coeff, spline->coeff_ym,
                                           spline->W, spline->compact_ym}
                             : SplineTable{};
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  View2D sp_soa = UseSpline ? spline->coeff_cpu_soa : View2D();
  const bool use_soa = (UseSpline && sp_soa.extent(0) > 0);
#endif

  // -------------------------------------------------------------------------
  // Fast Path 0: Layer 0 / l_hidden==0 (4 diagonal paths: 0e x l -> l, l=0..3)
  // -------------------------------------------------------------------------
  if (tp.is_layer0_scalar) {
    const int mul = tp.common_mul;
    const int wo0 = tp.instrs[0].w_offset;
    const int wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset;
    const int wo3 = tp.instrs[3].w_offset;
    auto x0 = node_up.groups[0];
    auto o0 = msg.groups[0];
    auto o1 = msg.groups[1];
    auto o2 = msg.groups[2];
    auto o3 = msg.groups[3];
    const int cb0 = tp.instrs[0].cg_begin;
    const int cb1 = tp.instrs[1].cg_begin;
    const int cb2 = tp.instrs[2].cg_begin;
    const int cb3 = tp.instrs[3].cg_begin;

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (!UseSpline || use_soa) {
      const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
      Kokkos::parallel_for(
          "mp::conv_tp_l0_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int dst) {
            constexpr int kTile = 32;
            const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
            for (int c0 = 0; c0 < mul; c0 += kTile) {
              const int cn = (c0 + kTile <= mul) ? kTile : (mul - c0);
              alignas(64) Net a0[kTile];
              alignas(64) Net a1[3][kTile];
              alignas(64) Net a2[5][kTile];
              alignas(64) Net a3[7][kTile];
              for (int c = 0; c < cn; ++c) {
                a0[c] = Net(0);
                for (int m = 0; m < 3; ++m) a1[m][c] = Net(0);
                for (int m = 0; m < 5; ++m) a2[m][c] = Net(0);
                for (int m = 0; m < 7; ++m) a3[m][c] = Net(0);
              }
              for (int k = k0; k < k1; ++k) {
                const int e = dst_edges(k), src = edge_src(e);
                const Net* __restrict__ px = &x0(src, c0);
                const Net sh0 = sh(e, 0) * f0;
                const Net sh1 = sh(e, 1) * f1, sh2 = sh(e, 2) * f1, sh3 = sh(e, 3) * f1;
                const Net sh4 = sh(e, 4) * f2, sh5 = sh(e, 5) * f2, sh6 = sh(e, 6) * f2, sh7 = sh(e, 7) * f2, sh8 = sh(e, 8) * f2;
                const Net sh9 = sh(e, 9) * f3, sh10 = sh(e, 10) * f3, sh11 = sh(e, 11) * f3, sh12 = sh(e, 12) * f3,
                          sh13 = sh(e, 13) * f3, sh14 = sh(e, 14) * f3, sh15 = sh(e, 15) * f3;
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ sc0 = UseSpline ? &sp_soa(r0 + 0, c0) : nullptr;
                const Net* __restrict__ sc1 = UseSpline ? &sp_soa(r0 + 1, c0) : nullptr;
                const Net* __restrict__ sc2 = UseSpline ? &sp_soa(r0 + 2, c0) : nullptr;
                const Net* __restrict__ sc3 = UseSpline ? &sp_soa(r0 + 3, c0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, c0);
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  const Net xv = px[c];
                  Net w0, w1, w2, w3;
                  if constexpr (UseSpline) {
                    w0 = ((sc3[wo0 + c] * t + sc2[wo0 + c]) * t + sc1[wo0 + c]) * t + sc0[wo0 + c];
                    w1 = ((sc3[wo1 + c] * t + sc2[wo1 + c]) * t + sc1[wo1 + c]) * t + sc0[wo1 + c];
                    w2 = ((sc3[wo2 + c] * t + sc2[wo2 + c]) * t + sc1[wo2 + c]) * t + sc0[wo2 + c];
                    w3 = ((sc3[wo3 + c] * t + sc2[wo3 + c]) * t + sc1[wo3 + c]) * t + sc0[wo3 + c];
                  } else {
                    w0 = tw[wo0 + c]; w1 = tw[wo1 + c]; w2 = tw[wo2 + c]; w3 = tw[wo3 + c];
                  }
                  const Net s0 = xv * w0, s1 = xv * w1, s2 = xv * w2, s3 = xv * w3;
                  a0[c] += s0 * sh0;
                  a1[0][c] += s1 * sh1; a1[1][c] += s1 * sh2; a1[2][c] += s1 * sh3;
                  a2[0][c] += s2 * sh4; a2[1][c] += s2 * sh5; a2[2][c] += s2 * sh6; a2[3][c] += s2 * sh7; a2[4][c] += s2 * sh8;
                  a3[0][c] += s3 * sh9; a3[1][c] += s3 * sh10; a3[2][c] += s3 * sh11; a3[3][c] += s3 * sh12;
                  a3[4][c] += s3 * sh13; a3[5][c] += s3 * sh14; a3[6][c] += s3 * sh15;
                }
              }
              Net* __restrict__ p0 = &o0(dst, c0);
              for (int c = 0; c < cn; ++c) p0[c] = a0[c];
              for (int m = 0; m < 3; ++m) { Net* __restrict__ p = &o1(dst * 3 + m, c0); for (int c = 0; c < cn; ++c) p[c] = a1[m][c]; }
              for (int m = 0; m < 5; ++m) { Net* __restrict__ p = &o2(dst * 5 + m, c0); for (int c = 0; c < cn; ++c) p[c] = a2[m][c]; }
              for (int m = 0; m < 7; ++m) { Net* __restrict__ p = &o3(dst * 7 + m, c0); for (int c = 0; c < cn; ++c) p[c] = a3[m][c]; }
            }
          });
      return;
    }
#endif

    Kokkos::parallel_for(
        "mp::conv_tp_l0_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul;
          const int c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);

          Net a0 = Net(0);
          Net a1[3] = {Net(0), Net(0), Net(0)};
          Net a2[5] = {Net(0), Net(0), Net(0), Net(0), Net(0)};
          Net a3[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};

          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k);
            const Net xv = x0(edge_src(e), c);
            Net w0, w1, w2, w3;
            if (UseSpline) {
              SplineIdx k4{}; Net t, inv_h_unused;
              const int pid = has_pairs ? edge_pair(e) : 0;
              spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, pid, k4, t, inv_h_unused);
              w0 = spline_eval(sp_coeff, k4, wo0 + c, t);
              w1 = spline_eval(sp_coeff, k4, wo1 + c, t);
              w2 = spline_eval(sp_coeff, k4, wo2 + c, t);
              w3 = spline_eval(sp_coeff, k4, wo3 + c, t);
            } else {
              w0 = tp_w(e, wo0 + c);
              w1 = tp_w(e, wo1 + c);
              w2 = tp_w(e, wo2 + c);
              w3 = tp_w(e, wo3 + c);
            }
            const Net s0 = xv * w0 * f0;
            const Net s1 = xv * w1 * f1;
            const Net s2 = xv * w2 * f2;
            const Net s3 = xv * w3 * f3;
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

  // -------------------------------------------------------------------------
  // Fast Path 1: Canonical 10-path L=1 MACE (OFF23-M, OMAT-0, Polar-1-M, ...)
  // -------------------------------------------------------------------------
  if (tp.is_canonical_l1) {
    const int mul = tp.common_mul;
    auto x0_v = node_up.groups[0];
    auto x1_v = node_up.groups[1];
    auto o0 = msg.groups[0], o1 = msg.groups[1], o2 = msg.groups[2], o3 = msg.groups[3];
    const int wo0 = tp.instrs[0].w_offset, wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset, wo3 = tp.instrs[3].w_offset, wo4 = tp.instrs[4].w_offset;
    const int wo5 = tp.instrs[5].w_offset, wo6 = tp.instrs[6].w_offset, wo7 = tp.instrs[7].w_offset;
    const int wo8 = tp.instrs[8].w_offset, wo9 = tp.instrs[9].w_offset;
    const int co0 = tp.instrs[0].out_col_offset, co1 = tp.instrs[1].out_col_offset;
    const int co2 = tp.instrs[2].out_col_offset, co3 = tp.instrs[3].out_col_offset, co4 = tp.instrs[4].out_col_offset;
    const int co5 = tp.instrs[5].out_col_offset, co6 = tp.instrs[6].out_col_offset, co7 = tp.instrs[7].out_col_offset;
    const int co8 = tp.instrs[8].out_col_offset, co9 = tp.instrs[9].out_col_offset;
    const Net pw0 = static_cast<Net>(tp.l1_pw_scale[0]), pw1 = static_cast<Net>(tp.l1_pw_scale[1]);
    const Net pw2 = static_cast<Net>(tp.l1_pw_scale[2]), pw3 = static_cast<Net>(tp.l1_pw_scale[3]), pw4 = static_cast<Net>(tp.l1_pw_scale[4]);
    const Net pw5 = static_cast<Net>(tp.l1_pw_scale[5]), pw6 = static_cast<Net>(tp.l1_pw_scale[6]), pw7 = static_cast<Net>(tp.l1_pw_scale[7]);
    const Net pw8 = static_cast<Net>(tp.l1_pw_scale[8]), pw9 = static_cast<Net>(tp.l1_pw_scale[9]);

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (!UseSpline || use_soa) {
      Kokkos::parallel_for(
          "mp::conv_tp_l1_fwd_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int dst) {
            constexpr int kTile = 32;
            const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
            for (int c0 = 0; c0 < mul; c0 += kTile) {
              const int cn = (c0 + kTile <= mul) ? kTile : (mul - c0);
              alignas(64) Net a0[2][kTile] = {};
              alignas(64) Net a1[9][kTile] = {};
              alignas(64) Net a2[15][kTile] = {};
              alignas(64) Net a3[14][kTile] = {};
              for (int k = k0; k < k1; ++k) {
                const int e = dst_edges(k), src = edge_src(e);
                const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
                const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
                const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                          sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ sc0 = UseSpline ? &sp_soa(r0 + 0, c0) : nullptr;
                const Net* __restrict__ sc1 = UseSpline ? &sp_soa(r0 + 1, c0) : nullptr;
                const Net* __restrict__ sc2 = UseSpline ? &sp_soa(r0 + 2, c0) : nullptr;
                const Net* __restrict__ sc3 = UseSpline ? &sp_soa(r0 + 3, c0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, c0);
                const Net* __restrict__ px0 = &x0_v(src, c0);
                const Net* __restrict__ px1_0 = &x1_v(src * 3 + 0, c0);
                const Net* __restrict__ px1_1 = &x1_v(src * 3 + 1, c0);
                const Net* __restrict__ px1_2 = &x1_v(src * 3 + 2, c0);
                auto ev = [&](int wo, int c, Net pw) -> Net {
                  if constexpr (UseSpline)
                    return (((sc3[wo + c] * t + sc2[wo + c]) * t + sc1[wo + c]) * t + sc0[wo + c]) * pw;
                  else
                    return tw[wo + c] * pw;
                };
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  detail::l1_fwd_01_step(
                      px0[c], px1_0[c], px1_1[c], px1_2[c], sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8,
                      ev(wo0, c, pw0), ev(wo1, c, pw1), ev(wo2, c, pw2), ev(wo3, c, pw3), ev(wo4, c, pw4),
                      a0[0][c], a0[1][c],
                      a1[0][c], a1[1][c], a1[2][c],
                      a1[3][c], a1[4][c], a1[5][c],
                      a1[6][c], a1[7][c], a1[8][c]);
                }
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  detail::l1_fwd_23_step(
                      px0[c], px1_0[c], px1_1[c], px1_2[c],
                      sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8, sh9, sh10, sh11, sh12, sh13, sh14, sh15,
                      ev(wo5, c, pw5), ev(wo6, c, pw6), ev(wo7, c, pw7), ev(wo8, c, pw8), ev(wo9, c, pw9),
                      a2[0][c], a2[1][c], a2[2][c], a2[3][c], a2[4][c],
                      a2[5][c], a2[6][c], a2[7][c], a2[8][c], a2[9][c],
                      a2[10][c], a2[11][c], a2[12][c], a2[13][c], a2[14][c],
                      a3[0][c], a3[1][c], a3[2][c], a3[3][c], a3[4][c], a3[5][c], a3[6][c],
                      a3[7][c], a3[8][c], a3[9][c], a3[10][c], a3[11][c], a3[12][c], a3[13][c]);
                }
              }
              for (int c = 0; c < cn; ++c) { o0(dst, co0 + c0 + c) = a0[0][c]; o0(dst, co1 + c0 + c) = a0[1][c]; }
              for (int m = 0; m < 3; ++m) for (int c = 0; c < cn; ++c) {
                o1(dst * 3 + m, co2 + c0 + c) = a1[m][c];
                o1(dst * 3 + m, co3 + c0 + c) = a1[3 + m][c];
                o1(dst * 3 + m, co4 + c0 + c) = a1[6 + m][c];
              }
              for (int m = 0; m < 5; ++m) for (int c = 0; c < cn; ++c) {
                o2(dst * 5 + m, co5 + c0 + c) = a2[m][c];
                o2(dst * 5 + m, co6 + c0 + c) = a2[5 + m][c];
                o2(dst * 5 + m, co7 + c0 + c) = a2[10 + m][c];
              }
              for (int m = 0; m < 7; ++m) for (int c = 0; c < cn; ++c) {
                o3(dst * 7 + m, co8 + c0 + c) = a3[m][c];
                o3(dst * 7 + m, co9 + c0 + c) = a3[7 + m][c];
              }
            }
          });
      return;
    }
#endif

    static const bool use_2pass = []() {
      const char* e = std::getenv("MACE_POLAR_L1FWD_2PASS");
      return (e && e[0] == '1');
    }();
    if (!use_2pass) {
      Kokkos::parallel_for(
          "mp::conv_tp_l1_fwd_1p", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
            const int dst = idx / mul, c = idx % mul;
            const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
            Net a0_0 = Net(0), a0_1 = Net(0);
            Net a1_0_0 = Net(0), a1_0_1 = Net(0), a1_0_2 = Net(0);
            Net a1_1_0 = Net(0), a1_1_1 = Net(0), a1_1_2 = Net(0);
            Net a1_2_0 = Net(0), a1_2_1 = Net(0), a1_2_2 = Net(0);
            Net a2_0_0 = Net(0), a2_0_1 = Net(0), a2_0_2 = Net(0), a2_0_3 = Net(0), a2_0_4 = Net(0);
            Net a2_1_0 = Net(0), a2_1_1 = Net(0), a2_1_2 = Net(0), a2_1_3 = Net(0), a2_1_4 = Net(0);
            Net a2_2_0 = Net(0), a2_2_1 = Net(0), a2_2_2 = Net(0), a2_2_3 = Net(0), a2_2_4 = Net(0);
            Net a3_0_0 = Net(0), a3_0_1 = Net(0), a3_0_2 = Net(0), a3_0_3 = Net(0), a3_0_4 = Net(0), a3_0_5 = Net(0), a3_0_6 = Net(0);
            Net a3_1_0 = Net(0), a3_1_1 = Net(0), a3_1_2 = Net(0), a3_1_3 = Net(0), a3_1_4 = Net(0), a3_1_5 = Net(0), a3_1_6 = Net(0);
            for (int k = k0; k < k1; ++k) {
              const int e = dst_edges(k), src = edge_src(e);
              const Net xv0 = x0_v(src, c);
              const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
              SplineIdx k4{}; Net t = Net(0), inv_h_unused = Net(0);
              if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t, inv_h_unused);
              const Net sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
              const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
              {
                const Net w0 = (UseSpline ? spline_eval(sp_coeff, k4, wo0 + c, t) : tp_w(e, wo0 + c)) * pw0;
                const Net w1 = (UseSpline ? spline_eval(sp_coeff, k4, wo1 + c, t) : tp_w(e, wo1 + c)) * pw1;
                const Net w2 = (UseSpline ? spline_eval(sp_coeff, k4, wo2 + c, t) : tp_w(e, wo2 + c)) * pw2;
                const Net w3 = (UseSpline ? spline_eval(sp_coeff, k4, wo3 + c, t) : tp_w(e, wo3 + c)) * pw3;
                const Net w4 = (UseSpline ? spline_eval(sp_coeff, k4, wo4 + c, t) : tp_w(e, wo4 + c)) * pw4;
                detail::l1_fwd_01_step(
                    xv0, xv1_0, xv1_1, xv1_2,
                    sh(e, 0), sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8,
                    w0, w1, w2, w3, w4,
                    a0_0, a0_1, a1_0_0, a1_0_1, a1_0_2, a1_1_0, a1_1_1, a1_1_2, a1_2_0, a1_2_1, a1_2_2);
              }
              {
                const Net w5 = (UseSpline ? spline_eval(sp_coeff, k4, wo5 + c, t) : tp_w(e, wo5 + c)) * pw5;
                const Net w6 = (UseSpline ? spline_eval(sp_coeff, k4, wo6 + c, t) : tp_w(e, wo6 + c)) * pw6;
                const Net w7 = (UseSpline ? spline_eval(sp_coeff, k4, wo7 + c, t) : tp_w(e, wo7 + c)) * pw7;
                const Net w8 = (UseSpline ? spline_eval(sp_coeff, k4, wo8 + c, t) : tp_w(e, wo8 + c)) * pw8;
                const Net w9 = (UseSpline ? spline_eval(sp_coeff, k4, wo9 + c, t) : tp_w(e, wo9 + c)) * pw9;
                detail::l1_fwd_23_step(
                    xv0, xv1_0, xv1_1, xv1_2,
                    sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8,
                    sh(e, 9), sh(e, 10), sh(e, 11), sh(e, 12), sh(e, 13), sh(e, 14), sh(e, 15),
                    w5, w6, w7, w8, w9,
                    a2_0_0, a2_0_1, a2_0_2, a2_0_3, a2_0_4,
                    a2_1_0, a2_1_1, a2_1_2, a2_1_3, a2_1_4,
                    a2_2_0, a2_2_1, a2_2_2, a2_2_3, a2_2_4,
                    a3_0_0, a3_0_1, a3_0_2, a3_0_3, a3_0_4, a3_0_5, a3_0_6,
                    a3_1_0, a3_1_1, a3_1_2, a3_1_3, a3_1_4, a3_1_5, a3_1_6);
              }
            }
            o0(dst, co0 + c) = a0_0; o0(dst, co1 + c) = a0_1;
            o1(dst * 3 + 0, co2 + c) = a1_0_0; o1(dst * 3 + 1, co2 + c) = a1_0_1; o1(dst * 3 + 2, co2 + c) = a1_0_2;
            o1(dst * 3 + 0, co3 + c) = a1_1_0; o1(dst * 3 + 1, co3 + c) = a1_1_1; o1(dst * 3 + 2, co3 + c) = a1_1_2;
            o1(dst * 3 + 0, co4 + c) = a1_2_0; o1(dst * 3 + 1, co4 + c) = a1_2_1; o1(dst * 3 + 2, co4 + c) = a1_2_2;
            o2(dst * 5 + 0, co5 + c) = a2_0_0; o2(dst * 5 + 1, co5 + c) = a2_0_1; o2(dst * 5 + 2, co5 + c) = a2_0_2; o2(dst * 5 + 3, co5 + c) = a2_0_3; o2(dst * 5 + 4, co5 + c) = a2_0_4;
            o2(dst * 5 + 0, co6 + c) = a2_1_0; o2(dst * 5 + 1, co6 + c) = a2_1_1; o2(dst * 5 + 2, co6 + c) = a2_1_2; o2(dst * 5 + 3, co6 + c) = a2_1_3; o2(dst * 5 + 4, co6 + c) = a2_1_4;
            o2(dst * 5 + 0, co7 + c) = a2_2_0; o2(dst * 5 + 1, co7 + c) = a2_2_1; o2(dst * 5 + 2, co7 + c) = a2_2_2; o2(dst * 5 + 3, co7 + c) = a2_2_3; o2(dst * 5 + 4, co7 + c) = a2_2_4;
            o3(dst * 7 + 0, co8 + c) = a3_0_0; o3(dst * 7 + 1, co8 + c) = a3_0_1; o3(dst * 7 + 2, co8 + c) = a3_0_2; o3(dst * 7 + 3, co8 + c) = a3_0_3; o3(dst * 7 + 4, co8 + c) = a3_0_4; o3(dst * 7 + 5, co8 + c) = a3_0_5; o3(dst * 7 + 6, co8 + c) = a3_0_6;
            o3(dst * 7 + 0, co9 + c) = a3_1_0; o3(dst * 7 + 1, co9 + c) = a3_1_1; o3(dst * 7 + 2, co9 + c) = a3_1_2; o3(dst * 7 + 3, co9 + c) = a3_1_3; o3(dst * 7 + 4, co9 + c) = a3_1_4; o3(dst * 7 + 5, co9 + c) = a3_1_5; o3(dst * 7 + 6, co9 + c) = a3_1_6;
          });
      return;
    }

    Kokkos::parallel_for(
        "mp::conv_tp_l1_fwd_01", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net a0_0 = Net(0), a0_1 = Net(0);
          Net a1_0_0 = Net(0), a1_0_1 = Net(0), a1_0_2 = Net(0);
          Net a1_1_0 = Net(0), a1_1_1 = Net(0), a1_1_2 = Net(0);
          Net a1_2_0 = Net(0), a1_2_1 = Net(0), a1_2_2 = Net(0);
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            Net w0, w1, w2, w3, w4;
            if (UseSpline) {
              SplineIdx k4{}; Net t, inv_h_unused;
              spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t, inv_h_unused);
              w0 = spline_eval(sp_coeff, k4, wo0 + c, t) * pw0;
              w1 = spline_eval(sp_coeff, k4, wo1 + c, t) * pw1;
              w2 = spline_eval(sp_coeff, k4, wo2 + c, t) * pw2;
              w3 = spline_eval(sp_coeff, k4, wo3 + c, t) * pw3;
              w4 = spline_eval(sp_coeff, k4, wo4 + c, t) * pw4;
            } else {
              w0 = tp_w(e, wo0 + c) * pw0; w1 = tp_w(e, wo1 + c) * pw1;
              w2 = tp_w(e, wo2 + c) * pw2; w3 = tp_w(e, wo3 + c) * pw3; w4 = tp_w(e, wo4 + c) * pw4;
            }
            detail::l1_fwd_01_step(
                xv0, xv1_0, xv1_1, xv1_2,
                sh(e, 0), sh(e, 1), sh(e, 2), sh(e, 3), sh(e, 4), sh(e, 5), sh(e, 6), sh(e, 7), sh(e, 8),
                w0, w1, w2, w3, w4,
                a0_0, a0_1, a1_0_0, a1_0_1, a1_0_2, a1_1_0, a1_1_1, a1_1_2, a1_2_0, a1_2_1, a1_2_2);
          }
          o0(dst, co0 + c) = a0_0; o0(dst, co1 + c) = a0_1;
          o1(dst * 3 + 0, co2 + c) = a1_0_0; o1(dst * 3 + 1, co2 + c) = a1_0_1; o1(dst * 3 + 2, co2 + c) = a1_0_2;
          o1(dst * 3 + 0, co3 + c) = a1_1_0; o1(dst * 3 + 1, co3 + c) = a1_1_1; o1(dst * 3 + 2, co3 + c) = a1_1_2;
          o1(dst * 3 + 0, co4 + c) = a1_2_0; o1(dst * 3 + 1, co4 + c) = a1_2_1; o1(dst * 3 + 2, co4 + c) = a1_2_2;
        });

    Kokkos::parallel_for(
        "mp::conv_tp_l1_fwd_23", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net a2_0_0 = Net(0), a2_0_1 = Net(0), a2_0_2 = Net(0), a2_0_3 = Net(0), a2_0_4 = Net(0);
          Net a2_1_0 = Net(0), a2_1_1 = Net(0), a2_1_2 = Net(0), a2_1_3 = Net(0), a2_1_4 = Net(0);
          Net a2_2_0 = Net(0), a2_2_1 = Net(0), a2_2_2 = Net(0), a2_2_3 = Net(0), a2_2_4 = Net(0);
          Net a3_0_0 = Net(0), a3_0_1 = Net(0), a3_0_2 = Net(0), a3_0_3 = Net(0), a3_0_4 = Net(0), a3_0_5 = Net(0), a3_0_6 = Net(0);
          Net a3_1_0 = Net(0), a3_1_1 = Net(0), a3_1_2 = Net(0), a3_1_3 = Net(0), a3_1_4 = Net(0), a3_1_5 = Net(0), a3_1_6 = Net(0);
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            Net w5, w6, w7, w8, w9;
            if (UseSpline) {
              SplineIdx k4{}; Net t, inv_h_unused;
              spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t, inv_h_unused);
              w5 = spline_eval(sp_coeff, k4, wo5 + c, t) * pw5;
              w6 = spline_eval(sp_coeff, k4, wo6 + c, t) * pw6;
              w7 = spline_eval(sp_coeff, k4, wo7 + c, t) * pw7;
              w8 = spline_eval(sp_coeff, k4, wo8 + c, t) * pw8;
              w9 = spline_eval(sp_coeff, k4, wo9 + c, t) * pw9;
            } else {
              w5 = tp_w(e, wo5 + c) * pw5; w6 = tp_w(e, wo6 + c) * pw6;
              w7 = tp_w(e, wo7 + c) * pw7; w8 = tp_w(e, wo8 + c) * pw8; w9 = tp_w(e, wo9 + c) * pw9;
            }
            detail::l1_fwd_23_step(
                xv0, xv1_0, xv1_1, xv1_2,
                sh(e, 1), sh(e, 2), sh(e, 3), sh(e, 4), sh(e, 5), sh(e, 6), sh(e, 7), sh(e, 8),
                sh(e, 9), sh(e, 10), sh(e, 11), sh(e, 12), sh(e, 13), sh(e, 14), sh(e, 15),
                w5, w6, w7, w8, w9,
                a2_0_0, a2_0_1, a2_0_2, a2_0_3, a2_0_4,
                a2_1_0, a2_1_1, a2_1_2, a2_1_3, a2_1_4,
                a2_2_0, a2_2_1, a2_2_2, a2_2_3, a2_2_4,
                a3_0_0, a3_0_1, a3_0_2, a3_0_3, a3_0_4, a3_0_5, a3_0_6,
                a3_1_0, a3_1_1, a3_1_2, a3_1_3, a3_1_4, a3_1_5, a3_1_6);
          }
          o2(dst * 5 + 0, co5 + c) = a2_0_0; o2(dst * 5 + 1, co5 + c) = a2_0_1; o2(dst * 5 + 2, co5 + c) = a2_0_2; o2(dst * 5 + 3, co5 + c) = a2_0_3; o2(dst * 5 + 4, co5 + c) = a2_0_4;
          o2(dst * 5 + 0, co6 + c) = a2_1_0; o2(dst * 5 + 1, co6 + c) = a2_1_1; o2(dst * 5 + 2, co6 + c) = a2_1_2; o2(dst * 5 + 3, co6 + c) = a2_1_3; o2(dst * 5 + 4, co6 + c) = a2_1_4;
          o2(dst * 5 + 0, co7 + c) = a2_2_0; o2(dst * 5 + 1, co7 + c) = a2_2_1; o2(dst * 5 + 2, co7 + c) = a2_2_2; o2(dst * 5 + 3, co7 + c) = a2_2_3; o2(dst * 5 + 4, co7 + c) = a2_2_4;
          o3(dst * 7 + 0, co8 + c) = a3_0_0; o3(dst * 7 + 1, co8 + c) = a3_0_1; o3(dst * 7 + 2, co8 + c) = a3_0_2; o3(dst * 7 + 3, co8 + c) = a3_0_3; o3(dst * 7 + 4, co8 + c) = a3_0_4; o3(dst * 7 + 5, co8 + c) = a3_0_5; o3(dst * 7 + 6, co8 + c) = a3_0_6;
          o3(dst * 7 + 0, co9 + c) = a3_1_0; o3(dst * 7 + 1, co9 + c) = a3_1_1; o3(dst * 7 + 2, co9 + c) = a3_1_2; o3(dst * 7 + 3, co9 + c) = a3_1_3; o3(dst * 7 + 4, co9 + c) = a3_1_4; o3(dst * 7 + 5, co9 + c) = a3_1_5; o3(dst * 7 + 6, co9 + c) = a3_1_6;
        });
    return;
  }

  // -------------------------------------------------------------------------
  // Fast Path 2: Canonical 17-path L=2 MACE (OFF23-large, Polar-1-L, ...)
  // 3 register-resident passes: (l3=0,1: 18 regs), (l3=2: 25 regs), (l3=3: 28 regs)
  // -------------------------------------------------------------------------
  if (tp.is_canonical_l2) {
    const int mul = tp.common_mul;
    auto x0_v = node_up.groups[0], x1_v = node_up.groups[1], x2_v = node_up.groups[2];
    auto o0 = msg.groups[0], o1 = msg.groups[1], o2 = msg.groups[2], o3 = msg.groups[3];
    L2Meta M{};
    for (int i = 0; i < 17; ++i) {
      M.wo[i] = tp.instrs[i].w_offset;
      M.co[i] = tp.instrs[i].out_col_offset;
      M.pw[i] = static_cast<Net>(tp.l2_pw_scale[i]);
    }

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (!UseSpline || use_soa) {
      Kokkos::parallel_for(
          "mp::conv_tp_l2_fwd_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int dst) {
            constexpr int kTile = 32;
            const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
            for (int c0 = 0; c0 < mul; c0 += kTile) {
              const int cn = (c0 + kTile <= mul) ? kTile : (mul - c0);
              alignas(64) Net a0[3][kTile] = {};
              alignas(64) Net a1[15][kTile] = {};
              alignas(64) Net a2[25][kTile] = {};
              alignas(64) Net a3[28][kTile] = {};
              for (int k = k0; k < k1; ++k) {
                const int e = dst_edges(k), src = edge_src(e);
                const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
                const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
                const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                          sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ sc0 = UseSpline ? &sp_soa(r0 + 0, c0) : nullptr;
                const Net* __restrict__ sc1 = UseSpline ? &sp_soa(r0 + 1, c0) : nullptr;
                const Net* __restrict__ sc2 = UseSpline ? &sp_soa(r0 + 2, c0) : nullptr;
                const Net* __restrict__ sc3 = UseSpline ? &sp_soa(r0 + 3, c0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, c0);
                const Net* __restrict__ px0 = &x0_v(src, c0);
                const Net* __restrict__ px1_0 = &x1_v(src * 3 + 0, c0);
                const Net* __restrict__ px1_1 = &x1_v(src * 3 + 1, c0);
                const Net* __restrict__ px1_2 = &x1_v(src * 3 + 2, c0);
                const Net* __restrict__ px2_0 = &x2_v(src * 5 + 0, c0);
                const Net* __restrict__ px2_1 = &x2_v(src * 5 + 1, c0);
                const Net* __restrict__ px2_2 = &x2_v(src * 5 + 2, c0);
                const Net* __restrict__ px2_3 = &x2_v(src * 5 + 3, c0);
                const Net* __restrict__ px2_4 = &x2_v(src * 5 + 4, c0);
                auto ev = [&](int i, int c) -> Net {
                  const int wo = M.wo[i];
                  if constexpr (UseSpline)
                    return (((sc3[wo + c] * t + sc2[wo + c]) * t + sc1[wo + c]) * t + sc0[wo + c]) * M.pw[i];
                  else
                    return tw[wo + c] * M.pw[i];
                };
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  const Net xv0 = px0[c], xv1_0 = px1_0[c], xv1_1 = px1_1[c], xv1_2 = px1_2[c];
                  const Net xv2_0 = px2_0[c], xv2_1 = px2_1[c], xv2_2 = px2_2[c], xv2_3 = px2_3[c], xv2_4 = px2_4[c];
                  detail::l2_fwd_ins0(xv0, ev(0, c), sh0, a0[0][c]);
                  detail::l2_fwd_ins1(xv1_0, xv1_1, xv1_2, ev(1, c), sh1, sh2, sh3, a0[1][c]);
                  detail::l2_fwd_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(2, c), sh4, sh5, sh6, sh7, sh8, a0[2][c]);
                  detail::l2_fwd_ins3(xv0, ev(3, c), sh1, sh2, sh3, a1[0][c], a1[1][c], a1[2][c]);
                  detail::l2_fwd_ins4(xv1_0, xv1_1, xv1_2, ev(4, c), sh0, a1[3][c], a1[4][c], a1[5][c]);
                  detail::l2_fwd_ins5(xv1_0, xv1_1, xv1_2, ev(5, c), sh4, sh5, sh6, sh7, sh8, a1[6][c], a1[7][c], a1[8][c]);
                  detail::l2_fwd_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(6, c), sh1, sh2, sh3, a1[9][c], a1[10][c], a1[11][c]);
                  detail::l2_fwd_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(7, c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a1[12][c], a1[13][c], a1[14][c]);
                }
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  const Net xv0 = px0[c], xv1_0 = px1_0[c], xv1_1 = px1_1[c], xv1_2 = px1_2[c];
                  const Net xv2_0 = px2_0[c], xv2_1 = px2_1[c], xv2_2 = px2_2[c], xv2_3 = px2_3[c], xv2_4 = px2_4[c];
                  detail::l2_fwd_ins8(xv0, ev(8, c), sh4, sh5, sh6, sh7, sh8, a2[0][c], a2[1][c], a2[2][c], a2[3][c], a2[4][c]);
                  detail::l2_fwd_ins9(xv1_0, xv1_1, xv1_2, ev(9, c), sh1, sh2, sh3, a2[5][c], a2[6][c], a2[7][c], a2[8][c], a2[9][c]);
                  detail::l2_fwd_ins10(xv1_0, xv1_1, xv1_2, ev(10, c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a2[10][c], a2[11][c], a2[12][c], a2[13][c], a2[14][c]);
                  detail::l2_fwd_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(11, c), sh0, a2[15][c], a2[16][c], a2[17][c], a2[18][c], a2[19][c]);
                  detail::l2_fwd_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(12, c), sh4, sh5, sh6, sh7, sh8, a2[20][c], a2[21][c], a2[22][c], a2[23][c], a2[24][c]);
                }
#if defined(_OPENMP)
#pragma omp simd
#endif
                for (int c = 0; c < cn; ++c) {
                  const Net xv0 = px0[c], xv1_0 = px1_0[c], xv1_1 = px1_1[c], xv1_2 = px1_2[c];
                  const Net xv2_0 = px2_0[c], xv2_1 = px2_1[c], xv2_2 = px2_2[c], xv2_3 = px2_3[c], xv2_4 = px2_4[c];
                  detail::l2_fwd_ins13(xv0, ev(13, c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a3[0][c], a3[1][c], a3[2][c], a3[3][c], a3[4][c], a3[5][c], a3[6][c]);
                  detail::l2_fwd_ins14(xv1_0, xv1_1, xv1_2, ev(14, c), sh4, sh5, sh6, sh7, sh8, a3[7][c], a3[8][c], a3[9][c], a3[10][c], a3[11][c], a3[12][c], a3[13][c]);
                  detail::l2_fwd_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(15, c), sh1, sh2, sh3, a3[14][c], a3[15][c], a3[16][c], a3[17][c], a3[18][c], a3[19][c], a3[20][c]);
                  detail::l2_fwd_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, ev(16, c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a3[21][c], a3[22][c], a3[23][c], a3[24][c], a3[25][c], a3[26][c], a3[27][c]);
                }
              }
              for (int i = 0; i < 3; ++i) for (int c = 0; c < cn; ++c) o0(dst, M.co[i] + c0 + c) = a0[i][c];
              for (int i = 0; i < 5; ++i) for (int m = 0; m < 3; ++m) for (int c = 0; c < cn; ++c) o1(dst * 3 + m, M.co[3 + i] + c0 + c) = a1[i * 3 + m][c];
              for (int i = 0; i < 5; ++i) for (int m = 0; m < 5; ++m) for (int c = 0; c < cn; ++c) o2(dst * 5 + m, M.co[8 + i] + c0 + c) = a2[i * 5 + m][c];
              for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) for (int c = 0; c < cn; ++c) o3(dst * 7 + m, M.co[13 + i] + c0 + c) = a3[i * 7 + m][c];
            }
          });
      return;
    }
#endif

    // Pass 1: l3 in {0, 1} (instructions 0..7, 18 scalar regs)
    Kokkos::parallel_for(
        "mp::conv_tp_l2_fwd_01", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net a0_0 = Net(0), a0_1 = Net(0), a0_2 = Net(0);
          Net a1_0_0 = Net(0), a1_0_1 = Net(0), a1_0_2 = Net(0);
          Net a1_1_0 = Net(0), a1_1_1 = Net(0), a1_1_2 = Net(0);
          Net a1_2_0 = Net(0), a1_2_1 = Net(0), a1_2_2 = Net(0);
          Net a1_3_0 = Net(0), a1_3_1 = Net(0), a1_3_2 = Net(0);
          Net a1_4_0 = Net(0), a1_4_1 = Net(0), a1_4_2 = Net(0);
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            const Net xv2_0 = x2_v(src * 5 + 0, c), xv2_1 = x2_v(src * 5 + 1, c), xv2_2 = x2_v(src * 5 + 2, c),
                      xv2_3 = x2_v(src * 5 + 3, c), xv2_4 = x2_v(src * 5 + 4, c);
            const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
            const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
            const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                      sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
            SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
            if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
            detail::l2_fwd_ins0(xv0, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 0, e, c, k4, t_sp), sh0, a0_0);
            detail::l2_fwd_ins1(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 1, e, c, k4, t_sp), sh1, sh2, sh3, a0_1);
            detail::l2_fwd_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 2, e, c, k4, t_sp), sh4, sh5, sh6, sh7, sh8, a0_2);
            detail::l2_fwd_ins3(xv0, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 3, e, c, k4, t_sp), sh1, sh2, sh3, a1_0_0, a1_0_1, a1_0_2);
            detail::l2_fwd_ins4(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 4, e, c, k4, t_sp), sh0, a1_1_0, a1_1_1, a1_1_2);
            detail::l2_fwd_ins5(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 5, e, c, k4, t_sp), sh4, sh5, sh6, sh7, sh8, a1_2_0, a1_2_1, a1_2_2);
            detail::l2_fwd_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 6, e, c, k4, t_sp), sh1, sh2, sh3, a1_3_0, a1_3_1, a1_3_2);
            detail::l2_fwd_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 7, e, c, k4, t_sp), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a1_4_0, a1_4_1, a1_4_2);
          }
          o0(dst, M.co[0] + c) = a0_0; o0(dst, M.co[1] + c) = a0_1; o0(dst, M.co[2] + c) = a0_2;
          o1(dst * 3 + 0, M.co[3] + c) = a1_0_0; o1(dst * 3 + 1, M.co[3] + c) = a1_0_1; o1(dst * 3 + 2, M.co[3] + c) = a1_0_2;
          o1(dst * 3 + 0, M.co[4] + c) = a1_1_0; o1(dst * 3 + 1, M.co[4] + c) = a1_1_1; o1(dst * 3 + 2, M.co[4] + c) = a1_1_2;
          o1(dst * 3 + 0, M.co[5] + c) = a1_2_0; o1(dst * 3 + 1, M.co[5] + c) = a1_2_1; o1(dst * 3 + 2, M.co[5] + c) = a1_2_2;
          o1(dst * 3 + 0, M.co[6] + c) = a1_3_0; o1(dst * 3 + 1, M.co[6] + c) = a1_3_1; o1(dst * 3 + 2, M.co[6] + c) = a1_3_2;
          o1(dst * 3 + 0, M.co[7] + c) = a1_4_0; o1(dst * 3 + 1, M.co[7] + c) = a1_4_1; o1(dst * 3 + 2, M.co[7] + c) = a1_4_2;
        });

    // Pass 2: l3 == 2 (instructions 8..12, 25 scalar regs)
    Kokkos::parallel_for(
        "mp::conv_tp_l2_fwd_2", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net a0_0 = Net(0), a0_1 = Net(0), a0_2 = Net(0), a0_3 = Net(0), a0_4 = Net(0);
          Net a1_0 = Net(0), a1_1 = Net(0), a1_2 = Net(0), a1_3 = Net(0), a1_4 = Net(0);
          Net a2_0 = Net(0), a2_1 = Net(0), a2_2 = Net(0), a2_3 = Net(0), a2_4 = Net(0);
          Net a3_0 = Net(0), a3_1 = Net(0), a3_2 = Net(0), a3_3 = Net(0), a3_4 = Net(0);
          Net a4_0 = Net(0), a4_1 = Net(0), a4_2 = Net(0), a4_3 = Net(0), a4_4 = Net(0);
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            const Net xv2_0 = x2_v(src * 5 + 0, c), xv2_1 = x2_v(src * 5 + 1, c), xv2_2 = x2_v(src * 5 + 2, c),
                      xv2_3 = x2_v(src * 5 + 3, c), xv2_4 = x2_v(src * 5 + 4, c);
            const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
            const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
            const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                      sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
            SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
            if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
            detail::l2_fwd_ins8(xv0, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 8, e, c, k4, t_sp), sh4, sh5, sh6, sh7, sh8, a0_0, a0_1, a0_2, a0_3, a0_4);
            detail::l2_fwd_ins9(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 9, e, c, k4, t_sp), sh1, sh2, sh3, a1_0, a1_1, a1_2, a1_3, a1_4);
            detail::l2_fwd_ins10(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 10, e, c, k4, t_sp), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a2_0, a2_1, a2_2, a2_3, a2_4);
            detail::l2_fwd_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 11, e, c, k4, t_sp), sh0, a3_0, a3_1, a3_2, a3_3, a3_4);
            detail::l2_fwd_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 12, e, c, k4, t_sp), sh4, sh5, sh6, sh7, sh8, a4_0, a4_1, a4_2, a4_3, a4_4);
          }
          o2(dst * 5 + 0, M.co[8] + c) = a0_0; o2(dst * 5 + 1, M.co[8] + c) = a0_1; o2(dst * 5 + 2, M.co[8] + c) = a0_2; o2(dst * 5 + 3, M.co[8] + c) = a0_3; o2(dst * 5 + 4, M.co[8] + c) = a0_4;
          o2(dst * 5 + 0, M.co[9] + c) = a1_0; o2(dst * 5 + 1, M.co[9] + c) = a1_1; o2(dst * 5 + 2, M.co[9] + c) = a1_2; o2(dst * 5 + 3, M.co[9] + c) = a1_3; o2(dst * 5 + 4, M.co[9] + c) = a1_4;
          o2(dst * 5 + 0, M.co[10] + c) = a2_0; o2(dst * 5 + 1, M.co[10] + c) = a2_1; o2(dst * 5 + 2, M.co[10] + c) = a2_2; o2(dst * 5 + 3, M.co[10] + c) = a2_3; o2(dst * 5 + 4, M.co[10] + c) = a2_4;
          o2(dst * 5 + 0, M.co[11] + c) = a3_0; o2(dst * 5 + 1, M.co[11] + c) = a3_1; o2(dst * 5 + 2, M.co[11] + c) = a3_2; o2(dst * 5 + 3, M.co[11] + c) = a3_3; o2(dst * 5 + 4, M.co[11] + c) = a3_4;
          o2(dst * 5 + 0, M.co[12] + c) = a4_0; o2(dst * 5 + 1, M.co[12] + c) = a4_1; o2(dst * 5 + 2, M.co[12] + c) = a4_2; o2(dst * 5 + 3, M.co[12] + c) = a4_3; o2(dst * 5 + 4, M.co[12] + c) = a4_4;
        });

    // Pass 3: l3 == 3 (instructions 13..16, 28 scalar regs)
    Kokkos::parallel_for(
        "mp::conv_tp_l2_fwd_3", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net a0_0 = Net(0), a0_1 = Net(0), a0_2 = Net(0), a0_3 = Net(0), a0_4 = Net(0), a0_5 = Net(0), a0_6 = Net(0);
          Net a1_0 = Net(0), a1_1 = Net(0), a1_2 = Net(0), a1_3 = Net(0), a1_4 = Net(0), a1_5 = Net(0), a1_6 = Net(0);
          Net a2_0 = Net(0), a2_1 = Net(0), a2_2 = Net(0), a2_3 = Net(0), a2_4 = Net(0), a2_5 = Net(0), a2_6 = Net(0);
          Net a3_0 = Net(0), a3_1 = Net(0), a3_2 = Net(0), a3_3 = Net(0), a3_4 = Net(0), a3_5 = Net(0), a3_6 = Net(0);
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            const Net xv2_0 = x2_v(src * 5 + 0, c), xv2_1 = x2_v(src * 5 + 1, c), xv2_2 = x2_v(src * 5 + 2, c),
                      xv2_3 = x2_v(src * 5 + 3, c), xv2_4 = x2_v(src * 5 + 4, c);
            const Net sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
            const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
            const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                      sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
            SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
            if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
            detail::l2_fwd_ins13(xv0, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 13, e, c, k4, t_sp), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6);
            detail::l2_fwd_ins14(xv1_0, xv1_1, xv1_2, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 14, e, c, k4, t_sp), sh4, sh5, sh6, sh7, sh8, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6);
            detail::l2_fwd_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 15, e, c, k4, t_sp), sh1, sh2, sh3, a2_0, a2_1, a2_2, a2_3, a2_4, a2_5, a2_6);
            detail::l2_fwd_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 16, e, c, k4, t_sp), sh9, sh10, sh11, sh12, sh13, sh14, sh15, a3_0, a3_1, a3_2, a3_3, a3_4, a3_5, a3_6);
          }
          o3(dst * 7 + 0, M.co[13] + c) = a0_0; o3(dst * 7 + 1, M.co[13] + c) = a0_1; o3(dst * 7 + 2, M.co[13] + c) = a0_2; o3(dst * 7 + 3, M.co[13] + c) = a0_3; o3(dst * 7 + 4, M.co[13] + c) = a0_4; o3(dst * 7 + 5, M.co[13] + c) = a0_5; o3(dst * 7 + 6, M.co[13] + c) = a0_6;
          o3(dst * 7 + 0, M.co[14] + c) = a1_0; o3(dst * 7 + 1, M.co[14] + c) = a1_1; o3(dst * 7 + 2, M.co[14] + c) = a1_2; o3(dst * 7 + 3, M.co[14] + c) = a1_3; o3(dst * 7 + 4, M.co[14] + c) = a1_4; o3(dst * 7 + 5, M.co[14] + c) = a1_5; o3(dst * 7 + 6, M.co[14] + c) = a1_6;
          o3(dst * 7 + 0, M.co[15] + c) = a2_0; o3(dst * 7 + 1, M.co[15] + c) = a2_1; o3(dst * 7 + 2, M.co[15] + c) = a2_2; o3(dst * 7 + 3, M.co[15] + c) = a2_3; o3(dst * 7 + 4, M.co[15] + c) = a2_4; o3(dst * 7 + 5, M.co[15] + c) = a2_5; o3(dst * 7 + 6, M.co[15] + c) = a2_6;
          o3(dst * 7 + 0, M.co[16] + c) = a3_0; o3(dst * 7 + 1, M.co[16] + c) = a3_1; o3(dst * 7 + 2, M.co[16] + c) = a3_2; o3(dst * 7 + 3, M.co[16] + c) = a3_3; o3(dst * 7 + 4, M.co[16] + c) = a3_4; o3(dst * 7 + 5, M.co[16] + c) = a3_5; o3(dst * 7 + 6, M.co[16] + c) = a3_6;
        });
    return;
  }

  // Fallback general per-instruction CSR path
  for (auto& g : msg.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));
  for (const auto& ins : tp.instrs) {
    const int d1 = 2 * ins.l1 + 1;
    const int d3 = 2 * ins.l3 + 1;
    const int sh_off = ins.l2 * ins.l2;
    const int mul = ins.mul;
    const int w_off = ins.w_offset;
    const int col_off = ins.out_col_offset;
    const int cg_b = ins.cg_begin, cg_e = ins.cg_end;
    auto x1 = node_up.groups[ins.i_in1];
    auto out_g = msg.groups[ins.i_out];

    Kokkos::parallel_for(
        "mp::conv_tp_fwd_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
          const int dst = idx / mul, c = idx % mul;
          const int k0 = dst_offsets(dst), k1 = dst_offsets(dst + 1);
          Net acc[7] = {Net(0), Net(0), Net(0), Net(0), Net(0), Net(0), Net(0)};
          for (int k = k0; k < k1; ++k) {
            const int e = dst_edges(k), src = edge_src(e);
            Net w;
            if (UseSpline) {
              SplineIdx k4{}; Net t_sp, inv_h_unused;
              spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
              w = spline_eval(sp_coeff, k4, w_off + c, t_sp);
            } else {
              w = tp_w(e, w_off + c);
            }
            for (int t = cg_b; t < cg_e; ++t) {
              acc[cg_m3(t)] += w * cg_val(t) * x1(src * d1 + cg_m1(t), c) * sh(e, sh_off + cg_m2(t));
            }
          }
          for (int m3 = 0; m3 < d3; ++m3) out_g(dst * d3 + m3, col_off + c) += acc[m3];
        });
  }
}

template <bool UseSpline>
void conv_tp_scatter_bwd_impl(IrrepTensor& d_node_up, View2D d_sh, View2D d_tp_w,
                              RView1D d_edge_dr, const IrrepTensor& d_msg,
                              const IrrepTensor& node_up, View2D sh, View2D tp_w,
                              RView1D edge_dist, IView1D edge_src, IView1D edge_dst,
                              IView1D src_offsets, IView1D dst_offsets, IView1D dst_edges,
                              const ConvTP& tp, const RadialSpline* spline,
                              bool compute_d_node_up, IView1D edge_pair) {
  auto d_grp = [&](int gi) -> View2D {
    return (compute_d_node_up && gi < static_cast<int>(d_node_up.groups.size()))
               ? d_node_up.groups[gi]
               : View2D();
  };
  if (compute_d_node_up) {
    for (auto& g : d_node_up.groups) Kokkos::deep_copy(ExecSpace(), g, Net(0));
  }
  const int N = node_up.n_nodes;
  const int N_dst = d_msg.n_nodes;
  const int E = static_cast<int>(edge_src.extent(0));
  if (E == 0 || N_dst == 0) return;

  auto cg_m1 = tp.cg_m1;
  auto cg_m2 = tp.cg_m2;
  auto cg_m3 = tp.cg_m3;
  auto cg_val = tp.cg_val;

  const int sp_K = UseSpline ? spline->K : 1;
  const int sp_W = UseSpline ? spline->W : 1;
  const double sp_inv_h = UseSpline ? spline->inv_h : 1.0;
  const double sp_r_max = UseSpline ? spline->r_max : 1.0;
  const bool sp_sqrt_grid = UseSpline ? spline->sqrt_grid : false;
  const bool has_pairs = (UseSpline && spline->n_pairs > 1);
  SplineTable sp_coeff = UseSpline
                             ? SplineTable{spline->coeff, spline->coeff_ym,
                                           spline->W, spline->compact_ym}
                             : SplineTable{};
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  View2D sp_soa = UseSpline ? spline->coeff_cpu_soa : View2D();
  const bool use_soa = (UseSpline && sp_soa.extent(0) > 0);
#endif

  // -------------------------------------------------------------------------
  // Fast Path 0: Layer 0 / l_hidden==0 (warp-shuffle multi-warp on GPU!)
  // -------------------------------------------------------------------------
  if (tp.is_layer0_scalar) {
    const int mul = tp.common_mul;
    const int wo0 = tp.instrs[0].w_offset, wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset, wo3 = tp.instrs[3].w_offset;
    const int cb0 = tp.instrs[0].cg_begin, cb1 = tp.instrs[1].cg_begin;
    const int cb2 = tp.instrs[2].cg_begin, cb3 = tp.instrs[3].cg_begin;
    auto x0 = node_up.groups[0];
    auto dm0 = d_msg.groups[0], dm1 = d_msg.groups[1], dm2 = d_msg.groups[2], dm3 = d_msg.groups[3];

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (mul <= 256) {
      const int tsz = (mul <= 64) ? 64 : ((mul <= 128) ? 128 : 256);
      auto dx0 = d_grp(0);
      auto launch_l0 = [&](auto need_dx_tag) {
        constexpr bool kDX = decltype(need_dx_tag)::value;
        ConvL0BwdDstFunctor<UseSpline, kDX> fn{
            mul, wo0, wo1, wo2, wo3, cb0, cb1, cb2, cb3, sp_K, sp_W, sp_inv_h, sp_r_max, sp_sqrt_grid, has_pairs,
            x0, dx0, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w, sp_coeff, cg_val,
            edge_dist, d_edge_dr, edge_src, dst_offsets, dst_edges, edge_pair};
        if (tsz <= 128)
          Kokkos::parallel_for("mp::conv_tp_l0_bwd_dst", FusedBwdTeam128(N_dst, tsz), fn);
        else
          Kokkos::parallel_for("mp::conv_tp_l0_bwd_dst", FusedBwdTeam256(N_dst, tsz), fn);
      };
      if (compute_d_node_up) launch_l0(std::true_type{});
      else                   launch_l0(std::false_type{});
      return;
    }
    Kokkos::parallel_for(
        "mp::conv_tp_l0_bwd_edge_ws", EdgeWarpPolicy(0, E * kWarpSize),
        KOKKOS_LAMBDA(const int gtid) {
          const int e = gtid / kWarpSize;
          const int lane = gtid % kWarpSize;
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
          const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
          const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
          const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                    sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
          SplineIdx k4{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
          Net d0 = Net(0), d1 = Net(0), d2 = Net(0), d3 = Net(0);
          Net d4 = Net(0), d5 = Net(0), d6 = Net(0), d7 = Net(0), d8 = Net(0);
          Net d9 = Net(0), d10 = Net(0), d11 = Net(0), d12 = Net(0), d13 = Net(0), d14 = Net(0), d15 = Net(0);
          Net loc_dr = Net(0);
          for (int c = lane; c < mul; c += kWarpSize) {
            const Net xv = x0(src, c);
            Net w0, w1, w2, w3, dw0 = Net(0), dw1 = Net(0), dw2 = Net(0), dw3 = Net(0);
            if (UseSpline) {
              spline_eval_vd(sp_coeff, k4, wo0 + c, t_sp, sp_inv_h_n, w0, dw0);
              spline_eval_vd(sp_coeff, k4, wo1 + c, t_sp, sp_inv_h_n, w1, dw1);
              spline_eval_vd(sp_coeff, k4, wo2 + c, t_sp, sp_inv_h_n, w2, dw2);
              spline_eval_vd(sp_coeff, k4, wo3 + c, t_sp, sp_inv_h_n, w3, dw3);
            } else {
              w0 = tp_w(e, wo0 + c); w1 = tp_w(e, wo1 + c); w2 = tp_w(e, wo2 + c); w3 = tp_w(e, wo3 + c);
            }
            const Net m0 = dm0(dst, c);
            const Net g0 = xv * f0 * sh0 * m0;
            d0 += w0 * xv * m0;
            const Net w1x = w1 * xv;
            const Net m1_0 = dm1(dst * 3 + 0, c), m1_1 = dm1(dst * 3 + 1, c), m1_2 = dm1(dst * 3 + 2, c);
            d1 += w1x * m1_0; d2 += w1x * m1_1; d3 += w1x * m1_2;
            const Net g1 = xv * f1 * (sh1 * m1_0 + sh2 * m1_1 + sh3 * m1_2);
            const Net w2x = w2 * xv;
            const Net m2_0 = dm2(dst * 5 + 0, c), m2_1 = dm2(dst * 5 + 1, c), m2_2 = dm2(dst * 5 + 2, c),
                      m2_3 = dm2(dst * 5 + 3, c), m2_4 = dm2(dst * 5 + 4, c);
            d4 += w2x * m2_0; d5 += w2x * m2_1; d6 += w2x * m2_2; d7 += w2x * m2_3; d8 += w2x * m2_4;
            const Net g2 = xv * f2 * (sh4 * m2_0 + sh5 * m2_1 + sh6 * m2_2 + sh7 * m2_3 + sh8 * m2_4);
            const Net w3x = w3 * xv;
            const Net m3_0 = dm3(dst * 7 + 0, c), m3_1 = dm3(dst * 7 + 1, c), m3_2 = dm3(dst * 7 + 2, c),
                      m3_3 = dm3(dst * 7 + 3, c), m3_4 = dm3(dst * 7 + 4, c), m3_5 = dm3(dst * 7 + 5, c),
                      m3_6 = dm3(dst * 7 + 6, c);
            d9 += w3x * m3_0; d10 += w3x * m3_1; d11 += w3x * m3_2; d12 += w3x * m3_3;
            d13 += w3x * m3_4; d14 += w3x * m3_5; d15 += w3x * m3_6;
            const Net g3 = xv * f3 * (sh9 * m3_0 + sh10 * m3_1 + sh11 * m3_2 + sh12 * m3_3 +
                                      sh13 * m3_4 + sh14 * m3_5 + sh15 * m3_6);
            if (UseSpline) loc_dr += g0 * dw0 + g1 * dw1 + g2 * dw2 + g3 * dw3;
            else { d_tp_w(e, wo0 + c) = g0; d_tp_w(e, wo1 + c) = g1; d_tp_w(e, wo2 + c) = g2; d_tp_w(e, wo3 + c) = g3; }
          }
          d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1); d2 = warp_reduce_sum(d2); d3 = warp_reduce_sum(d3);
          d4 = warp_reduce_sum(d4); d5 = warp_reduce_sum(d5); d6 = warp_reduce_sum(d6); d7 = warp_reduce_sum(d7); d8 = warp_reduce_sum(d8);
          d9 = warp_reduce_sum(d9); d10 = warp_reduce_sum(d10); d11 = warp_reduce_sum(d11); d12 = warp_reduce_sum(d12);
          d13 = warp_reduce_sum(d13); d14 = warp_reduce_sum(d14); d15 = warp_reduce_sum(d15);
          if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
          if (lane == 0) {
            d_sh(e, 0) += f0 * d0;
            d_sh(e, 1) += f1 * d1; d_sh(e, 2) += f1 * d2; d_sh(e, 3) += f1 * d3;
            d_sh(e, 4) += f2 * d4; d_sh(e, 5) += f2 * d5; d_sh(e, 6) += f2 * d6; d_sh(e, 7) += f2 * d7; d_sh(e, 8) += f2 * d8;
            d_sh(e, 9) += f3 * d9; d_sh(e, 10) += f3 * d10; d_sh(e, 11) += f3 * d11; d_sh(e, 12) += f3 * d12;
            d_sh(e, 13) += f3 * d13; d_sh(e, 14) += f3 * d14; d_sh(e, 15) += f3 * d15;
            if (UseSpline) d_edge_dr(e) += static_cast<Real>(loc_dr);
          }
        });
#else
    if (!UseSpline || use_soa) {
      const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
      auto dx0 = d_grp(0);
      auto run_l0_bwd_cpu = [&](auto dx_tag) {
        constexpr bool kDX = decltype(dx_tag)::value;
        Kokkos::parallel_for(
            "mp::conv_tp_l0_bwd_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int src) {
              constexpr int kV = 16;
              const Net* __restrict__ px = &x0(src, 0);
              Net* __restrict__ pdx = kDX ? &dx0(src, 0) : nullptr;
              const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
              for (int e = e0; e < e1; ++e) {
                const int dst = edge_dst(e);
                if (dst >= N_dst) continue;
                const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
                const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
                const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                          sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ c0 = UseSpline ? &sp_soa(r0 + 0, 0) : nullptr;
                const Net* __restrict__ c1 = UseSpline ? &sp_soa(r0 + 1, 0) : nullptr;
                const Net* __restrict__ c2 = UseSpline ? &sp_soa(r0 + 2, 0) : nullptr;
                const Net* __restrict__ c3 = UseSpline ? &sp_soa(r0 + 3, 0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, 0);
                Net* __restrict__ dtw = UseSpline ? nullptr : &d_tp_w(e, 0);
                const Net* __restrict__ pm0 = &dm0(dst, 0);
                const Net* __restrict__ pm1_0 = &dm1(dst * 3 + 0, 0), * __restrict__ pm1_1 = &dm1(dst * 3 + 1, 0), * __restrict__ pm1_2 = &dm1(dst * 3 + 2, 0);
                const Net* __restrict__ pm2_0 = &dm2(dst * 5 + 0, 0), * __restrict__ pm2_1 = &dm2(dst * 5 + 1, 0), * __restrict__ pm2_2 = &dm2(dst * 5 + 2, 0),
                                      * __restrict__ pm2_3 = &dm2(dst * 5 + 3, 0), * __restrict__ pm2_4 = &dm2(dst * 5 + 4, 0);
                const Net* __restrict__ pm3_0 = &dm3(dst * 7 + 0, 0), * __restrict__ pm3_1 = &dm3(dst * 7 + 1, 0), * __restrict__ pm3_2 = &dm3(dst * 7 + 2, 0),
                                      * __restrict__ pm3_3 = &dm3(dst * 7 + 3, 0), * __restrict__ pm3_4 = &dm3(dst * 7 + 4, 0), * __restrict__ pm3_5 = &dm3(dst * 7 + 5, 0),
                                      * __restrict__ pm3_6 = &dm3(dst * 7 + 6, 0);
                alignas(64) Net dv[16][kV] = {};
                alignas(64) Net drv[kV] = {};
                for (int cb = 0; cb < mul; cb += kV) {
                  const int cn = (cb + kV <= mul) ? kV : (mul - cb);
#if defined(_OPENMP)
#pragma omp simd
#endif
                  for (int cc = 0; cc < cn; ++cc) {
                    const int c = cb + cc;
                    const Net xv = px[c];
                    Net w0, w1, w2, w3, dw0 = Net(0), dw1 = Net(0), dw2 = Net(0), dw3 = Net(0);
                    if constexpr (UseSpline) {
                      w0 = ((c3[wo0 + c] * t + c2[wo0 + c]) * t + c1[wo0 + c]) * t + c0[wo0 + c];
                      dw0 = ((Net(3) * c3[wo0 + c] * t + Net(2) * c2[wo0 + c]) * t + c1[wo0 + c]) * ih;
                      w1 = ((c3[wo1 + c] * t + c2[wo1 + c]) * t + c1[wo1 + c]) * t + c0[wo1 + c];
                      dw1 = ((Net(3) * c3[wo1 + c] * t + Net(2) * c2[wo1 + c]) * t + c1[wo1 + c]) * ih;
                      w2 = ((c3[wo2 + c] * t + c2[wo2 + c]) * t + c1[wo2 + c]) * t + c0[wo2 + c];
                      dw2 = ((Net(3) * c3[wo2 + c] * t + Net(2) * c2[wo2 + c]) * t + c1[wo2 + c]) * ih;
                      w3 = ((c3[wo3 + c] * t + c2[wo3 + c]) * t + c1[wo3 + c]) * t + c0[wo3 + c];
                      dw3 = ((Net(3) * c3[wo3 + c] * t + Net(2) * c2[wo3 + c]) * t + c1[wo3 + c]) * ih;
                    } else {
                      w0 = tw[wo0 + c]; w1 = tw[wo1 + c]; w2 = tw[wo2 + c]; w3 = tw[wo3 + c];
                    }
                    const Net m0 = pm0[c];
                    const Net s0 = f0 * sh0 * m0;
                    const Net g0 = xv * s0;
                    dv[0][cc] += w0 * xv * m0;

                    const Net m1_0 = pm1_0[c], m1_1 = pm1_1[c], m1_2 = pm1_2[c];
                    const Net w1x = w1 * xv;
                    dv[1][cc] += w1x * m1_0; dv[2][cc] += w1x * m1_1; dv[3][cc] += w1x * m1_2;
                    const Net s1 = f1 * (sh1 * m1_0 + sh2 * m1_1 + sh3 * m1_2);
                    const Net g1 = xv * s1;

                    const Net m2_0 = pm2_0[c], m2_1 = pm2_1[c], m2_2 = pm2_2[c], m2_3 = pm2_3[c], m2_4 = pm2_4[c];
                    const Net w2x = w2 * xv;
                    dv[4][cc] += w2x * m2_0; dv[5][cc] += w2x * m2_1; dv[6][cc] += w2x * m2_2; dv[7][cc] += w2x * m2_3; dv[8][cc] += w2x * m2_4;
                    const Net s2 = f2 * (sh4 * m2_0 + sh5 * m2_1 + sh6 * m2_2 + sh7 * m2_3 + sh8 * m2_4);
                    const Net g2 = xv * s2;

                    const Net m3_0 = pm3_0[c], m3_1 = pm3_1[c], m3_2 = pm3_2[c], m3_3 = pm3_3[c],
                              m3_4 = pm3_4[c], m3_5 = pm3_5[c], m3_6 = pm3_6[c];
                    const Net w3x = w3 * xv;
                    dv[9][cc] += w3x * m3_0; dv[10][cc] += w3x * m3_1; dv[11][cc] += w3x * m3_2; dv[12][cc] += w3x * m3_3;
                    dv[13][cc] += w3x * m3_4; dv[14][cc] += w3x * m3_5; dv[15][cc] += w3x * m3_6;
                    const Net s3 = f3 * (sh9 * m3_0 + sh10 * m3_1 + sh11 * m3_2 + sh12 * m3_3 +
                                         sh13 * m3_4 + sh14 * m3_5 + sh15 * m3_6);
                    const Net g3 = xv * s3;

                    if constexpr (kDX) pdx[c] += w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3;
                    if constexpr (UseSpline) drv[cc] += g0 * dw0 + g1 * dw1 + g2 * dw2 + g3 * dw3;
                    else { dtw[wo0 + c] = g0; dtw[wo1 + c] = g1; dtw[wo2 + c] = g2; dtw[wo3 + c] = g3; }
                  }
                }
                Net dsum[16] = {};
                Net dr_sum = Net(0);
                for (int cc = 0; cc < kV; ++cc) {
                  for (int j = 0; j < 16; ++j) dsum[j] += dv[j][cc];
                  dr_sum += drv[cc];
                }
                d_sh(e, 0) += f0 * dsum[0];
                for (int j = 1; j < 4; ++j) d_sh(e, j) += f1 * dsum[j];
                for (int j = 4; j < 9; ++j) d_sh(e, j) += f2 * dsum[j];
                for (int j = 9; j < 16; ++j) d_sh(e, j) += f3 * dsum[j];
                if constexpr (UseSpline) d_edge_dr(e) += static_cast<Real>(dr_sum);
              }
            });
      };
      if (compute_d_node_up) run_l0_bwd_cpu(std::true_type{});
      else                   run_l0_bwd_cpu(std::false_type{});
      return;
    }
    Kokkos::parallel_for(
        "mp::conv_tp_l0_bwd_edge_cpu", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
          Net sh_e[16];
          for (int j = 0; j < 16; ++j) sh_e[j] = sh(e, j);
          SplineIdx k4{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
          Net loc[16] = {};
          Net loc_dr = Net(0);
          for (int c = 0; c < mul; ++c) {
            const Net xv = x0(src, c);
            Net w0, w1, w2, w3, dw0 = Net(0), dw1 = Net(0), dw2 = Net(0), dw3 = Net(0);
            if (UseSpline) {
              spline_eval_vd(sp_coeff, k4, wo0 + c, t_sp, sp_inv_h_n, w0, dw0);
              spline_eval_vd(sp_coeff, k4, wo1 + c, t_sp, sp_inv_h_n, w1, dw1);
              spline_eval_vd(sp_coeff, k4, wo2 + c, t_sp, sp_inv_h_n, w2, dw2);
              spline_eval_vd(sp_coeff, k4, wo3 + c, t_sp, sp_inv_h_n, w3, dw3);
            } else {
              w0 = tp_w(e, wo0 + c); w1 = tp_w(e, wo1 + c); w2 = tp_w(e, wo2 + c); w3 = tp_w(e, wo3 + c);
            }
            const Net m0 = dm0(dst, c);
            const Net g0 = xv * f0 * sh_e[0] * m0;
            loc[0] += w0 * xv * m0;
            Net g1 = Net(0); const Net w1x = w1 * xv;
            for (int m = 0; m < 3; ++m) { const Net v = dm1(dst * 3 + m, c); loc[1 + m] += w1x * v; g1 += sh_e[1 + m] * v; }
            g1 *= xv * f1;
            Net g2 = Net(0); const Net w2x = w2 * xv;
            for (int m = 0; m < 5; ++m) { const Net v = dm2(dst * 5 + m, c); loc[4 + m] += w2x * v; g2 += sh_e[4 + m] * v; }
            g2 *= xv * f2;
            Net g3 = Net(0); const Net w3x = w3 * xv;
            for (int m = 0; m < 7; ++m) { const Net v = dm3(dst * 7 + m, c); loc[9 + m] += w3x * v; g3 += sh_e[9 + m] * v; }
            g3 *= xv * f3;
            if (UseSpline) loc_dr += g0 * dw0 + g1 * dw1 + g2 * dw2 + g3 * dw3;
            else { d_tp_w(e, wo0 + c) = g0; d_tp_w(e, wo1 + c) = g1; d_tp_w(e, wo2 + c) = g2; d_tp_w(e, wo3 + c) = g3; }
          }
          d_sh(e, 0) += f0 * loc[0];
          for (int m = 0; m < 3; ++m) d_sh(e, 1 + m) += f1 * loc[1 + m];
          for (int m = 0; m < 5; ++m) d_sh(e, 4 + m) += f2 * loc[4 + m];
          for (int m = 0; m < 7; ++m) d_sh(e, 9 + m) += f3 * loc[9 + m];
          if (UseSpline) d_edge_dr(e) += static_cast<Real>(loc_dr);
        });
#endif

    if (compute_d_node_up) {
      auto dx0 = d_grp(0);
      Kokkos::parallel_for(
          "mp::conv_tp_l0_bwd_x_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
            const int src = idx / mul, c = idx % mul;
            const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
            const Net f0 = cg_val(cb0), f1 = cg_val(cb1), f2 = cg_val(cb2), f3 = cg_val(cb3);
            Net acc = Net(0);
            for (int e = e0; e < e1; ++e) {
              const int dst = edge_dst(e);
              if (dst >= N_dst) continue;
              Net w0, w1, w2, w3;
              if (UseSpline) {
                SplineIdx k4{}; Net t, inv_h_unused;
                spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t, inv_h_unused);
                w0 = spline_eval(sp_coeff, k4, wo0 + c, t);
                w1 = spline_eval(sp_coeff, k4, wo1 + c, t);
                w2 = spline_eval(sp_coeff, k4, wo2 + c, t);
                w3 = spline_eval(sp_coeff, k4, wo3 + c, t);
              } else {
                w0 = tp_w(e, wo0 + c); w1 = tp_w(e, wo1 + c); w2 = tp_w(e, wo2 + c); w3 = tp_w(e, wo3 + c);
              }
              acc += w0 * f0 * sh(e, 0) * dm0(dst, c);
              Net g1 = Net(0); for (int m = 0; m < 3; ++m) g1 += sh(e, 1 + m) * dm1(dst * 3 + m, c);
              acc += w1 * f1 * g1;
              Net g2 = Net(0); for (int m = 0; m < 5; ++m) g2 += sh(e, 4 + m) * dm2(dst * 5 + m, c);
              acc += w2 * f2 * g2;
              Net g3 = Net(0); for (int m = 0; m < 7; ++m) g3 += sh(e, 9 + m) * dm3(dst * 7 + m, c);
              acc += w3 * f3 * g3;
            }
            dx0(src, c) = acc;
          });
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Fast Path 1: Canonical 10-path L=1 MACE (warp-shuffle multi-warp on GPU!)
  // -------------------------------------------------------------------------
  if (tp.is_canonical_l1) {
    const int mul = tp.common_mul;
    auto x0_v = node_up.groups[0], x1_v = node_up.groups[1];
    auto dm0 = d_msg.groups[0], dm1 = d_msg.groups[1], dm2 = d_msg.groups[2], dm3 = d_msg.groups[3];
    const int wo0 = tp.instrs[0].w_offset, wo1 = tp.instrs[1].w_offset;
    const int wo2 = tp.instrs[2].w_offset, wo3 = tp.instrs[3].w_offset, wo4 = tp.instrs[4].w_offset;
    const int wo5 = tp.instrs[5].w_offset, wo6 = tp.instrs[6].w_offset, wo7 = tp.instrs[7].w_offset;
    const int wo8 = tp.instrs[8].w_offset, wo9 = tp.instrs[9].w_offset;
    const int co0 = tp.instrs[0].out_col_offset, co1 = tp.instrs[1].out_col_offset;
    const int co2 = tp.instrs[2].out_col_offset, co3 = tp.instrs[3].out_col_offset, co4 = tp.instrs[4].out_col_offset;
    const int co5 = tp.instrs[5].out_col_offset, co6 = tp.instrs[6].out_col_offset, co7 = tp.instrs[7].out_col_offset;
    const int co8 = tp.instrs[8].out_col_offset, co9 = tp.instrs[9].out_col_offset;
    const Net pw0 = static_cast<Net>(tp.l1_pw_scale[0]), pw1 = static_cast<Net>(tp.l1_pw_scale[1]);
    const Net pw2 = static_cast<Net>(tp.l1_pw_scale[2]), pw3 = static_cast<Net>(tp.l1_pw_scale[3]), pw4 = static_cast<Net>(tp.l1_pw_scale[4]);
    const Net pw5 = static_cast<Net>(tp.l1_pw_scale[5]), pw6 = static_cast<Net>(tp.l1_pw_scale[6]), pw7 = static_cast<Net>(tp.l1_pw_scale[7]);
    const Net pw8 = static_cast<Net>(tp.l1_pw_scale[8]), pw9 = static_cast<Net>(tp.l1_pw_scale[9]);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    {
      L1Meta M{};
      for (int i = 0; i < 10; ++i) {
        M.wo[i] = tp.instrs[i].w_offset;
        M.co[i] = tp.instrs[i].out_col_offset;
        M.pw[i] = static_cast<Net>(tp.l1_pw_scale[i]);
      }
      auto dx0 = d_grp(0), dx1 = d_grp(1);
      if (mul <= 128 && !sp_sqrt_grid) {
        const int tsz = (mul <= 64) ? 64 : 128;
        auto launch_l1_dst = [&](auto need_dx_tag) {
          constexpr bool kDX = decltype(need_dx_tag)::value;
          ConvL1BwdDst01Functor<UseSpline, kDX, false> f01{
              1, mul, sp_K, sp_W, sp_inv_h, sp_r_max, sp_sqrt_grid, has_pairs, M,
              x0_v, x1_v, dx0, dx1, dm0, dm1, sh, d_sh, tp_w, d_tp_w, sp_coeff,
              edge_dist, d_edge_dr, edge_src, dst_offsets, dst_edges, edge_pair};
          ConvL1BwdDst23Functor<UseSpline, kDX, false> f23{
              1, mul, sp_K, sp_W, sp_inv_h, sp_r_max, sp_sqrt_grid, has_pairs, M,
              x0_v, x1_v, dx0, dx1, dm2, dm3, sh, d_sh, tp_w, d_tp_w, sp_coeff,
              edge_dist, d_edge_dr, edge_src, dst_offsets, dst_edges, edge_pair};
          Kokkos::parallel_for("mp::conv_tp_l1_bwd_dst01", FusedBwdTeam128(N_dst, tsz), f01);
          Kokkos::parallel_for("mp::conv_tp_l1_bwd_dst23", FusedBwdTeam128(N_dst, tsz), f23);
        };
        if (compute_d_node_up) launch_l1_dst(std::true_type{});
        else                   launch_l1_dst(std::false_type{});
        return;
      }
      {
        constexpr int kTC = ConvL1BwdSrcFunctor<UseSpline, false, false>::kTileC;
        const int n_tiles = (mul + kTC - 1) / kTC;
        const int tsz = (n_tiles == 1) ? ((mul <= 64) ? 64 : ((mul <= 128) ? 128 : 256)) : kTC;
        auto launch_l1_src = [&](auto need_dx_tag, auto atomic_tag) {
          constexpr bool kDX = decltype(need_dx_tag)::value;
          constexpr bool kAE = decltype(atomic_tag)::value;
          ConvL1BwdSrcFunctor<UseSpline, kDX, kAE> fn{
              n_tiles, mul, N_dst, sp_K, sp_W, sp_inv_h, sp_r_max, sp_sqrt_grid, has_pairs, M,
              x0_v, x1_v, dx0, dx1, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w, sp_coeff,
              edge_dist, d_edge_dr, edge_dst, src_offsets, edge_pair};
          if (tsz <= 128)
            Kokkos::parallel_for("mp::conv_tp_l1_bwd_src", FusedBwdTeam128(N * n_tiles, tsz), fn);
          else
            Kokkos::parallel_for("mp::conv_tp_l1_bwd_src", FusedBwdTeam256(N * n_tiles, tsz), fn);
        };
        if (compute_d_node_up && n_tiles == 1)       launch_l1_src(std::true_type{}, std::false_type{});
        else if (compute_d_node_up && n_tiles > 1)   launch_l1_src(std::true_type{}, std::true_type{});
        else if (!compute_d_node_up && n_tiles == 1) launch_l1_src(std::false_type{}, std::false_type{});
        else                                         launch_l1_src(std::false_type{}, std::true_type{});
        return;
      }
    }
#else
    if (!UseSpline || use_soa) {
      auto dx0 = d_grp(0), dx1 = d_grp(1);
      auto run_l1_bwd_cpu = [&](auto dx_tag) {
        constexpr bool kDX = decltype(dx_tag)::value;
        Kokkos::parallel_for(
            "mp::conv_tp_l1_bwd_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int src) {
              constexpr int kV = 16;
              const Net* __restrict__ px0 = &x0_v(src, 0);
              const Net* __restrict__ px1_0 = &x1_v(src * 3 + 0, 0);
              const Net* __restrict__ px1_1 = &x1_v(src * 3 + 1, 0);
              const Net* __restrict__ px1_2 = &x1_v(src * 3 + 2, 0);
              Net* __restrict__ pdx0 = kDX ? &dx0(src, 0) : nullptr;
              Net* __restrict__ pdx1_0 = kDX ? &dx1(src * 3 + 0, 0) : nullptr;
              Net* __restrict__ pdx1_1 = kDX ? &dx1(src * 3 + 1, 0) : nullptr;
              Net* __restrict__ pdx1_2 = kDX ? &dx1(src * 3 + 2, 0) : nullptr;
              const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
              for (int e = e0; e < e1; ++e) {
                const int dst = edge_dst(e);
                if (dst >= N_dst) continue;
                const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
                const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
                const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                          sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ sc0 = UseSpline ? &sp_soa(r0 + 0, 0) : nullptr;
                const Net* __restrict__ sc1 = UseSpline ? &sp_soa(r0 + 1, 0) : nullptr;
                const Net* __restrict__ sc2 = UseSpline ? &sp_soa(r0 + 2, 0) : nullptr;
                const Net* __restrict__ sc3 = UseSpline ? &sp_soa(r0 + 3, 0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, 0);
                Net* __restrict__ dtw = UseSpline ? nullptr : &d_tp_w(e, 0);
                const Net* __restrict__ pdm0 = &dm0(dst, 0);
                const Net* __restrict__ pdm1_0 = &dm1(dst * 3 + 0, 0), * __restrict__ pdm1_1 = &dm1(dst * 3 + 1, 0), * __restrict__ pdm1_2 = &dm1(dst * 3 + 2, 0);
                const Net* __restrict__ pdm2_0 = &dm2(dst * 5 + 0, 0), * __restrict__ pdm2_1 = &dm2(dst * 5 + 1, 0), * __restrict__ pdm2_2 = &dm2(dst * 5 + 2, 0),
                                      * __restrict__ pdm2_3 = &dm2(dst * 5 + 3, 0), * __restrict__ pdm2_4 = &dm2(dst * 5 + 4, 0);
                const Net* __restrict__ pdm3_0 = &dm3(dst * 7 + 0, 0), * __restrict__ pdm3_1 = &dm3(dst * 7 + 1, 0), * __restrict__ pdm3_2 = &dm3(dst * 7 + 2, 0),
                                      * __restrict__ pdm3_3 = &dm3(dst * 7 + 3, 0), * __restrict__ pdm3_4 = &dm3(dst * 7 + 4, 0), * __restrict__ pdm3_5 = &dm3(dst * 7 + 5, 0),
                                      * __restrict__ pdm3_6 = &dm3(dst * 7 + 6, 0);
                alignas(64) Net dv[16][kV] = {};
                alignas(64) Net drv[kV] = {};
                auto ev = [&](int wo, int c, Net pw, Net& w, Net& dw) {
                  if constexpr (UseSpline) {
                    const Net a0 = sc0[wo + c], a1 = sc1[wo + c], a2 = sc2[wo + c], a3 = sc3[wo + c];
                    w = (((a3 * t + a2) * t + a1) * t + a0) * pw;
                    dw = (((Net(3) * a3 * t + Net(2) * a2) * t + a1) * ih) * pw;
                  } else {
                    w = tw[wo + c] * pw;
                    dw = Net(0);
                  }
                };
                for (int cb = 0; cb < mul; cb += kV) {
                  const int cn = (cb + kV <= mul) ? kV : (mul - cb);
#if defined(_OPENMP)
#pragma omp simd
#endif
                  for (int cc = 0; cc < cn; ++cc) {
                    const int c = cb + cc;
                    const Net xv0 = px0[c], xv1_0 = px1_0[c], xv1_1 = px1_1[c], xv1_2 = px1_2[c];
                    Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
                    Net w, dw, gw;
                    { const Net m0 = pdm0[co0 + c]; ev(wo0, c, pw0, w, dw); gw = detail::l1_bwd_edge_ins0(xv0, w, m0, sh0, dv[0][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo0 + c] = gw * pw0; if constexpr (kDX) detail::l1_bwd_x_ins0(w, m0, sh0, gx0); }
                    { const Net m0 = pdm0[co1 + c]; ev(wo1, c, pw1, w, dw); gw = detail::l1_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, m0, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo1 + c] = gw * pw1; if constexpr (kDX) detail::l1_bwd_x_ins1(w, m0, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm1_0[co2 + c], m1 = pdm1_1[co2 + c], m2 = pdm1_2[co2 + c]; ev(wo2, c, pw2, w, dw); gw = detail::l1_bwd_edge_ins2(xv0, w, m0, m1, m2, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo2 + c] = gw * pw2; if constexpr (kDX) detail::l1_bwd_x_ins2(w, m0, m1, m2, sh1, sh2, sh3, gx0); }
                    { const Net m0 = pdm1_0[co3 + c], m1 = pdm1_1[co3 + c], m2 = pdm1_2[co3 + c]; ev(wo3, c, pw3, w, dw); gw = detail::l1_bwd_edge_ins3(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh0, dv[0][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo3 + c] = gw * pw3; if constexpr (kDX) detail::l1_bwd_x_ins3(w, m0, m1, m2, sh0, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm1_0[co4 + c], m1 = pdm1_1[co4 + c], m2 = pdm1_2[co4 + c]; ev(wo4, c, pw4, w, dw); gw = detail::l1_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo4 + c] = gw * pw4; if constexpr (kDX) detail::l1_bwd_x_ins4(w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm2_0[co5 + c], m1 = pdm2_1[co5 + c], m2 = pdm2_2[co5 + c], m3 = pdm2_3[co5 + c], m4 = pdm2_4[co5 + c]; ev(wo5, c, pw5, w, dw); gw = detail::l1_bwd_edge_ins5(xv0, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo5 + c] = gw * pw5; if constexpr (kDX) detail::l1_bwd_x_ins5(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx0); }
                    { const Net m0 = pdm2_0[co6 + c], m1 = pdm2_1[co6 + c], m2 = pdm2_2[co6 + c], m3 = pdm2_3[co6 + c], m4 = pdm2_4[co6 + c]; ev(wo6, c, pw6, w, dw); gw = detail::l1_bwd_edge_ins6(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo6 + c] = gw * pw6; if constexpr (kDX) detail::l1_bwd_x_ins6(w, m0, m1, m2, m3, m4, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm2_0[co7 + c], m1 = pdm2_1[co7 + c], m2 = pdm2_2[co7 + c], m3 = pdm2_3[co7 + c], m4 = pdm2_4[co7 + c]; ev(wo7, c, pw7, w, dw); gw = detail::l1_bwd_edge_ins7(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo7 + c] = gw * pw7; if constexpr (kDX) detail::l1_bwd_x_ins7(w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm3_0[co8 + c], m1 = pdm3_1[co8 + c], m2 = pdm3_2[co8 + c], m3 = pdm3_3[co8 + c], m4 = pdm3_4[co8 + c], m5 = pdm3_5[co8 + c], m6 = pdm3_6[co8 + c]; ev(wo8, c, pw8, w, dw); gw = detail::l1_bwd_edge_ins8(xv0, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo8 + c] = gw * pw8; if constexpr (kDX) detail::l1_bwd_x_ins8(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0); }
                    { const Net m0 = pdm3_0[co9 + c], m1 = pdm3_1[co9 + c], m2 = pdm3_2[co9 + c], m3 = pdm3_3[co9 + c], m4 = pdm3_4[co9 + c], m5 = pdm3_5[co9 + c], m6 = pdm3_6[co9 + c]; ev(wo9, c, pw9, w, dw); gw = detail::l1_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[wo9 + c] = gw * pw9; if constexpr (kDX) detail::l1_bwd_x_ins9(w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
                    if constexpr (kDX) {
                      pdx0[c] += gx0;
                      pdx1_0[c] += gx1_0; pdx1_1[c] += gx1_1; pdx1_2[c] += gx1_2;
                    }
                  }
                }
                Net dsum[16] = {};
                Net dr_sum = Net(0);
                for (int cc = 0; cc < kV; ++cc) {
                  for (int j = 0; j < 16; ++j) dsum[j] += dv[j][cc];
                  dr_sum += drv[cc];
                }
                for (int j = 0; j < 16; ++j) d_sh(e, j) += dsum[j];
                if constexpr (UseSpline) d_edge_dr(e) += static_cast<Real>(dr_sum);
              }
            });
      };
      if (compute_d_node_up) run_l1_bwd_cpu(std::true_type{});
      else                   run_l1_bwd_cpu(std::false_type{});
      return;
    }
    Kokkos::parallel_for(
        "mp::conv_tp_l1_bwd_edge_cpu", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
          const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
          const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                    sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
          SplineIdx k4{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
          Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
          Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
          Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
              dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
          Net loc_dr = Net(0);
          auto get_w = [&](int wo, Net pw, Net& w, Net& dw) {
            if (UseSpline) { spline_eval_vd(sp_coeff, k4, wo, t_sp, sp_inv_h_n, w, dw); w *= pw; dw *= pw; }
            else { w = tp_w(e, wo) * pw; dw = Net(0); }
          };
          for (int c = 0; c < mul; ++c) {
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            Net w, dw, gw;
            get_w(wo0 + c, pw0, w, dw); gw = detail::l1_bwd_edge_ins0(xv0, w, dm0(dst, co0 + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo0 + c) = gw * pw0;
            get_w(wo1 + c, pw1, w, dw); gw = detail::l1_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, dm0(dst, co1 + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo1 + c) = gw * pw1;
            get_w(wo2 + c, pw2, w, dw); gw = detail::l1_bwd_edge_ins2(xv0, w, dm1(dst * 3 + 0, co2 + c), dm1(dst * 3 + 1, co2 + c), dm1(dst * 3 + 2, co2 + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo2 + c) = gw * pw2;
            get_w(wo3 + c, pw3, w, dw); gw = detail::l1_bwd_edge_ins3(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, co3 + c), dm1(dst * 3 + 1, co3 + c), dm1(dst * 3 + 2, co3 + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo3 + c) = gw * pw3;
            get_w(wo4 + c, pw4, w, dw); gw = detail::l1_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, co4 + c), dm1(dst * 3 + 1, co4 + c), dm1(dst * 3 + 2, co4 + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo4 + c) = gw * pw4;
            get_w(wo5 + c, pw5, w, dw); gw = detail::l1_bwd_edge_ins5(xv0, w, dm2(dst * 5 + 0, co5 + c), dm2(dst * 5 + 1, co5 + c), dm2(dst * 5 + 2, co5 + c), dm2(dst * 5 + 3, co5 + c), dm2(dst * 5 + 4, co5 + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo5 + c) = gw * pw5;
            get_w(wo6 + c, pw6, w, dw); gw = detail::l1_bwd_edge_ins6(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, co6 + c), dm2(dst * 5 + 1, co6 + c), dm2(dst * 5 + 2, co6 + c), dm2(dst * 5 + 3, co6 + c), dm2(dst * 5 + 4, co6 + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo6 + c) = gw * pw6;
            get_w(wo7 + c, pw7, w, dw); gw = detail::l1_bwd_edge_ins7(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, co7 + c), dm2(dst * 5 + 1, co7 + c), dm2(dst * 5 + 2, co7 + c), dm2(dst * 5 + 3, co7 + c), dm2(dst * 5 + 4, co7 + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo7 + c) = gw * pw7;
            get_w(wo8 + c, pw8, w, dw); gw = detail::l1_bwd_edge_ins8(xv0, w, dm3(dst * 7 + 0, co8 + c), dm3(dst * 7 + 1, co8 + c), dm3(dst * 7 + 2, co8 + c), dm3(dst * 7 + 3, co8 + c), dm3(dst * 7 + 4, co8 + c), dm3(dst * 7 + 5, co8 + c), dm3(dst * 7 + 6, co8 + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo8 + c) = gw * pw8;
            get_w(wo9 + c, pw9, w, dw); gw = detail::l1_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, dm3(dst * 7 + 0, co9 + c), dm3(dst * 7 + 1, co9 + c), dm3(dst * 7 + 2, co9 + c), dm3(dst * 7 + 3, co9 + c), dm3(dst * 7 + 4, co9 + c), dm3(dst * 7 + 5, co9 + c), dm3(dst * 7 + 6, co9 + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, wo9 + c) = gw * pw9;
          }
          d_sh(e, 0) += dsh0; d_sh(e, 1) += dsh1; d_sh(e, 2) += dsh2; d_sh(e, 3) += dsh3;
          d_sh(e, 4) += dsh4; d_sh(e, 5) += dsh5; d_sh(e, 6) += dsh6; d_sh(e, 7) += dsh7; d_sh(e, 8) += dsh8;
          d_sh(e, 9) += dsh9; d_sh(e, 10) += dsh10; d_sh(e, 11) += dsh11; d_sh(e, 12) += dsh12;
          d_sh(e, 13) += dsh13; d_sh(e, 14) += dsh14; d_sh(e, 15) += dsh15;
          if (UseSpline) d_edge_dr(e) += static_cast<Real>(loc_dr);
        });
#endif

    if (compute_d_node_up) {
      auto dx0 = d_grp(0), dx1 = d_grp(1);
      Kokkos::parallel_for(
          "mp::conv_tp_l1_bwd_x", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
            const int src = idx / mul, c = idx % mul;
            const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
            Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
            for (int e = e0; e < e1; ++e) {
              const int dst = edge_dst(e);
              if (dst >= N_dst) continue;
              const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
              const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
              const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                        sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
              SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
              if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
              auto get_w = [&](int wo, Net pw) -> Net {
                return (UseSpline ? spline_eval(sp_coeff, k4, wo, t_sp) : tp_w(e, wo)) * pw;
              };
              detail::l1_bwd_x_ins0(get_w(wo0 + c, pw0), dm0(dst, co0 + c), sh0, gx0);
              detail::l1_bwd_x_ins1(get_w(wo1 + c, pw1), dm0(dst, co1 + c), sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);
              detail::l1_bwd_x_ins2(get_w(wo2 + c, pw2), dm1(dst * 3 + 0, co2 + c), dm1(dst * 3 + 1, co2 + c), dm1(dst * 3 + 2, co2 + c), sh1, sh2, sh3, gx0);
              detail::l1_bwd_x_ins3(get_w(wo3 + c, pw3), dm1(dst * 3 + 0, co3 + c), dm1(dst * 3 + 1, co3 + c), dm1(dst * 3 + 2, co3 + c), sh0, gx1_0, gx1_1, gx1_2);
              detail::l1_bwd_x_ins4(get_w(wo4 + c, pw4), dm1(dst * 3 + 0, co4 + c), dm1(dst * 3 + 1, co4 + c), dm1(dst * 3 + 2, co4 + c), sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);
              detail::l1_bwd_x_ins5(get_w(wo5 + c, pw5), dm2(dst * 5 + 0, co5 + c), dm2(dst * 5 + 1, co5 + c), dm2(dst * 5 + 2, co5 + c), dm2(dst * 5 + 3, co5 + c), dm2(dst * 5 + 4, co5 + c), sh4, sh5, sh6, sh7, sh8, gx0);
              detail::l1_bwd_x_ins6(get_w(wo6 + c, pw6), dm2(dst * 5 + 0, co6 + c), dm2(dst * 5 + 1, co6 + c), dm2(dst * 5 + 2, co6 + c), dm2(dst * 5 + 3, co6 + c), dm2(dst * 5 + 4, co6 + c), sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);
              detail::l1_bwd_x_ins7(get_w(wo7 + c, pw7), dm2(dst * 5 + 0, co7 + c), dm2(dst * 5 + 1, co7 + c), dm2(dst * 5 + 2, co7 + c), dm2(dst * 5 + 3, co7 + c), dm2(dst * 5 + 4, co7 + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2);
              detail::l1_bwd_x_ins8(get_w(wo8 + c, pw8), dm3(dst * 7 + 0, co8 + c), dm3(dst * 7 + 1, co8 + c), dm3(dst * 7 + 2, co8 + c), dm3(dst * 7 + 3, co8 + c), dm3(dst * 7 + 4, co8 + c), dm3(dst * 7 + 5, co8 + c), dm3(dst * 7 + 6, co8 + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0);
              detail::l1_bwd_x_ins9(get_w(wo9 + c, pw9), dm3(dst * 7 + 0, co9 + c), dm3(dst * 7 + 1, co9 + c), dm3(dst * 7 + 2, co9 + c), dm3(dst * 7 + 3, co9 + c), dm3(dst * 7 + 4, co9 + c), dm3(dst * 7 + 5, co9 + c), dm3(dst * 7 + 6, co9 + c), sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);
            }
            dx0(src, c) = gx0;
            dx1(src * 3 + 0, c) = gx1_0; dx1(src * 3 + 1, c) = gx1_1; dx1(src * 3 + 2, c) = gx1_2;
          });
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Fast Path 2: Canonical 17-path L=2 MACE (OFF23-large, Polar-1-L, ...)
  // -------------------------------------------------------------------------
  if (tp.is_canonical_l2) {
    const int mul = tp.common_mul;
    auto x0_v = node_up.groups[0], x1_v = node_up.groups[1], x2_v = node_up.groups[2];
    auto dm0 = d_msg.groups[0], dm1 = d_msg.groups[1], dm2 = d_msg.groups[2], dm3 = d_msg.groups[3];
    L2Meta M{};
    for (int i = 0; i < 17; ++i) {
      M.wo[i] = tp.instrs[i].w_offset;
      M.co[i] = tp.instrs[i].out_col_offset;
      M.pw[i] = static_cast<Net>(tp.l2_pw_scale[i]);
    }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (mul <= 256) {
      const int tsz = (mul <= 64) ? 64 : ((mul <= 128) ? 128 : 256);
      auto dx0 = d_grp(0), dx1 = d_grp(1), dx2 = d_grp(2);
      auto launch_l2 = [&](auto need_dx_tag) {
        constexpr bool kDX = decltype(need_dx_tag)::value;
        ConvL2BwdSrcFunctor<UseSpline, kDX, false> fn{
            1, mul, N_dst, sp_K, sp_W, sp_inv_h, sp_r_max, sp_sqrt_grid, has_pairs, M,
            x0_v, x1_v, x2_v, dx0, dx1, dx2, dm0, dm1, dm2, dm3, sh, d_sh, tp_w, d_tp_w, sp_coeff,
            edge_dist, d_edge_dr, edge_dst, src_offsets, edge_pair};
        if (tsz <= 128)
          Kokkos::parallel_for("mp::conv_tp_l2_bwd_src", FusedBwdTeam128(N, tsz), fn);
        else
          Kokkos::parallel_for("mp::conv_tp_l2_bwd_src", FusedBwdTeam256(N, tsz), fn);
      };
      if (compute_d_node_up) launch_l2(std::true_type{});
      else                   launch_l2(std::false_type{});
      return;
    }
    Kokkos::parallel_for(
        "mp::conv_tp_l2_bwd_edge_ws", EdgeWarpPolicy(0, E * kWarpSize),
        KOKKOS_LAMBDA(const int gtid) {
          const int e = gtid / kWarpSize;
          const int lane = gtid % kWarpSize;
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
          const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
          const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                    sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
          SplineIdx k4{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
          Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
          Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
          Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
              dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
          Net loc_dr = Net(0);
          for (int c = lane; c < mul; c += kWarpSize) {
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            const Net xv2_0 = x2_v(src * 5 + 0, c), xv2_1 = x2_v(src * 5 + 1, c), xv2_2 = x2_v(src * 5 + 2, c),
                      xv2_3 = x2_v(src * 5 + 3, c), xv2_4 = x2_v(src * 5 + 4, c);
            Net w, dw, gw;
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 0, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins0(xv0, w, dm0(dst, M.co[0] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[0] + c) = gw * M.pw[0];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 1, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, dm0(dst, M.co[1] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[1] + c) = gw * M.pw[1];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 2, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm0(dst, M.co[2] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[2] + c) = gw * M.pw[2];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 3, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins3(xv0, w, dm1(dst * 3 + 0, M.co[3] + c), dm1(dst * 3 + 1, M.co[3] + c), dm1(dst * 3 + 2, M.co[3] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[3] + c) = gw * M.pw[3];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 4, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, M.co[4] + c), dm1(dst * 3 + 1, M.co[4] + c), dm1(dst * 3 + 2, M.co[4] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[4] + c) = gw * M.pw[4];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 5, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins5(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, M.co[5] + c), dm1(dst * 3 + 1, M.co[5] + c), dm1(dst * 3 + 2, M.co[5] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[5] + c) = gw * M.pw[5];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 6, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm1(dst * 3 + 0, M.co[6] + c), dm1(dst * 3 + 1, M.co[6] + c), dm1(dst * 3 + 2, M.co[6] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[6] + c) = gw * M.pw[6];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 7, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm1(dst * 3 + 0, M.co[7] + c), dm1(dst * 3 + 1, M.co[7] + c), dm1(dst * 3 + 2, M.co[7] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[7] + c) = gw * M.pw[7];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 8, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins8(xv0, w, dm2(dst * 5 + 0, M.co[8] + c), dm2(dst * 5 + 1, M.co[8] + c), dm2(dst * 5 + 2, M.co[8] + c), dm2(dst * 5 + 3, M.co[8] + c), dm2(dst * 5 + 4, M.co[8] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[8] + c) = gw * M.pw[8];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 9, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, M.co[9] + c), dm2(dst * 5 + 1, M.co[9] + c), dm2(dst * 5 + 2, M.co[9] + c), dm2(dst * 5 + 3, M.co[9] + c), dm2(dst * 5 + 4, M.co[9] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[9] + c) = gw * M.pw[9];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 10, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins10(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, M.co[10] + c), dm2(dst * 5 + 1, M.co[10] + c), dm2(dst * 5 + 2, M.co[10] + c), dm2(dst * 5 + 3, M.co[10] + c), dm2(dst * 5 + 4, M.co[10] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[10] + c) = gw * M.pw[10];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 11, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm2(dst * 5 + 0, M.co[11] + c), dm2(dst * 5 + 1, M.co[11] + c), dm2(dst * 5 + 2, M.co[11] + c), dm2(dst * 5 + 3, M.co[11] + c), dm2(dst * 5 + 4, M.co[11] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[11] + c) = gw * M.pw[11];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 12, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm2(dst * 5 + 0, M.co[12] + c), dm2(dst * 5 + 1, M.co[12] + c), dm2(dst * 5 + 2, M.co[12] + c), dm2(dst * 5 + 3, M.co[12] + c), dm2(dst * 5 + 4, M.co[12] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[12] + c) = gw * M.pw[12];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 13, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins13(xv0, w, dm3(dst * 7 + 0, M.co[13] + c), dm3(dst * 7 + 1, M.co[13] + c), dm3(dst * 7 + 2, M.co[13] + c), dm3(dst * 7 + 3, M.co[13] + c), dm3(dst * 7 + 4, M.co[13] + c), dm3(dst * 7 + 5, M.co[13] + c), dm3(dst * 7 + 6, M.co[13] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[13] + c) = gw * M.pw[13];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 14, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins14(xv1_0, xv1_1, xv1_2, w, dm3(dst * 7 + 0, M.co[14] + c), dm3(dst * 7 + 1, M.co[14] + c), dm3(dst * 7 + 2, M.co[14] + c), dm3(dst * 7 + 3, M.co[14] + c), dm3(dst * 7 + 4, M.co[14] + c), dm3(dst * 7 + 5, M.co[14] + c), dm3(dst * 7 + 6, M.co[14] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[14] + c) = gw * M.pw[14];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 15, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm3(dst * 7 + 0, M.co[15] + c), dm3(dst * 7 + 1, M.co[15] + c), dm3(dst * 7 + 2, M.co[15] + c), dm3(dst * 7 + 3, M.co[15] + c), dm3(dst * 7 + 4, M.co[15] + c), dm3(dst * 7 + 5, M.co[15] + c), dm3(dst * 7 + 6, M.co[15] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[15] + c) = gw * M.pw[15];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 16, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm3(dst * 7 + 0, M.co[16] + c), dm3(dst * 7 + 1, M.co[16] + c), dm3(dst * 7 + 2, M.co[16] + c), dm3(dst * 7 + 3, M.co[16] + c), dm3(dst * 7 + 4, M.co[16] + c), dm3(dst * 7 + 5, M.co[16] + c), dm3(dst * 7 + 6, M.co[16] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[16] + c) = gw * M.pw[16];
          }
          dsh0 = warp_reduce_sum(dsh0); dsh1 = warp_reduce_sum(dsh1); dsh2 = warp_reduce_sum(dsh2); dsh3 = warp_reduce_sum(dsh3);
          dsh4 = warp_reduce_sum(dsh4); dsh5 = warp_reduce_sum(dsh5); dsh6 = warp_reduce_sum(dsh6); dsh7 = warp_reduce_sum(dsh7); dsh8 = warp_reduce_sum(dsh8);
          dsh9 = warp_reduce_sum(dsh9); dsh10 = warp_reduce_sum(dsh10); dsh11 = warp_reduce_sum(dsh11); dsh12 = warp_reduce_sum(dsh12);
          dsh13 = warp_reduce_sum(dsh13); dsh14 = warp_reduce_sum(dsh14); dsh15 = warp_reduce_sum(dsh15);
          if (UseSpline) loc_dr = warp_reduce_sum(loc_dr);
          if (lane == 0) {
            d_sh(e, 0) += dsh0; d_sh(e, 1) += dsh1; d_sh(e, 2) += dsh2; d_sh(e, 3) += dsh3;
            d_sh(e, 4) += dsh4; d_sh(e, 5) += dsh5; d_sh(e, 6) += dsh6; d_sh(e, 7) += dsh7; d_sh(e, 8) += dsh8;
            d_sh(e, 9) += dsh9; d_sh(e, 10) += dsh10; d_sh(e, 11) += dsh11; d_sh(e, 12) += dsh12;
            d_sh(e, 13) += dsh13; d_sh(e, 14) += dsh14; d_sh(e, 15) += dsh15;
            if (UseSpline) d_edge_dr(e) += static_cast<Real>(loc_dr);
          }
        });
#else
    if (!UseSpline || use_soa) {
      auto dx0 = d_grp(0), dx1 = d_grp(1), dx2 = d_grp(2);
      auto run_l2_bwd_cpu = [&](auto dx_tag) {
        constexpr bool kDX = decltype(dx_tag)::value;
        Kokkos::parallel_for(
            "mp::conv_tp_l2_bwd_cpu_simd", RangePolicy(0, N), KOKKOS_LAMBDA(const int src) {
              constexpr int kV = 16;
              const Net* __restrict__ px0 = &x0_v(src, 0);
              const Net* __restrict__ px1_0 = &x1_v(src * 3 + 0, 0), * __restrict__ px1_1 = &x1_v(src * 3 + 1, 0), * __restrict__ px1_2 = &x1_v(src * 3 + 2, 0);
              const Net* __restrict__ px2_0 = &x2_v(src * 5 + 0, 0), * __restrict__ px2_1 = &x2_v(src * 5 + 1, 0), * __restrict__ px2_2 = &x2_v(src * 5 + 2, 0),
                                    * __restrict__ px2_3 = &x2_v(src * 5 + 3, 0), * __restrict__ px2_4 = &x2_v(src * 5 + 4, 0);
              Net* __restrict__ pdx0 = kDX ? &dx0(src, 0) : nullptr;
              Net* __restrict__ pdx1_0 = kDX ? &dx1(src * 3 + 0, 0) : nullptr, * __restrict__ pdx1_1 = kDX ? &dx1(src * 3 + 1, 0) : nullptr, * __restrict__ pdx1_2 = kDX ? &dx1(src * 3 + 2, 0) : nullptr;
              Net* __restrict__ pdx2_0 = kDX ? &dx2(src * 5 + 0, 0) : nullptr, * __restrict__ pdx2_1 = kDX ? &dx2(src * 5 + 1, 0) : nullptr, * __restrict__ pdx2_2 = kDX ? &dx2(src * 5 + 2, 0) : nullptr,
                                * __restrict__ pdx2_3 = kDX ? &dx2(src * 5 + 3, 0) : nullptr, * __restrict__ pdx2_4 = kDX ? &dx2(src * 5 + 4, 0) : nullptr;
              const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
              for (int e = e0; e < e1; ++e) {
                const int dst = edge_dst(e);
                if (dst >= N_dst) continue;
                const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
                const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
                const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                          sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
                int r0 = 0; Net t = Net(0), ih = Net(0);
                if constexpr (UseSpline) cpu_spline_locate(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, has_pairs ? edge_pair(e) : 0, r0, t, ih);
                const Net* __restrict__ sc0 = UseSpline ? &sp_soa(r0 + 0, 0) : nullptr;
                const Net* __restrict__ sc1 = UseSpline ? &sp_soa(r0 + 1, 0) : nullptr;
                const Net* __restrict__ sc2 = UseSpline ? &sp_soa(r0 + 2, 0) : nullptr;
                const Net* __restrict__ sc3 = UseSpline ? &sp_soa(r0 + 3, 0) : nullptr;
                const Net* __restrict__ tw = UseSpline ? nullptr : &tp_w(e, 0);
                Net* __restrict__ dtw = UseSpline ? nullptr : &d_tp_w(e, 0);
                const Net* __restrict__ pdm0 = &dm0(dst, 0);
                const Net* __restrict__ pdm1_0 = &dm1(dst * 3 + 0, 0), * __restrict__ pdm1_1 = &dm1(dst * 3 + 1, 0), * __restrict__ pdm1_2 = &dm1(dst * 3 + 2, 0);
                const Net* __restrict__ pdm2_0 = &dm2(dst * 5 + 0, 0), * __restrict__ pdm2_1 = &dm2(dst * 5 + 1, 0), * __restrict__ pdm2_2 = &dm2(dst * 5 + 2, 0),
                                      * __restrict__ pdm2_3 = &dm2(dst * 5 + 3, 0), * __restrict__ pdm2_4 = &dm2(dst * 5 + 4, 0);
                const Net* __restrict__ pdm3_0 = &dm3(dst * 7 + 0, 0), * __restrict__ pdm3_1 = &dm3(dst * 7 + 1, 0), * __restrict__ pdm3_2 = &dm3(dst * 7 + 2, 0),
                                      * __restrict__ pdm3_3 = &dm3(dst * 7 + 3, 0), * __restrict__ pdm3_4 = &dm3(dst * 7 + 4, 0), * __restrict__ pdm3_5 = &dm3(dst * 7 + 5, 0),
                                      * __restrict__ pdm3_6 = &dm3(dst * 7 + 6, 0);
                alignas(64) Net dv[16][kV] = {};
                alignas(64) Net drv[kV] = {};
                auto ev = [&](int i, int c, Net& w, Net& dw) {
                  const int wo = M.wo[i];
                  const Net pw = M.pw[i];
                  if constexpr (UseSpline) {
                    const Net a0 = sc0[wo + c], a1 = sc1[wo + c], a2 = sc2[wo + c], a3 = sc3[wo + c];
                    w = (((a3 * t + a2) * t + a1) * t + a0) * pw;
                    dw = (((Net(3) * a3 * t + Net(2) * a2) * t + a1) * ih) * pw;
                  } else {
                    w = tw[wo + c] * pw;
                    dw = Net(0);
                  }
                };
                for (int cb = 0; cb < mul; cb += kV) {
                  const int cn = (cb + kV <= mul) ? kV : (mul - cb);
#if defined(_OPENMP)
#pragma omp simd
#endif
                  for (int cc = 0; cc < cn; ++cc) {
                    const int c = cb + cc;
                    const Net xv0 = px0[c], xv1_0 = px1_0[c], xv1_1 = px1_1[c], xv1_2 = px1_2[c];
                    const Net xv2_0 = px2_0[c], xv2_1 = px2_1[c], xv2_2 = px2_2[c], xv2_3 = px2_3[c], xv2_4 = px2_4[c];
                    Net gx0 = Net(0), gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
                    Net gx2_0 = Net(0), gx2_1 = Net(0), gx2_2 = Net(0), gx2_3 = Net(0), gx2_4 = Net(0);
                    Net w, dw, gw;
                    { const Net m = pdm0[M.co[0] + c]; ev(0, c, w, dw); gw = detail::l2_bwd_edge_ins0(xv0, w, m, sh0, dv[0][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[0] + c] = gw * M.pw[0]; if constexpr (kDX) detail::l2_bwd_x_ins0(w, m, sh0, gx0); }
                    { const Net m = pdm0[M.co[1] + c]; ev(1, c, w, dw); gw = detail::l2_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, m, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[1] + c] = gw * M.pw[1]; if constexpr (kDX) detail::l2_bwd_x_ins1(w, m, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
                    { const Net m = pdm0[M.co[2] + c]; ev(2, c, w, dw); gw = detail::l2_bwd_edge_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[2] + c] = gw * M.pw[2]; if constexpr (kDX) detail::l2_bwd_x_ins2(w, m, sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm1_0[M.co[3] + c], m1 = pdm1_1[M.co[3] + c], m2 = pdm1_2[M.co[3] + c]; ev(3, c, w, dw); gw = detail::l2_bwd_edge_ins3(xv0, w, m0, m1, m2, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[3] + c] = gw * M.pw[3]; if constexpr (kDX) detail::l2_bwd_x_ins3(w, m0, m1, m2, sh1, sh2, sh3, gx0); }
                    { const Net m0 = pdm1_0[M.co[4] + c], m1 = pdm1_1[M.co[4] + c], m2 = pdm1_2[M.co[4] + c]; ev(4, c, w, dw); gw = detail::l2_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh0, dv[0][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[4] + c] = gw * M.pw[4]; if constexpr (kDX) detail::l2_bwd_x_ins4(w, m0, m1, m2, sh0, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm1_0[M.co[5] + c], m1 = pdm1_1[M.co[5] + c], m2 = pdm1_2[M.co[5] + c]; ev(5, c, w, dw); gw = detail::l2_bwd_edge_ins5(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[5] + c] = gw * M.pw[5]; if constexpr (kDX) detail::l2_bwd_x_ins5(w, m0, m1, m2, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm1_0[M.co[6] + c], m1 = pdm1_1[M.co[6] + c], m2 = pdm1_2[M.co[6] + c]; ev(6, c, w, dw); gw = detail::l2_bwd_edge_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[6] + c] = gw * M.pw[6]; if constexpr (kDX) detail::l2_bwd_x_ins6(w, m0, m1, m2, sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm1_0[M.co[7] + c], m1 = pdm1_1[M.co[7] + c], m2 = pdm1_2[M.co[7] + c]; ev(7, c, w, dw); gw = detail::l2_bwd_edge_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[7] + c] = gw * M.pw[7]; if constexpr (kDX) detail::l2_bwd_x_ins7(w, m0, m1, m2, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm2_0[M.co[8] + c], m1 = pdm2_1[M.co[8] + c], m2 = pdm2_2[M.co[8] + c], m3 = pdm2_3[M.co[8] + c], m4 = pdm2_4[M.co[8] + c]; ev(8, c, w, dw); gw = detail::l2_bwd_edge_ins8(xv0, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[8] + c] = gw * M.pw[8]; if constexpr (kDX) detail::l2_bwd_x_ins8(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx0); }
                    { const Net m0 = pdm2_0[M.co[9] + c], m1 = pdm2_1[M.co[9] + c], m2 = pdm2_2[M.co[9] + c], m3 = pdm2_3[M.co[9] + c], m4 = pdm2_4[M.co[9] + c]; ev(9, c, w, dw); gw = detail::l2_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[9] + c] = gw * M.pw[9]; if constexpr (kDX) detail::l2_bwd_x_ins9(w, m0, m1, m2, m3, m4, sh1, sh2, sh3, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm2_0[M.co[10] + c], m1 = pdm2_1[M.co[10] + c], m2 = pdm2_2[M.co[10] + c], m3 = pdm2_3[M.co[10] + c], m4 = pdm2_4[M.co[10] + c]; ev(10, c, w, dw); gw = detail::l2_bwd_edge_ins10(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[10] + c] = gw * M.pw[10]; if constexpr (kDX) detail::l2_bwd_x_ins10(w, m0, m1, m2, m3, m4, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm2_0[M.co[11] + c], m1 = pdm2_1[M.co[11] + c], m2 = pdm2_2[M.co[11] + c], m3 = pdm2_3[M.co[11] + c], m4 = pdm2_4[M.co[11] + c]; ev(11, c, w, dw); gw = detail::l2_bwd_edge_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, sh0, dv[0][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[11] + c] = gw * M.pw[11]; if constexpr (kDX) detail::l2_bwd_x_ins11(w, m0, m1, m2, m3, m4, sh0, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm2_0[M.co[12] + c], m1 = pdm2_1[M.co[12] + c], m2 = pdm2_2[M.co[12] + c], m3 = pdm2_3[M.co[12] + c], m4 = pdm2_4[M.co[12] + c]; ev(12, c, w, dw); gw = detail::l2_bwd_edge_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[12] + c] = gw * M.pw[12]; if constexpr (kDX) detail::l2_bwd_x_ins12(w, m0, m1, m2, m3, m4, sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm3_0[M.co[13] + c], m1 = pdm3_1[M.co[13] + c], m2 = pdm3_2[M.co[13] + c], m3 = pdm3_3[M.co[13] + c], m4 = pdm3_4[M.co[13] + c], m5 = pdm3_5[M.co[13] + c], m6 = pdm3_6[M.co[13] + c]; ev(13, c, w, dw); gw = detail::l2_bwd_edge_ins13(xv0, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[13] + c] = gw * M.pw[13]; if constexpr (kDX) detail::l2_bwd_x_ins13(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0); }
                    { const Net m0 = pdm3_0[M.co[14] + c], m1 = pdm3_1[M.co[14] + c], m2 = pdm3_2[M.co[14] + c], m3 = pdm3_3[M.co[14] + c], m4 = pdm3_4[M.co[14] + c], m5 = pdm3_5[M.co[14] + c], m6 = pdm3_6[M.co[14] + c]; ev(14, c, w, dw); gw = detail::l2_bwd_edge_ins14(xv1_0, xv1_1, xv1_2, w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, dv[4][cc], dv[5][cc], dv[6][cc], dv[7][cc], dv[8][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[14] + c] = gw * M.pw[14]; if constexpr (kDX) detail::l2_bwd_x_ins14(w, m0, m1, m2, m3, m4, m5, m6, sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2); }
                    { const Net m0 = pdm3_0[M.co[15] + c], m1 = pdm3_1[M.co[15] + c], m2 = pdm3_2[M.co[15] + c], m3 = pdm3_3[M.co[15] + c], m4 = pdm3_4[M.co[15] + c], m5 = pdm3_5[M.co[15] + c], m6 = pdm3_6[M.co[15] + c]; ev(15, c, w, dw); gw = detail::l2_bwd_edge_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, m5, m6, sh1, sh2, sh3, dv[1][cc], dv[2][cc], dv[3][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[15] + c] = gw * M.pw[15]; if constexpr (kDX) detail::l2_bwd_x_ins15(w, m0, m1, m2, m3, m4, m5, m6, sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    { const Net m0 = pdm3_0[M.co[16] + c], m1 = pdm3_1[M.co[16] + c], m2 = pdm3_2[M.co[16] + c], m3 = pdm3_3[M.co[16] + c], m4 = pdm3_4[M.co[16] + c], m5 = pdm3_5[M.co[16] + c], m6 = pdm3_6[M.co[16] + c]; ev(16, c, w, dw); gw = detail::l2_bwd_edge_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, dv[9][cc], dv[10][cc], dv[11][cc], dv[12][cc], dv[13][cc], dv[14][cc], dv[15][cc]); if constexpr (UseSpline) drv[cc] += gw * dw; else dtw[M.wo[16] + c] = gw * M.pw[16]; if constexpr (kDX) detail::l2_bwd_x_ins16(w, m0, m1, m2, m3, m4, m5, m6, sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4); }
                    if constexpr (kDX) {
                      pdx0[c] += gx0;
                      pdx1_0[c] += gx1_0; pdx1_1[c] += gx1_1; pdx1_2[c] += gx1_2;
                      pdx2_0[c] += gx2_0; pdx2_1[c] += gx2_1; pdx2_2[c] += gx2_2; pdx2_3[c] += gx2_3; pdx2_4[c] += gx2_4;
                    }
                  }
                }
                Net dsum[16] = {};
                Net dr_sum = Net(0);
                for (int cc = 0; cc < kV; ++cc) {
                  for (int j = 0; j < 16; ++j) dsum[j] += dv[j][cc];
                  dr_sum += drv[cc];
                }
                for (int j = 0; j < 16; ++j) d_sh(e, j) += dsum[j];
                if constexpr (UseSpline) d_edge_dr(e) += static_cast<Real>(dr_sum);
              }
            });
      };
      if (compute_d_node_up) run_l2_bwd_cpu(std::true_type{});
      else                   run_l2_bwd_cpu(std::false_type{});
      return;
    }
    Kokkos::parallel_for(
        "mp::conv_tp_l2_bwd_edge_cpu", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
          const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
          const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                    sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
          SplineIdx k4{}; Net t_sp = Net(0), sp_inv_h_n = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
          Net dsh0 = Net(0), dsh1 = Net(0), dsh2 = Net(0), dsh3 = Net(0);
          Net dsh4 = Net(0), dsh5 = Net(0), dsh6 = Net(0), dsh7 = Net(0), dsh8 = Net(0);
          Net dsh9 = Net(0), dsh10 = Net(0), dsh11 = Net(0), dsh12 = Net(0),
              dsh13 = Net(0), dsh14 = Net(0), dsh15 = Net(0);
          Net loc_dr = Net(0);
          for (int c = 0; c < mul; ++c) {
            const Net xv0 = x0_v(src, c);
            const Net xv1_0 = x1_v(src * 3 + 0, c), xv1_1 = x1_v(src * 3 + 1, c), xv1_2 = x1_v(src * 3 + 2, c);
            const Net xv2_0 = x2_v(src * 5 + 0, c), xv2_1 = x2_v(src * 5 + 1, c), xv2_2 = x2_v(src * 5 + 2, c),
                      xv2_3 = x2_v(src * 5 + 3, c), xv2_4 = x2_v(src * 5 + 4, c);
            Net w, dw, gw;
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 0, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins0(xv0, w, dm0(dst, M.co[0] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[0] + c) = gw * M.pw[0];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 1, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins1(xv1_0, xv1_1, xv1_2, w, dm0(dst, M.co[1] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[1] + c) = gw * M.pw[1];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 2, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins2(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm0(dst, M.co[2] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[2] + c) = gw * M.pw[2];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 3, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins3(xv0, w, dm1(dst * 3 + 0, M.co[3] + c), dm1(dst * 3 + 1, M.co[3] + c), dm1(dst * 3 + 2, M.co[3] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[3] + c) = gw * M.pw[3];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 4, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins4(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, M.co[4] + c), dm1(dst * 3 + 1, M.co[4] + c), dm1(dst * 3 + 2, M.co[4] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[4] + c) = gw * M.pw[4];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 5, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins5(xv1_0, xv1_1, xv1_2, w, dm1(dst * 3 + 0, M.co[5] + c), dm1(dst * 3 + 1, M.co[5] + c), dm1(dst * 3 + 2, M.co[5] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[5] + c) = gw * M.pw[5];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 6, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins6(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm1(dst * 3 + 0, M.co[6] + c), dm1(dst * 3 + 1, M.co[6] + c), dm1(dst * 3 + 2, M.co[6] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[6] + c) = gw * M.pw[6];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 7, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins7(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm1(dst * 3 + 0, M.co[7] + c), dm1(dst * 3 + 1, M.co[7] + c), dm1(dst * 3 + 2, M.co[7] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[7] + c) = gw * M.pw[7];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 8, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins8(xv0, w, dm2(dst * 5 + 0, M.co[8] + c), dm2(dst * 5 + 1, M.co[8] + c), dm2(dst * 5 + 2, M.co[8] + c), dm2(dst * 5 + 3, M.co[8] + c), dm2(dst * 5 + 4, M.co[8] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[8] + c) = gw * M.pw[8];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 9, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins9(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, M.co[9] + c), dm2(dst * 5 + 1, M.co[9] + c), dm2(dst * 5 + 2, M.co[9] + c), dm2(dst * 5 + 3, M.co[9] + c), dm2(dst * 5 + 4, M.co[9] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[9] + c) = gw * M.pw[9];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 10, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins10(xv1_0, xv1_1, xv1_2, w, dm2(dst * 5 + 0, M.co[10] + c), dm2(dst * 5 + 1, M.co[10] + c), dm2(dst * 5 + 2, M.co[10] + c), dm2(dst * 5 + 3, M.co[10] + c), dm2(dst * 5 + 4, M.co[10] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[10] + c) = gw * M.pw[10];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 11, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins11(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm2(dst * 5 + 0, M.co[11] + c), dm2(dst * 5 + 1, M.co[11] + c), dm2(dst * 5 + 2, M.co[11] + c), dm2(dst * 5 + 3, M.co[11] + c), dm2(dst * 5 + 4, M.co[11] + c), sh0, dsh0); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[11] + c) = gw * M.pw[11];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 12, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins12(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm2(dst * 5 + 0, M.co[12] + c), dm2(dst * 5 + 1, M.co[12] + c), dm2(dst * 5 + 2, M.co[12] + c), dm2(dst * 5 + 3, M.co[12] + c), dm2(dst * 5 + 4, M.co[12] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[12] + c) = gw * M.pw[12];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 13, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins13(xv0, w, dm3(dst * 7 + 0, M.co[13] + c), dm3(dst * 7 + 1, M.co[13] + c), dm3(dst * 7 + 2, M.co[13] + c), dm3(dst * 7 + 3, M.co[13] + c), dm3(dst * 7 + 4, M.co[13] + c), dm3(dst * 7 + 5, M.co[13] + c), dm3(dst * 7 + 6, M.co[13] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[13] + c) = gw * M.pw[13];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 14, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins14(xv1_0, xv1_1, xv1_2, w, dm3(dst * 7 + 0, M.co[14] + c), dm3(dst * 7 + 1, M.co[14] + c), dm3(dst * 7 + 2, M.co[14] + c), dm3(dst * 7 + 3, M.co[14] + c), dm3(dst * 7 + 4, M.co[14] + c), dm3(dst * 7 + 5, M.co[14] + c), dm3(dst * 7 + 6, M.co[14] + c), sh4, sh5, sh6, sh7, sh8, dsh4, dsh5, dsh6, dsh7, dsh8); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[14] + c) = gw * M.pw[14];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 15, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins15(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm3(dst * 7 + 0, M.co[15] + c), dm3(dst * 7 + 1, M.co[15] + c), dm3(dst * 7 + 2, M.co[15] + c), dm3(dst * 7 + 3, M.co[15] + c), dm3(dst * 7 + 4, M.co[15] + c), dm3(dst * 7 + 5, M.co[15] + c), dm3(dst * 7 + 6, M.co[15] + c), sh1, sh2, sh3, dsh1, dsh2, dsh3); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[15] + c) = gw * M.pw[15];
            l2_eval_w_vd<UseSpline>(sp_coeff, tp_w, M, 16, e, c, k4, t_sp, sp_inv_h_n, w, dw); gw = detail::l2_bwd_edge_ins16(xv2_0, xv2_1, xv2_2, xv2_3, xv2_4, w, dm3(dst * 7 + 0, M.co[16] + c), dm3(dst * 7 + 1, M.co[16] + c), dm3(dst * 7 + 2, M.co[16] + c), dm3(dst * 7 + 3, M.co[16] + c), dm3(dst * 7 + 4, M.co[16] + c), dm3(dst * 7 + 5, M.co[16] + c), dm3(dst * 7 + 6, M.co[16] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, dsh9, dsh10, dsh11, dsh12, dsh13, dsh14, dsh15); if (UseSpline) loc_dr += gw * dw; else d_tp_w(e, M.wo[16] + c) = gw * M.pw[16];
          }
          d_sh(e, 0) += dsh0; d_sh(e, 1) += dsh1; d_sh(e, 2) += dsh2; d_sh(e, 3) += dsh3;
          d_sh(e, 4) += dsh4; d_sh(e, 5) += dsh5; d_sh(e, 6) += dsh6; d_sh(e, 7) += dsh7; d_sh(e, 8) += dsh8;
          d_sh(e, 9) += dsh9; d_sh(e, 10) += dsh10; d_sh(e, 11) += dsh11; d_sh(e, 12) += dsh12;
          d_sh(e, 13) += dsh13; d_sh(e, 14) += dsh14; d_sh(e, 15) += dsh15;
          if (UseSpline) d_edge_dr(e) += static_cast<Real>(loc_dr);
        });
#endif

    if (compute_d_node_up) {
      auto dx0 = d_grp(0), dx1 = d_grp(1), dx2 = d_grp(2);
      Kokkos::parallel_for(
          "mp::conv_tp_l2_bwd_x", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
            const int src = idx / mul, c = idx % mul;
            const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
            Net gx0 = Net(0);
            Net gx1_0 = Net(0), gx1_1 = Net(0), gx1_2 = Net(0);
            Net gx2_0 = Net(0), gx2_1 = Net(0), gx2_2 = Net(0), gx2_3 = Net(0), gx2_4 = Net(0);
            for (int e = e0; e < e1; ++e) {
              const int dst = edge_dst(e);
              if (dst >= N_dst) continue;
              const Net sh0 = sh(e, 0), sh1 = sh(e, 1), sh2 = sh(e, 2), sh3 = sh(e, 3);
              const Net sh4 = sh(e, 4), sh5 = sh(e, 5), sh6 = sh(e, 6), sh7 = sh(e, 7), sh8 = sh(e, 8);
              const Net sh9 = sh(e, 9), sh10 = sh(e, 10), sh11 = sh(e, 11), sh12 = sh(e, 12),
                        sh13 = sh(e, 13), sh14 = sh(e, 14), sh15 = sh(e, 15);
              SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
              if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
              detail::l2_bwd_x_ins0(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 0, e, c, k4, t_sp), dm0(dst, M.co[0] + c), sh0, gx0);
              detail::l2_bwd_x_ins1(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 1, e, c, k4, t_sp), dm0(dst, M.co[1] + c), sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins2(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 2, e, c, k4, t_sp), dm0(dst, M.co[2] + c), sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins3(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 3, e, c, k4, t_sp), dm1(dst * 3 + 0, M.co[3] + c), dm1(dst * 3 + 1, M.co[3] + c), dm1(dst * 3 + 2, M.co[3] + c), sh1, sh2, sh3, gx0);
              detail::l2_bwd_x_ins4(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 4, e, c, k4, t_sp), dm1(dst * 3 + 0, M.co[4] + c), dm1(dst * 3 + 1, M.co[4] + c), dm1(dst * 3 + 2, M.co[4] + c), sh0, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins5(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 5, e, c, k4, t_sp), dm1(dst * 3 + 0, M.co[5] + c), dm1(dst * 3 + 1, M.co[5] + c), dm1(dst * 3 + 2, M.co[5] + c), sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins6(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 6, e, c, k4, t_sp), dm1(dst * 3 + 0, M.co[6] + c), dm1(dst * 3 + 1, M.co[6] + c), dm1(dst * 3 + 2, M.co[6] + c), sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins7(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 7, e, c, k4, t_sp), dm1(dst * 3 + 0, M.co[7] + c), dm1(dst * 3 + 1, M.co[7] + c), dm1(dst * 3 + 2, M.co[7] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins8(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 8, e, c, k4, t_sp), dm2(dst * 5 + 0, M.co[8] + c), dm2(dst * 5 + 1, M.co[8] + c), dm2(dst * 5 + 2, M.co[8] + c), dm2(dst * 5 + 3, M.co[8] + c), dm2(dst * 5 + 4, M.co[8] + c), sh4, sh5, sh6, sh7, sh8, gx0);
              detail::l2_bwd_x_ins9(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 9, e, c, k4, t_sp), dm2(dst * 5 + 0, M.co[9] + c), dm2(dst * 5 + 1, M.co[9] + c), dm2(dst * 5 + 2, M.co[9] + c), dm2(dst * 5 + 3, M.co[9] + c), dm2(dst * 5 + 4, M.co[9] + c), sh1, sh2, sh3, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins10(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 10, e, c, k4, t_sp), dm2(dst * 5 + 0, M.co[10] + c), dm2(dst * 5 + 1, M.co[10] + c), dm2(dst * 5 + 2, M.co[10] + c), dm2(dst * 5 + 3, M.co[10] + c), dm2(dst * 5 + 4, M.co[10] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins11(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 11, e, c, k4, t_sp), dm2(dst * 5 + 0, M.co[11] + c), dm2(dst * 5 + 1, M.co[11] + c), dm2(dst * 5 + 2, M.co[11] + c), dm2(dst * 5 + 3, M.co[11] + c), dm2(dst * 5 + 4, M.co[11] + c), sh0, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins12(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 12, e, c, k4, t_sp), dm2(dst * 5 + 0, M.co[12] + c), dm2(dst * 5 + 1, M.co[12] + c), dm2(dst * 5 + 2, M.co[12] + c), dm2(dst * 5 + 3, M.co[12] + c), dm2(dst * 5 + 4, M.co[12] + c), sh4, sh5, sh6, sh7, sh8, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins13(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 13, e, c, k4, t_sp), dm3(dst * 7 + 0, M.co[13] + c), dm3(dst * 7 + 1, M.co[13] + c), dm3(dst * 7 + 2, M.co[13] + c), dm3(dst * 7 + 3, M.co[13] + c), dm3(dst * 7 + 4, M.co[13] + c), dm3(dst * 7 + 5, M.co[13] + c), dm3(dst * 7 + 6, M.co[13] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx0);
              detail::l2_bwd_x_ins14(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 14, e, c, k4, t_sp), dm3(dst * 7 + 0, M.co[14] + c), dm3(dst * 7 + 1, M.co[14] + c), dm3(dst * 7 + 2, M.co[14] + c), dm3(dst * 7 + 3, M.co[14] + c), dm3(dst * 7 + 4, M.co[14] + c), dm3(dst * 7 + 5, M.co[14] + c), dm3(dst * 7 + 6, M.co[14] + c), sh4, sh5, sh6, sh7, sh8, gx1_0, gx1_1, gx1_2);
              detail::l2_bwd_x_ins15(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 15, e, c, k4, t_sp), dm3(dst * 7 + 0, M.co[15] + c), dm3(dst * 7 + 1, M.co[15] + c), dm3(dst * 7 + 2, M.co[15] + c), dm3(dst * 7 + 3, M.co[15] + c), dm3(dst * 7 + 4, M.co[15] + c), dm3(dst * 7 + 5, M.co[15] + c), dm3(dst * 7 + 6, M.co[15] + c), sh1, sh2, sh3, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
              detail::l2_bwd_x_ins16(l2_eval_w<UseSpline>(sp_coeff, tp_w, M, 16, e, c, k4, t_sp), dm3(dst * 7 + 0, M.co[16] + c), dm3(dst * 7 + 1, M.co[16] + c), dm3(dst * 7 + 2, M.co[16] + c), dm3(dst * 7 + 3, M.co[16] + c), dm3(dst * 7 + 4, M.co[16] + c), dm3(dst * 7 + 5, M.co[16] + c), dm3(dst * 7 + 6, M.co[16] + c), sh9, sh10, sh11, sh12, sh13, sh14, sh15, gx2_0, gx2_1, gx2_2, gx2_3, gx2_4);
            }
            dx0(src, c) = gx0;
            dx1(src * 3 + 0, c) = gx1_0; dx1(src * 3 + 1, c) = gx1_1; dx1(src * 3 + 2, c) = gx1_2;
            dx2(src * 5 + 0, c) = gx2_0; dx2(src * 5 + 1, c) = gx2_1; dx2(src * 5 + 2, c) = gx2_2; dx2(src * 5 + 3, c) = gx2_3; dx2(src * 5 + 4, c) = gx2_4;
          });
    }
    return;
  }

  // Fallback general per-instruction backward
  for (const auto& ins : tp.instrs) {
    const int d1 = 2 * ins.l1 + 1, d2 = 2 * ins.l2 + 1, d3 = 2 * ins.l3 + 1;
    const int sh_off = ins.l2 * ins.l2;
    const int mul = ins.mul, w_off = ins.w_offset, col_off = ins.out_col_offset;
    const int cg_b = ins.cg_begin, cg_e = ins.cg_end;
    auto x1 = node_up.groups[ins.i_in1];
    auto dx1 = d_grp(ins.i_in1);
    auto dmsg_g = d_msg.groups[ins.i_out];

    if (!UseSpline) {
      Kokkos::parallel_for(
          "mp::conv_tp_bwd_w", RangePolicy(0, E * mul), KOKKOS_LAMBDA(const int idx) {
            const int e = idx / mul, c = idx % mul;
            const int src = edge_src(e), dst = edge_dst(e);
            if (dst >= N_dst) { d_tp_w(e, w_off + c) = Net(0); return; }
            Net gw = Net(0);
            for (int t = cg_b; t < cg_e; ++t) {
              gw += cg_val(t) * x1(src * d1 + cg_m1(t), c) * sh(e, sh_off + cg_m2(t)) *
                    dmsg_g(dst * d3 + cg_m3(t), col_off + c);
            }
            d_tp_w(e, w_off + c) = gw;
          });
    } else {
      Kokkos::parallel_for(
          "mp::conv_tp_bwd_dr_fb", TeamPolicy(E, kWarpSize),
          KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
            const int e = team.league_rank();
            const int src = edge_src(e), dst = edge_dst(e);
            if (dst >= N_dst) return;
            SplineIdx k4{}; Net t_sp, sp_inv_h_n;
            spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, sp_inv_h_n);
            Net dr = Net(0);
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, mul),
                [&](const int c, Net& loc) {
                  Net w, dw;
                  spline_eval_vd(sp_coeff, k4, w_off + c, t_sp, sp_inv_h_n, w, dw);
                  Net gw = Net(0);
                  for (int t = cg_b; t < cg_e; ++t) {
                    gw += cg_val(t) * x1(src * d1 + cg_m1(t), c) * sh(e, sh_off + cg_m2(t)) *
                          dmsg_g(dst * d3 + cg_m3(t), col_off + c);
                  }
                  loc += gw * dw;
                },
                dr);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { d_edge_dr(e) += static_cast<Real>(dr); });
          });
    }

    if (compute_d_node_up) {
      Kokkos::parallel_for(
          "mp::conv_tp_bwd_x_csr", RangePolicy(0, N * mul), KOKKOS_LAMBDA(const int idx) {
            const int src = idx / mul, c = idx % mul;
            const int e0 = src_offsets(src), e1 = src_offsets(src + 1);
            Net gx1[7] = {};
            for (int e = e0; e < e1; ++e) {
              const int dst = edge_dst(e);
              if (dst >= N_dst) continue;
              Net w;
              if (UseSpline) {
                SplineIdx k4{}; Net t_sp, inv_h_unused;
                spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
                w = spline_eval(sp_coeff, k4, w_off + c, t_sp);
              } else {
                w = tp_w(e, w_off + c);
              }
              for (int t = cg_b; t < cg_e; ++t) {
                gx1[cg_m1(t)] += w * cg_val(t) * sh(e, sh_off + cg_m2(t)) * dmsg_g(dst * d3 + cg_m3(t), col_off + c);
              }
            }
            for (int m1 = 0; m1 < d1; ++m1) dx1(src * d1 + m1, c) += gx1[m1];
          });
    }

    Kokkos::parallel_for(
        "mp::conv_tp_bwd_sh", TeamPolicy(E * d2, kWarpSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int idx = team.league_rank();
          const int e = idx / d2, m2_target = idx % d2;
          const int src = edge_src(e), dst = edge_dst(e);
          if (dst >= N_dst) return;
          SplineIdx k4{}; Net t_sp = Net(0), inv_h_unused = Net(0);
          if (UseSpline) spline_locate_pair(edge_dist(e), sp_inv_h, sp_r_max, sp_sqrt_grid, sp_K, sp_W, has_pairs ? edge_pair(e) : 0, k4, t_sp, inv_h_unused);
          Net acc = Net(0);
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, mul),
              [&](const int c, Net& local) {
                Net w = UseSpline ? spline_eval(sp_coeff, k4, w_off + c, t_sp) : tp_w(e, w_off + c);
                Net s = Net(0);
                for (int t = cg_b; t < cg_e; ++t) {
                  if (cg_m2(t) == m2_target) {
                    s += cg_val(t) * x1(src * d1 + cg_m1(t), c) * dmsg_g(dst * d3 + cg_m3(t), col_off + c);
                  }
                }
                local += w * s;
              },
              acc);
          Kokkos::single(Kokkos::PerTeam(team), [&]() { d_sh(e, sh_off + m2_target) += acc; });
        });
  }
}

}  // namespace

void conv_tp_scatter_fwd(IrrepTensor& msg, const IrrepTensor& node_up, View2D sh, View2D tp_w,
                         IView1D edge_src, IView1D dst_offsets, IView1D dst_edges,
                         const ConvTP& tp) {
  conv_tp_scatter_fwd_impl<false>(msg, node_up, sh, tp_w, RView1D(), edge_src, dst_offsets,
                                  dst_edges, tp, nullptr, IView1D());
}

void conv_tp_scatter_fwd_spline(IrrepTensor& msg, const IrrepTensor& node_up, View2D sh,
                                RView1D edge_dist, IView1D edge_src, IView1D dst_offsets,
                                IView1D dst_edges, const ConvTP& tp, const RadialSpline& spline,
                                IView1D edge_pair) {
  conv_tp_scatter_fwd_impl<true>(msg, node_up, sh, View2D(), edge_dist, edge_src, dst_offsets,
                                 dst_edges, tp, &spline, edge_pair);
}

void conv_tp_scatter_bwd(IrrepTensor& d_node_up, View2D d_sh, View2D d_tp_w,
                         const IrrepTensor& d_msg, const IrrepTensor& node_up, View2D sh,
                         View2D tp_w, IView1D edge_src, IView1D edge_dst, IView1D src_offsets,
                         IView1D dst_offsets, IView1D dst_edges,
                         const ConvTP& tp, bool compute_d_node_up) {
  conv_tp_scatter_bwd_impl<false>(d_node_up, d_sh, d_tp_w, RView1D(), d_msg, node_up, sh, tp_w,
                                  RView1D(), edge_src, edge_dst, src_offsets, dst_offsets, dst_edges,
                                  tp, nullptr, compute_d_node_up, IView1D());
}

void conv_tp_scatter_bwd_spline(IrrepTensor& d_node_up, View2D d_sh, RView1D d_edge_dr,
                                const IrrepTensor& d_msg, const IrrepTensor& node_up, View2D sh,
                                RView1D edge_dist, IView1D edge_src, IView1D edge_dst,
                                IView1D src_offsets, IView1D dst_offsets, IView1D dst_edges,
                                const ConvTP& tp, const RadialSpline& spline,
                                bool compute_d_node_up, IView1D edge_pair) {
  conv_tp_scatter_bwd_impl<true>(d_node_up, d_sh, View2D(), d_edge_dr, d_msg, node_up, sh, View2D(),
                                 edge_dist, edge_src, edge_dst, src_offsets, dst_offsets, dst_edges,
                                 tp, &spline, compute_d_node_up, edge_pair);
}

}  // namespace mace_polar
