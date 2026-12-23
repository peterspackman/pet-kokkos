#include "mace_polar/electrostatics.hpp"
#include "mace_polar/gemm.hpp"
#include "mlip/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(MACE_POLAR_HAVE_FFT)
#include <KokkosFFT.hpp>
#endif

namespace mace_polar {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kFieldConst = 1.0 / (5.526349406e-3);
constexpr double kCoulombPref = kFieldConst / (4.0 * kPi);
constexpr double kTwoSqrtPi = 3.5449077018110320545963349666822903656;
constexpr double kPiSqrt1_5 = 3.8476494904855901725317270606467502116;
constexpr double kInvSqrtPi = 0.5641895835477562869480794515607725858;
constexpr int kMaxCachedTrigPairs = 8000000;

constexpr int kTeamSize = kWarpSize;

KOKKOS_INLINE_FUNCTION double smooth_inv_r(double d, double w) {
  return Kokkos::erf(0.5 * d / w) / (d + 1e-6);
}

KOKKOS_INLINE_FUNCTION double d_smooth_inv_r_dd(double d, double w) {
  const double u = 0.5 * d / w;
  const double erf_u = Kokkos::erf(u);
  const double d_erf_dd = (kInvSqrtPi / w) * Kokkos::exp(-u * u);
  const double denom = d + 1e-6;
  return (d_erf_dd * denom - erf_u) / (denom * denom);
}

KOKKOS_INLINE_FUNCTION void smooth_inv_r_vd(double d, double w, double& val, double& dval) {
  const double u = 0.5 * d / w;
  const double erf_u = Kokkos::erf(u);
  const double d_erf_dd = (kInvSqrtPi / w) * Kokkos::exp(-u * u);
  const double inv_den = 1.0 / (d + 1e-6);
  val = erf_u * inv_den;
  dval = (d_erf_dd - val) * inv_den;
}

KOKKOS_INLINE_FUNCTION void atomic_add_voigt_sym(RView2D strain, int b,
                                                 double ax, double ay, double az,
                                                 double bx, double by, double bz) {
  Kokkos::atomic_add(&strain(b, 0), ax * bx);
  Kokkos::atomic_add(&strain(b, 1), ay * by);
  Kokkos::atomic_add(&strain(b, 2), az * bz);
  Kokkos::atomic_add(&strain(b, 3), 0.5 * (ax * by + ay * bx));
  Kokkos::atomic_add(&strain(b, 4), 0.5 * (ax * bz + az * bx));
  Kokkos::atomic_add(&strain(b, 5), 0.5 * (ay * bz + az * by));
}

template <typename V, typename T>
void upload_into_1d(V dst, const std::vector<T>& src) {
  if (src.empty()) return;
  auto h = Kokkos::create_mirror_view(dst);
  for (std::size_t i = 0; i < src.size(); ++i) h(i) = static_cast<typename V::non_const_value_type>(src[i]);
  Kokkos::deep_copy(dst, h);
}

template <typename V, typename T>
void upload_into_2d(V dst, const std::vector<T>& src, int R, int C) {
  if (R == 0 || C == 0) return;
  auto h = Kokkos::create_mirror_view(dst);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      h(r, c) = static_cast<typename V::non_const_value_type>(src[std::size_t(r) * C + c]);
  Kokkos::deep_copy(dst, h);
}

inline int polar_owned_count(const BatchedGraph& g, int b) {
  const int a0 = g.atom_offsets[b], a1 = g.atom_offsets[b + 1];
  if (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < (a1 - a0)) return g.n_local;
  return a1 - a0;
}

inline bool is_distributed(const BatchedGraph& g) {
  return g.polar_comm != nullptr && g.polar_comm->num_ranks() > 1;
}

inline double kspace_rank_share(const BatchedGraph& g, int na_own) {
  if (!is_distributed(g)) return 1.0;
  const int ng = g.polar_comm->global_n_atoms();
  return (ng > 0) ? (static_cast<double>(na_own) / static_cast<double>(ng)) : 0.0;
}

inline void allreduce_rview_sum(mlip::PolarComm* comm, RView2D v, int rows, int cols) {
  if (!comm || comm->num_ranks() <= 1 || rows <= 0 || cols <= 0) return;
  ExecSpace().fence();
  static_assert(std::is_same_v<Real, double>, "PolarComm expects double Real");
  comm->allreduce_sum_device(v.data(), static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
}

// Helper for team-parallel 8-double reduction
struct Sum8 {
  double v[8];
  KOKKOS_INLINE_FUNCTION Sum8() { for (int i = 0; i < 8; ++i) v[i] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum8& o) { for (int i = 0; i < 8; ++i) v[i] += o.v[i]; }
};

struct Sum6 {
  double v[6];
  KOKKOS_INLINE_FUNCTION Sum6() { for (int i = 0; i < 6; ++i) v[i] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum6& o) { for (int i = 0; i < 6; ++i) v[i] += o.v[i]; }
};

struct Sum7 {
  double v[7];
  KOKKOS_INLINE_FUNCTION Sum7() { for (int i = 0; i < 7; ++i) v[i] = 0.0; }
  KOKKOS_INLINE_FUNCTION void operator+=(const Sum7& o) { for (int i = 0; i < 7; ++i) v[i] += o.v[i]; }
};

#if defined(MACE_POLAR_HAVE_FFT)
int query_pme_env() {
  const char* e = std::getenv("MLIP_PME");
  if (!e || !e[0]) e = std::getenv("MACE_POLAR_PME");
  if (!e || !e[0]) return -1;  // auto
  if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "true") == 0) return 1;
  if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
  return -1;
}
#endif

}  // namespace

#if defined(MACE_POLAR_HAVE_FFT)
namespace pme_detail {

constexpr int kPmeOrder = 6;
constexpr int64_t kPmeAutoPairThreshold = 65536;

using D1 = Kokkos::View<double*, LR, MemSpace>;
using D2 = Kokkos::View<double**, LR, MemSpace>;
using D3 = Kokkos::View<double***, LR, MemSpace>;
using C3 = Kokkos::View<Kokkos::complex<double>***, LR, MemSpace>;

inline bool is_nice_fft_len(int k) {
  if (k <= 0) return false;
  for (int f : {2, 3, 5}) {
    while (k % f == 0) k /= f;
  }
  return k == 1;
}

inline std::vector<double> bspline_at_integers(int p) {
  std::vector<double> m(p + 1, 0.0);
  m[1] = 1.0;
  for (int q = 3; q <= p; ++q) {
    std::vector<double> n(p + 1, 0.0);
    for (int x = 1; x < q; ++x) n[x] = (x * m[x] + (q - x) * m[x - 1]) / (q - 1);
    m = std::move(n);
  }
  return m;
}

KOKKOS_INLINE_FUNCTION
void eval_bspline_tables(double w, double T[kPmeOrder + 1][kPmeOrder]) {
  for (int n = 0; n <= kPmeOrder; ++n)
    for (int j = 0; j < kPmeOrder; ++j) T[n][j] = 0.0;
  T[2][0] = w;
  T[2][1] = 1.0 - w;
  for (int n = 3; n <= kPmeOrder; ++n) {
    for (int j = 0; j < n; ++j) {
      const double x = w + j;
      const double a = (j < n - 1) ? T[n - 1][j] : 0.0;
      const double b = (j >= 1) ? T[n - 1][j - 1] : 0.0;
      T[n][j] = (x * a + (n - x) * b) / (n - 1);
    }
  }
}

struct PmeGraph {
  bool active = false;
  int a0 = 0;
  int na = 0;
  std::array<int, 3> K{0, 0, 0};
  double vol = 0.0;
  double kcut2 = 0.0;
  std::array<double, 9> rcell{};     // rows = 2*pi * cell^{-T}
  std::array<double, 9> cell_inv{};  // rows = cell^{-T} = rcell / (2*pi)

  D1 bmod[3];
  IView2D base;   // [na, 3]
  D2 theta;       // [na, 9 * kPmeOrder]

  D3 grid;        // [K0, K1, K2]
  C3 spec;        // [K0, K1, H2] scratch for c2r (may be clobbered by cuFFT/FFTW)
  C3 spec_q;      // [K0, K1, H2] holds F[Q]
  C3 spec_d;      // [K0, K1, H2] scratch for F[D_s]
  C3 spec_d_sum;  // [K0, K1, H2] accumulates sum_s G_s * F[D_s]
  std::vector<C3> cached_spec_q;  // per-(step, spin) cached global F[Q] reused in backward!
  std::vector<uint64_t> cached_spec_gen;  // generation stamp for each cached_spec_q slot
  uint64_t spec_gen = 0;          // bumped on init / update_cell / update_splines
  uint64_t energy_spec_gen = 0;   // generation stamp when spec_q holds energy F[Q]

  C3 get_or_alloc_slot(int slot) {
    if (static_cast<int>(cached_spec_q.size()) <= slot) {
      cached_spec_q.resize(static_cast<std::size_t>(slot + 1));
      cached_spec_gen.resize(static_cast<std::size_t>(slot + 1), 0);
    }
    if (cached_spec_q[slot].extent(0) == 0) {
      const int H2 = K[2] / 2 + 1;
      cached_spec_q[slot] =
          C3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:spec_c"), K[0], K[1], H2);
    }
    return cached_spec_q[slot];
  }

  bool slot_valid(int slot) const {
    return slot >= 0 && slot < static_cast<int>(cached_spec_q.size()) &&
           slot < static_cast<int>(cached_spec_gen.size()) &&
           cached_spec_q[slot].extent(0) > 0 && cached_spec_gen[slot] == spec_gen;
  }

  std::unique_ptr<KokkosFFT::Plan<ExecSpace, D3, C3, 3>> fwd;
  std::unique_ptr<KokkosFFT::Plan<ExecSpace, C3, D3, 3>> bwd;

  static double target_grid_spacing(double kcut) {
    return std::min(0.65, (2.0 * kPi * 0.19) / std::max(kcut, 0.5));
  }

  static std::array<int, 3> choose_grid(const std::array<double, 9>& cell, double kcut) {
    const double h_target = target_grid_spacing(kcut);
    std::array<int, 3> out{0, 0, 0};
    for (int d = 0; d < 3; ++d) {
      const double ax = cell[3 * d + 0], ay = cell[3 * d + 1], az = cell[3 * d + 2];
      const double len = std::sqrt(ax * ax + ay * ay + az * az);
      int kd = std::max(kPmeOrder + 2, static_cast<int>(std::ceil(len / h_target)));
      while (!is_nice_fft_len(kd)) ++kd;
      out[d] = kd;
    }
    return out;
  }

  bool grid_valid_for_cell(const std::array<double, 9>& cell, double kcut) const {
    if (!active || !fwd || !bwd) return false;
    const double h_target = target_grid_spacing(kcut);
    for (int d = 0; d < 3; ++d) {
      if (K[d] < kPmeOrder + 2) return false;
      const double ax = cell[3 * d + 0], ay = cell[3 * d + 1], az = cell[3 * d + 2];
      const double len = std::sqrt(ax * ax + ay * ay + az * az);
      const double h = len / static_cast<double>(K[d]);
      // 5% hysteresis prevents FFT plan thrashing when NPT oscillates across a grid threshold
      if (h > h_target * 1.05) return false;
      if (K[d] > kPmeOrder + 2 && h < h_target * 0.60) return false;
    }
    return true;
  }

  void update_atoms(int a0_in, int na_in) {
    a0 = a0_in;
    na = na_in;
    if (static_cast<int>(base.extent(0)) < na) {
      base = IView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:base"), na, 3);
      theta = D2(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:theta"), na, 9 * kPmeOrder);
    }
  }

  void update_cell(const std::array<double, 9>& rcell_in, double vol_in, double kcut) {
    vol = vol_in;
    kcut2 = kcut * kcut;
    rcell = rcell_in;
    const double inv_2pi = 1.0 / (2.0 * kPi);
    for (int i = 0; i < 9; ++i) cell_inv[i] = rcell[i] * inv_2pi;
    ++spec_gen;
    energy_spec_gen = 0;
  }

  void init(int a0_in, int na_in, const std::array<double, 9>& cell,
            const std::array<double, 9>& rcell_in, double vol_in, double kcut,
            const std::array<int, 3>* forced_K = nullptr) {
    active = true;
    a0 = a0_in;
    na = na_in;
    cached_spec_q.clear();
    cached_spec_gen.clear();
    update_cell(rcell_in, vol_in, kcut);
    K = forced_K ? *forced_K : choose_grid(cell, kcut);

    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int H2 = K2 / 2 + 1;
    grid = D3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:grid"), K0, K1, K2);
    spec = C3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:spec"), K0, K1, H2);
    spec_q = C3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:spec_q"), K0, K1, H2);
    spec_d = C3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:spec_d"), K0, K1, H2);
    spec_d_sum = C3(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:spec_ds"), K0, K1, H2);

    fwd = std::make_unique<KokkosFFT::Plan<ExecSpace, D3, C3, 3>>(
        ExecSpace(), grid, spec_q, KokkosFFT::Direction::forward, KokkosFFT::axis_type<3>{0, 1, 2});
    bwd = std::make_unique<KokkosFFT::Plan<ExecSpace, C3, D3, 3>>(
        ExecSpace(), spec, grid, KokkosFFT::Direction::backward, KokkosFFT::axis_type<3>{0, 1, 2});

    const std::vector<double> mi = bspline_at_integers(kPmeOrder);
    for (int d = 0; d < 3; ++d) {
      const int Kd = K[d];
      bmod[d] = D1(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:bmod"), Kd);
      auto h = Kokkos::create_mirror_view(bmod[d]);
      for (int m = 0; m < Kd; ++m) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j <= kPmeOrder - 2; ++j) {
          const double ph = 2.0 * kPi * m * j / Kd;
          re += mi[j + 1] * std::cos(ph);
          im += mi[j + 1] * std::sin(ph);
        }
        const double den = re * re + im * im;
        h(m) = (den > 1e-10) ? (1.0 / den) : 0.0;
      }
      Kokkos::deep_copy(bmod[d], h);
    }

    base = IView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:base"), na, 3);
    theta = D2(Kokkos::view_alloc(Kokkos::WithoutInitializing, "pme:theta"), na, 9 * kPmeOrder);
  }

  void update_splines(RView2D pos) {
    ++spec_gen;
    energy_spec_gen = 0;
    if (!active || na == 0) return;
    const int a0_l = a0;
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const double ci0 = cell_inv[0], ci1 = cell_inv[1], ci2 = cell_inv[2];
    const double ci3 = cell_inv[3], ci4 = cell_inv[4], ci5 = cell_inv[5];
    const double ci6 = cell_inv[6], ci7 = cell_inv[7], ci8 = cell_inv[8];
    auto b_v = base;
    auto th_v = theta;

    Kokkos::parallel_for(
        "mp::pme_splines", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
          const int i = a0_l + al;
          const double rx = static_cast<double>(pos(i, 0));
          const double ry = static_cast<double>(pos(i, 1));
          const double rz = static_cast<double>(pos(i, 2));
          const double f[3] = {
              ci0 * rx + ci1 * ry + ci2 * rz,
              ci3 * rx + ci4 * ry + ci5 * rz,
              ci6 * rx + ci7 * ry + ci8 * rz,
          };
          const int Kd[3] = {K0, K1, K2};
          double T[kPmeOrder + 1][kPmeOrder];
          for (int d = 0; d < 3; ++d) {
            double u = Kd[d] * f[d];
            u -= Kd[d] * Kokkos::floor(u / Kd[d]);
            int bd = static_cast<int>(Kokkos::floor(u));
            const double w = u - bd;
            if (bd >= Kd[d]) bd -= Kd[d];
            if (bd < 0) bd += Kd[d];
            b_v(al, d) = bd;
            eval_bspline_tables(w, T);
            for (int j = 0; j < kPmeOrder; ++j) {
              th_v(al, (d * 3 + 0) * kPmeOrder + j) = T[kPmeOrder][j];
              th_v(al, (d * 3 + 1) * kPmeOrder + j) =
                  T[kPmeOrder - 1][j] - (j >= 1 ? T[kPmeOrder - 1][j - 1] : 0.0);
              th_v(al, (d * 3 + 2) * kPmeOrder + j) =
                  T[kPmeOrder - 2][j] - 2.0 * (j >= 1 ? T[kPmeOrder - 2][j - 1] : 0.0) +
                  (j >= 2 ? T[kPmeOrder - 2][j - 2] : 0.0);
            }
          }
        });
  }

  void spread_and_rfft(RView2D src, int col_q0, int col_py, double sc0, double sc1, C3 out_spec,
                       mlip::PolarComm* comm = nullptr, bool do_allreduce = false) {
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int a0_l = a0;
    const double A00 = K0 * cell_inv[0], A01 = K0 * cell_inv[1], A02 = K0 * cell_inv[2];
    const double A10 = K1 * cell_inv[3], A11 = K1 * cell_inv[4], A12 = K1 * cell_inv[5];
    const double A20 = K2 * cell_inv[6], A21 = K2 * cell_inv[7], A22 = K2 * cell_inv[8];
    auto g_v = grid;
    auto b_v = base;
    auto th_v = theta;

    Kokkos::deep_copy(ExecSpace(), g_v, 0.0);
    if (na > 0) {
      constexpr int P = kPmeOrder;
      constexpr int PP = P * P;
      Kokkos::parallel_for(
          "mp::pme_spread", RangePolicy(0, na * PP), KOKKOS_LAMBDA(const int idx) {
            const int al = idx / PP;
            const int rem = idx - al * PP;
            const int j0 = rem / P;
            const int j1 = rem - j0 * P;
            const int i = a0_l + al;

            const double q0 = sc0 * static_cast<double>(src(i, col_q0));
            const double py = sc1 * static_cast<double>(src(i, col_py + 0));
            const double pz = sc1 * static_cast<double>(src(i, col_py + 1));
            const double px = sc1 * static_cast<double>(src(i, col_py + 2));
            const double pu0 = px * A00 + py * A01 + pz * A02;
            const double pu1 = px * A10 + py * A11 + pz * A12;
            const double pu2 = px * A20 + py * A21 + pz * A22;

            int g0 = b_v(al, 0) - j0; if (g0 < 0) g0 += K0;
            int g1 = b_v(al, 1) - j1; if (g1 < 0) g1 += K1;
            const int b2 = b_v(al, 2);

            const double t0 = th_v(al, j0), d0 = th_v(al, P + j0);
            const double t1 = th_v(al, 3 * P + j1), d1 = th_v(al, 4 * P + j1);
            const double c_val = q0 * t0 * t1 + pu0 * d0 * t1 + pu1 * t0 * d1;
            const double c_d2 = pu2 * t0 * t1;

            for (int j2 = 0; j2 < P; ++j2) {
              int g2 = b2 - j2; if (g2 < 0) g2 += K2;
              const double v = c_val * th_v(al, 6 * P + j2) + c_d2 * th_v(al, 7 * P + j2);
              Kokkos::atomic_add(&g_v(g0, g1, g2), v);
            }
          });
    }
    if (do_allreduce && comm && comm->num_ranks() > 1) {
      ExecSpace().fence();
      comm->allreduce_sum_device(g_v.data(), static_cast<std::size_t>(K0) * K1 * K2);
    }
    KokkosFFT::execute(*fwd, g_v, out_spec, KokkosFFT::Normalization::none);
  }

  void interp_features_fwd(RView2D out_feat, int n_sig, int s, double c1s) const {
    if (na == 0) return;
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int a0_l = a0;
    const double A00 = K0 * cell_inv[0], A01 = K0 * cell_inv[1], A02 = K0 * cell_inv[2];
    const double A10 = K1 * cell_inv[3], A11 = K1 * cell_inv[4], A12 = K1 * cell_inv[5];
    const double A20 = K2 * cell_inv[6], A21 = K2 * cell_inv[7], A22 = K2 * cell_inv[8];
    auto g_v = grid;
    auto b_v = base;
    auto th_v = theta;

    constexpr int P = kPmeOrder;
    Kokkos::parallel_for(
        "mp::pme_interp_feat", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
          const int i = a0_l + al;
          const int b0 = b_v(al, 0), b1 = b_v(al, 1), b2 = b_v(al, 2);
          double p0 = 0.0, p1_0 = 0.0, p1_1 = 0.0, p1_2 = 0.0;
          for (int j0 = 0; j0 < P; ++j0) {
            int g0 = b0 - j0; if (g0 < 0) g0 += K0;
            const double t0 = th_v(al, j0), d0 = th_v(al, P + j0);
            double s0 = 0.0, s1_1 = 0.0, s1_2 = 0.0;
            for (int j1 = 0; j1 < P; ++j1) {
              int g1 = b1 - j1; if (g1 < 0) g1 += K1;
              const double t1 = th_v(al, 3 * P + j1), d1 = th_v(al, 4 * P + j1);
              double r0 = 0.0, r1 = 0.0;
              for (int j2 = 0; j2 < P; ++j2) {
                int g2 = b2 - j2; if (g2 < 0) g2 += K2;
                const double gv = g_v(g0, g1, g2);
                r0 += gv * th_v(al, 6 * P + j2);
                r1 += gv * th_v(al, 7 * P + j2);
              }
              s0 += t1 * r0;
              s1_1 += d1 * r0;
              s1_2 += t1 * r1;
            }
            p0 += t0 * s0;
            p1_0 += d0 * s0;
            p1_1 += t0 * s1_1;
            p1_2 += t0 * s1_2;
          }
          const double fx = A00 * p1_0 + A10 * p1_1 + A20 * p1_2;
          const double fy = A01 * p1_0 + A11 * p1_1 + A21 * p1_2;
          const double fz = A02 * p1_0 + A12 * p1_1 + A22 * p1_2;
          out_feat(i, s) = static_cast<Real>(kTwoSqrtPi * p0);
          out_feat(i, n_sig + s * 3 + 0) = static_cast<Real>(c1s * fy);
          out_feat(i, n_sig + s * 3 + 1) = static_cast<Real>(c1s * fz);
          out_feat(i, n_sig + s * 3 + 2) = static_cast<Real>(c1s * fx);
        });
  }

  void interp_bwd(RView2D src, int col_q0, int col_py, double sc0, double sc1,
                  RView2D d_q, bool write_dq, RView2D d_pos, RView2D d_strain, int b) const {
    if (na == 0) return;
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int a0_l = a0;
    const int na_l = na;
    const double A00 = K0 * cell_inv[0], A01 = K0 * cell_inv[1], A02 = K0 * cell_inv[2];
    const double A10 = K1 * cell_inv[3], A11 = K1 * cell_inv[4], A12 = K1 * cell_inv[5];
    const double A20 = K2 * cell_inv[6], A21 = K2 * cell_inv[7], A22 = K2 * cell_inv[8];
    auto g_v = grid;
    auto b_v = base;
    auto th_v = theta;

    constexpr int P = kPmeOrder;
    const int tsz = (kWarpSize > 1) ? 128 : 1;
    const int n_blks = (kWarpSize > 1)
                           ? std::min(256, std::max(1, (na_l + tsz - 1) / tsz))
                           : std::min(64, std::max(1, na_l));
    Kokkos::parallel_for(
        "mp::pme_interp_bwd", TeamPolicy(n_blks, tsz),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int blk = team.league_rank();
          const int chunk = (na_l + n_blks - 1) / n_blks;
          const int lo = blk * chunk;
          const int hi = (lo + chunk < na_l) ? (lo + chunk) : na_l;
          Sum6 wd;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, lo, hi),
              [&](const int al, Sum6& acc) {
                const int i = a0_l + al;
                const int b0 = b_v(al, 0), b1 = b_v(al, 1), b2 = b_v(al, 2);
                double p0 = 0.0, p1_0 = 0.0, p1_1 = 0.0, p1_2 = 0.0;
                double p2_00 = 0.0, p2_11 = 0.0, p2_22 = 0.0;
                double p2_01 = 0.0, p2_02 = 0.0, p2_12 = 0.0;
                for (int j0 = 0; j0 < P; ++j0) {
                  int g0 = b0 - j0; if (g0 < 0) g0 += K0;
                  const double t0 = th_v(al, j0), d0 = th_v(al, P + j0), e0 = th_v(al, 2 * P + j0);
                  double s0 = 0.0, s1_1 = 0.0, s1_2 = 0.0;
                  double s2_11 = 0.0, s2_12 = 0.0, s2_22 = 0.0;
                  for (int j1 = 0; j1 < P; ++j1) {
                    int g1 = b1 - j1; if (g1 < 0) g1 += K1;
                    const double t1 = th_v(al, 3 * P + j1), d1 = th_v(al, 4 * P + j1),
                                 e1 = th_v(al, 5 * P + j1);
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    for (int j2 = 0; j2 < P; ++j2) {
                      int g2 = b2 - j2; if (g2 < 0) g2 += K2;
                      const double gv = g_v(g0, g1, g2);
                      r0 += gv * th_v(al, 6 * P + j2);
                      r1 += gv * th_v(al, 7 * P + j2);
                      r2 += gv * th_v(al, 8 * P + j2);
                    }
                    s0 += t1 * r0;
                    s1_1 += d1 * r0;
                    s1_2 += t1 * r1;
                    s2_11 += e1 * r0;
                    s2_12 += d1 * r1;
                    s2_22 += t1 * r2;
                  }
                  p0 += t0 * s0;
                  p1_0 += d0 * s0;
                  p1_1 += t0 * s1_1;
                  p1_2 += t0 * s1_2;
                  p2_00 += e0 * s0;
                  p2_01 += d0 * s1_1;
                  p2_02 += d0 * s1_2;
                  p2_11 += t0 * s2_11;
                  p2_12 += t0 * s2_12;
                  p2_22 += t0 * s2_22;
                }

                const double gx = A00 * p1_0 + A10 * p1_1 + A20 * p1_2;
                const double gy = A01 * p1_0 + A11 * p1_1 + A21 * p1_2;
                const double gz = A02 * p1_0 + A12 * p1_1 + A22 * p1_2;
                if (write_dq) {
                  d_q(i, 0) += static_cast<Real>(sc0 * p0);
                  d_q(i, 1) += static_cast<Real>(sc1 * gy);
                  d_q(i, 2) += static_cast<Real>(sc1 * gz);
                  d_q(i, 3) += static_cast<Real>(sc1 * gx);
                }

                const double q0 = sc0 * static_cast<double>(src(i, col_q0));
                const double py = sc1 * static_cast<double>(src(i, col_py + 0));
                const double pz = sc1 * static_cast<double>(src(i, col_py + 1));
                const double px = sc1 * static_cast<double>(src(i, col_py + 2));
                const double pu0 = px * A00 + py * A01 + pz * A02;
                const double pu1 = px * A10 + py * A11 + pz * A12;
                const double pu2 = px * A20 + py * A21 + pz * A22;

                const double gu0 = q0 * p1_0 + pu0 * p2_00 + pu1 * p2_01 + pu2 * p2_02;
                const double gu1 = q0 * p1_1 + pu0 * p2_01 + pu1 * p2_11 + pu2 * p2_12;
                const double gu2 = q0 * p1_2 + pu0 * p2_02 + pu1 * p2_12 + pu2 * p2_22;

                d_pos(i, 0) += static_cast<Real>(A00 * gu0 + A10 * gu1 + A20 * gu2);
                d_pos(i, 1) += static_cast<Real>(A01 * gu0 + A11 * gu1 + A21 * gu2);
                d_pos(i, 2) += static_cast<Real>(A02 * gu0 + A12 * gu1 + A22 * gu2);

                acc.v[0] -= gx * px;
                acc.v[1] -= gy * py;
                acc.v[2] -= gz * pz;
                acc.v[3] -= 0.5 * (gx * py + gy * px);
                acc.v[4] -= 0.5 * (gx * pz + gz * px);
                acc.v[5] -= 0.5 * (gy * pz + gz * py);
              },
              wd);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            for (int k = 0; k < 6; ++k)
              Kokkos::atomic_add(&d_strain(b, k), static_cast<Real>(wd.v[k]));
          });
        });
  }

  void convolve_and_irfft_feat(double half_sig2_sum) {
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int H2 = K2 / 2 + 1;
    const double pref = kFieldConst / vol;
    const double kc2 = kcut2;
    const double r0 = rcell[0], r1 = rcell[1], r2 = rcell[2];
    const double r3 = rcell[3], r4 = rcell[4], r5 = rcell[5];
    const double r6 = rcell[6], r7 = rcell[7], r8 = rcell[8];
    auto bm0 = bmod[0], bm1 = bmod[1], bm2 = bmod[2];
    auto sq = spec_q;
    auto sp = spec;

    Kokkos::parallel_for(
        "mp::pme_conv_feat", RangePolicy(0, K0 * K1 * H2), KOKKOS_LAMBDA(const int idx) {
          const int i0 = idx / (K1 * H2);
          const int rem = idx - i0 * (K1 * H2);
          const int i1 = rem / H2;
          const int i2 = rem - i1 * H2;
          const int m0 = (i0 <= K0 / 2) ? i0 : (i0 - K0);
          const int m1 = (i1 <= K1 / 2) ? i1 : (i1 - K1);
          const int m2 = i2;
          if ((m0 == 0 && m1 == 0 && m2 == 0) ||
              (2 * i0 == K0) || (2 * i1 == K1) || (2 * i2 == K2)) {
            sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
            return;
          }
          const double kx = m0 * r0 + m1 * r3 + m2 * r6;
          const double ky = m0 * r1 + m1 * r4 + m2 * r7;
          const double kz = m0 * r2 + m1 * r5 + m2 * r8;
          const double k2 = kx * kx + ky * ky + kz * kz;
          if (k2 > kc2) {
            sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
            return;
          }
          const double G = (pref / k2) * Kokkos::exp(-half_sig2_sum * k2) * bm0(i0) * bm1(i1) * bm2(i2);
          sp(i0, i1, i2) = sq(i0, i1, i2) * G;
        });
    KokkosFFT::execute(*bwd, sp, grid, KokkosFFT::Normalization::none);
  }

  void convolve_feat_bwd_step(double sig2_sum, RView2D d_strain, int b, bool first_s,
                              C3 sq_override = C3()) {
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int H2 = K2 / 2 + 1;
    const double pref = kFieldConst / vol;
    const double half_sig2 = 0.5 * sig2_sum;
    const double kc2 = kcut2;
    const double r0 = rcell[0], r1 = rcell[1], r2 = rcell[2];
    const double r3 = rcell[3], r4 = rcell[4], r5 = rcell[5];
    const double r6 = rcell[6], r7 = rcell[7], r8 = rcell[8];
    auto bm0 = bmod[0], bm1 = bmod[1], bm2 = bmod[2];
    auto sq = (sq_override.extent(0) > 0) ? sq_override : spec_q;
    auto sd = spec_d;
    auto sds = spec_d_sum;
    auto sp = spec;

    const int total = K0 * K1 * H2;
    const int tsz = (kWarpSize > 1) ? 256 : 1;
    const int n_blks = (kWarpSize > 1)
                           ? std::min(256, std::max(1, (total + tsz - 1) / tsz))
                           : std::min(64, std::max(1, total));
    Kokkos::parallel_for(
        "mp::pme_conv_fbwd", TeamPolicy(n_blks, tsz),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int blk = team.league_rank();
          const int chunk = (total + n_blks - 1) / n_blks;
          const int lo = blk * chunk;
          const int hi = (lo + chunk < total) ? (lo + chunk) : total;
          Sum6 wk;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, lo, hi),
              [&](const int idx, Sum6& acc) {
                const int i0 = idx / (K1 * H2);
                const int rem = idx - i0 * (K1 * H2);
                const int i1 = rem / H2;
                const int i2 = rem - i1 * H2;
                const int m0 = (i0 <= K0 / 2) ? i0 : (i0 - K0);
                const int m1 = (i1 <= K1 / 2) ? i1 : (i1 - K1);
                const int m2 = i2;
                if ((m0 == 0 && m1 == 0 && m2 == 0) ||
                    (2 * i0 == K0) || (2 * i1 == K1) || (2 * i2 == K2)) {
                  sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  if (first_s) sds(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  return;
                }
                const double kx = m0 * r0 + m1 * r3 + m2 * r6;
                const double ky = m0 * r1 + m1 * r4 + m2 * r7;
                const double kz = m0 * r2 + m1 * r5 + m2 * r8;
                const double k2 = kx * kx + ky * ky + kz * kz;
                if (k2 > kc2) {
                  sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  if (first_s) sds(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  return;
                }
                const double G = (pref / k2) * Kokkos::exp(-half_sig2 * k2) * bm0(i0) * bm1(i1) * bm2(i2);
                const auto Qm = sq(i0, i1, i2);
                const auto Dm = sd(i0, i1, i2);
                sp(i0, i1, i2) = Qm * G;
                if (first_s) sds(i0, i1, i2) = Dm * G;
                else sds(i0, i1, i2) += Dm * G;

                const double wt = (i2 == 0 || (K2 % 2 == 0 && i2 == K2 / 2)) ? 1.0 : 2.0;
                const double val = wt * G * (Dm.real() * Qm.real() + Dm.imag() * Qm.imag());
                const double fac = (2.0 / k2 + sig2_sum) * val;
                acc.v[0] += fac * kx * kx - val;
                acc.v[1] += fac * ky * ky - val;
                acc.v[2] += fac * kz * kz - val;
                acc.v[3] += fac * kx * ky;
                acc.v[4] += fac * kx * kz;
                acc.v[5] += fac * ky * kz;
              },
              wk);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            for (int k = 0; k < 6; ++k)
              Kokkos::atomic_add(&d_strain(b, k), static_cast<Real>(wk.v[k]));
          });
        });
    KokkosFFT::execute(*bwd, sp, grid, KokkosFFT::Normalization::none);
  }

  void irfft_spec_d_sum() {
    // spec_d_sum is dead immediately after this IRFFT -> execute directly without copying into spec.
    KokkosFFT::execute(*bwd, spec_d_sum, grid, KokkosFFT::Normalization::none);
  }

  void energy_fwd_from_spec(double sig_d2, RView1D energy, int b, double share,
                            RView1D per_atom_e) const {
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int H2 = K2 / 2 + 1;
    const double pref = 0.5 * kFieldConst / vol;
    const double kc2 = kcut2;
    const double r0 = rcell[0], r1 = rcell[1], r2 = rcell[2];
    const double r3 = rcell[3], r4 = rcell[4], r5 = rcell[5];
    const double r6 = rcell[6], r7 = rcell[7], r8 = rcell[8];
    auto bm0 = bmod[0], bm1 = bmod[1], bm2 = bmod[2];
    auto sq = spec_q;

    const int total = K0 * K1 * H2;
    const int tsz = (kWarpSize > 1) ? 256 : 1;
    const int n_blks = (kWarpSize > 1)
                           ? std::min(256, std::max(1, (total + tsz - 1) / tsz))
                           : std::min(64, std::max(1, total));
    Kokkos::parallel_for(
        "mp::pme_efwd", TeamPolicy(n_blks, tsz),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int blk = team.league_rank();
          const int chunk = (total + n_blks - 1) / n_blks;
          const int lo = blk * chunk;
          const int hi = (lo + chunk < total) ? (lo + chunk) : total;
          double esum = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, lo, hi),
              [&](const int idx, double& acc) {
                const int i0 = idx / (K1 * H2);
                const int rem = idx - i0 * (K1 * H2);
                const int i1 = rem / H2;
                const int i2 = rem - i1 * H2;
                const int m0 = (i0 <= K0 / 2) ? i0 : (i0 - K0);
                const int m1 = (i1 <= K1 / 2) ? i1 : (i1 - K1);
                const int m2 = i2;
                if ((m0 == 0 && m1 == 0 && m2 == 0) ||
                    (2 * i0 == K0) || (2 * i1 == K1) || (2 * i2 == K2)) {
                  return;
                }
                const double kx = m0 * r0 + m1 * r3 + m2 * r6;
                const double ky = m0 * r1 + m1 * r4 + m2 * r7;
                const double kz = m0 * r2 + m1 * r5 + m2 * r8;
                const double k2 = kx * kx + ky * ky + kz * kz;
                if (k2 > kc2) return;
                const double C = (pref / k2) * Kokkos::exp(-sig_d2 * k2) * bm0(i0) * bm1(i1) * bm2(i2);
                const double wt = (i2 == 0 || (K2 % 2 == 0 && i2 == K2 / 2)) ? 1.0 : 2.0;
                const auto Qm = sq(i0, i1, i2);
                acc += wt * C * (Qm.real() * Qm.real() + Qm.imag() * Qm.imag());
              },
              esum);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            Kokkos::atomic_add(&energy(b), static_cast<Real>(share * esum));
          });
        });
    if (per_atom_e.extent(0) > 0 && na > 0) {
      const int a0_l = a0, na_l = na;
      Kokkos::parallel_for(
          "mp::pme_efwd_pa", RangePolicy(0, na_l), KOKKOS_LAMBDA(const int al) {
            per_atom_e(a0_l + al) += energy(b) / static_cast<Real>(na_l);
          });
    }
  }

  void energy_bwd_convolve(double sig_d2, RView2D d_strain, int b, double share) {
    const int K0 = K[0], K1 = K[1], K2 = K[2];
    const int H2 = K2 / 2 + 1;
    const double pref = kFieldConst / vol;
    const double kc2 = kcut2;
    const double r0 = rcell[0], r1 = rcell[1], r2 = rcell[2];
    const double r3 = rcell[3], r4 = rcell[4], r5 = rcell[5];
    const double r6 = rcell[6], r7 = rcell[7], r8 = rcell[8];
    auto bm0 = bmod[0], bm1 = bmod[1], bm2 = bmod[2];
    auto sq = spec_q;
    auto sp = spec;

    const int total = K0 * K1 * H2;
    const int tsz = (kWarpSize > 1) ? 256 : 1;
    const int n_blks = (kWarpSize > 1)
                           ? std::min(256, std::max(1, (total + tsz - 1) / tsz))
                           : std::min(64, std::max(1, total));
    Kokkos::parallel_for(
        "mp::pme_ebwd", TeamPolicy(n_blks, tsz),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int blk = team.league_rank();
          const int chunk = (total + n_blks - 1) / n_blks;
          const int lo = blk * chunk;
          const int hi = (lo + chunk < total) ? (lo + chunk) : total;
          Sum6 wk;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, lo, hi),
              [&](const int idx, Sum6& acc) {
                const int i0 = idx / (K1 * H2);
                const int rem = idx - i0 * (K1 * H2);
                const int i1 = rem / H2;
                const int i2 = rem - i1 * H2;
                const int m0 = (i0 <= K0 / 2) ? i0 : (i0 - K0);
                const int m1 = (i1 <= K1 / 2) ? i1 : (i1 - K1);
                const int m2 = i2;
                if ((m0 == 0 && m1 == 0 && m2 == 0) ||
                    (2 * i0 == K0) || (2 * i1 == K1) || (2 * i2 == K2)) {
                  sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  return;
                }
                const double kx = m0 * r0 + m1 * r3 + m2 * r6;
                const double ky = m0 * r1 + m1 * r4 + m2 * r7;
                const double kz = m0 * r2 + m1 * r5 + m2 * r8;
                const double k2 = kx * kx + ky * ky + kz * kz;
                if (k2 > kc2) {
                  sp(i0, i1, i2) = Kokkos::complex<double>(0.0, 0.0);
                  return;
                }
                const double G = (pref / k2) * Kokkos::exp(-sig_d2 * k2) * bm0(i0) * bm1(i1) * bm2(i2);
                const auto Qm = sq(i0, i1, i2);
                sp(i0, i1, i2) = Qm * G;

                const double wt = (i2 == 0 || (K2 % 2 == 0 && i2 == K2 / 2)) ? 1.0 : 2.0;
                const double ek = 0.5 * wt * G * (Qm.real() * Qm.real() + Qm.imag() * Qm.imag());
                const double fac = 2.0 * (1.0 / k2 + sig_d2) * ek;
                acc.v[0] += fac * kx * kx - ek;
                acc.v[1] += fac * ky * ky - ek;
                acc.v[2] += fac * kz * kz - ek;
                acc.v[3] += fac * kx * ky;
                acc.v[4] += fac * kx * kz;
                acc.v[5] += fac * ky * kz;
              },
              wk);
          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            for (int k = 0; k < 6; ++k)
              Kokkos::atomic_add(&d_strain(b, k), static_cast<Real>(share * wk.v[k]));
          });
        });
    KokkosFFT::execute(*bwd, sp, grid, KokkosFFT::Normalization::none);
  }
};

}  // namespace pme_detail

struct PmeState {
  std::vector<pme_detail::PmeGraph> graphs;
};
#else
struct PmeState {};
#endif  // MACE_POLAR_HAVE_FFT

KSpaceGeometry build_kspace_geometry(Workspace& ws, const BatchedGraph& g, const PolarParams& p) {
  KSpaceGeometry kg;
  kg.n_graphs = g.n_graphs;
  kg.k_offsets.assign(g.n_graphs + 1, 0);

  std::vector<double> hk_vecs;
  std::vector<double> hk_norm2;
  std::vector<int> hk_graph;
  std::vector<int> h_is_pbc(g.n_graphs, 0);
  const double kcut2 = p.kspace_cutoff * p.kspace_cutoff;

  for (int b = 0; b < g.n_graphs; ++b) {
    const bool p0 = g.pbcs[b][0] != 0, p1 = g.pbcs[b][1] != 0, p2 = g.pbcs[b][2] != 0;
    const bool all_pbc = (p0 && p1 && p2);
    const bool any_pbc_b = (p0 || p1 || p2);
    if (any_pbc_b && !all_pbc)
      throw std::invalid_argument("PolarMACE k-space electrostatics requires all-periodic or all-open PBC");
    if (all_pbc && g.volumes[b] <= 1e-12)
      throw std::invalid_argument("PolarMACE k-space electrostatics requires positive 3D cell volume");
    h_is_pbc[b] = all_pbc ? 1 : 0;
    if (all_pbc)
      kg.any_pbc = true;
    else
      kg.any_open = true;
  }

  if (is_distributed(g)) {
    if (g.n_graphs != 1 || !kg.any_pbc || kg.any_open)
      throw std::invalid_argument(
          "PolarMACE distributed MPI electrostatics requires a single 3D-periodic simulation box");
  }

  // Owned atom offsets for polar block (in ghost mode B == 1: [0, n_local))
  std::vector<int> h_own_aoff(g.n_graphs + 1, 0);
  if (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < g.n_atoms) {
    h_own_aoff[0] = 0;
    h_own_aoff[1] = g.n_local;
  } else {
    h_own_aoff = g.atom_offsets;
  }

#if defined(MACE_POLAR_HAVE_FFT)
  {
    const int pme_env = query_pme_env();
    bool want_pme = false;
    if (kg.any_pbc && pme_env != 0) {
      if (pme_env == 1) {
        want_pme = true;
      } else {
        int64_t max_est_pairs = 0;
        const double k3 = p.kspace_cutoff * p.kspace_cutoff * p.kspace_cutoff;
        const double nk_per_vol = k3 / (12.0 * kPi * kPi);
        for (int b = 0; b < g.n_graphs; ++b) {
          if (!h_is_pbc[b]) continue;
          const int64_t na = is_distributed(g) ? int64_t(g.polar_comm->global_n_atoms())
                                               : int64_t(h_own_aoff[b + 1] - h_own_aoff[b]);
          const int64_t est_nk = std::max<int64_t>(1, static_cast<int64_t>(nk_per_vol * g.volumes[b]));
          max_est_pairs = std::max(max_est_pairs, na * est_nk);
        }
        want_pme = (max_est_pairs > pme_detail::kPmeAutoPairThreshold);
      }
    }
    // Cross-rank consensus on want_pme and grid dimensions K[0..2] (rank 0 decides).
    std::array<int, 3> consensus_K{0, 0, 0};
    bool use_consensus_K = false;
    if (is_distributed(g)) {
      double msg[4] = {0.0, 0.0, 0.0, 0.0};
      if (g.polar_comm->rank() == 0) {
        msg[0] = want_pme ? 1.0 : 0.0;
        if (want_pme && g.n_graphs == 1 && h_is_pbc[0]) {
          auto k0 = pme_detail::PmeGraph::choose_grid(g.cells[0], p.kspace_cutoff);
          msg[1] = static_cast<double>(k0[0]);
          msg[2] = static_cast<double>(k0[1]);
          msg[3] = static_cast<double>(k0[2]);
        }
      }
      g.polar_comm->allreduce_sum_host(msg, 4);
      want_pme = (msg[0] > 0.5);
      if (want_pme && msg[1] > 0.5) {
        consensus_K = {static_cast<int>(std::llround(msg[1])),
                       static_cast<int>(std::llround(msg[2])),
                       static_cast<int>(std::llround(msg[3]))};
        use_consensus_K = true;
      }
    }
    if (want_pme) {
      kg.use_pme = true;
      kg.volumes = ws.r1("ks:vol", g.n_graphs);
      kg.graph_is_pbc = ws.i1("ks:ispbc", g.n_graphs);
      kg.atom_offsets = ws.i1("ks:aoff", g.n_graphs + 1);
      kg.k_offsets_dev = ws.i1("ks:koff", g.n_graphs + 1);
      upload_into_1d(kg.volumes, g.volumes);
      upload_into_1d(kg.graph_is_pbc, h_is_pbc);
      upload_into_1d(kg.atom_offsets, h_own_aoff);
      upload_into_1d(kg.k_offsets_dev, kg.k_offsets);

      kg.pme = std::make_shared<PmeState>();
      kg.pme->graphs.resize(static_cast<std::size_t>(g.n_graphs));
      for (int b = 0; b < g.n_graphs; ++b) {
        if (!h_is_pbc[b]) continue;
        const int a0 = h_own_aoff[b];
        const int na = h_own_aoff[b + 1] - a0;
        kg.pme->graphs[b].init(a0, na, g.cells[b], g.rcells[b], g.volumes[b], p.kspace_cutoff,
                               (use_consensus_K && b == 0) ? &consensus_K : nullptr);
      }
      update_kspace_trig(kg, g);
      return kg;
    }
  }
#endif

  for (int b = 0; b < g.n_graphs; ++b) {
    kg.k_offsets[b] = static_cast<int>(hk_graph.size());
    if (!h_is_pbc[b]) continue;

    const auto& cell = g.cells[b];
    const auto& rcell = g.rcells[b];
    int nmax[3] = {1, 1, 1};
    for (int d = 0; d < 3; ++d) {
      const double a0 = cell[3 * d + 0], a1 = cell[3 * d + 1], a2 = cell[3 * d + 2];
      const double norm = std::sqrt(a0 * a0 + a1 * a1 + a2 * a2);
      const double dot =
          (rcell[3 * d + 0] * a0 + rcell[3 * d + 1] * a1 + rcell[3 * d + 2] * a2) / norm;
      nmax[d] = static_cast<int>(std::ceil(p.kspace_cutoff / std::fabs(dot))) + 1;
    }

    auto try_push = [&](int n1, int n2, int n3) {
      const double kx = n1 * rcell[0] + n2 * rcell[3] + n3 * rcell[6];
      const double ky = n1 * rcell[1] + n2 * rcell[4] + n3 * rcell[7];
      const double kz = n1 * rcell[2] + n2 * rcell[5] + n3 * rcell[8];
      const double k2 = kx * kx + ky * ky + kz * kz;
      if (k2 <= kcut2 && k2 > 0.0) {
        hk_vecs.push_back(kx);
        hk_vecs.push_back(ky);
        hk_vecs.push_back(kz);
        hk_norm2.push_back(k2);
        hk_graph.push_back(b);
      }
    };

    for (int n3 = 1; n3 < nmax[2]; ++n3) try_push(0, 0, n3);
    for (int n2 = 1; n2 < nmax[1]; ++n2)
      for (int n3 = -nmax[2]; n3 < nmax[2]; ++n3) try_push(0, n2, n3);
    for (int n1 = 1; n1 < nmax[0]; ++n1)
      for (int n2 = -nmax[1]; n2 < nmax[1]; ++n2)
        for (int n3 = -nmax[2]; n3 < nmax[2]; ++n3) try_push(n1, n2, n3);
  }
  kg.k_offsets[g.n_graphs] = static_cast<int>(hk_graph.size());
  kg.n_k = static_cast<int>(hk_graph.size());

  kg.k_vecs = ws.r2("ks:kvecs", kg.n_k, 3);
  kg.k_norm2 = ws.r1("ks:knorm2", kg.n_k);
  kg.k_graph = ws.i1("ks:kgraph", kg.n_k);
  kg.volumes = ws.r1("ks:vol", g.n_graphs);
  kg.graph_is_pbc = ws.i1("ks:ispbc", g.n_graphs);
  kg.atom_offsets = ws.i1("ks:aoff", g.n_graphs + 1);
  kg.k_offsets_dev = ws.i1("ks:koff", g.n_graphs + 1);

  upload_into_2d(kg.k_vecs, hk_vecs, kg.n_k, 3);
  upload_into_1d(kg.k_norm2, hk_norm2);
  upload_into_1d(kg.k_graph, hk_graph);
  upload_into_1d(kg.volumes, g.volumes);
  upload_into_1d(kg.graph_is_pbc, h_is_pbc);
  upload_into_1d(kg.atom_offsets, h_own_aoff);
  upload_into_1d(kg.k_offsets_dev, kg.k_offsets);

  // Precompute per-k Gaussian factors and (k, atom) cos/sin table ONCE per eval!
  const int n_sig = static_cast<int>(p.field_feature_widths.size());
  if (n_sig > 8) throw std::runtime_error("PolarMACE supports at most 8 field_feature_widths");
  kg.ed = ws.r1("ks:ed", kg.n_k);
  kg.es = ws.r2("ks:es", kg.n_k, n_sig);

  if (kg.n_k > 0) {
    const double half_sd2 = 0.5 * p.atomic_multipoles_smearing_width * p.atomic_multipoles_smearing_width;
    double half_sr2[8] = {};
    for (int s = 0; s < n_sig; ++s) half_sr2[s] = 0.5 * p.field_feature_widths[s] * p.field_feature_widths[s];
    auto kn2 = kg.k_norm2;
    auto ed = kg.ed;
    auto es = kg.es;
    Kokkos::parallel_for(
        "mp::ks_gauss", RangePolicy(0, kg.n_k), KOKKOS_LAMBDA(const int ki) {
          const double k2 = kn2(ki);
          ed(ki) = Kokkos::exp(-half_sd2 * k2);
          for (int s = 0; s < n_sig; ++s) es(ki, s) = Kokkos::exp(-half_sr2[s] * k2);
        });

    std::vector<int> h_poff(g.n_graphs + 1, 0);
    int64_t total_p = 0;
    for (int b = 0; b < g.n_graphs; ++b) {
      h_poff[b] = static_cast<int>(total_p);
      total_p += int64_t(kg.k_offsets[b + 1] - kg.k_offsets[b]) *
                 int64_t(h_own_aoff[b + 1] - h_own_aoff[b]);
    }
    h_poff[g.n_graphs] = static_cast<int>(total_p);

    const bool dist = is_distributed(g);
    const int64_t check_p = dist ? (int64_t(kg.n_k) * int64_t(g.polar_comm->global_n_atoms())) : total_p;
    if ((dist && kg.n_k > 0) || (check_p > 0 && check_p <= kMaxCachedTrigPairs)) {
      kg.has_cached_trig = true;
      kg.total_pairs = static_cast<int>(total_p);
      kg.pair_offsets_host = h_poff;
      kg.pair_offsets = ws.i1("ks:poff", g.n_graphs + 1);
      upload_into_1d(kg.pair_offsets, h_poff);
      kg.cos_kr = ws.r1("ks:cos", std::max(kg.total_pairs, 1));
      kg.sin_kr = ws.r1("ks:sin", std::max(kg.total_pairs, 1));
      update_kspace_trig(kg, g);
    }
  }
  return kg;
}

void update_kspace_trig(KSpaceGeometry& kg, const BatchedGraph& g) {
#if defined(MACE_POLAR_HAVE_FFT)
  if (kg.use_pme && kg.pme) {
    for (auto& pg : kg.pme->graphs) {
      if (pg.active) pg.update_splines(g.positions);
    }
    return;
  }
#endif
  if (!kg.has_cached_trig || kg.n_k <= 0) return;
  auto k_vecs = kg.k_vecs;
  auto k_graph = kg.k_graph;
  auto koff = kg.k_offsets_dev;
  auto aoff = kg.atom_offsets;
  auto poff = kg.pair_offsets;
  auto pos = g.positions;
  auto cos_kr = kg.cos_kr;
  auto sin_kr = kg.sin_kr;

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  Kokkos::parallel_for(
      "mp::ks_trig_cpu", RangePolicy(0, kg.n_k), KOKKOS_LAMBDA(const int ki) {
        const int b = k_graph(ki);
        const int a0 = aoff(b), a1 = aoff(b + 1);
        const int na = a1 - a0;
        const int base = poff(b) + (ki - koff(b)) * na;
        const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
        Real* __restrict__ cp = cos_kr.data() + base;
        Real* __restrict__ sp = sin_kr.data() + base;
#if defined(_OPENMP)
#pragma omp simd
#endif
        for (int al = 0; al < na; ++al) {
          const int i = a0 + al;
          const double ph = kx * static_cast<double>(pos(i, 0)) +
                            ky * static_cast<double>(pos(i, 1)) +
                            kz * static_cast<double>(pos(i, 2));
          cp[al] = static_cast<Real>(std::cos(ph));
          sp[al] = static_cast<Real>(std::sin(ph));
        }
      });
#else
  // Team-parallel over k-vectors, threads across atoms in graph b -> 100% coalesced!
  Kokkos::parallel_for(
      "mp::ks_trig", TeamPolicy(kg.n_k, kTeamSize),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int ki = team.league_rank();
        const int b = k_graph(ki);
        const int a0 = aoff(b), a1 = aoff(b + 1);
        const int na = a1 - a0;
        const int base = poff(b) + (ki - koff(b)) * na;
        const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na), [&](const int al) {
          const int i = a0 + al;
          const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
          cos_kr(base + al) = Kokkos::cos(ph);
          sin_kr(base + al) = Kokkos::sin(ph);
        });
      });
#endif
}

bool try_update_kspace_cell(KSpaceGeometry& kg, const BatchedGraph& g, const PolarParams& p) {
#if defined(MACE_POLAR_HAVE_FFT)
  bool ok = (kg.use_pme && kg.pme && kg.n_graphs == g.n_graphs &&
             static_cast<int>(kg.pme->graphs.size()) == g.n_graphs);
  if (ok) {
    for (int b = 0; b < g.n_graphs; ++b) {
      const bool p0 = g.pbcs[b][0] != 0, p1 = g.pbcs[b][1] != 0, p2 = g.pbcs[b][2] != 0;
      const bool all_pbc = (p0 && p1 && p2);
      if ((p0 || p1 || p2) && !all_pbc) { ok = false; break; }
      auto& pg = kg.pme->graphs[b];
      if (all_pbc != pg.active) { ok = false; break; }
      if (!all_pbc) continue;
      if (g.volumes[b] <= 1e-12) { ok = false; break; }
      if (!pg.grid_valid_for_cell(g.cells[b], p.kspace_cutoff)) { ok = false; break; }
    }
  }
  if (is_distributed(g)) {
    double fail = ok ? 0.0 : 1.0;
    g.polar_comm->allreduce_sum_host(&fail, 1);
    if (fail > 0.5) return false;
  } else if (!ok) {
    return false;
  }
  std::vector<int> h_own_aoff(g.n_graphs + 1, 0);
  for (int b = 0; b < g.n_graphs; ++b) {
    const int a0 = g.atom_offsets[b];
    const int na = polar_owned_count(g, b);
    h_own_aoff[b] = a0;
    h_own_aoff[b + 1] = a0 + na;
    auto& pg = kg.pme->graphs[b];
    if (pg.active) {
      pg.update_atoms(a0, na);
      pg.update_cell(g.rcells[b], g.volumes[b], p.kspace_cutoff);
    }
  }
  upload_into_1d(kg.atom_offsets, h_own_aoff);
  upload_into_1d(kg.volumes, g.volumes);
  update_kspace_trig(kg, g);
  return true;
#else
  (void)kg;
  (void)g;
  (void)p;
  return false;
#endif
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Features: Forward
// -----------------------------------------------------------------------------
void gto_features_fwd(Workspace& ws, RView2D out_feat, RView2D q, const BatchedGraph& g,
                      const KSpaceGeometry& kg, const PolarParams& p, int cache_slot) {
  if (out_feat.extent(0) > 0) Kokkos::deep_copy(ExecSpace(), out_feat, Real(0));
  const int N = g.n_atoms;
  const int NP = (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < N) ? g.n_local : N;
  if (NP == 0 && !is_distributed(g)) return;

  const int n_sig = static_cast<int>(p.field_feature_widths.size());
  if (n_sig > 8) throw std::runtime_error("gto_features_fwd supports up to 8 feature widths");
  if (p.atomic_multipoles_max_l != 1 || p.field_feature_max_l != 1)
    throw std::runtime_error("gto_features_fwd currently implements max_l = 1");

  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_features_offset;
  const bool field_si = p.field_si;

  double tot_w[8] = {};
  double c1_arr[8] = {};
  for (int s = 0; s < n_sig; ++s) {
    const double sr = p.field_feature_widths[s];
    tot_w[s] = std::sqrt(0.5 * (sig_d * sig_d + sr * sr));
    c1_arr[s] = kPiSqrt1_5 * sr;
  }

  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto feat_si_c = p.d_features_self_constants;

  if (kg.any_open && NP > 0) {
    Kokkos::parallel_for(
        "mp::rs_feat_fwd", RangePolicy(0, NP), KOKKOS_LAMBDA(const int j) {
          const int b = batch(j);
          if (is_pbc(b)) return;
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const double rj0 = pos(j, 0), rj1 = pos(j, 1), rj2 = pos(j, 2);
          double phi[4][8];
          for (int bv = 0; bv < 4; ++bv)
            for (int s = 0; s < n_sig; ++s) phi[bv][s] = 0.0;

          const double inv_off = 1.0 / off;
          for (int i = a0; i < a1; ++i) {
            if (i == j) continue;
            const double ci1 = q(i, 3) * inv_off;
            const double ci2 = q(i, 1) * inv_off;
            const double ci3 = q(i, 2) * inv_off;
            const double ci0 = q(i, 0) - (ci1 + ci2 + ci3);
            const double ci[4] = {ci0, ci1, ci2, ci3};

            const double dx0 = pos(i, 0) - rj0;
            const double dy0 = pos(i, 1) - rj1;
            const double dz0 = pos(i, 2) - rj2;

            for (int av = 0; av < 4; ++av) {
              const double ax = dx0 + (av == 1 ? off : 0.0);
              const double ay = dy0 + (av == 2 ? off : 0.0);
              const double az = dz0 + (av == 3 ? off : 0.0);
              const double qa = ci[av];
              for (int bv = 0; bv < 4; ++bv) {
                const double rx = ax - (bv == 1 ? off : 0.0);
                const double ry = ay - (bv == 2 ? off : 0.0);
                const double rz = az - (bv == 3 ? off : 0.0);
                const double d = Kokkos::sqrt(rx * rx + ry * ry + rz * rz);
                for (int s = 0; s < n_sig; ++s) phi[bv][s] += qa * smooth_inv_r(d, tot_w[s]);
              }
            }
          }

          for (int s = 0; s < n_sig; ++s) {
            const double p0 = kCoulombPref * phi[0][s];
            const double px = kCoulombPref * phi[1][s];
            const double py = kCoulombPref * phi[2][s];
            const double pz = kCoulombPref * phi[3][s];
            out_feat(j, s) = kTwoSqrtPi * p0;
            const double l1f = c1_arr[s] * inv_off;
            out_feat(j, n_sig + s * 3 + 0) = l1f * (py - p0);
            out_feat(j, n_sig + s * 3 + 1) = l1f * (pz - p0);
            out_feat(j, n_sig + s * 3 + 2) = l1f * (px - p0);
          }

          if (field_si) {
            for (int s = 0; s < n_sig; ++s) {
              out_feat(j, s) += feat_si_c(s) * q(j, 0);
              for (int m = 0; m < 3; ++m)
                out_feat(j, n_sig + s * 3 + m) += feat_si_c(n_sig + s * 3 + m) * q(j, 1 + m);
            }
          }
        });
  }

  if (kg.any_pbc) {
#if defined(MACE_POLAR_HAVE_FFT)
    if (kg.use_pme && kg.pme) {
      for (int b = 0; b < g.n_graphs; ++b) {
        auto& pg = kg.pme->graphs[b];
        if (!pg.active || (pg.na == 0 && !is_distributed(g))) continue;
        pg.spread_and_rfft(q, 0, 1, 1.0, 1.0, pg.spec_q, g.polar_comm, /*do_allreduce=*/true);
        pg.energy_spec_gen = 0;
        if (pg.na == 0) continue;
        if (cache_slot >= 0) {
          Kokkos::deep_copy(ExecSpace(), pg.get_or_alloc_slot(cache_slot), pg.spec_q);
          pg.cached_spec_gen[cache_slot] = pg.spec_gen;
        }
        for (int s = 0; s < n_sig; ++s) {
          const double sr = p.field_feature_widths[s];
          const double half_sig2 = 0.5 * (sig_d * sig_d + sr * sr);
          pg.convolve_and_irfft_feat(half_sig2);
          pg.interp_features_fwd(out_feat, n_sig, s, c1_arr[s]);
        }
        if (!field_si) {
          const int a0_l = pg.a0;
          Kokkos::parallel_for(
              "mp::pme_feat_sub_si", RangePolicy(0, pg.na), KOKKOS_LAMBDA(const int al) {
                const int i = a0_l + al;
                for (int s = 0; s < n_sig; ++s) {
                  out_feat(i, s) -= feat_si_c(s) * q(i, 0);
                  out_feat(i, n_sig + s * 3 + 0) -= feat_si_c(n_sig + s * 3 + 0) * q(i, 1);
                  out_feat(i, n_sig + s * 3 + 1) -= feat_si_c(n_sig + s * 3 + 1) * q(i, 2);
                  out_feat(i, n_sig + s * 3 + 2) -= feat_si_c(n_sig + s * 3 + 2) * q(i, 3);
                }
              });
        }
      }
      return;
    }
#endif
    const int n_k = kg.n_k;
    auto k_vecs = kg.k_vecs;
    auto k_norm2 = kg.k_norm2;
    auto k_graph = kg.k_graph;
    auto volumes = kg.volumes;
    auto koff = kg.k_offsets_dev;
    auto ed_v = kg.ed;
    auto es_v = kg.es;
    const bool cached = kg.has_cached_trig;
    auto poff = kg.pair_offsets;
    auto cos_kr = kg.cos_kr;
    auto sin_kr = kg.sin_kr;

    if (cached && n_k > 0) {
      // Fast BLAS GEMM path: 100% coalesced C/S matmuls per periodic graph!
      const int fdim = 4 * n_sig;
      int max_nk = 0;
      for (int b = 0; b < g.n_graphs; ++b) {
        if (g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])
          max_nk = std::max(max_nk, kg.k_offsets[b + 1] - kg.k_offsets[b]);
      }
      RView2D Qc = ws.r2("ks:f_qc", std::max(max_nk, 1), 4);
      RView2D Qs = ws.r2("ks:f_qs", std::max(max_nk, 1), 4);
      RView2D Ac = ws.r2("ks:f_ac", std::max(max_nk, 1), fdim);
      RView2D As = ws.r2("ks:f_as", std::max(max_nk, 1), fdim);

      for (int b = 0; b < g.n_graphs; ++b) {
        if (!(g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])) continue;
        const int a0 = g.atom_offsets[b];
        const int na = polar_owned_count(g, b);
        const int a1 = a0 + na;
        const int k0 = kg.k_offsets[b], k1 = kg.k_offsets[b + 1];
        const int nk = k1 - k0;
        if (na == 0 && !is_distributed(g)) continue;

        if (nk > 0) {
          auto Qc_sub = Kokkos::subview(Qc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Qs_sub = Kokkos::subview(Qs, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Ac_sub = Kokkos::subview(Ac, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto As_sub = Kokkos::subview(As, Kokkos::make_pair(0, nk), Kokkos::ALL);
          if (na > 0) {
            const int pb = kg.pair_offsets_host[b];
            RView2D C_mat(cos_kr.data() + pb, nk, na);
            RView2D S_mat(sin_kr.data() + pb, nk, na);
            auto Q_sub = Kokkos::subview(q, Kokkos::make_pair(a0, a1), Kokkos::ALL);
            gemm_real(Qc_sub, C_mat, Q_sub, Real(1), Real(0), false, false);
            gemm_real(Qs_sub, S_mat, Q_sub, Real(1), Real(0), false, false);
          } else {
            Kokkos::deep_copy(ExecSpace(), Qc_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Qs_sub, Real(0));
          }
          if (is_distributed(g)) {
            allreduce_rview_sum(g.polar_comm, Qc, nk, 4);
            allreduce_rview_sum(g.polar_comm, Qs, nk, 4);
          }
          if (na == 0) continue;

          const int pb = kg.pair_offsets_host[b];
          RView2D C_mat(cos_kr.data() + pb, nk, na);
          RView2D S_mat(sin_kr.data() + pb, nk, na);
          auto out_sub = Kokkos::subview(out_feat, Kokkos::make_pair(a0, a1), Kokkos::ALL);

          const double pref = 2.0 * kFieldConst / g.volumes[b];
          Kokkos::parallel_for(
              "mp::ks_feat_kmat", RangePolicy(0, nk), KOKKOS_LAMBDA(const int kl) {
                const int ki = k0 + kl;
                const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
                const double ed = ed_v(ki);
                const double rr = ed * (Qc_sub(kl, 0) - (ky * Qs_sub(kl, 1) + kz * Qs_sub(kl, 2) + kx * Qs_sub(kl, 3)));
                const double ri = ed * (-Qs_sub(kl, 0) - (ky * Qc_sub(kl, 1) + kz * Qc_sub(kl, 2) + kx * Qc_sub(kl, 3)));
                const double inv_k2 = pref / k_norm2(ki);
                for (int s = 0; s < n_sig; ++s) {
                  const double wk = inv_k2 * es_v(ki, s);
                  const double w0 = wk * kTwoSqrtPi;
                  Ac_sub(kl, s) = w0 * rr;
                  As_sub(kl, s) = -w0 * ri;
                  const double w1 = -wk * c1_arr[s];
                  const double a_c = w1 * ri;
                  const double a_s = w1 * rr;
                  Ac_sub(kl, n_sig + s * 3 + 0) = a_c * ky;
                  Ac_sub(kl, n_sig + s * 3 + 1) = a_c * kz;
                  Ac_sub(kl, n_sig + s * 3 + 2) = a_c * kx;
                  As_sub(kl, n_sig + s * 3 + 0) = a_s * ky;
                  As_sub(kl, n_sig + s * 3 + 1) = a_s * kz;
                  As_sub(kl, n_sig + s * 3 + 2) = a_s * kx;
                }
              });

          gemm_real(out_sub, C_mat, Ac_sub, Real(1), Real(0), true, false);
          gemm_real(out_sub, S_mat, As_sub, Real(1), Real(1), true, false);
        }

        if (!field_si) {
          Kokkos::parallel_for(
              "mp::ks_feat_sub_si", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                const int i = a0 + al;
                for (int s = 0; s < n_sig; ++s) {
                  out_feat(i, s) -= feat_si_c(s) * q(i, 0);
                  out_feat(i, n_sig + s * 3 + 0) -= feat_si_c(n_sig + s * 3 + 0) * q(i, 1);
                  out_feat(i, n_sig + s * 3 + 1) -= feat_si_c(n_sig + s * 3 + 1) * q(i, 2);
                  out_feat(i, n_sig + s * 3 + 2) -= feat_si_c(n_sig + s * 3 + 2) * q(i, 3);
                }
              });
        }
      }
      return;
    }

    RView2D tilde_rho = ws.r2("ks:trho", std::max(n_k, 1), 2);

    // Step 2a: team-parallel density assembly per k-vector (only when n_k > 0)
    if (n_k > 0) Kokkos::parallel_for(
        "mp::ks_rho_fwd", TeamPolicy(n_k, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int ki = team.league_rank();
          const int b = k_graph(ki);
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const int na = a1 - a0;
          const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
          const int base = cached ? (poff(b) + (ki - koff(b)) * na) : 0;

          Sum8 cs_sum;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, na),
              [&](const int al, Sum8& acc) {
                const int i = a0 + al;
                double cs, sn;
                if (cached) {
                  cs = cos_kr(base + al);
                  sn = sin_kr(base + al);
                } else {
                  const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }
                acc.v[0] += q(i, 0) * cs; acc.v[1] += q(i, 0) * sn;
                acc.v[2] += q(i, 1) * cs; acc.v[3] += q(i, 1) * sn;
                acc.v[4] += q(i, 2) * cs; acc.v[5] += q(i, 2) * sn;
                acc.v[6] += q(i, 3) * cs; acc.v[7] += q(i, 3) * sn;
              },
              cs_sum);

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const double ed = ed_v(ki);
            tilde_rho(ki, 0) = ed * (cs_sum.v[0] - (ky * cs_sum.v[3] + kz * cs_sum.v[5] + kx * cs_sum.v[7]));
            tilde_rho(ki, 1) = ed * (-cs_sum.v[1] - (ky * cs_sum.v[2] + kz * cs_sum.v[4] + kx * cs_sum.v[6]));
          });
        });

    // Step 2b: team-parallel projection per atom (all SMs active!)
    if (NP > 0)
    Kokkos::parallel_for(
        "mp::ks_feat_proj", TeamPolicy(NP, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int i = team.league_rank();
          const int b = batch(i);
          if (!is_pbc(b)) return;
          const int k0 = koff(b), k1 = koff(b + 1);
          const int nk = k1 - k0;
          const int a0 = aoff(b);
          const int na = aoff(b + 1) - a0;
          const int al = i - a0;
          const int pb = cached ? poff(b) : 0;
          const double rx = pos(i, 0), ry = pos(i, 1), rz = pos(i, 2);
          const double pref = 2.0 * kFieldConst / volumes(b);

          // Reduce up to n_sig * 4 <= 8 (for n_sig=2) values per team!
          // Loop over radial widths s (typically n_sig = 2) cleanly using Sum8 for n_sig <= 2.
          for (int s = 0; s < n_sig; ++s) {
            Sum6 fsum;  // [f0, f1_y, f1_z, f1_x, 0, 0]
            const double c1s = c1_arr[s];
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, nk),
                [&](const int kl, Sum6& acc) {
                  const int ki = k0 + kl;
                  const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
                  double cs, sn;
                  if (cached) {
                    cs = cos_kr(pb + kl * na + al);
                    sn = sin_kr(pb + kl * na + al);
                  } else {
                    const double ph = kx * rx + ky * ry + kz * rz;
                    cs = Kokkos::cos(ph);
                    sn = Kokkos::sin(ph);
                  }
                  const double rr = tilde_rho(ki, 0);
                  const double ri = tilde_rho(ki, 1);
                  const double wk = (pref / k_norm2(ki)) * es_v(ki, s);
                  const double re_proj = rr * cs - ri * sn;
                  const double im_proj = ri * cs + rr * sn;
                  acc.v[0] += wk * kTwoSqrtPi * re_proj;
                  const double c1e = -wk * c1s * im_proj;
                  acc.v[1] += c1e * ky;
                  acc.v[2] += c1e * kz;
                  acc.v[3] += c1e * kx;
                },
                fsum);

            Kokkos::single(Kokkos::PerTeam(team), [&]() {
              out_feat(i, s) = fsum.v[0] - (field_si ? 0.0 : feat_si_c(s) * q(i, 0));
              out_feat(i, n_sig + s * 3 + 0) =
                  fsum.v[1] - (field_si ? 0.0 : feat_si_c(n_sig + s * 3 + 0) * q(i, 1));
              out_feat(i, n_sig + s * 3 + 1) =
                  fsum.v[2] - (field_si ? 0.0 : feat_si_c(n_sig + s * 3 + 1) * q(i, 2));
              out_feat(i, n_sig + s * 3 + 2) =
                  fsum.v[3] - (field_si ? 0.0 : feat_si_c(n_sig + s * 3 + 2) * q(i, 3));
            });
          }
        });
  }
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Features: Exact Analytic Backward
// -----------------------------------------------------------------------------
void gto_features_bwd(Workspace& ws, RView2D d_q, RView2D d_pos, RView2D d_strain, RView2D d_feat,
                      RView2D q, const BatchedGraph& g, const KSpaceGeometry& kg,
                      const PolarParams& p, int cache_slot) {
  const int N = g.n_atoms;
  const int NP = (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < N) ? g.n_local : N;
  if (NP == 0 && !is_distributed(g)) return;

  const int n_sig = static_cast<int>(p.field_feature_widths.size());
  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_features_offset;
  const bool field_si = p.field_si;

  double sig_r[8] = {};
  double tot_w[8] = {};
  double c1_arr[8] = {};
  for (int s = 0; s < n_sig; ++s) {
    sig_r[s] = p.field_feature_widths[s];
    tot_w[s] = std::sqrt(0.5 * (sig_d * sig_d + sig_r[s] * sig_r[s]));
    c1_arr[s] = kPiSqrt1_5 * sig_r[s];
  }

  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto feat_si_c = p.d_features_self_constants;

  if (kg.any_open && NP > 0) {
    // 100% atomic-free backward: thread j accumulates both its receiver (i -> j) and sender (j -> i)
    // force terms plus its own d_q(j) using the exact same R_{ab} = (r_i + e_a) - (r_j + e_b) distances,
    // with fused smooth_inv_r_vd (1 erf/exp) and diagonal av == bv factoring (13 distances vs 16).
    Kokkos::parallel_for(
        "mp::rs_feat_bwd", RangePolicy(0, NP), KOKKOS_LAMBDA(const int j) {
          const int b = batch(j);
          if (is_pbc(b)) return;
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const double inv_off = 1.0 / off;

          const double cj1 = q(j, 3) * inv_off;
          const double cj2 = q(j, 1) * inv_off;
          const double cj3 = q(j, 2) * inv_off;
          const double cj0 = q(j, 0) - (cj1 + cj2 + cj3);
          const double cj[4] = {cj0, cj1, cj2, cj3};

          double dphi_j[4][8];
          for (int s = 0; s < n_sig; ++s) {
            const double df0 = d_feat(j, s);
            const double dfy = d_feat(j, n_sig + s * 3 + 0);
            const double dfz = d_feat(j, n_sig + s * 3 + 1);
            const double dfx = d_feat(j, n_sig + s * 3 + 2);
            const double l1f = kCoulombPref * c1_arr[s] * inv_off;
            dphi_j[1][s] = l1f * dfx;
            dphi_j[2][s] = l1f * dfy;
            dphi_j[3][s] = l1f * dfz;
            dphi_j[0][s] = kCoulombPref * kTwoSqrtPi * df0 - (dphi_j[1][s] + dphi_j[2][s] + dphi_j[3][s]);
          }

          const double rj0 = pos(j, 0), rj1 = pos(j, 1), rj2 = pos(j, 2);
          double dcj[4] = {0.0, 0.0, 0.0, 0.0};
          double drj0 = 0.0, drj1 = 0.0, drj2 = 0.0;

          for (int i = a0; i < a1; ++i) {
            if (i == j) continue;
            const double ci1 = q(i, 3) * inv_off;
            const double ci2 = q(i, 1) * inv_off;
            const double ci3 = q(i, 2) * inv_off;
            const double ci0 = q(i, 0) - (ci1 + ci2 + ci3);
            const double ci[4] = {ci0, ci1, ci2, ci3};

            double dphi_i[4][8];
            for (int s = 0; s < n_sig; ++s) {
              const double df0 = d_feat(i, s);
              const double dfy = d_feat(i, n_sig + s * 3 + 0);
              const double dfz = d_feat(i, n_sig + s * 3 + 1);
              const double dfx = d_feat(i, n_sig + s * 3 + 2);
              const double l1f = kCoulombPref * c1_arr[s] * inv_off;
              dphi_i[1][s] = l1f * dfx;
              dphi_i[2][s] = l1f * dfy;
              dphi_i[3][s] = l1f * dfz;
              dphi_i[0][s] = kCoulombPref * kTwoSqrtPi * df0 - (dphi_i[1][s] + dphi_i[2][s] + dphi_i[3][s]);
            }

            const double dx0 = pos(i, 0) - rj0;
            const double dy0 = pos(i, 1) - rj1;
            const double dz0 = pos(i, 2) - rj2;

            // Diagonal pairs av == bv (all 4 share displacement (dx0, dy0, dz0))
            {
              const double d = Kokkos::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
              const double inv_d = (d > 1e-15) ? (1.0 / d) : 0.0;
              double d_pair_dd = 0.0;
              for (int s = 0; s < n_sig; ++s) {
                double fv, dfv;
                smooth_inv_r_vd(d, tot_w[s], fv, dfv);
                double diag_w = 0.0;
                for (int a = 0; a < 4; ++a) {
                  dcj[a] += dphi_i[a][s] * fv;
                  diag_w += dphi_j[a][s] * ci[a] + dphi_i[a][s] * cj[a];
                }
                d_pair_dd += diag_w * dfv;
              }
              const double fac = d_pair_dd * inv_d;
              drj0 -= fac * dx0;
              drj1 -= fac * dy0;
              drj2 -= fac * dz0;
            }

            // Off-diagonal pairs av != bv
            for (int av = 0; av < 4; ++av) {
              const double ax = dx0 + (av == 1 ? off : 0.0);
              const double ay = dy0 + (av == 2 ? off : 0.0);
              const double az = dz0 + (av == 3 ? off : 0.0);
              const double qa = ci[av];
              for (int bv = 0; bv < 4; ++bv) {
                if (av == bv) continue;
                const double rx = ax - (bv == 1 ? off : 0.0);
                const double ry = ay - (bv == 2 ? off : 0.0);
                const double rz = az - (bv == 3 ? off : 0.0);
                const double d = Kokkos::sqrt(rx * rx + ry * ry + rz * rz);
                const double inv_d = (d > 1e-15) ? (1.0 / d) : 0.0;
                const double qb = cj[bv];
                double d_pair_dd = 0.0;
                for (int s = 0; s < n_sig; ++s) {
                  double fv, dfv;
                  smooth_inv_r_vd(d, tot_w[s], fv, dfv);
                  dcj[bv] += dphi_i[av][s] * fv;
                  d_pair_dd += (dphi_j[bv][s] * qa + dphi_i[av][s] * qb) * dfv;
                }
                const double fac = d_pair_dd * inv_d;
                drj0 -= fac * rx;
                drj1 -= fac * ry;
                drj2 -= fac * rz;
              }
            }
          }

          double dq0 = dcj[0];
          double dq1 = (dcj[2] - dcj[0]) * inv_off;
          double dq2 = (dcj[3] - dcj[0]) * inv_off;
          double dq3 = (dcj[1] - dcj[0]) * inv_off;
          if (field_si) {
            for (int s = 0; s < n_sig; ++s) {
              dq0 += d_feat(j, s) * feat_si_c(s);
              dq1 += d_feat(j, n_sig + s * 3 + 0) * feat_si_c(n_sig + s * 3 + 0);
              dq2 += d_feat(j, n_sig + s * 3 + 1) * feat_si_c(n_sig + s * 3 + 1);
              dq3 += d_feat(j, n_sig + s * 3 + 2) * feat_si_c(n_sig + s * 3 + 2);
            }
          }
          d_q(j, 0) += dq0;
          d_q(j, 1) += dq1;
          d_q(j, 2) += dq2;
          d_q(j, 3) += dq3;
          d_pos(j, 0) += drj0;
          d_pos(j, 1) += drj1;
          d_pos(j, 2) += drj2;
        });
  }

  if (kg.any_pbc) {
#if defined(MACE_POLAR_HAVE_FFT)
    if (kg.use_pme && kg.pme) {
      const bool dist = is_distributed(g);
      for (int b = 0; b < g.n_graphs; ++b) {
        auto& pg = kg.pme->graphs[b];
        if (!pg.active || (pg.na == 0 && !dist)) continue;
        const bool use_cached = pg.slot_valid(cache_slot);
        if (!use_cached) {
          pg.spread_and_rfft(q, 0, 1, 1.0, 1.0, pg.spec_q, g.polar_comm, /*do_allreduce=*/true);
          pg.energy_spec_gen = 0;
        }
        if (pg.na > 0) {
          auto sq_use = use_cached ? pg.cached_spec_q[cache_slot] : pg.spec_q;
          for (int s = 0; s < n_sig; ++s) {
            const double sig2_sum = sig_d * sig_d + sig_r[s] * sig_r[s];
            // Local D_r(k) (no MPI per s!): Re(D_r * Q_global^*) sums across ranks to exact strain!
            pg.spread_and_rfft(d_feat, s, n_sig + s * 3, kTwoSqrtPi, c1_arr[s], pg.spec_d,
                               nullptr, /*do_allreduce=*/false);
            pg.convolve_feat_bwd_step(sig2_sum, d_strain, b, s == 0, sq_use);
            pg.interp_bwd(d_feat, s, n_sig + s * 3, kTwoSqrtPi, c1_arr[s],
                          d_q, /*write_dq=*/false, d_pos, d_strain, b);
          }
          pg.irfft_spec_d_sum();
        } else {
          Kokkos::deep_copy(ExecSpace(), pg.grid, 0.0);
        }
        if (dist) {
          ExecSpace().fence();
          const std::size_t n_grid =
              static_cast<std::size_t>(pg.K[0]) * pg.K[1] * pg.K[2];
          g.polar_comm->allreduce_sum_device(pg.grid.data(), n_grid);
        }
        if (pg.na == 0) continue;
        pg.interp_bwd(q, 0, 1, 1.0, 1.0, d_q, /*write_dq=*/true, d_pos, d_strain, b);
        if (!field_si) {
          const int a0_l = pg.a0;
          Kokkos::parallel_for(
              "mp::pme_fbwd_sub_si", RangePolicy(0, pg.na), KOKKOS_LAMBDA(const int al) {
                const int i = a0_l + al;
                for (int s = 0; s < n_sig; ++s) {
                  d_q(i, 0) -= d_feat(i, s) * feat_si_c(s);
                  d_q(i, 1) -= d_feat(i, n_sig + s * 3 + 0) * feat_si_c(n_sig + s * 3 + 0);
                  d_q(i, 2) -= d_feat(i, n_sig + s * 3 + 1) * feat_si_c(n_sig + s * 3 + 1);
                  d_q(i, 3) -= d_feat(i, n_sig + s * 3 + 2) * feat_si_c(n_sig + s * 3 + 2);
                }
              });
        }
      }
      return;
    }
#endif
    const int n_k = kg.n_k;
    auto k_vecs = kg.k_vecs;
    auto k_norm2 = kg.k_norm2;
    auto k_graph = kg.k_graph;
    auto volumes = kg.volumes;
    auto koff = kg.k_offsets_dev;
    auto ed_v = kg.ed;
    auto es_v = kg.es;
    const bool cached = kg.has_cached_trig;
    auto poff = kg.pair_offsets;
    auto cos_kr = kg.cos_kr;
    auto sin_kr = kg.sin_kr;

    if (cached && n_k > 0) {
      const int fdim = 4 * n_sig;
      const int gcols = 10 + 9 * n_sig;
      int max_nk = 0, max_na = 0;
      for (int b = 0; b < g.n_graphs; ++b) {
        if (g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2]) {
          max_nk = std::max(max_nk, kg.k_offsets[b + 1] - kg.k_offsets[b]);
          max_na = std::max(max_na, polar_owned_count(g, b));
        }
      }
      RView2D Qc = ws.r2("ks:bf_qc", std::max(max_nk, 1), 4);
      RView2D Qs = ws.r2("ks:bf_qs", std::max(max_nk, 1), 4);
      RView2D Dc = ws.r2("ks:bf_dc", std::max(max_nk, 1), fdim);
      RView2D Ds = ws.r2("ks:bf_ds", std::max(max_nk, 1), fdim);
      RView2D Bc = ws.r2("ks:bf_bc", std::max(max_nk, 1), gcols);
      RView2D Bs = ws.r2("ks:bf_bs", std::max(max_nk, 1), gcols);
      RView2D G = ws.r2("ks:bf_g", std::max(max_na, 1), gcols);

      for (int b = 0; b < g.n_graphs; ++b) {
        if (!(g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])) continue;
        const int a0 = g.atom_offsets[b];
        const int na = polar_owned_count(g, b);
        const int a1 = a0 + na;
        const int k0 = kg.k_offsets[b], k1 = kg.k_offsets[b + 1];
        const int nk = k1 - k0;
        if (na == 0 && !is_distributed(g)) continue;

        if (nk > 0) {
          auto Qc_sub = Kokkos::subview(Qc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Qs_sub = Kokkos::subview(Qs, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Dc_sub = Kokkos::subview(Dc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Ds_sub = Kokkos::subview(Ds, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Bc_sub = Kokkos::subview(Bc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Bs_sub = Kokkos::subview(Bs, Kokkos::make_pair(0, nk), Kokkos::ALL);

          if (na > 0) {
            const int pb = kg.pair_offsets_host[b];
            RView2D C_mat(cos_kr.data() + pb, nk, na);
            RView2D S_mat(sin_kr.data() + pb, nk, na);
            auto Q_sub = Kokkos::subview(q, Kokkos::make_pair(a0, a1), Kokkos::ALL);
            auto Df_sub = Kokkos::subview(d_feat, Kokkos::make_pair(a0, a1), Kokkos::ALL);
            gemm_real(Qc_sub, C_mat, Q_sub, Real(1), Real(0), false, false);
            gemm_real(Qs_sub, S_mat, Q_sub, Real(1), Real(0), false, false);
            gemm_real(Dc_sub, C_mat, Df_sub, Real(1), Real(0), false, false);
            gemm_real(Ds_sub, S_mat, Df_sub, Real(1), Real(0), false, false);
          } else {
            Kokkos::deep_copy(ExecSpace(), Qc_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Qs_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Dc_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Ds_sub, Real(0));
          }
          if (is_distributed(g)) {
            allreduce_rview_sum(g.polar_comm, Qc, nk, 4);
            allreduce_rview_sum(g.polar_comm, Qs, nk, 4);
            allreduce_rview_sum(g.polar_comm, Dc, nk, fdim);
            allreduce_rview_sum(g.polar_comm, Ds, nk, fdim);
          }
          if (na == 0) continue;

          const int pb = kg.pair_offsets_host[b];
          RView2D C_mat(cos_kr.data() + pb, nk, na);
          RView2D S_mat(sin_kr.data() + pb, nk, na);
          auto G_sub = Kokkos::subview(G, Kokkos::make_pair(0, na), Kokkos::ALL);
          const double share = kspace_rank_share(g, na);

          const double vol = g.volumes[b];
          const double pref = 2.0 * kFieldConst / vol;
          const double sd2 = sig_d * sig_d;

          // Parallel strain reduction + build Bc/Bs[nk, 10 + 9*n_sig]
          auto ks_fbwd_body = KOKKOS_LAMBDA(const int kl, Sum6& acc) {
            const int ki = k0 + kl;
            const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
            const double k2 = k_norm2(ki);
            const double inv_k2 = 1.0 / k2;
            const double ed = ed_v(ki);
            const double wk = pref * inv_k2;

            const double c0 = Qc_sub(kl, 0), s0 = Qs_sub(kl, 0);
            const double c1 = Qc_sub(kl, 1), s1 = Qs_sub(kl, 1);
            const double c2 = Qc_sub(kl, 2), s2 = Qs_sub(kl, 2);
            const double c3 = Qc_sub(kl, 3), s3 = Qs_sub(kl, 3);
            const double rr = ed * (c0 - (ky * s1 + kz * s2 + kx * s3));
            const double ri = ed * (-s0 - (ky * c1 + kz * c2 + kx * c3));

            double d_rr = 0.0, d_ri = 0.0;
            double d_kx = 0.0, d_ky = 0.0, d_kz = 0.0;
            double total_val_k = 0.0;

            const double kxx = kx * kx, kyy = ky * ky, kzz = kz * kz;
            const double kxy = kx * ky, kxz = kx * kz, kyz = ky * kz;

            for (int s = 0; s < n_sig; ++s) {
              const double es = es_v(ki, s);
              const double sr2 = sig_r[s] * sig_r[s];
              const double a0s = wk * kTwoSqrtPi * es;
              const double df0c = Dc_sub(kl, s), df0s = Ds_sub(kl, s);
              const double val0 = a0s * (rr * df0c - ri * df0s);
              total_val_k += val0;
              d_rr += a0s * df0c;
              d_ri -= a0s * df0s;
              const double dk_es0 = -sr2 * val0;
              d_kx += dk_es0 * kx;
              d_ky += dk_es0 * ky;
              d_kz += dk_es0 * kz;

              const double a1s = -wk * c1_arr[s] * es;
              const double kperm[3] = {ky, kz, kx};
              double val1_s = 0.0;
              for (int m = 0; m < 3; ++m) {
                const double dc = Dc_sub(kl, n_sig + s * 3 + m);
                const double ds = Ds_sub(kl, n_sig + s * 3 + m);
                const double comb = ri * dc + rr * ds;
                const double term = a1s * kperm[m] * comb;
                val1_s += term;
                d_ri += a1s * kperm[m] * dc;
                d_rr += a1s * kperm[m] * ds;
                const double dk_lin = a1s * comb;
                if (m == 0) d_ky += dk_lin;
                else if (m == 1) d_kz += dk_lin;
                else d_kx += dk_lin;
              }
              total_val_k += val1_s;
              const double dk_es1 = -sr2 * val1_s;
              d_kx += dk_es1 * kx;
              d_ky += dk_es1 * ky;
              d_kz += dk_es1 * kz;

              const int base = 10 + s * 9;
              const double c0p = -a0s * ri, s0p = -a0s * rr;
              Bc_sub(kl, base + 0) = c0p * kx;
              Bc_sub(kl, base + 1) = c0p * ky;
              Bc_sub(kl, base + 2) = c0p * kz;
              Bs_sub(kl, base + 0) = s0p * kx;
              Bs_sub(kl, base + 1) = s0p * ky;
              Bs_sub(kl, base + 2) = s0p * kz;

              const double c1p = a1s * rr, s1p = -a1s * ri;
              Bc_sub(kl, base + 3) = c1p * kxx;
              Bc_sub(kl, base + 4) = c1p * kyy;
              Bc_sub(kl, base + 5) = c1p * kzz;
              Bc_sub(kl, base + 6) = c1p * kxy;
              Bc_sub(kl, base + 7) = c1p * kxz;
              Bc_sub(kl, base + 8) = c1p * kyz;
              Bs_sub(kl, base + 3) = s1p * kxx;
              Bs_sub(kl, base + 4) = s1p * kyy;
              Bs_sub(kl, base + 5) = s1p * kzz;
              Bs_sub(kl, base + 6) = s1p * kxy;
              Bs_sub(kl, base + 7) = s1p * kxz;
              Bs_sub(kl, base + 8) = s1p * kyz;
            }

            const double dk_invk2 = -2.0 * inv_k2 * total_val_k;
            const double dk_ed = -sd2 * (d_rr * rr + d_ri * ri);
            const double drr = d_rr * ed;
            const double dri = d_ri * ed;
            d_kx += (dk_invk2 + dk_ed) * kx - drr * s3 - dri * c3;
            d_ky += (dk_invk2 + dk_ed) * ky - drr * s1 - dri * c1;
            d_kz += (dk_invk2 + dk_ed) * kz - drr * s2 - dri * c2;

            acc.v[0] += -total_val_k - kx * d_kx;
            acc.v[1] += -total_val_k - ky * d_ky;
            acc.v[2] += -total_val_k - kz * d_kz;
            acc.v[3] += -0.5 * (kx * d_ky + ky * d_kx);
            acc.v[4] += -0.5 * (kx * d_kz + kz * d_kx);
            acc.v[5] += -0.5 * (ky * d_kz + kz * d_ky);

            Bc_sub(kl, 0) = drr;        Bs_sub(kl, 0) = -dri;
            Bc_sub(kl, 1) = -dri * ky;  Bs_sub(kl, 1) = -drr * ky;
            Bc_sub(kl, 2) = -dri * kz;  Bs_sub(kl, 2) = -drr * kz;
            Bc_sub(kl, 3) = -dri * kx;  Bs_sub(kl, 3) = -drr * kx;

            const double cp = -drr, sp = dri;
            Bc_sub(kl, 4) = cp * kxx; Bs_sub(kl, 4) = sp * kxx;
            Bc_sub(kl, 5) = cp * kyy; Bs_sub(kl, 5) = sp * kyy;
            Bc_sub(kl, 6) = cp * kzz; Bs_sub(kl, 6) = sp * kzz;
            Bc_sub(kl, 7) = cp * kxy; Bs_sub(kl, 7) = sp * kxy;
            Bc_sub(kl, 8) = cp * kxz; Bs_sub(kl, 8) = sp * kxz;
            Bc_sub(kl, 9) = cp * kyz; Bs_sub(kl, 9) = sp * kyz;
          };
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
          Sum6 st;
          Kokkos::parallel_reduce("mp::ks_fbwd_kmat", RangePolicy(0, nk), ks_fbwd_body, st);
          for (int k = 0; k < 6; ++k) d_strain(b, k) += static_cast<Real>(share * st.v[k]);
#else
          const int n_blks = std::max(1, std::min(64, (nk + 255) / 256));
          Kokkos::parallel_for(
              "mp::ks_fbwd_kmat", TeamPolicy(n_blks, 256),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int blk = team.league_rank();
                const int chunk = (nk + n_blks - 1) / n_blks;
                const int kl0 = blk * chunk;
                const int kl1 = (kl0 + chunk < nk) ? (kl0 + chunk) : nk;
                if (kl0 >= kl1) return;
                Sum6 st;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, kl0, kl1), ks_fbwd_body, st);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  for (int k = 0; k < 6; ++k)
                    Kokkos::atomic_add(&d_strain(b, k), static_cast<Real>(share * st.v[k]));
                });
              });
#endif

          gemm_real(G_sub, C_mat, Bc_sub, Real(1), Real(0), true, false);
          gemm_real(G_sub, S_mat, Bs_sub, Real(1), Real(1), true, false);

          Kokkos::parallel_for(
              "mp::ks_fbwd_combine", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                const int i = a0 + al;
                const double g0 = G_sub(al, 0), g1 = G_sub(al, 1), g2 = G_sub(al, 2), g3 = G_sub(al, 3);
                double dq0 = g0, dq1 = g1, dq2 = g2, dq3 = g3;
                const double q0 = q(i, 0), q1 = q(i, 1), q2 = q(i, 2), q3 = q(i, 3);
                double drx = q0 * g3 + G_sub(al, 7) * q1 + G_sub(al, 8) * q2 + G_sub(al, 4) * q3;
                double dry = q0 * g1 + G_sub(al, 5) * q1 + G_sub(al, 9) * q2 + G_sub(al, 7) * q3;
                double drz = q0 * g2 + G_sub(al, 9) * q1 + G_sub(al, 6) * q2 + G_sub(al, 8) * q3;

                for (int s = 0; s < n_sig; ++s) {
                  const double df0 = d_feat(i, s);
                  const double df1y = d_feat(i, n_sig + s * 3 + 0);
                  const double df1z = d_feat(i, n_sig + s * 3 + 1);
                  const double df1x = d_feat(i, n_sig + s * 3 + 2);
                  const int base = 10 + s * 9;
                  drx += df0 * G_sub(al, base + 0) + df1y * G_sub(al, base + 6) +
                         df1z * G_sub(al, base + 7) + df1x * G_sub(al, base + 3);
                  dry += df0 * G_sub(al, base + 1) + df1y * G_sub(al, base + 4) +
                         df1z * G_sub(al, base + 8) + df1x * G_sub(al, base + 6);
                  drz += df0 * G_sub(al, base + 2) + df1y * G_sub(al, base + 8) +
                         df1z * G_sub(al, base + 5) + df1x * G_sub(al, base + 7);
                  if (!field_si) {
                    dq0 -= df0 * feat_si_c(s);
                    dq1 -= df1y * feat_si_c(n_sig + s * 3 + 0);
                    dq2 -= df1z * feat_si_c(n_sig + s * 3 + 1);
                    dq3 -= df1x * feat_si_c(n_sig + s * 3 + 2);
                  }
                }
                d_q(i, 0) += dq0; d_q(i, 1) += dq1; d_q(i, 2) += dq2; d_q(i, 3) += dq3;
                d_pos(i, 0) += drx; d_pos(i, 1) += dry; d_pos(i, 2) += drz;
              });
        } else if (!field_si) {
          Kokkos::parallel_for(
              "mp::ks_fbwd_si_only", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                const int i = a0 + al;
                for (int s = 0; s < n_sig; ++s) {
                  d_q(i, 0) -= d_feat(i, s) * feat_si_c(s);
                  d_q(i, 1) -= d_feat(i, n_sig + s * 3 + 0) * feat_si_c(n_sig + s * 3 + 0);
                  d_q(i, 2) -= d_feat(i, n_sig + s * 3 + 1) * feat_si_c(n_sig + s * 3 + 1);
                  d_q(i, 3) -= d_feat(i, n_sig + s * 3 + 2) * feat_si_c(n_sig + s * 3 + 2);
                }
              });
        }
      }
      return;
    }

    RView2D tilde_rho = ws.r2("ks:b_trho", std::max(n_k, 1), 2);
    RView2D d_trho = ws.r2("ks:b_dtrho", std::max(n_k, 1), 2);

    // Step 2a: team-parallel k-mode backward (only when n_k > 0)
    if (n_k > 0) Kokkos::parallel_for(
        "mp::ks_feat_bwd_k", TeamPolicy(n_k, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int ki = team.league_rank();
          const int b = k_graph(ki);
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const int na = a1 - a0;
          const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
          const double k2 = k_norm2(ki);
          const double inv_k2 = 1.0 / k2;
          const double ed = ed_v(ki);
          const double vol = volumes(b);
          const double wk = (2.0 * kFieldConst / vol) * inv_k2;
          const int base = cached ? (poff(b) + (ki - koff(b)) * na) : 0;

          // Reduce density (c0,s0..c3,s3)
          Sum8 cs_sum;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, na),
              [&](const int al, Sum8& acc) {
                const int i = a0 + al;
                double cs, sn;
                if (cached) {
                  cs = cos_kr(base + al);
                  sn = sin_kr(base + al);
                } else {
                  const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }
                acc.v[0] += q(i, 0) * cs; acc.v[1] += q(i, 0) * sn;
                acc.v[2] += q(i, 1) * cs; acc.v[3] += q(i, 1) * sn;
                acc.v[4] += q(i, 2) * cs; acc.v[5] += q(i, 2) * sn;
                acc.v[6] += q(i, 3) * cs; acc.v[7] += q(i, 3) * sn;
              },
              cs_sum);

          const double raw_r = cs_sum.v[0] - (ky * cs_sum.v[3] + kz * cs_sum.v[5] + kx * cs_sum.v[7]);
          const double raw_i = -cs_sum.v[1] - (ky * cs_sum.v[2] + kz * cs_sum.v[4] + kx * cs_sum.v[6]);
          const double rr = ed * raw_r;
          const double ri = ed * raw_i;

          double d_rr = 0.0, d_ri = 0.0;
          double d_kx = 0.0, d_ky = 0.0, d_kz = 0.0;
          double total_val_k = 0.0;

          // Reduce adjoint projection sums per width s (8 doubles per width: df0_c, df0_s, df1_c[3], df1_s[3])
          for (int s = 0; s < n_sig; ++s) {
            Sum8 df_sum;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, na),
                [&](const int al, Sum8& acc) {
                  const int i = a0 + al;
                  double cs, sn;
                  if (cached) {
                    cs = cos_kr(base + al);
                    sn = sin_kr(base + al);
                  } else {
                    const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
                    cs = Kokkos::cos(ph);
                    sn = Kokkos::sin(ph);
                  }
                  const double g0 = d_feat(i, s);
                  acc.v[0] += g0 * cs;
                  acc.v[1] += g0 * sn;
                  for (int m = 0; m < 3; ++m) {
                    const double g1 = d_feat(i, n_sig + s * 3 + m);
                    acc.v[2 + m] += g1 * cs;
                    acc.v[5 + m] += g1 * sn;
                  }
                },
                df_sum);

            const double es = es_v(ki, s);
            const double sr2 = sig_r[s] * sig_r[s];
            const double a0s = wk * kTwoSqrtPi * es;
            const double val0 = a0s * (rr * df_sum.v[0] - ri * df_sum.v[1]);
            total_val_k += val0;
            d_rr += a0s * df_sum.v[0];
            d_ri -= a0s * df_sum.v[1];
            const double dk_es0 = -sr2 * val0;
            d_kx += dk_es0 * kx;
            d_ky += dk_es0 * ky;
            d_kz += dk_es0 * kz;

            const double a1s = -wk * c1_arr[s] * es;
            const double kperm[3] = {ky, kz, kx};
            double val1_s = 0.0;
            for (int m = 0; m < 3; ++m) {
              const double comb = ri * df_sum.v[2 + m] + rr * df_sum.v[5 + m];
              const double term = a1s * kperm[m] * comb;
              val1_s += term;
              d_ri += a1s * kperm[m] * df_sum.v[2 + m];
              d_rr += a1s * kperm[m] * df_sum.v[5 + m];
              const double dk_lin = a1s * comb;
              if (m == 0) d_ky += dk_lin;
              else if (m == 1) d_kz += dk_lin;
              else d_kx += dk_lin;
            }
            total_val_k += val1_s;
            const double dk_es1 = -sr2 * val1_s;
            d_kx += dk_es1 * kx;
            d_ky += dk_es1 * ky;
            d_kz += dk_es1 * kz;
          }

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            tilde_rho(ki, 0) = rr;
            tilde_rho(ki, 1) = ri;

            const double dk_invk2 = -2.0 * inv_k2 * total_val_k;
            d_kx += dk_invk2 * kx;
            d_ky += dk_invk2 * ky;
            d_kz += dk_invk2 * kz;

            const double dk_ed = -(sig_d * sig_d) * (d_rr * rr + d_ri * ri);
            d_kx += dk_ed * kx;
            d_ky += dk_ed * ky;
            d_kz += dk_ed * kz;

            const double d_raw_r = d_rr * ed;
            const double d_raw_i = d_ri * ed;
            d_ky += -d_raw_r * cs_sum.v[3] - d_raw_i * cs_sum.v[2];
            d_kz += -d_raw_r * cs_sum.v[5] - d_raw_i * cs_sum.v[4];
            d_kx += -d_raw_r * cs_sum.v[7] - d_raw_i * cs_sum.v[6];

            d_trho(ki, 0) = d_raw_r;
            d_trho(ki, 1) = d_raw_i;

            Kokkos::atomic_add(&d_strain(b, 0), -total_val_k);
            Kokkos::atomic_add(&d_strain(b, 1), -total_val_k);
            Kokkos::atomic_add(&d_strain(b, 2), -total_val_k);
            atomic_add_voigt_sym(d_strain, b, -kx, -ky, -kz, d_kx, d_ky, d_kz);
          });
        });

    // Step 2b: team-parallel atom backward (dq[4], dpos[3] = 7 doubles!)
    if (NP > 0)
    Kokkos::parallel_for(
        "mp::ks_feat_bwd_atom", TeamPolicy(NP, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int i = team.league_rank();
          const int b = batch(i);
          if (!is_pbc(b)) return;
          const int k0 = koff(b), k1 = koff(b + 1);
          const int nk = k1 - k0;
          const int a0 = aoff(b);
          const int na = aoff(b + 1) - a0;
          const int al = i - a0;
          const int pb = cached ? poff(b) : 0;
          const double rx = pos(i, 0), ry = pos(i, 1), rz = pos(i, 2);
          const double q0 = q(i, 0), q1 = q(i, 1), q2 = q(i, 2), q3 = q(i, 3);
          const double pref = 2.0 * kFieldConst / volumes(b);

          // Preload atom i's d_feat into registers
          double df0[8], df1[8][3];
          for (int s = 0; s < n_sig; ++s) {
            df0[s] = d_feat(i, s);
            df1[s][0] = d_feat(i, n_sig + s * 3 + 0);
            df1[s][1] = d_feat(i, n_sig + s * 3 + 1);
            df1[s][2] = d_feat(i, n_sig + s * 3 + 2);
          }

          Sum7 gsum;  // dq0, dq1, dq2, dq3, drx, dry, drz
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, nk),
              [&](const int kl, Sum7& acc) {
                const int ki = k0 + kl;
                const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
                const double k2 = k_norm2(ki);
                double cs, sn;
                if (cached) {
                  cs = cos_kr(pb + kl * na + al);
                  sn = sin_kr(pb + kl * na + al);
                } else {
                  const double ph = kx * rx + ky * ry + kz * rz;
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }

                const double drr = d_trho(ki, 0);
                const double dri = d_trho(ki, 1);
                acc.v[0] += drr * cs - dri * sn;
                const double kq_coeff = -(drr * sn + dri * cs);
                acc.v[1] += kq_coeff * ky;
                acc.v[2] += kq_coeff * kz;
                acc.v[3] += kq_coeff * kx;

                const double k_dot_p = ky * q1 + kz * q2 + kx * q3;
                const double dph_dens =
                    drr * (-q0 * sn - k_dot_p * cs) + dri * (-q0 * cs + k_dot_p * sn);

                const double rr = tilde_rho(ki, 0);
                const double ri = tilde_rho(ki, 1);
                const double wk = pref / k2;
                const double re_proj = rr * cs - ri * sn;
                const double im_proj = ri * cs + rr * sn;
                double dph_proj = 0.0;
                for (int s = 0; s < n_sig; ++s) {
                  const double es = es_v(ki, s);
                  dph_proj += df0[s] * (wk * kTwoSqrtPi * es) * (-im_proj);
                  const double gd = df1[s][0] * ky + df1[s][1] * kz + df1[s][2] * kx;
                  dph_proj += gd * (-wk * c1_arr[s] * es) * re_proj;
                }

                const double dph = dph_dens + dph_proj;
                acc.v[4] += dph * kx;
                acc.v[5] += dph * ky;
                acc.v[6] += dph * kz;
              },
              gsum);

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            if (!field_si) {
              for (int s = 0; s < n_sig; ++s) {
                gsum.v[0] -= df0[s] * feat_si_c(s);
                gsum.v[1] -= df1[s][0] * feat_si_c(n_sig + s * 3 + 0);
                gsum.v[2] -= df1[s][1] * feat_si_c(n_sig + s * 3 + 1);
                gsum.v[3] -= df1[s][2] * feat_si_c(n_sig + s * 3 + 2);
              }
            }
            d_q(i, 0) += gsum.v[0];
            d_q(i, 1) += gsum.v[1];
            d_q(i, 2) += gsum.v[2];
            d_q(i, 3) += gsum.v[3];
            d_pos(i, 0) += gsum.v[4];
            d_pos(i, 1) += gsum.v[5];
            d_pos(i, 2) += gsum.v[6];
          });
        });
  }
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Coulomb Energy: Forward
// -----------------------------------------------------------------------------
void gto_energy_fwd(Workspace& ws, RView1D energy, RView2D q, const BatchedGraph& g,
                    const KSpaceGeometry& kg, const PolarParams& p, RView1D per_atom_e) {
  (void)ws;
  Kokkos::deep_copy(ExecSpace(), energy, Real(0));
  const int N = g.n_atoms;
  const int NP = (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < N) ? g.n_local : N;
  if (NP == 0 && !is_distributed(g)) return;

  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_energy_offset;
  const bool incl_si = p.include_electrostatic_self_interaction;
  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto coul_si = p.d_coulomb_self_constants;

  if (kg.any_open && NP > 0) {
    Kokkos::parallel_for(
        "mp::rs_energy_fwd", RangePolicy(0, NP), KOKKOS_LAMBDA(const int j) {
          const int b = batch(j);
          if (is_pbc(b)) return;
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const double inv_off = 1.0 / off;

          const double cj1 = q(j, 3) * inv_off;
          const double cj2 = q(j, 1) * inv_off;
          const double cj3 = q(j, 2) * inv_off;
          const double cj0 = q(j, 0) - (cj1 + cj2 + cj3);
          const double cj[4] = {cj0, cj1, cj2, cj3};
          const double rj0 = pos(j, 0), rj1 = pos(j, 1), rj2 = pos(j, 2);

          double ej = 0.0;
          for (int i = a0; i < a1; ++i) {
            if (i == j) continue;
            const double ci1 = q(i, 3) * inv_off;
            const double ci2 = q(i, 1) * inv_off;
            const double ci3 = q(i, 2) * inv_off;
            const double ci0 = q(i, 0) - (ci1 + ci2 + ci3);
            const double ci[4] = {ci0, ci1, ci2, ci3};

            const double dx0 = rj0 - pos(i, 0);
            const double dy0 = rj1 - pos(i, 1);
            const double dz0 = rj2 - pos(i, 2);

            for (int av = 0; av < 4; ++av) {
              const double ax = dx0 - (av == 1 ? off : 0.0);
              const double ay = dy0 - (av == 2 ? off : 0.0);
              const double az = dz0 - (av == 3 ? off : 0.0);
              const double qa = ci[av];
              for (int bv = 0; bv < 4; ++bv) {
                const double rx = ax + (bv == 1 ? off : 0.0);
                const double ry = ay + (bv == 2 ? off : 0.0);
                const double rz = az + (bv == 3 ? off : 0.0);
                const double d = Kokkos::sqrt(rx * rx + ry * ry + rz * rz);
                ej += qa * cj[bv] * smooth_inv_r(d, sig_d);
              }
            }
          }
          ej *= 0.5 * kCoulombPref;

          if (incl_si) {
            double si = 0.0;
            for (int m = 0; m < 4; ++m) si += coul_si(m) * q(j, m) * q(j, m);
            ej += 0.5 * si;
          }
          if (per_atom_e.extent(0) > 0) per_atom_e(j) += static_cast<Real>(ej);
          Kokkos::atomic_add(&energy(b), ej);
        });
  }

  if (kg.any_pbc) {
#if defined(MACE_POLAR_HAVE_FFT)
    if (kg.use_pme && kg.pme) {
      const double sd2 = sig_d * sig_d;
      const bool dist = is_distributed(g);
      for (int b = 0; b < g.n_graphs; ++b) {
        auto& pg = kg.pme->graphs[b];
        if (!pg.active || (pg.na == 0 && !dist)) continue;
        pg.spread_and_rfft(q, 0, 1, 1.0, 1.0, pg.spec_q, g.polar_comm, /*do_allreduce=*/true);
        pg.energy_spec_gen = pg.spec_gen;
        if (pg.na == 0) continue;
        const double share = kspace_rank_share(g, pg.na);
        pg.energy_fwd_from_spec(sd2, energy, b, share, per_atom_e);
        if (!incl_si) {
          const int a0_l = pg.a0;
          const int na_l = pg.na;
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
          double sisum = 0.0;
          Kokkos::parallel_reduce(
              "mp::pme_efwd_si", RangePolicy(0, na_l),
              KOKKOS_LAMBDA(const int al, double& acc) {
                const int i = a0_l + al;
                double si = 0.0;
                for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
                const double d_si = -0.5 * si;
                if (per_atom_e.extent(0) > 0) per_atom_e(i) += static_cast<Real>(d_si);
                acc += d_si;
              },
              sisum);
          energy(b) += static_cast<Real>(sisum);
#else
          const int n_blks = std::max(1, std::min(64, (na_l + 255) / 256));
          Kokkos::parallel_for(
              "mp::pme_efwd_si", TeamPolicy(n_blks, 256),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int blk = team.league_rank();
                const int chunk = (na_l + n_blks - 1) / n_blks;
                const int l0 = blk * chunk;
                const int l1 = (l0 + chunk < na_l) ? (l0 + chunk) : na_l;
                if (l0 >= l1) return;
                double sisum = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, l0, l1),
                    [&](const int al, double& acc) {
                      const int i = a0_l + al;
                      double si = 0.0;
                      for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
                      const double d_si = -0.5 * si;
                      if (per_atom_e.extent(0) > 0) per_atom_e(i) += static_cast<Real>(d_si);
                      acc += d_si;
                    },
                    sisum);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  Kokkos::atomic_add(&energy(b), static_cast<Real>(sisum));
                });
              });
#endif
        }
      }
      return;
    }
#endif
    const int n_k = kg.n_k;
    auto k_vecs = kg.k_vecs;
    auto k_norm2 = kg.k_norm2;
    auto k_graph = kg.k_graph;
    auto volumes = kg.volumes;
    auto koff = kg.k_offsets_dev;
    auto ed_v = kg.ed;
    const bool cached = kg.has_cached_trig;
    auto poff = kg.pair_offsets;
    auto cos_kr = kg.cos_kr;
    auto sin_kr = kg.sin_kr;

    if (cached && n_k > 0) {
      int max_nk = 0;
      for (int b = 0; b < g.n_graphs; ++b) {
        if (g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])
          max_nk = std::max(max_nk, kg.k_offsets[b + 1] - kg.k_offsets[b]);
      }
      RView2D Qc = ws.r2("ks:e_qc", std::max(max_nk, 1), 4);
      RView2D Qs = ws.r2("ks:e_qs", std::max(max_nk, 1), 4);

      for (int b = 0; b < g.n_graphs; ++b) {
        if (!(g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])) continue;
        const int a0 = g.atom_offsets[b];
        const int na = polar_owned_count(g, b);
        const int a1 = a0 + na;
        const int k0 = kg.k_offsets[b], k1 = kg.k_offsets[b + 1];
        const int nk = k1 - k0;
        if (na == 0 && !is_distributed(g)) continue;

        if (nk > 0) {
          auto Qc_sub = Kokkos::subview(Qc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Qs_sub = Kokkos::subview(Qs, Kokkos::make_pair(0, nk), Kokkos::ALL);
          if (na > 0) {
            const int pb = kg.pair_offsets_host[b];
            RView2D C_mat(cos_kr.data() + pb, nk, na);
            RView2D S_mat(sin_kr.data() + pb, nk, na);
            auto Q_sub = Kokkos::subview(q, Kokkos::make_pair(a0, a1), Kokkos::ALL);
            gemm_real(Qc_sub, C_mat, Q_sub, Real(1), Real(0), false, false);
            gemm_real(Qs_sub, S_mat, Q_sub, Real(1), Real(0), false, false);
          } else {
            Kokkos::deep_copy(ExecSpace(), Qc_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Qs_sub, Real(0));
          }
          if (is_distributed(g)) {
            allreduce_rview_sum(g.polar_comm, Qc, nk, 4);
            allreduce_rview_sum(g.polar_comm, Qs, nk, 4);
          }
          if (na == 0) continue;

          const double inv_vol = kFieldConst / g.volumes[b];
          const double share = kspace_rank_share(g, na);
          auto ks_efwd_body = KOKKOS_LAMBDA(const int kl, double& acc) {
            const int ki = k0 + kl;
            const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
            const double raw_r = Qc_sub(kl, 0) - (ky * Qs_sub(kl, 1) + kz * Qs_sub(kl, 2) + kx * Qs_sub(kl, 3));
            const double raw_i = -Qs_sub(kl, 0) - (ky * Qc_sub(kl, 1) + kz * Qc_sub(kl, 2) + kx * Qc_sub(kl, 3));
            const double ed = ed_v(ki);
            acc += inv_vol * (ed * ed / k_norm2(ki)) * (raw_r * raw_r + raw_i * raw_i);
          };
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
          double esum = 0.0;
          Kokkos::parallel_reduce("mp::ks_efwd_sum", RangePolicy(0, nk), ks_efwd_body, esum);
          energy(b) += static_cast<Real>(share * esum);
#else
          const int n_blks = std::max(1, std::min(64, (nk + 255) / 256));
          Kokkos::parallel_for(
              "mp::ks_efwd_sum", TeamPolicy(n_blks, 256),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int blk = team.league_rank();
                const int chunk = (nk + n_blks - 1) / n_blks;
                const int kl0 = blk * chunk;
                const int kl1 = (kl0 + chunk < nk) ? (kl0 + chunk) : nk;
                if (kl0 >= kl1) return;
                double esum = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, kl0, kl1), ks_efwd_body, esum);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  Kokkos::atomic_add(&energy(b), static_cast<Real>(share * esum));
                });
              });
#endif
          if (per_atom_e.extent(0) > 0) {
            Kokkos::parallel_for(
                "mp::ks_efwd_pa", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                  per_atom_e(a0 + al) += energy(b) / static_cast<Real>(na);
                });
          }
        }
        if (!incl_si && na > 0) {
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
          double sisum = 0.0;
          Kokkos::parallel_reduce(
              "mp::ks_efwd_si", RangePolicy(0, na),
              KOKKOS_LAMBDA(const int al, double& acc) {
                const int i = a0 + al;
                double si = 0.0;
                for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
                const double d_si = -0.5 * si;
                if (per_atom_e.extent(0) > 0) per_atom_e(i) += static_cast<Real>(d_si);
                acc += d_si;
              },
              sisum);
          energy(b) += static_cast<Real>(sisum);
#else
          const int n_blks = std::max(1, std::min(64, (na + 255) / 256));
          Kokkos::parallel_for(
              "mp::ks_efwd_si", TeamPolicy(n_blks, 256),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int blk = team.league_rank();
                const int chunk = (na + n_blks - 1) / n_blks;
                const int l0 = blk * chunk;
                const int l1 = (l0 + chunk < na) ? (l0 + chunk) : na;
                if (l0 >= l1) return;
                double sisum = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, l0, l1),
                    [&](const int al, double& acc) {
                      const int i = a0 + al;
                      double si = 0.0;
                      for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
                      const double d_si = -0.5 * si;
                      if (per_atom_e.extent(0) > 0) per_atom_e(i) += static_cast<Real>(d_si);
                      acc += d_si;
                    },
                    sisum);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  Kokkos::atomic_add(&energy(b), static_cast<Real>(sisum));
                });
              });
#endif
        }
      }
      return;
    }

    if (n_k > 0) Kokkos::parallel_for(
        "mp::ks_energy_fwd", TeamPolicy(n_k, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int ki = team.league_rank();
          const int b = k_graph(ki);
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const int na = a1 - a0;
          const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
          const int base = cached ? (poff(b) + (ki - koff(b)) * na) : 0;

          Sum8 cs_sum;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, na),
              [&](const int al, Sum8& acc) {
                const int i = a0 + al;
                double cs, sn;
                if (cached) {
                  cs = cos_kr(base + al);
                  sn = sin_kr(base + al);
                } else {
                  const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }
                acc.v[0] += q(i, 0) * cs; acc.v[1] += q(i, 0) * sn;
                acc.v[2] += q(i, 1) * cs; acc.v[3] += q(i, 1) * sn;
                acc.v[4] += q(i, 2) * cs; acc.v[5] += q(i, 2) * sn;
                acc.v[6] += q(i, 3) * cs; acc.v[7] += q(i, 3) * sn;
              },
              cs_sum);

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const double raw_r = cs_sum.v[0] - (ky * cs_sum.v[3] + kz * cs_sum.v[5] + kx * cs_sum.v[7]);
            const double raw_i = -cs_sum.v[1] - (ky * cs_sum.v[2] + kz * cs_sum.v[4] + kx * cs_sum.v[6]);
            const double ed = ed_v(ki);
            const double ek = (kFieldConst / volumes(b)) * (ed * ed / k_norm2(ki)) *
                              (raw_r * raw_r + raw_i * raw_i);
            Kokkos::atomic_add(&energy(b), ek);
          });
        });

    if (per_atom_e.extent(0) > 0 && NP > 0) {
      Kokkos::parallel_for(
          "mp::ks_energy_pa", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
            const int b = batch(i);
            if (!is_pbc(b)) return;
            const int na_b = aoff(b + 1) - aoff(b);
            if (na_b > 0) per_atom_e(i) += energy(b) / static_cast<Real>(na_b);
          });
    }

    if (!incl_si && NP > 0) {
      Kokkos::parallel_for(
          "mp::ks_energy_sub_si", RangePolicy(0, NP), KOKKOS_LAMBDA(const int i) {
            const int b = batch(i);
            if (!is_pbc(b)) return;
            double si = 0.0;
            for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
            const double d_si = -0.5 * si;
            if (per_atom_e.extent(0) > 0) per_atom_e(i) += static_cast<Real>(d_si);
            Kokkos::atomic_add(&energy(b), d_si);
          });
    }
  }
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Coulomb Energy: Exact Analytic Backward
// -----------------------------------------------------------------------------
void gto_energy_bwd(Workspace& ws, RView2D d_q, RView2D d_pos, RView2D d_strain, RView2D q,
                    const BatchedGraph& g, const KSpaceGeometry& kg, const PolarParams& p,
                    bool reuse_fwd_spec) {
  const int N = g.n_atoms;
  const int NP = (g.n_graphs == 1 && g.n_local >= 0 && g.n_local < N) ? g.n_local : N;
  if (NP == 0 && !is_distributed(g)) return;

  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_energy_offset;
  const bool incl_si = p.include_electrostatic_self_interaction;
  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto coul_si = p.d_coulomb_self_constants;

  if (kg.any_open && NP > 0) {
    Kokkos::parallel_for(
        "mp::rs_energy_bwd", RangePolicy(0, NP), KOKKOS_LAMBDA(const int j) {
          const int b = batch(j);
          if (is_pbc(b)) return;
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const double inv_off = 1.0 / off;

          const double cj1 = q(j, 3) * inv_off;
          const double cj2 = q(j, 1) * inv_off;
          const double cj3 = q(j, 2) * inv_off;
          const double cj0 = q(j, 0) - (cj1 + cj2 + cj3);
          const double cj[4] = {cj0, cj1, cj2, cj3};
          const double rj0 = pos(j, 0), rj1 = pos(j, 1), rj2 = pos(j, 2);

          double dcj[4] = {0.0, 0.0, 0.0, 0.0};
          double drj0 = 0.0, drj1 = 0.0, drj2 = 0.0;

          for (int i = a0; i < a1; ++i) {
            if (i == j) continue;
            const double ci1 = q(i, 3) * inv_off;
            const double ci2 = q(i, 1) * inv_off;
            const double ci3 = q(i, 2) * inv_off;
            const double ci0 = q(i, 0) - (ci1 + ci2 + ci3);
            const double ci[4] = {ci0, ci1, ci2, ci3};

            const double dx0 = rj0 - pos(i, 0);
            const double dy0 = rj1 - pos(i, 1);
            const double dz0 = rj2 - pos(i, 2);

            for (int av = 0; av < 4; ++av) {
              const double ax = dx0 - (av == 1 ? off : 0.0);
              const double ay = dy0 - (av == 2 ? off : 0.0);
              const double az = dz0 - (av == 3 ? off : 0.0);
              const double qa = ci[av];
              for (int bv = 0; bv < 4; ++bv) {
                const double rx = ax + (bv == 1 ? off : 0.0);
                const double ry = ay + (bv == 2 ? off : 0.0);
                const double rz = az + (bv == 3 ? off : 0.0);
                const double d = Kokkos::sqrt(rx * rx + ry * ry + rz * rz);
                const double inv_d = (d > 1e-15) ? (1.0 / d) : 0.0;
                double fv, dfv;
                smooth_inv_r_vd(d, sig_d, fv, dfv);
                dcj[bv] += kCoulombPref * qa * fv;
                const double fac = kCoulombPref * qa * cj[bv] * dfv * inv_d;
                drj0 += fac * rx;
                drj1 += fac * ry;
                drj2 += fac * rz;
              }
            }
          }

          double dq0 = dcj[0];
          double dq1 = (dcj[2] - dcj[0]) * inv_off;
          double dq2 = (dcj[3] - dcj[0]) * inv_off;
          double dq3 = (dcj[1] - dcj[0]) * inv_off;
          if (incl_si) {
            dq0 += coul_si(0) * q(j, 0);
            dq1 += coul_si(1) * q(j, 1);
            dq2 += coul_si(2) * q(j, 2);
            dq3 += coul_si(3) * q(j, 3);
          }

          d_q(j, 0) += dq0;
          d_q(j, 1) += dq1;
          d_q(j, 2) += dq2;
          d_q(j, 3) += dq3;
          d_pos(j, 0) += drj0;
          d_pos(j, 1) += drj1;
          d_pos(j, 2) += drj2;
        });
  }

  if (kg.any_pbc) {
#if defined(MACE_POLAR_HAVE_FFT)
    if (kg.use_pme && kg.pme) {
      const double sd2 = sig_d * sig_d;
      const bool dist = is_distributed(g);
      for (int b = 0; b < g.n_graphs; ++b) {
        auto& pg = kg.pme->graphs[b];
        if (!pg.active || (pg.na == 0 && !dist)) continue;
        const bool can_reuse = reuse_fwd_spec && (pg.energy_spec_gen == pg.spec_gen);
        if (!can_reuse) {
          pg.spread_and_rfft(q, 0, 1, 1.0, 1.0, pg.spec_q, g.polar_comm, /*do_allreduce=*/true);
          pg.energy_spec_gen = pg.spec_gen;
        }
        if (pg.na == 0) continue;
        const double share = kspace_rank_share(g, pg.na);
        pg.energy_bwd_convolve(sd2, d_strain, b, share);
        pg.interp_bwd(q, 0, 1, 1.0, 1.0, d_q, /*write_dq=*/true, d_pos, d_strain, b);
        if (!incl_si) {
          const int a0_l = pg.a0;
          Kokkos::parallel_for(
              "mp::pme_ebwd_si", RangePolicy(0, pg.na), KOKKOS_LAMBDA(const int al) {
                const int i = a0_l + al;
                for (int m = 0; m < 4; ++m) d_q(i, m) -= coul_si(m) * q(i, m);
              });
        }
      }
      return;
    }
#endif
    const int n_k = kg.n_k;
    auto k_vecs = kg.k_vecs;
    auto k_norm2 = kg.k_norm2;
    auto k_graph = kg.k_graph;
    auto volumes = kg.volumes;
    auto koff = kg.k_offsets_dev;
    auto ed_v = kg.ed;
    const bool cached = kg.has_cached_trig;
    auto poff = kg.pair_offsets;
    auto cos_kr = kg.cos_kr;
    auto sin_kr = kg.sin_kr;
    const double sd2 = sig_d * sig_d;

    if (cached && n_k > 0) {
      int max_nk = 0, max_na = 0;
      for (int b = 0; b < g.n_graphs; ++b) {
        if (g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2]) {
          max_nk = std::max(max_nk, kg.k_offsets[b + 1] - kg.k_offsets[b]);
          max_na = std::max(max_na, polar_owned_count(g, b));
        }
      }
      RView2D Qc = ws.r2("ks:be_qc", std::max(max_nk, 1), 4);
      RView2D Qs = ws.r2("ks:be_qs", std::max(max_nk, 1), 4);
      RView2D Bc = ws.r2("ks:be_bc", std::max(max_nk, 1), 10);
      RView2D Bs = ws.r2("ks:be_bs", std::max(max_nk, 1), 10);
      RView2D G = ws.r2("ks:be_g", std::max(max_na, 1), 10);

      for (int b = 0; b < g.n_graphs; ++b) {
        if (!(g.pbcs[b][0] && g.pbcs[b][1] && g.pbcs[b][2])) continue;
        const int a0 = g.atom_offsets[b];
        const int na = polar_owned_count(g, b);
        const int a1 = a0 + na;
        const int k0 = kg.k_offsets[b], k1 = kg.k_offsets[b + 1];
        const int nk = k1 - k0;
        if (na == 0 && !is_distributed(g)) continue;

        if (nk > 0) {
          auto Qc_sub = Kokkos::subview(Qc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Qs_sub = Kokkos::subview(Qs, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Bc_sub = Kokkos::subview(Bc, Kokkos::make_pair(0, nk), Kokkos::ALL);
          auto Bs_sub = Kokkos::subview(Bs, Kokkos::make_pair(0, nk), Kokkos::ALL);

          if (na > 0) {
            const int pb = kg.pair_offsets_host[b];
            RView2D C_mat(cos_kr.data() + pb, nk, na);
            RView2D S_mat(sin_kr.data() + pb, nk, na);
            auto Q_sub = Kokkos::subview(q, Kokkos::make_pair(a0, a1), Kokkos::ALL);
            gemm_real(Qc_sub, C_mat, Q_sub, Real(1), Real(0), false, false);
            gemm_real(Qs_sub, S_mat, Q_sub, Real(1), Real(0), false, false);
          } else {
            Kokkos::deep_copy(ExecSpace(), Qc_sub, Real(0));
            Kokkos::deep_copy(ExecSpace(), Qs_sub, Real(0));
          }
          if (is_distributed(g)) {
            allreduce_rview_sum(g.polar_comm, Qc, nk, 4);
            allreduce_rview_sum(g.polar_comm, Qs, nk, 4);
          }
          if (na == 0) continue;

          const int pb = kg.pair_offsets_host[b];
          RView2D C_mat(cos_kr.data() + pb, nk, na);
          RView2D S_mat(sin_kr.data() + pb, nk, na);
          auto G_sub = Kokkos::subview(G, Kokkos::make_pair(0, na), Kokkos::ALL);
          const double share = kspace_rank_share(g, na);

          const double inv_vol = kFieldConst / g.volumes[b];
          auto ks_ebwd_body = KOKKOS_LAMBDA(const int kl, Sum6& acc) {
            const int ki = k0 + kl;
            const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
            const double inv_k2 = 1.0 / k_norm2(ki);
            const double ed = ed_v(ki);
            const double c0 = Qc_sub(kl, 0), s0 = Qs_sub(kl, 0);
            const double c1 = Qc_sub(kl, 1), s1 = Qs_sub(kl, 1);
            const double c2 = Qc_sub(kl, 2), s2 = Qs_sub(kl, 2);
            const double c3 = Qc_sub(kl, 3), s3 = Qs_sub(kl, 3);
            const double raw_r = c0 - (ky * s1 + kz * s2 + kx * s3);
            const double raw_i = -s0 - (ky * c1 + kz * c2 + kx * c3);
            const double w = inv_vol * (ed * ed * inv_k2);
            const double ek = w * (raw_r * raw_r + raw_i * raw_i);
            const double drr = 2.0 * w * raw_r;
            const double dri = 2.0 * w * raw_i;

            const double fac_k = -2.0 * (sd2 + inv_k2) * ek;
            const double d_kx = fac_k * kx - drr * s3 - dri * c3;
            const double d_ky = fac_k * ky - drr * s1 - dri * c1;
            const double d_kz = fac_k * kz - drr * s2 - dri * c2;

            acc.v[0] += -ek - kx * d_kx;
            acc.v[1] += -ek - ky * d_ky;
            acc.v[2] += -ek - kz * d_kz;
            acc.v[3] += -0.5 * (kx * d_ky + ky * d_kx);
            acc.v[4] += -0.5 * (kx * d_kz + kz * d_kx);
            acc.v[5] += -0.5 * (ky * d_kz + kz * d_ky);

            Bc_sub(kl, 0) = drr;        Bs_sub(kl, 0) = -dri;
            Bc_sub(kl, 1) = -dri * ky;  Bs_sub(kl, 1) = -drr * ky;
            Bc_sub(kl, 2) = -dri * kz;  Bs_sub(kl, 2) = -drr * kz;
            Bc_sub(kl, 3) = -dri * kx;  Bs_sub(kl, 3) = -drr * kx;

            const double cp = -drr, sp = dri;
            Bc_sub(kl, 4) = cp * kx * kx; Bs_sub(kl, 4) = sp * kx * kx;
            Bc_sub(kl, 5) = cp * ky * ky; Bs_sub(kl, 5) = sp * ky * ky;
            Bc_sub(kl, 6) = cp * kz * kz; Bs_sub(kl, 6) = sp * kz * kz;
            Bc_sub(kl, 7) = cp * kx * ky; Bs_sub(kl, 7) = sp * kx * ky;
            Bc_sub(kl, 8) = cp * kx * kz; Bs_sub(kl, 8) = sp * kx * kz;
            Bc_sub(kl, 9) = cp * ky * kz; Bs_sub(kl, 9) = sp * ky * kz;
          };
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
          Sum6 st;
          Kokkos::parallel_reduce("mp::ks_ebwd_kmat", RangePolicy(0, nk), ks_ebwd_body, st);
          for (int k = 0; k < 6; ++k) d_strain(b, k) += static_cast<Real>(share * st.v[k]);
#else
          const int n_blks = std::max(1, std::min(64, (nk + 255) / 256));
          Kokkos::parallel_for(
              "mp::ks_ebwd_kmat", TeamPolicy(n_blks, 256),
              KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
                const int blk = team.league_rank();
                const int chunk = (nk + n_blks - 1) / n_blks;
                const int kl0 = blk * chunk;
                const int kl1 = (kl0 + chunk < nk) ? (kl0 + chunk) : nk;
                if (kl0 >= kl1) return;
                Sum6 st;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, kl0, kl1), ks_ebwd_body, st);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                  for (int k = 0; k < 6; ++k)
                    Kokkos::atomic_add(&d_strain(b, k), static_cast<Real>(share * st.v[k]));
                });
              });
#endif

          gemm_real(G_sub, C_mat, Bc_sub, Real(1), Real(0), true, false);
          gemm_real(G_sub, S_mat, Bs_sub, Real(1), Real(1), true, false);

          Kokkos::parallel_for(
              "mp::ks_ebwd_combine", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                const int i = a0 + al;
                const double g0 = G_sub(al, 0), g1 = G_sub(al, 1), g2 = G_sub(al, 2), g3 = G_sub(al, 3);
                const double q0 = q(i, 0), q1 = q(i, 1), q2 = q(i, 2), q3 = q(i, 3);
                d_q(i, 0) += g0 - (incl_si ? 0.0 : coul_si(0) * q0);
                d_q(i, 1) += g1 - (incl_si ? 0.0 : coul_si(1) * q1);
                d_q(i, 2) += g2 - (incl_si ? 0.0 : coul_si(2) * q2);
                d_q(i, 3) += g3 - (incl_si ? 0.0 : coul_si(3) * q3);
                d_pos(i, 0) += q0 * g3 + G_sub(al, 7) * q1 + G_sub(al, 8) * q2 + G_sub(al, 4) * q3;
                d_pos(i, 1) += q0 * g1 + G_sub(al, 5) * q1 + G_sub(al, 9) * q2 + G_sub(al, 7) * q3;
                d_pos(i, 2) += q0 * g2 + G_sub(al, 9) * q1 + G_sub(al, 6) * q2 + G_sub(al, 8) * q3;
              });
        } else if (!incl_si) {
          Kokkos::parallel_for(
              "mp::ks_ebwd_si_only", RangePolicy(0, na), KOKKOS_LAMBDA(const int al) {
                const int i = a0 + al;
                for (int m = 0; m < 4; ++m) d_q(i, m) -= coul_si(m) * q(i, m);
              });
        }
      }
      return;
    }

    RView2D d_raw = ws.r2("ks:ke_draw", std::max(n_k, 1), 2);

    if (n_k > 0) Kokkos::parallel_for(
        "mp::ks_energy_bwd_k", TeamPolicy(n_k, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int ki = team.league_rank();
          const int b = k_graph(ki);
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const int na = a1 - a0;
          const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
          const double k2 = k_norm2(ki);
          const double inv_k2 = 1.0 / k2;
          const int base = cached ? (poff(b) + (ki - koff(b)) * na) : 0;

          Sum8 cs_sum;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, na),
              [&](const int al, Sum8& acc) {
                const int i = a0 + al;
                double cs, sn;
                if (cached) {
                  cs = cos_kr(base + al);
                  sn = sin_kr(base + al);
                } else {
                  const double ph = kx * pos(i, 0) + ky * pos(i, 1) + kz * pos(i, 2);
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }
                acc.v[0] += q(i, 0) * cs; acc.v[1] += q(i, 0) * sn;
                acc.v[2] += q(i, 1) * cs; acc.v[3] += q(i, 1) * sn;
                acc.v[4] += q(i, 2) * cs; acc.v[5] += q(i, 2) * sn;
                acc.v[6] += q(i, 3) * cs; acc.v[7] += q(i, 3) * sn;
              },
              cs_sum);

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const double raw_r = cs_sum.v[0] - (ky * cs_sum.v[3] + kz * cs_sum.v[5] + kx * cs_sum.v[7]);
            const double raw_i = -cs_sum.v[1] - (ky * cs_sum.v[2] + kz * cs_sum.v[4] + kx * cs_sum.v[6]);
            const double ed = ed_v(ki);
            const double w = (kFieldConst / volumes(b)) * (ed * ed * inv_k2);
            const double ek = w * (raw_r * raw_r + raw_i * raw_i);

            const double d_rr = 2.0 * w * raw_r;
            const double d_ri = 2.0 * w * raw_i;
            d_raw(ki, 0) = d_rr;
            d_raw(ki, 1) = d_ri;

            const double fac_k = -2.0 * (sd2 + inv_k2) * ek;
            const double d_kx = fac_k * kx - d_rr * cs_sum.v[7] - d_ri * cs_sum.v[6];
            const double d_ky = fac_k * ky - d_rr * cs_sum.v[3] - d_ri * cs_sum.v[2];
            const double d_kz = fac_k * kz - d_rr * cs_sum.v[5] - d_ri * cs_sum.v[4];

            Kokkos::atomic_add(&d_strain(b, 0), -ek);
            Kokkos::atomic_add(&d_strain(b, 1), -ek);
            Kokkos::atomic_add(&d_strain(b, 2), -ek);
            atomic_add_voigt_sym(d_strain, b, -kx, -ky, -kz, d_kx, d_ky, d_kz);
          });
        });

    if (NP > 0)
    Kokkos::parallel_for(
        "mp::ks_energy_bwd_atom", TeamPolicy(NP, kTeamSize),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int i = team.league_rank();
          const int b = batch(i);
          if (!is_pbc(b)) return;
          const int k0 = koff(b), k1 = koff(b + 1);
          const int nk = k1 - k0;
          const int a0 = aoff(b);
          const int na = aoff(b + 1) - a0;
          const int al = i - a0;
          const int pb = cached ? poff(b) : 0;
          const double rx = pos(i, 0), ry = pos(i, 1), rz = pos(i, 2);
          const double q0 = q(i, 0), q1 = q(i, 1), q2 = q(i, 2), q3 = q(i, 3);

          Sum7 gsum;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, nk),
              [&](const int kl, Sum7& acc) {
                const int ki = k0 + kl;
                const double kx = k_vecs(ki, 0), ky = k_vecs(ki, 1), kz = k_vecs(ki, 2);
                double cs, sn;
                if (cached) {
                  cs = cos_kr(pb + kl * na + al);
                  sn = sin_kr(pb + kl * na + al);
                } else {
                  const double ph = kx * rx + ky * ry + kz * rz;
                  cs = Kokkos::cos(ph);
                  sn = Kokkos::sin(ph);
                }
                const double drr = d_raw(ki, 0);
                const double dri = d_raw(ki, 1);

                acc.v[0] += drr * cs - dri * sn;
                const double kq_coeff = -(drr * sn + dri * cs);
                acc.v[1] += kq_coeff * ky;
                acc.v[2] += kq_coeff * kz;
                acc.v[3] += kq_coeff * kx;

                const double k_dot_p = ky * q1 + kz * q2 + kx * q3;
                const double dph =
                    drr * (-q0 * sn - k_dot_p * cs) + dri * (-q0 * cs + k_dot_p * sn);
                acc.v[4] += dph * kx;
                acc.v[5] += dph * ky;
                acc.v[6] += dph * kz;
              },
              gsum);

          Kokkos::single(Kokkos::PerTeam(team), [&]() {
            if (!incl_si) {
              gsum.v[0] -= coul_si(0) * q0;
              gsum.v[1] -= coul_si(1) * q1;
              gsum.v[2] -= coul_si(2) * q2;
              gsum.v[3] -= coul_si(3) * q3;
            }
            d_q(i, 0) += gsum.v[0];
            d_q(i, 1) += gsum.v[1];
            d_q(i, 2) += gsum.v[2];
            d_q(i, 3) += gsum.v[3];
            d_pos(i, 0) += gsum.v[4];
            d_pos(i, 1) += gsum.v[5];
            d_pos(i, 2) += gsum.v[6];
          });
        });
  }
}

}  // namespace mace_polar
