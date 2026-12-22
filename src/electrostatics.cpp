#include "mace_polar/electrostatics.hpp"

#include <cmath>
#include <stdexcept>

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

}  // namespace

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
    kg.k_offsets[b] = static_cast<int>(hk_graph.size());
    const bool p0 = g.pbcs[b][0] != 0, p1 = g.pbcs[b][1] != 0, p2 = g.pbcs[b][2] != 0;
    const bool all_pbc = (p0 && p1 && p2);
    const bool any_pbc_b = (p0 || p1 || p2);
    if (any_pbc_b && !all_pbc)
      throw std::invalid_argument("PolarMACE k-space electrostatics requires all-periodic or all-open PBC");
    if (all_pbc && g.volumes[b] <= 1e-12)
      throw std::invalid_argument("PolarMACE k-space electrostatics requires positive 3D cell volume");
    const bool is_pbc = all_pbc;
    h_is_pbc[b] = is_pbc ? 1 : 0;
    if (is_pbc)
      kg.any_pbc = true;
    else
      kg.any_open = true;
    if (!is_pbc) continue;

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
  upload_into_1d(kg.atom_offsets, g.atom_offsets);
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
                 int64_t(g.atom_offsets[b + 1] - g.atom_offsets[b]);
    }
    h_poff[g.n_graphs] = static_cast<int>(total_p);

    if (total_p > 0 && total_p <= kMaxCachedTrigPairs) {
      kg.has_cached_trig = true;
      kg.total_pairs = static_cast<int>(total_p);
      kg.pair_offsets = ws.i1("ks:poff", g.n_graphs + 1);
      upload_into_1d(kg.pair_offsets, h_poff);
      kg.cos_kr = ws.r1("ks:cos", kg.total_pairs);
      kg.sin_kr = ws.r1("ks:sin", kg.total_pairs);
      update_kspace_trig(kg, g);
    }
  }
  return kg;
}

void update_kspace_trig(KSpaceGeometry& kg, const BatchedGraph& g) {
  if (!kg.has_cached_trig || kg.n_k <= 0) return;
  auto k_vecs = kg.k_vecs;
  auto k_graph = kg.k_graph;
  auto koff = kg.k_offsets_dev;
  auto aoff = kg.atom_offsets;
  auto poff = kg.pair_offsets;
  auto pos = g.positions;
  auto cos_kr = kg.cos_kr;
  auto sin_kr = kg.sin_kr;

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
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Features: Forward
// -----------------------------------------------------------------------------
void gto_features_fwd(Workspace& ws, RView2D out_feat, RView2D q, const BatchedGraph& g,
                      const KSpaceGeometry& kg, const PolarParams& p) {
  Kokkos::deep_copy(ExecSpace(), out_feat, Real(0));
  const int N = g.n_atoms;
  if (N == 0) return;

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

  if (kg.any_open) {
    Kokkos::parallel_for(
        "mp::rs_feat_fwd", RangePolicy(0, N), KOKKOS_LAMBDA(const int j) {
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
    const int n_k = kg.n_k;
    RView2D tilde_rho = ws.r2("ks:trho", std::max(n_k, 1), 2);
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
    Kokkos::parallel_for(
        "mp::ks_feat_proj", TeamPolicy(N, kTeamSize),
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
                      const PolarParams& p) {
  const int N = g.n_atoms;
  if (N == 0) return;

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

  if (kg.any_open) {
    Kokkos::parallel_for(
        "mp::rs_feat_bwd", RangePolicy(0, N), KOKKOS_LAMBDA(const int j) {
          const int b = batch(j);
          if (is_pbc(b)) return;
          const int a0 = aoff(b), a1 = aoff(b + 1);
          const double inv_off = 1.0 / off;

          if (field_si) {
            for (int s = 0; s < n_sig; ++s) {
              Kokkos::atomic_add(&d_q(j, 0), d_feat(j, s) * feat_si_c(s));
              for (int m = 0; m < 3; ++m)
                Kokkos::atomic_add(&d_q(j, 1 + m),
                                   d_feat(j, n_sig + s * 3 + m) * feat_si_c(n_sig + s * 3 + m));
            }
          }

          double dphi[4][8];
          for (int s = 0; s < n_sig; ++s) {
            const double df0 = d_feat(j, s);
            const double dfy = d_feat(j, n_sig + s * 3 + 0);
            const double dfz = d_feat(j, n_sig + s * 3 + 1);
            const double dfx = d_feat(j, n_sig + s * 3 + 2);
            const double l1f = kCoulombPref * c1_arr[s] * inv_off;
            dphi[1][s] = l1f * dfx;
            dphi[2][s] = l1f * dfy;
            dphi[3][s] = l1f * dfz;
            dphi[0][s] = kCoulombPref * kTwoSqrtPi * df0 - (dphi[1][s] + dphi[2][s] + dphi[3][s]);
          }

          const double rj0 = pos(j, 0), rj1 = pos(j, 1), rj2 = pos(j, 2);
          double drj0 = 0.0, drj1 = 0.0, drj2 = 0.0;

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

            double dci[4] = {0.0, 0.0, 0.0, 0.0};
            double dri0 = 0.0, dri1 = 0.0, dri2 = 0.0;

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
                const double inv_d = (d > 1e-15) ? (1.0 / d) : 0.0;
                double d_pair_dd = 0.0;
                for (int s = 0; s < n_sig; ++s) {
                  const double dp = dphi[bv][s];
                  dci[av] += dp * smooth_inv_r(d, tot_w[s]);
                  d_pair_dd += dp * qa * d_smooth_inv_r_dd(d, tot_w[s]);
                }
                const double fac = d_pair_dd * inv_d;
                dri0 += fac * rx;
                dri1 += fac * ry;
                dri2 += fac * rz;
                drj0 -= fac * rx;
                drj1 -= fac * ry;
                drj2 -= fac * rz;
              }
            }

            Kokkos::atomic_add(&d_q(i, 0), dci[0]);
            Kokkos::atomic_add(&d_q(i, 1), (dci[2] - dci[0]) * inv_off);
            Kokkos::atomic_add(&d_q(i, 2), (dci[3] - dci[0]) * inv_off);
            Kokkos::atomic_add(&d_q(i, 3), (dci[1] - dci[0]) * inv_off);
            Kokkos::atomic_add(&d_pos(i, 0), dri0);
            Kokkos::atomic_add(&d_pos(i, 1), dri1);
            Kokkos::atomic_add(&d_pos(i, 2), dri2);
          }

          Kokkos::atomic_add(&d_pos(j, 0), drj0);
          Kokkos::atomic_add(&d_pos(j, 1), drj1);
          Kokkos::atomic_add(&d_pos(j, 2), drj2);
        });
  }

  if (kg.any_pbc) {
    const int n_k = kg.n_k;
    RView2D tilde_rho = ws.r2("ks:b_trho", std::max(n_k, 1), 2);
    RView2D d_trho = ws.r2("ks:b_dtrho", std::max(n_k, 1), 2);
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
    Kokkos::parallel_for(
        "mp::ks_feat_bwd_atom", TeamPolicy(N, kTeamSize),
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
                    const KSpaceGeometry& kg, const PolarParams& p) {
  (void)ws;
  Kokkos::deep_copy(ExecSpace(), energy, Real(0));
  const int N = g.n_atoms;
  if (N == 0) return;

  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_energy_offset;
  const bool incl_si = p.include_electrostatic_self_interaction;
  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto coul_si = p.d_coulomb_self_constants;

  if (kg.any_open) {
    Kokkos::parallel_for(
        "mp::rs_energy_fwd", RangePolicy(0, N), KOKKOS_LAMBDA(const int j) {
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
          Kokkos::atomic_add(&energy(b), ej);
        });
  }

  if (kg.any_pbc) {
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

    if (!incl_si) {
      Kokkos::parallel_for(
          "mp::ks_energy_sub_si", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
            const int b = batch(i);
            if (!is_pbc(b)) return;
            double si = 0.0;
            for (int m = 0; m < 4; ++m) si += coul_si(m) * q(i, m) * q(i, m);
            Kokkos::atomic_add(&energy(b), -0.5 * si);
          });
    }
  }
}

// -----------------------------------------------------------------------------
// GTO Electrostatic Coulomb Energy: Exact Analytic Backward
// -----------------------------------------------------------------------------
void gto_energy_bwd(Workspace& ws, RView2D d_q, RView2D d_pos, RView2D d_strain, RView2D q,
                    const BatchedGraph& g, const KSpaceGeometry& kg, const PolarParams& p) {
  const int N = g.n_atoms;
  if (N == 0) return;

  const double sig_d = p.atomic_multipoles_smearing_width;
  const double off = p.realspace_energy_offset;
  const bool incl_si = p.include_electrostatic_self_interaction;
  auto pos = g.positions;
  auto batch = g.batch;
  auto is_pbc = kg.graph_is_pbc;
  auto aoff = kg.atom_offsets;
  auto coul_si = p.d_coulomb_self_constants;

  if (kg.any_open) {
    Kokkos::parallel_for(
        "mp::rs_energy_bwd", RangePolicy(0, N), KOKKOS_LAMBDA(const int j) {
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
                dcj[bv] += kCoulombPref * qa * smooth_inv_r(d, sig_d);
                const double fac = kCoulombPref * qa * cj[bv] * d_smooth_inv_r_dd(d, sig_d) * inv_d;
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
    const int n_k = kg.n_k;
    RView2D d_raw = ws.r2("ks:ke_draw", std::max(n_k, 1), 2);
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

    Kokkos::parallel_for(
        "mp::ks_energy_bwd_atom", TeamPolicy(N, kTeamSize),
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
