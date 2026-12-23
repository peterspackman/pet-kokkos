#include "mace_polar/neighbors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mace_polar {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void cell_inverse_and_volume(const std::array<double, 9>& cell,
                             std::array<double, 9>& rcell,
                             double& vol) {
  const double a0 = cell[0], a1 = cell[1], a2 = cell[2];
  const double b0 = cell[3], b1 = cell[4], b2 = cell[5];
  const double c0 = cell[6], c1 = cell[7], c2 = cell[8];

  const double bc0 = b1 * c2 - b2 * c1;
  const double bc1 = b2 * c0 - b0 * c2;
  const double bc2 = b0 * c1 - b1 * c0;

  const double ca0 = c1 * a2 - c2 * a1;
  const double ca1 = c2 * a0 - c0 * a2;
  const double ca2 = c0 * a1 - c1 * a0;

  const double ab0 = a1 * b2 - a2 * b1;
  const double ab1 = a2 * b0 - a0 * b2;
  const double ab2 = a0 * b1 - a1 * b0;

  const double det = a0 * bc0 + a1 * bc1 + a2 * bc2;
  vol = std::fabs(det);
  if (vol < 1e-12) {
    rcell.fill(0.0);
    vol = 0.0;
    return;
  }
  const double s = (2.0 * kPi) / det;
  rcell[0] = bc0 * s; rcell[1] = bc1 * s; rcell[2] = bc2 * s;
  rcell[3] = ca0 * s; rcell[4] = ca1 * s; rcell[5] = ca2 * s;
  rcell[6] = ab0 * s; rcell[7] = ab1 * s; rcell[8] = ab2 * s;
}

// Build a non-singular 3x3 cell for mixed PBC (e.g., 2D slab or 1D wire with zero non-periodic
// cell rows) by replacing degenerate non-periodic rows with orthonormal unit vectors.
std::array<double, 9> augment_cell_for_pbc(const std::array<double, 9>& cell,
                                           const std::array<bool, 3>& pbc) {
  std::array<double, 9> out = cell;
  if (!pbc[0] && !pbc[1] && !pbc[2]) return out;
  auto det3 = [](const std::array<double, 9>& m) {
    const double c0 = m[4] * m[8] - m[5] * m[7];
    const double c1 = m[5] * m[6] - m[3] * m[8];
    const double c2 = m[3] * m[7] - m[4] * m[6];
    return std::fabs(m[0] * c0 + m[1] * c1 + m[2] * c2);
  };
  if (pbc[0] && pbc[1] && pbc[2]) return out;
  if (det3(out) > 1e-12) return out;

  // Collect periodic basis vectors
  std::vector<int> p_idx, np_idx;
  for (int d = 0; d < 3; ++d) (pbc[d] ? p_idx : np_idx).push_back(d);

  if (p_idx.size() == 2) {
    const int d0 = p_idx[0], d1 = p_idx[1], dn = np_idx[0];
    const double a[3] = {out[3 * d0 + 0], out[3 * d0 + 1], out[3 * d0 + 2]};
    const double b[3] = {out[3 * d1 + 0], out[3 * d1 + 1], out[3 * d1 + 2]};
    double n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (nn > 1e-12) {
      out[3 * dn + 0] = n[0] / nn;
      out[3 * dn + 1] = n[1] / nn;
      out[3 * dn + 2] = n[2] / nn;
    }
  } else if (p_idx.size() == 1) {
    const int d0 = p_idx[0], dn0 = np_idx[0], dn1 = np_idx[1];
    double a[3] = {out[3 * d0 + 0], out[3 * d0 + 1], out[3 * d0 + 2]};
    const double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (na > 1e-12) {
      a[0] /= na; a[1] /= na; a[2] /= na;
      // Pick axis least aligned with a
      double ref[3] = {0.0, 0.0, 0.0};
      int min_k = (std::fabs(a[0]) <= std::fabs(a[1]) && std::fabs(a[0]) <= std::fabs(a[2]))
                      ? 0
                      : (std::fabs(a[1]) <= std::fabs(a[2]) ? 1 : 2);
      ref[min_k] = 1.0;
      double u[3] = {a[1] * ref[2] - a[2] * ref[1], a[2] * ref[0] - a[0] * ref[2],
                     a[0] * ref[1] - a[1] * ref[0]};
      const double nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      u[0] /= nu; u[1] /= nu; u[2] /= nu;
      double v[3] = {a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2],
                     a[0] * u[1] - a[1] * u[0]};
      out[3 * dn0 + 0] = u[0]; out[3 * dn0 + 1] = u[1]; out[3 * dn0 + 2] = u[2];
      out[3 * dn1 + 0] = v[0]; out[3 * dn1 + 1] = v[1]; out[3 * dn1 + 2] = v[2];
    }
  }
  return out;
}

void compute_perp_widths(const std::array<double, 9>& cell, double h_perp[3]) {
  h_perp[0] = h_perp[1] = h_perp[2] = 0.0;
  const double a[3] = {cell[0], cell[1], cell[2]};
  const double b[3] = {cell[3], cell[4], cell[5]};
  const double c[3] = {cell[6], cell[7], cell[8]};
  const double bc[3] = {b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
                        b[0] * c[1] - b[1] * c[0]};
  const double ca[3] = {c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2],
                        c[0] * a[1] - c[1] * a[0]};
  const double ab[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0]};
  const double vol = std::fabs(a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2]);
  if (vol < 1e-12) return;
  const double nbc = std::sqrt(bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]);
  const double nca = std::sqrt(ca[0] * ca[0] + ca[1] * ca[1] + ca[2] * ca[2]);
  const double nab = std::sqrt(ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]);
  h_perp[0] = vol / nbc;
  h_perp[1] = vol / nca;
  h_perp[2] = vol / nab;
}

void image_ranges_centered(const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                           double cutoff, int n_img[3]) {
  n_img[0] = n_img[1] = n_img[2] = 0;
  if (!pbc[0] && !pbc[1] && !pbc[2]) return;
  const auto aug = augment_cell_for_pbc(cell, pbc);
  double hp[3];
  compute_perp_widths(aug, hp);
  if (hp[0] <= 0.0) return;
  if (pbc[0]) n_img[0] = static_cast<int>(std::ceil(cutoff / hp[0] + 0.5));
  if (pbc[1]) n_img[1] = static_cast<int>(std::ceil(cutoff / hp[1] + 0.5));
  if (pbc[2]) n_img[2] = static_cast<int>(std::ceil(cutoff / hp[2] + 0.5));
}

template <typename V, typename T>
void upload_into_1d(V dst, const std::vector<T>& src) {
  if (src.empty()) return;
  auto h = Kokkos::create_mirror_view(dst);
  for (std::size_t i = 0; i < src.size(); ++i)
    h(i) = static_cast<typename V::non_const_value_type>(src[i]);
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

// Check whether Verlet candidate cache is still valid for the current batch.
bool check_cache_valid(const NeighborCache& cache, const std::vector<System>& systems,
                       double r_max) {
  if (!cache.valid || cache.r_max != r_max || cache.skin <= 0.0) return false;
  const int B = static_cast<int>(systems.size());
  if (B != cache.n_graphs) return false;

  int off = 0;
  for (int b = 0; b < B; ++b) {
    const auto& s = systems[b];
    if (s.n_atoms != cache.n_atoms_per_graph[b]) return false;
    if (static_cast<int>(s.atomic_numbers.size()) != s.n_atoms ||
        static_cast<int>(s.positions.size()) != 3 * s.n_atoms)
      throw std::invalid_argument("System atomic_numbers/positions length mismatch with n_atoms");
    if ((s.pbc[0] ? 1 : 0) != cache.pbcs[b][0] ||
        (s.pbc[1] ? 1 : 0) != cache.pbcs[b][1] ||
        (s.pbc[2] ? 1 : 0) != cache.pbcs[b][2]) return false;
    for (int i = 0; i < s.n_atoms; ++i) {
      if (s.atomic_numbers[i] != cache.atomic_numbers[off + i]) return false;
    }

    double max_d2 = 0.0;
    for (int i = 0; i < s.n_atoms; ++i) {
      const double dx = s.positions[3 * i + 0] - cache.ref_positions[3 * (off + i) + 0];
      const double dy = s.positions[3 * i + 1] - cache.ref_positions[3 * (off + i) + 1];
      const double dz = s.positions[3 * i + 2] - cache.ref_positions[3 * (off + i) + 2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > max_d2) max_d2 = d2;
    }

    // Rigorous upper bound on cell-change drift of shift @ (cell - ref_cell):
    // ||inv(ref_cell) @ (cell - ref_cell)||_F * ((r_max + skin) + ref_diam[b])
    double cell_drift = 0.0;
    const bool is_pbc = (cache.pbcs[b][0] || cache.pbcs[b][1] || cache.pbcs[b][2]);
    if (is_pbc) {
      double dc[9];
      bool same = true;
      for (int k = 0; k < 9; ++k) {
        dc[k] = s.cell[k] - cache.ref_cells[b][k];
        if (dc[k] != 0.0) same = false;
      }
      if (!same) {
        const auto& inv = cache.ref_inv_cells[b];
        double frob2 = 0.0;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            double v = 0.0;
            for (int k = 0; k < 3; ++k) v += inv[r * 3 + k] * dc[k * 3 + c];
            frob2 += v * v;
          }
        }
        cell_drift = std::sqrt(frob2) * (r_max + cache.skin + cache.ref_diam[b]);
      }
    }

    if (2.0 * std::sqrt(max_d2) + cell_drift >= cache.skin * 0.999) return false;
    off += s.n_atoms;
  }
  return true;
}

// Fast O(E_cand) filter from cached candidate (src, dst, shift) pairs -> exact r <= r_max graph!
void filter_candidates_to_graph(Workspace& ws, BatchedGraph& g,
                                IView1D cand_src_off, IView1D cand_dst, IView2D cand_shift,
                                RView2D d_cells, double r_max) {
  const int N = g.n_atoms;
  const double r_max2 = r_max * r_max;
  auto pos = g.positions;
  auto batch = g.batch;

  IView1D d_counts = ws.i1("ng:fcounts", N);
  IView1D d_dst_counts = ws.i1("ng:fdcounts", N, true);

  // Pass 1: count active edges per sender atom (zero atomics!)
  Kokkos::parallel_for(
      "mp::ng_filt_cnt", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
        const int b = batch(i);
        const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);
        const double c0 = d_cells(b, 0), c1 = d_cells(b, 1), c2 = d_cells(b, 2);
        const double c3 = d_cells(b, 3), c4 = d_cells(b, 4), c5 = d_cells(b, 5);
        const double c6 = d_cells(b, 6), c7 = d_cells(b, 7), c8 = d_cells(b, 8);
        const int k0 = cand_src_off(i), k1 = cand_src_off(i + 1);
        int cnt = 0;
        for (int k = k0; k < k1; ++k) {
          const int j = cand_dst(k);
          const double s0 = static_cast<double>(cand_shift(k, 0));
          const double s1 = static_cast<double>(cand_shift(k, 1));
          const double s2 = static_cast<double>(cand_shift(k, 2));
          const double vx = (pos(j, 0) - xi) + s0 * c0 + s1 * c3 + s2 * c6;
          const double vy = (pos(j, 1) - yi) + s0 * c1 + s1 * c4 + s2 * c7;
          const double vz = (pos(j, 2) - zi) + s0 * c2 + s1 * c5 + s2 * c8;
          const double d2 = vx * vx + vy * vy + vz * vz;
          if (d2 > 0.0 && d2 <= r_max2) ++cnt;
        }
        d_counts(i) = cnt;
      });

  g.src_offsets = ws.i1("ng:src_off", N + 1);
  auto src_off = g.src_offsets;
  int total_edges = 0;
  if (N > 0) {
    Kokkos::parallel_scan(
        "mp::ng_fscan", RangePolicy(0, N),
        KOKKOS_LAMBDA(const int i, int& update, const bool final_pass) {
          const int c = d_counts(i);
          if (final_pass) src_off(i) = update;
          update += c;
        },
        total_edges);
  }
  Kokkos::parallel_for(
      "mp::ng_fsrc_end", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
        src_off(N) = total_edges;
      });
  g.n_edges = total_edges;

  g.edge_src = ws.i1("ng:esrc", total_edges);
  g.edge_dst = ws.i1("ng:edst", total_edges);
  g.edge_vec = ws.r2("ng:evec", total_edges, 3);
  g.edge_dist = ws.r1("ng:edist", total_edges);
  g.dst_offsets = ws.i1("ng:dst_off", N + 1, true);
  g.dst_edges = ws.i1("ng:dst_e", total_edges);

  if (total_edges == 0) return;

  auto esrc = g.edge_src;
  auto edst = g.edge_dst;
  auto evec = g.edge_vec;
  auto edist = g.edge_dist;

  // Pass 2: fill active edges (zero atomics on edge_*!) + count receiver degrees
  Kokkos::parallel_for(
      "mp::ng_filt_fill", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
        const int b = batch(i);
        const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);
        const double c0 = d_cells(b, 0), c1 = d_cells(b, 1), c2 = d_cells(b, 2);
        const double c3 = d_cells(b, 3), c4 = d_cells(b, 4), c5 = d_cells(b, 5);
        const double c6 = d_cells(b, 6), c7 = d_cells(b, 7), c8 = d_cells(b, 8);
        const int k0 = cand_src_off(i), k1 = cand_src_off(i + 1);
        int e = src_off(i);
        for (int k = k0; k < k1; ++k) {
          const int j = cand_dst(k);
          const double s0 = static_cast<double>(cand_shift(k, 0));
          const double s1 = static_cast<double>(cand_shift(k, 1));
          const double s2 = static_cast<double>(cand_shift(k, 2));
          const double vx = (pos(j, 0) - xi) + s0 * c0 + s1 * c3 + s2 * c6;
          const double vy = (pos(j, 1) - yi) + s0 * c1 + s1 * c4 + s2 * c7;
          const double vz = (pos(j, 2) - zi) + s0 * c2 + s1 * c5 + s2 * c8;
          const double d2 = vx * vx + vy * vy + vz * vz;
          if (d2 > 0.0 && d2 <= r_max2) {
            esrc(e) = i;
            edst(e) = j;
            evec(e, 0) = vx;
            evec(e, 1) = vy;
            evec(e, 2) = vz;
            edist(e) = Kokkos::sqrt(d2);
            ++e;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            Kokkos::atomic_add(&d_dst_counts(j), 1);
#endif
          }
        }
      });

  // Pass 3: receiver CSR (zero-atomic host sweep on CPU, atomic fill on GPU)
  auto dst_off = g.dst_offsets;
  auto dst_edges = g.dst_edges;
  IView1D d_cursor = ws.i1("ng:fcur", N);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  Kokkos::parallel_scan(
      "mp::ng_fdscan", RangePolicy(0, N),
      KOKKOS_LAMBDA(const int i, int& update, const bool final_pass) {
        const int c = d_dst_counts(i);
        if (final_pass) dst_off(i) = update;
        update += c;
      });
  Kokkos::parallel_for(
      "mp::ng_fdst_end", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
        dst_off(N) = total_edges;
      });
  Kokkos::parallel_for(
      "mp::ng_fdcur_init", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
        d_cursor(i) = dst_off(i);
      });
  Kokkos::parallel_for(
      "mp::ng_fdfill", RangePolicy(0, total_edges), KOKKOS_LAMBDA(const int e) {
        const int j = edst(e);
        const int pos_idx = Kokkos::atomic_fetch_add(&d_cursor(j), 1);
        dst_edges(pos_idx) = e;
      });
#else
  Kokkos::fence();
  int* __restrict__ cnt = d_dst_counts.data();
  const int* __restrict__ ed = edst.data();
  for (int e = 0; e < total_edges; ++e) ++cnt[ed[e]];
  int* __restrict__ doff = dst_off.data();
  int* __restrict__ cur = d_cursor.data();
  int acc = 0;
  for (int i = 0; i < N; ++i) {
    doff[i] = acc;
    cur[i] = acc;
    acc += cnt[i];
  }
  doff[N] = acc;
  int* __restrict__ de = dst_edges.data();
  for (int e = 0; e < total_edges; ++e) de[cur[ed[e]]++] = e;
#endif
}

struct DeviceVerletState {
  double max_d2 = 0.0;
  double max_cdrift = 0.0;
  int bad = 0;
};

struct DeviceVerletReducer {
  using reducer = DeviceVerletReducer;
  using value_type = DeviceVerletState;
  using result_view_type = Kokkos::View<value_type, HostSpace, Kokkos::MemoryUnmanaged>;

  value_type* value;
  KOKKOS_INLINE_FUNCTION explicit DeviceVerletReducer(value_type& v) : value(&v) {}
  KOKKOS_INLINE_FUNCTION void join(value_type& dst, const value_type& src) const {
    if (src.max_d2 > dst.max_d2) dst.max_d2 = src.max_d2;
    if (src.max_cdrift > dst.max_cdrift) dst.max_cdrift = src.max_cdrift;
    dst.bad |= src.bad;
  }
  KOKKOS_INLINE_FUNCTION void init(value_type& val) const {
    val.max_d2 = 0.0;
    val.max_cdrift = 0.0;
    val.bad = 0;
  }
  [[maybe_unused]] KOKKOS_INLINE_FUNCTION value_type& reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(value); }
};

// Shared device candidate builder (cell-list for large 3D PBC boxes, team-parallel all-pairs otherwise).
void build_candidates_on_device(Workspace& ws, int total_atoms, int total_cells,
                                RView2D pos, IView1D d_batch, IView1D d_aoff,
                                RView2D d_cells, RView2D d_icells, IView2D d_pbc, IView2D d_nimg,
                                IView1D d_use_cl, IView2D d_cl_dims, IView1D d_cl_off,
                                double r_cut, bool own_outputs,
                                IView1D& cand_src_off, IView1D& cand_dst, IView2D& cand_shift,
                                int& total_cand) {
  // Compute fractional coordinates & wrapped cell indices on device
  RView2D d_frac = ws.r2("ng:frac", total_atoms, 3);
  IView2D d_fwrap = ws.i2("ng:fwrap", total_atoms, 3);
  IView1D d_atom_cell = ws.i1("ng:acell", total_atoms);
  IView1D d_cell_cnt = ws.i1("ng:ccnt", std::max(total_cells, 1), true);
  Kokkos::parallel_for(
      "mp::ng_frac_cl", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
        const int b = d_batch(i);
        const double rx = pos(i, 0), ry = pos(i, 1), rz = pos(i, 2);
        double f[3];
        for (int k = 0; k < 3; ++k) {
          f[k] = d_pbc(b, k) ? (rx * d_icells(b, 0 * 3 + k) +
                                ry * d_icells(b, 1 * 3 + k) +
                                rz * d_icells(b, 2 * 3 + k))
                             : 0.0;
          d_frac(i, k) = f[k];
        }
        if (d_use_cl(b)) {
          const int nc0 = d_cl_dims(b, 0), nc1 = d_cl_dims(b, 1), nc2 = d_cl_dims(b, 2);
          int w0 = static_cast<int>(Kokkos::floor(f[0]));
          int w1 = static_cast<int>(Kokkos::floor(f[1]));
          int w2 = static_cast<int>(Kokkos::floor(f[2]));
          int c0 = static_cast<int>((f[0] - w0) * nc0);
          int c1 = static_cast<int>((f[1] - w1) * nc1);
          int c2 = static_cast<int>((f[2] - w2) * nc2);
          if (c0 < 0) c0 = 0; else if (c0 >= nc0) { c0 = 0; w0 += 1; }
          if (c1 < 0) c1 = 0; else if (c1 >= nc1) { c1 = 0; w1 += 1; }
          if (c2 < 0) c2 = 0; else if (c2 >= nc2) { c2 = 0; w2 += 1; }
          d_fwrap(i, 0) = w0;
          d_fwrap(i, 1) = w1;
          d_fwrap(i, 2) = w2;
          const int cid = d_cl_off(b) + (c0 * nc1 + c1) * nc2 + c2;
          d_atom_cell(i) = cid;
          Kokkos::atomic_add(&d_cell_cnt(cid), 1);
        }
      });

  // Build cell list CSR (only when total_cells > 0)
  IView1D d_cell_off = ws.i1("ng:coff", std::max(total_cells + 1, 2));
  IView1D d_cell_atoms = ws.i1("ng:catoms", std::max(total_atoms, 1));
  if (total_cells > 0) {
    IView1D d_ccur = ws.i1("ng:ccur", total_cells);
    int sum_cl = 0;
    Kokkos::parallel_scan(
        "mp::ng_cscan", RangePolicy(0, total_cells),
        KOKKOS_LAMBDA(const int c, int& update, const bool final_pass) {
          const int cnt = d_cell_cnt(c);
          if (final_pass) d_cell_off(c) = update;
          update += cnt;
        },
        sum_cl);
    Kokkos::parallel_for(
        "mp::ng_cend", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
          d_cell_off(total_cells) = sum_cl;
        });
    Kokkos::parallel_for(
        "mp::ng_ccur_init", RangePolicy(0, total_cells), KOKKOS_LAMBDA(const int c) {
          d_ccur(c) = d_cell_off(c);
        });
    Kokkos::parallel_for(
        "mp::ng_cfill", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
          if (d_use_cl(d_batch(i))) {
            const int cid = d_atom_cell(i);
            const int slot = Kokkos::atomic_fetch_add(&d_ccur(cid), 1);
            d_cell_atoms(slot) = i;
          }
        });
  }

  const double r_cut2 = r_cut * r_cut;
  const float r_cut2_pad = static_cast<float>((r_cut + 1e-3) * (r_cut + 1e-3));
  IView1D d_counts = ws.i1("ng:counts", total_atoms);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  constexpr int kNgTeam = 64;
#else
  constexpr int kNgTeam = 1;
#endif

  Kokkos::parallel_for(
      "mp::ng_count", TeamPolicy(total_atoms, kNgTeam),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int i = team.league_rank();
        const int b = d_batch(i);
        const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);

        if (d_use_cl(b)) {
          const int nc0 = d_cl_dims(b, 0), nc1 = d_cl_dims(b, 1), nc2 = d_cl_dims(b, 2);
          const int cl_base = d_cl_off(b);
          const int local_cid = d_atom_cell(i) - cl_base;
          const int c2_i = local_cid % nc2;
          const int c1_i = (local_cid / nc2) % nc1;
          const int c0_i = local_cid / (nc1 * nc2);
          const int wi0 = d_fwrap(i, 0), wi1 = d_fwrap(i, 1), wi2 = d_fwrap(i, 2);
          const double m0 = d_cells(b, 0), m1 = d_cells(b, 1), m2 = d_cells(b, 2);
          const double m3 = d_cells(b, 3), m4 = d_cells(b, 4), m5 = d_cells(b, 5);
          const double m6 = d_cells(b, 6), m7 = d_cells(b, 7), m8 = d_cells(b, 8);

          int cnt = 0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, 27),
              [&](const int nb_idx, int& lcnt) {
                const int d2 = (nb_idx % 3) - 1;
                const int d1 = ((nb_idx / 3) % 3) - 1;
                const int d0 = (nb_idx / 9) - 1;
                int n0 = c0_i + d0, sh0 = 0;
                if (n0 < 0) { n0 += nc0; sh0 = -1; } else if (n0 >= nc0) { n0 -= nc0; sh0 = 1; }
                int n1 = c1_i + d1, sh1 = 0;
                if (n1 < 0) { n1 += nc1; sh1 = -1; } else if (n1 >= nc1) { n1 -= nc1; sh1 = 1; }
                int n2 = c2_i + d2, sh2 = 0;
                if (n2 < 0) { n2 += nc2; sh2 = -1; } else if (n2 >= nc2) { n2 -= nc2; sh2 = 1; }
                const int ncid = cl_base + (n0 * nc1 + n1) * nc2 + n2;
                const int p0 = d_cell_off(ncid), p1 = d_cell_off(ncid + 1);
                for (int p = p0; p < p1; ++p) {
                  const int j = d_cell_atoms(p);
                  const int s0 = wi0 - d_fwrap(j, 0) + sh0;
                  const int s1 = wi1 - d_fwrap(j, 1) + sh1;
                  const int s2 = wi2 - d_fwrap(j, 2) + sh2;
                  if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                  const double vx = (pos(j, 0) - xi) + s0 * m0 + s1 * m3 + s2 * m6;
                  const double vy = (pos(j, 1) - yi) + s0 * m1 + s1 * m4 + s2 * m7;
                  const double vz = (pos(j, 2) - zi) + s0 * m2 + s1 * m5 + s2 * m8;
                  const double dist2 = vx * vx + vy * vy + vz * vz;
                  if (dist2 > 0.0 && dist2 <= r_cut2) ++lcnt;
                }
              },
              cnt);
          Kokkos::single(Kokkos::PerTeam(team), [&]() { d_counts(i) = cnt; });
          return;
        }

        const int a0 = d_aoff(b), a1 = d_aoff(b + 1);
        const int na = a1 - a0;
        const int ni0 = d_nimg(b, 0), ni1 = d_nimg(b, 1), ni2 = d_nimg(b, 2);
        const bool is_pbc = (d_pbc(b, 0) || d_pbc(b, 1) || d_pbc(b, 2));
        const double fi0 = d_frac(i, 0), fi1 = d_frac(i, 1), fi2 = d_frac(i, 2);

        const float fc0 = static_cast<float>(d_cells(b, 0));
        const float fc1 = static_cast<float>(d_cells(b, 1));
        const float fc2 = static_cast<float>(d_cells(b, 2));
        const float fc3 = static_cast<float>(d_cells(b, 3));
        const float fc4 = static_cast<float>(d_cells(b, 4));
        const float fc5 = static_cast<float>(d_cells(b, 5));
        const float fc6 = static_cast<float>(d_cells(b, 6));
        const float fc7 = static_cast<float>(d_cells(b, 7));
        const float fc8 = static_cast<float>(d_cells(b, 8));

        int cnt = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, na),
            [&](const int jl, int& lcnt) {
              const int j = a0 + jl;
              const double dx0 = pos(j, 0) - xi;
              const double dy0 = pos(j, 1) - yi;
              const double dz0 = pos(j, 2) - zi;
              if (is_pbc) {
                const int s0b = d_pbc(b, 0) ? static_cast<int>(Kokkos::round(fi0 - d_frac(j, 0))) : 0;
                const int s1b = d_pbc(b, 1) ? static_cast<int>(Kokkos::round(fi1 - d_frac(j, 1))) : 0;
                const int s2b = d_pbc(b, 2) ? static_cast<int>(Kokkos::round(fi2 - d_frac(j, 2))) : 0;
                const double dx_b = dx0 + s0b * d_cells(b, 0) + s1b * d_cells(b, 3) + s2b * d_cells(b, 6);
                const double dy_b = dy0 + s0b * d_cells(b, 1) + s1b * d_cells(b, 4) + s2b * d_cells(b, 7);
                const double dz_b = dz0 + s0b * d_cells(b, 2) + s1b * d_cells(b, 5) + s2b * d_cells(b, 8);
                const float fdx = static_cast<float>(dx_b);
                const float fdy = static_cast<float>(dy_b);
                const float fdz = static_cast<float>(dz_b);
                for (int ds0 = -ni0; ds0 <= ni0; ++ds0) {
                  const int s0 = s0b + ds0;
                  for (int ds1 = -ni1; ds1 <= ni1; ++ds1) {
                    const int s1 = s1b + ds1;
                    const float bx = fdx + ds0 * fc0 + ds1 * fc3;
                    const float by = fdy + ds0 * fc1 + ds1 * fc4;
                    const float bz = fdz + ds0 * fc2 + ds1 * fc5;
                    for (int ds2 = -ni2; ds2 <= ni2; ++ds2) {
                      const int s2 = s2b + ds2;
                      if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                      const float fvx = bx + ds2 * fc6;
                      const float fvy = by + ds2 * fc7;
                      const float fvz = bz + ds2 * fc8;
                      if (fvx * fvx + fvy * fvy + fvz * fvz > r_cut2_pad) continue;
                      const double vx = dx_b + ds0 * d_cells(b, 0) + ds1 * d_cells(b, 3) + ds2 * d_cells(b, 6);
                      const double vy = dy_b + ds0 * d_cells(b, 1) + ds1 * d_cells(b, 4) + ds2 * d_cells(b, 7);
                      const double vz = dz_b + ds0 * d_cells(b, 2) + ds1 * d_cells(b, 5) + ds2 * d_cells(b, 8);
                      const double d2 = vx * vx + vy * vy + vz * vz;
                      if (d2 > 0.0 && d2 <= r_cut2) ++lcnt;
                    }
                  }
                }
              } else {
                if (i != j) {
                  const double d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                  if (d2 > 0.0 && d2 <= r_cut2) ++lcnt;
                }
              }
            },
            cnt);
        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_counts(i) = cnt; });
      });

  cand_src_off =
      own_outputs ? IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:soff"), total_atoms + 1)
                  : ws.i1("ng:csoff", total_atoms + 1);
  total_cand = 0;
  if (total_atoms > 0) {
    Kokkos::parallel_scan(
        "mp::ng_scan", RangePolicy(0, total_atoms),
        KOKKOS_LAMBDA(const int i, int& update, const bool final_pass) {
          const int c = d_counts(i);
          if (final_pass) cand_src_off(i) = update;
          update += c;
        },
        total_cand);
  }
  Kokkos::parallel_for(
      "mp::ng_src_end", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
        cand_src_off(total_atoms) = total_cand;
      });

  cand_dst =
      own_outputs ? IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:cdst"), std::max(total_cand, 1))
                  : ws.i1("ng:cdst", std::max(total_cand, 1));
  cand_shift =
      own_outputs ? IView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:csh"), std::max(total_cand, 1), 3)
                  : ws.i2("ng:csh", std::max(total_cand, 1), 3);

  if (total_cand > 0) {
    IView1D d_cursor = ws.i1("ng:cursor", total_atoms);
    Kokkos::parallel_for(
        "mp::ng_cur_init", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
          d_cursor(i) = cand_src_off(i);
        });

    Kokkos::parallel_for(
        "mp::ng_fill", TeamPolicy(total_atoms, kNgTeam),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int i = team.league_rank();
          const int b = d_batch(i);
          const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);

          if (d_use_cl(b)) {
            const int nc0 = d_cl_dims(b, 0), nc1 = d_cl_dims(b, 1), nc2 = d_cl_dims(b, 2);
            const int cl_base = d_cl_off(b);
            const int local_cid = d_atom_cell(i) - cl_base;
            const int c2_i = local_cid % nc2;
            const int c1_i = (local_cid / nc2) % nc1;
            const int c0_i = local_cid / (nc1 * nc2);
            const int wi0 = d_fwrap(i, 0), wi1 = d_fwrap(i, 1), wi2 = d_fwrap(i, 2);
            const double m0 = d_cells(b, 0), m1 = d_cells(b, 1), m2 = d_cells(b, 2);
            const double m3 = d_cells(b, 3), m4 = d_cells(b, 4), m5 = d_cells(b, 5);
            const double m6 = d_cells(b, 6), m7 = d_cells(b, 7), m8 = d_cells(b, 8);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 27), [&](const int nb_idx) {
              const int d2 = (nb_idx % 3) - 1;
              const int d1 = ((nb_idx / 3) % 3) - 1;
              const int d0 = (nb_idx / 9) - 1;
              int n0 = c0_i + d0, sh0 = 0;
              if (n0 < 0) { n0 += nc0; sh0 = -1; } else if (n0 >= nc0) { n0 -= nc0; sh0 = 1; }
              int n1 = c1_i + d1, sh1 = 0;
              if (n1 < 0) { n1 += nc1; sh1 = -1; } else if (n1 >= nc1) { n1 -= nc1; sh1 = 1; }
              int n2 = c2_i + d2, sh2 = 0;
              if (n2 < 0) { n2 += nc2; sh2 = -1; } else if (n2 >= nc2) { n2 -= nc2; sh2 = 1; }
              const int ncid = cl_base + (n0 * nc1 + n1) * nc2 + n2;
              const int p0 = d_cell_off(ncid), p1 = d_cell_off(ncid + 1);
              for (int p = p0; p < p1; ++p) {
                const int j = d_cell_atoms(p);
                const int s0 = wi0 - d_fwrap(j, 0) + sh0;
                const int s1 = wi1 - d_fwrap(j, 1) + sh1;
                const int s2 = wi2 - d_fwrap(j, 2) + sh2;
                if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                const double vx = (pos(j, 0) - xi) + s0 * m0 + s1 * m3 + s2 * m6;
                const double vy = (pos(j, 1) - yi) + s0 * m1 + s1 * m4 + s2 * m7;
                const double vz = (pos(j, 2) - zi) + s0 * m2 + s1 * m5 + s2 * m8;
                const double dist2 = vx * vx + vy * vy + vz * vz;
                if (dist2 > 0.0 && dist2 <= r_cut2) {
                  const int e = (kNgTeam > 1) ? Kokkos::atomic_fetch_add(&d_cursor(i), 1)
                                              : d_cursor(i)++;
                  cand_dst(e) = j;
                  cand_shift(e, 0) = s0;
                  cand_shift(e, 1) = s1;
                  cand_shift(e, 2) = s2;
                }
              }
            });
            return;
          }

          const int a0 = d_aoff(b), a1 = d_aoff(b + 1);
          const int na = a1 - a0;
          const int ni0 = d_nimg(b, 0), ni1 = d_nimg(b, 1), ni2 = d_nimg(b, 2);
          const bool is_pbc = (d_pbc(b, 0) || d_pbc(b, 1) || d_pbc(b, 2));
          const double fi0 = d_frac(i, 0), fi1 = d_frac(i, 1), fi2 = d_frac(i, 2);

          const float fc0 = static_cast<float>(d_cells(b, 0));
          const float fc1 = static_cast<float>(d_cells(b, 1));
          const float fc2 = static_cast<float>(d_cells(b, 2));
          const float fc3 = static_cast<float>(d_cells(b, 3));
          const float fc4 = static_cast<float>(d_cells(b, 4));
          const float fc5 = static_cast<float>(d_cells(b, 5));
          const float fc6 = static_cast<float>(d_cells(b, 6));
          const float fc7 = static_cast<float>(d_cells(b, 7));
          const float fc8 = static_cast<float>(d_cells(b, 8));

          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na), [&](const int jl) {
            const int j = a0 + jl;
            const double dx0 = pos(j, 0) - xi;
            const double dy0 = pos(j, 1) - yi;
            const double dz0 = pos(j, 2) - zi;
            if (is_pbc) {
              const int s0b = d_pbc(b, 0) ? static_cast<int>(Kokkos::round(fi0 - d_frac(j, 0))) : 0;
              const int s1b = d_pbc(b, 1) ? static_cast<int>(Kokkos::round(fi1 - d_frac(j, 1))) : 0;
              const int s2b = d_pbc(b, 2) ? static_cast<int>(Kokkos::round(fi2 - d_frac(j, 2))) : 0;
              const double dx_b = dx0 + s0b * d_cells(b, 0) + s1b * d_cells(b, 3) + s2b * d_cells(b, 6);
              const double dy_b = dy0 + s0b * d_cells(b, 1) + s1b * d_cells(b, 4) + s2b * d_cells(b, 7);
              const double dz_b = dz0 + s0b * d_cells(b, 2) + s1b * d_cells(b, 5) + s2b * d_cells(b, 8);
              const float fdx = static_cast<float>(dx_b);
              const float fdy = static_cast<float>(dy_b);
              const float fdz = static_cast<float>(dz_b);
              for (int ds0 = -ni0; ds0 <= ni0; ++ds0) {
                const int s0 = s0b + ds0;
                for (int ds1 = -ni1; ds1 <= ni1; ++ds1) {
                  const int s1 = s1b + ds1;
                  const float bx = fdx + ds0 * fc0 + ds1 * fc3;
                  const float by = fdy + ds0 * fc1 + ds1 * fc4;
                  const float bz = fdz + ds0 * fc2 + ds1 * fc5;
                  for (int ds2 = -ni2; ds2 <= ni2; ++ds2) {
                    const int s2 = s2b + ds2;
                    if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                    const float fvx = bx + ds2 * fc6;
                    const float fvy = by + ds2 * fc7;
                    const float fvz = bz + ds2 * fc8;
                    if (fvx * fvx + fvy * fvy + fvz * fvz > r_cut2_pad) continue;
                    const double vx = dx_b + ds0 * d_cells(b, 0) + ds1 * d_cells(b, 3) + ds2 * d_cells(b, 6);
                    const double vy = dy_b + ds0 * d_cells(b, 1) + ds1 * d_cells(b, 4) + ds2 * d_cells(b, 7);
                    const double vz = dz_b + ds0 * d_cells(b, 2) + ds1 * d_cells(b, 5) + ds2 * d_cells(b, 8);
                    const double d2 = vx * vx + vy * vy + vz * vz;
                    if (d2 > 0.0 && d2 <= r_cut2) {
                      const int e = (kNgTeam > 1) ? Kokkos::atomic_fetch_add(&d_cursor(i), 1)
                                                  : d_cursor(i)++;
                      cand_dst(e) = j;
                      cand_shift(e, 0) = s0;
                      cand_shift(e, 1) = s1;
                      cand_shift(e, 2) = s2;
                    }
                  }
                }
              }
            } else {
              if (i != j) {
                const double d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                if (d2 > 0.0 && d2 <= r_cut2) {
                  const int e = (kNgTeam > 1) ? Kokkos::atomic_fetch_add(&d_cursor(i), 1)
                                              : d_cursor(i)++;
                  cand_dst(e) = j;
                  cand_shift(e, 0) = 0;
                  cand_shift(e, 1) = 0;
                  cand_shift(e, 2) = 0;
                }
              }
            }
          });
        });
  }
}

double resolve_skin(double skin_opt) {
  if (skin_opt >= 0.0) return skin_opt;
  static const double default_skin = [] {
    const char* e = std::getenv("MACE_POLAR_NEIGHBOR_SKIN");
    if (!e) return 0.5;
    return std::max(0.0, std::atof(e));
  }();
  return default_skin;
}

}  // namespace

BatchedGraph build_batched_graph(Workspace& ws,
                                 const std::vector<System>& systems,
                                 const std::vector<int>& z_to_species,
                                 double r_max,
                                 NeighborCache* cache,
                                 double skin_opt) {
  const double eff_skin = resolve_skin(skin_opt);

  BatchedGraph g;
  g.n_graphs = static_cast<int>(systems.size());
  g.atom_offsets.resize(g.n_graphs + 1, 0);
  g.n_atoms_per_graph.resize(g.n_graphs, 0);
  g.cells.resize(g.n_graphs);
  g.rcells.resize(g.n_graphs);
  g.volumes.resize(g.n_graphs, 0.0);
  g.pbcs.resize(g.n_graphs);
  g.total_charges.resize(g.n_graphs);
  g.total_spins.resize(g.n_graphs);
  g.external_fields.resize(g.n_graphs);

  int total_atoms = 0;
  for (int b = 0; b < g.n_graphs; ++b) {
    g.atom_offsets[b] = total_atoms;
    g.n_atoms_per_graph[b] = systems[b].n_atoms;
    total_atoms += systems[b].n_atoms;
  }
  g.atom_offsets[g.n_graphs] = total_atoms;
  g.n_atoms = total_atoms;

  std::vector<double> h_pos(std::size_t(total_atoms) * 3);
  std::vector<double> h_cells(std::size_t(g.n_graphs) * 9, 0.0);
  for (int b = 0; b < g.n_graphs; ++b) {
    const auto& sys = systems[b];
    const int off = g.atom_offsets[b];
    g.cells[b] = sys.cell;
    g.pbcs[b] = {sys.pbc[0] ? 1 : 0, sys.pbc[1] ? 1 : 0, sys.pbc[2] ? 1 : 0};
    g.total_charges[b] = sys.total_charge;
    g.total_spins[b] = sys.total_spin;
    g.external_fields[b] = sys.external_field;
    cell_inverse_and_volume(sys.cell, g.rcells[b], g.volumes[b]);
    for (int k = 0; k < 9; ++k) h_cells[9 * b + k] = sys.cell[k];
    for (int i = 0; i < sys.n_atoms; ++i) {
      h_pos[3 * (off + i) + 0] = sys.positions[3 * i + 0];
      h_pos[3 * (off + i) + 1] = sys.positions[3 * i + 1];
      h_pos[3 * (off + i) + 2] = sys.positions[3 * i + 2];
    }
  }

  g.positions = ws.r2("ng:pos", total_atoms, 3);
  RView2D d_cells = ws.r2("ng:cells", g.n_graphs, 9);
  upload_into_2d(g.positions, h_pos, total_atoms, 3);
  upload_into_2d(d_cells, h_cells, g.n_graphs, 9);

  // Fast path: Verlet skin cache HIT!
  if (cache && eff_skin > 0.0 && cache->skin == eff_skin && check_cache_valid(*cache, systems, r_max)) {
    g.species = cache->species;
    g.batch = cache->batch;
    filter_candidates_to_graph(ws, g, cache->cand_src_off, cache->cand_dst, cache->cand_shift,
                               d_cells, r_max);
    return g;
  }

  // Cache MISS (or uncached): build full candidate list up to r_cut = r_max + skin
  const double skin = (cache != nullptr) ? eff_skin : 0.0;
  const double r_cut = r_max + skin;

  std::vector<int> h_species(total_atoms);
  std::vector<int> h_batch(total_atoms);
  std::vector<int> h_z_flat(total_atoms);
  std::vector<double> h_inv_cells(std::size_t(g.n_graphs) * 9, 0.0);
  std::vector<int> h_pbc(std::size_t(g.n_graphs) * 3, 0);
  std::vector<int> h_nimg(std::size_t(g.n_graphs) * 3, 0);
  std::vector<std::array<double, 9>> inv_cells_arr(g.n_graphs);
  std::vector<double> ref_diam(g.n_graphs, 0.0);

  // Per-graph cell-list parameters (used when periodic 3D box has >= 3 cells along every axis!)
  std::vector<int> h_use_cl(g.n_graphs, 0);
  std::vector<int> h_cl_dims(std::size_t(g.n_graphs) * 3, 1);
  std::vector<int> h_cl_off(g.n_graphs + 1, 0);
  int total_cells = 0;

  for (int b = 0; b < g.n_graphs; ++b) {
    const auto& sys = systems[b];
    if (static_cast<int>(sys.atomic_numbers.size()) != sys.n_atoms ||
        static_cast<int>(sys.positions.size()) != 3 * sys.n_atoms)
      throw std::invalid_argument("System atomic_numbers/positions length mismatch with n_atoms");
    const int off = g.atom_offsets[b];
    const int na = sys.n_atoms;
    inv_cells_arr[b].fill(0.0);
    const bool any_pbc_b = (sys.pbc[0] || sys.pbc[1] || sys.pbc[2]);
    if (any_pbc_b) {
      const auto aug_cell = augment_cell_for_pbc(sys.cell, sys.pbc);
      std::array<double, 9> aug_rcell{};
      double aug_vol = 0.0;
      cell_inverse_and_volume(aug_cell, aug_rcell, aug_vol);
      if (aug_vol > 1e-12) {
        const double inv2pi = 1.0 / (2.0 * kPi);
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            const double v = aug_rcell[c * 3 + r] * inv2pi;
            h_inv_cells[9 * b + r * 3 + c] = v;
            inv_cells_arr[b][r * 3 + c] = v;
          }
      }
    }
    int n_img[3] = {0, 0, 0};
    image_ranges_centered(sys.cell, sys.pbc, r_cut, n_img);
    for (int d = 0; d < 3; ++d) {
      h_pbc[3 * b + d] = g.pbcs[b][d];
      h_nimg[3 * b + d] = n_img[d];
    }

    // Check if 3D periodic cell list applies (strictly >= 3 bins per axis -> 27 unique neighbor cells!)
    h_cl_off[b] = total_cells;
    if (sys.pbc[0] && sys.pbc[1] && sys.pbc[2] && na >= 128 && g.volumes[b] > 1e-12) {
      double hp[3];
      compute_perp_widths(sys.cell, hp);
      const double r_cut_safe = r_cut * (1.0 + 1e-9);
      int nc0 = static_cast<int>(std::min(32.0, std::floor(hp[0] / r_cut_safe)));
      int nc1 = static_cast<int>(std::min(32.0, std::floor(hp[1] / r_cut_safe)));
      int nc2 = static_cast<int>(std::min(32.0, std::floor(hp[2] / r_cut_safe)));
      if (nc0 >= 3 && nc1 >= 3 && nc2 >= 3) {
        h_use_cl[b] = 1;
        h_cl_dims[3 * b + 0] = nc0;
        h_cl_dims[3 * b + 1] = nc1;
        h_cl_dims[3 * b + 2] = nc2;
        total_cells += nc0 * nc1 * nc2;
      }
    }

    double mx = 0.0, my = 0.0, mz = 0.0;
    for (int i = 0; i < na; ++i) {
      const int z = sys.atomic_numbers.at(i);
      if (z < 0 || z >= static_cast<int>(z_to_species.size()) || z_to_species[z] < 0)
        throw std::runtime_error("Unsupported atomic number Z=" + std::to_string(z));
      h_species[off + i] = z_to_species[z];
      h_batch[off + i] = b;
      h_z_flat[off + i] = z;
      mx += sys.positions[3 * i + 0];
      my += sys.positions[3 * i + 1];
      mz += sys.positions[3 * i + 2];
    }
    if (na > 0) {
      mx /= na; my /= na; mz /= na;
      double rmax2 = 0.0;
      for (int i = 0; i < na; ++i) {
        const double dx = sys.positions[3 * i + 0] - mx;
        const double dy = sys.positions[3 * i + 1] - my;
        const double dz = sys.positions[3 * i + 2] - mz;
        rmax2 = std::max(rmax2, dx * dx + dy * dy + dz * dz);
      }
      ref_diam[b] = 2.0 * std::sqrt(rmax2);
    }
  }
  h_cl_off[g.n_graphs] = total_cells;

  IView1D d_spec = cache ? IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:spec"), total_atoms)
                         : ws.i1("ng:spec", total_atoms);
  IView1D d_batch = cache ? IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:batch"), total_atoms)
                          : ws.i1("ng:batch", total_atoms);
  IView1D d_aoff = ws.i1("ng:aoff", g.n_graphs + 1);
  RView2D d_icells = ws.r2("ng:icells", g.n_graphs, 9);
  IView2D d_pbc = ws.i2("ng:pbc", g.n_graphs, 3);
  IView2D d_nimg = ws.i2("ng:nimg", g.n_graphs, 3);
  IView1D d_use_cl = ws.i1("ng:use_cl", g.n_graphs);
  IView2D d_cl_dims = ws.i2("ng:cl_dims", g.n_graphs, 3);
  IView1D d_cl_off = ws.i1("ng:cl_off", g.n_graphs + 1);

  upload_into_1d(d_spec, h_species);
  upload_into_1d(d_batch, h_batch);
  upload_into_1d(d_aoff, g.atom_offsets);
  upload_into_2d(d_icells, h_inv_cells, g.n_graphs, 9);
  upload_into_2d(d_pbc, h_pbc, g.n_graphs, 3);
  upload_into_2d(d_nimg, h_nimg, g.n_graphs, 3);
  upload_into_1d(d_use_cl, h_use_cl);
  upload_into_2d(d_cl_dims, h_cl_dims, g.n_graphs, 3);
  upload_into_1d(d_cl_off, h_cl_off);

  g.species = d_spec;
  g.batch = d_batch;

  IView1D cand_src_off, cand_dst;
  IView2D cand_shift;
  int total_cand = 0;
  build_candidates_on_device(ws, total_atoms, total_cells, g.positions, d_batch, d_aoff,
                             d_cells, d_icells, d_pbc, d_nimg, d_use_cl, d_cl_dims, d_cl_off,
                             r_cut, cache != nullptr && skin > 0.0,
                             cand_src_off, cand_dst, cand_shift, total_cand);

  // Save cache snapshot if enabled
  if (cache && skin > 0.0) {
    cache->valid = true;
    cache->device_refs_valid = false;
    cache->r_max = r_max;
    cache->skin = skin;
    cache->n_graphs = g.n_graphs;
    cache->n_atoms = total_atoms;
    cache->n_cand = total_cand;
    cache->atom_offsets = g.atom_offsets;
    cache->n_atoms_per_graph = g.n_atoms_per_graph;
    cache->atomic_numbers = std::move(h_z_flat);
    cache->pbcs = g.pbcs;
    cache->ref_cells = g.cells;
    cache->ref_inv_cells = std::move(inv_cells_arr);
    cache->ref_diam = std::move(ref_diam);
    cache->ref_positions = std::move(h_pos);
    cache->species = d_spec;
    cache->batch = d_batch;
    cache->cand_src_off = cand_src_off;
    cache->cand_dst = cand_dst;
    cache->cand_shift = cand_shift;
  }

  filter_candidates_to_graph(ws, g, cand_src_off, cand_dst, cand_shift, d_cells, r_max);
  return g;
}

BatchedGraph build_batched_graph_device(Workspace& ws,
                                        int B, int Ntot,
                                        RView2D pos, IView1D sid, IView1D spec,
                                        IView1D soff, IView1D scnt, IView1D sper,
                                        RView2D scell,
                                        double r_max,
                                        NeighborCache* cache,
                                        double skin_opt,
                                        bool need_host_cells) {
  const double eff_skin = resolve_skin(skin_opt);
  if (static_cast<int>(pos.extent(0)) > Ntot)
    pos = Kokkos::subview(pos, std::make_pair(0, Ntot), Kokkos::ALL);
  if (static_cast<int>(sid.extent(0)) > Ntot)
    sid = Kokkos::subview(sid, std::make_pair(0, Ntot));
  if (static_cast<int>(spec.extent(0)) > Ntot)
    spec = Kokkos::subview(spec, std::make_pair(0, Ntot));
  if (static_cast<int>(soff.extent(0)) > B)
    soff = Kokkos::subview(soff, std::make_pair(0, B));
  if (static_cast<int>(scnt.extent(0)) > B)
    scnt = Kokkos::subview(scnt, std::make_pair(0, B));
  if (static_cast<int>(sper.extent(0)) > B)
    sper = Kokkos::subview(sper, std::make_pair(0, B));
  if (static_cast<int>(scell.extent(0)) > B)
    scell = Kokkos::subview(scell, std::make_pair(0, B), Kokkos::ALL);

  BatchedGraph g;
  g.n_graphs = B;
  g.n_atoms = Ntot;
  g.positions = pos;
  g.species = spec;
  g.batch = sid;

  auto populate_host_cells = [&]() {
    auto h_soff = Kokkos::create_mirror_view_and_copy(HostSpace(), soff);
    auto h_scnt = Kokkos::create_mirror_view_and_copy(HostSpace(), scnt);
    auto h_sper = Kokkos::create_mirror_view_and_copy(HostSpace(), sper);
    auto h_scell = Kokkos::create_mirror_view_and_copy(HostSpace(), scell);
    g.atom_offsets.resize(B + 1, 0);
    g.n_atoms_per_graph.resize(B, 0);
    g.cells.resize(B);
    g.rcells.resize(B);
    g.volumes.resize(B, 0.0);
    g.pbcs.resize(B);
    for (int b = 0; b < B; ++b) {
      g.atom_offsets[b] = h_soff(b);
      g.n_atoms_per_graph[b] = h_scnt(b);
      g.pbcs[b] = {(h_sper(b) & 1) ? 1 : 0, (h_sper(b) & 2) ? 1 : 0, (h_sper(b) & 4) ? 1 : 0};
      for (int k = 0; k < 9; ++k) g.cells[b][k] = h_scell(b, k);
      cell_inverse_and_volume(g.cells[b], g.rcells[b], g.volumes[b]);
    }
    g.atom_offsets[B] = Ntot;
  };

  // Fast path: zero-host-copy device Verlet skin validity check!
  if (cache && eff_skin > 0.0 && cache->valid && cache->device_refs_valid &&
      cache->r_max == r_max && cache->skin == eff_skin &&
      cache->n_graphs == B && cache->n_atoms == Ntot) {
    auto c_pos = cache->d_ref_pos;
    auto c_spec = cache->species;
    auto c_batch = cache->batch;
    auto c_cells = cache->d_ref_cells;
    auto c_icells = cache->d_ref_inv_cells;
    auto c_diam = cache->d_ref_diam;
    auto c_soff = cache->d_soff;
    auto c_scnt = cache->d_scnt;
    auto c_sper = cache->d_sper;
    const double r_cut_ref = r_max + eff_skin;

    DeviceVerletState st;
    Kokkos::parallel_reduce(
        "mp::ng_dev_verlet", RangePolicy(0, Ntot + B),
        KOKKOS_LAMBDA(const int idx, DeviceVerletState& loc) {
          if (idx < Ntot) {
            if (spec(idx) != c_spec(idx) || sid(idx) != c_batch(idx)) {
              loc.bad = 1;
              return;
            }
            const double dx = pos(idx, 0) - c_pos(idx, 0);
            const double dy = pos(idx, 1) - c_pos(idx, 1);
            const double dz = pos(idx, 2) - c_pos(idx, 2);
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > loc.max_d2) loc.max_d2 = d2;
          } else {
            const int b = idx - Ntot;
            if (soff(b) != c_soff(b) || scnt(b) != c_scnt(b) || sper(b) != c_sper(b)) {
              loc.bad = 1;
              return;
            }
            if (sper(b) != 0) {
              double dc[9];
              bool same = true;
              for (int k = 0; k < 9; ++k) {
                dc[k] = scell(b, k) - c_cells(b, k);
                if (dc[k] != 0.0) same = false;
              }
              if (!same) {
                double frob2 = 0.0;
                for (int r = 0; r < 3; ++r) {
                  for (int c = 0; c < 3; ++c) {
                    double v = 0.0;
                    for (int k = 0; k < 3; ++k) v += c_icells(b, r * 3 + k) * dc[k * 3 + c];
                    frob2 += v * v;
                  }
                }
                const double cd = Kokkos::sqrt(frob2) * (r_cut_ref + c_diam(b));
                if (cd > loc.max_cdrift) loc.max_cdrift = cd;
              }
            }
          }
        },
        DeviceVerletReducer(st));

    if (st.bad == 0 && (2.0 * std::sqrt(st.max_d2) + st.max_cdrift) < eff_skin * 0.999) {
      if (need_host_cells) populate_host_cells();
      filter_candidates_to_graph(ws, g, cache->cand_src_off, cache->cand_dst, cache->cand_shift,
                                 scell, r_max);
      return g;
    }
  }

  // Cache MISS: copy ONLY tiny per-graph metadata (B scalars + B*9 cells; NEVER pos or spec!)
  populate_host_cells();
  const double skin = (cache != nullptr) ? eff_skin : 0.0;
  const double r_cut = r_max + skin;

  std::vector<double> h_inv_cells(std::size_t(B) * 9, 0.0);
  std::vector<int> h_pbc(std::size_t(B) * 3, 0);
  std::vector<int> h_nimg(std::size_t(B) * 3, 0);
  std::vector<int> h_use_cl(B, 0);
  std::vector<int> h_cl_dims(std::size_t(B) * 3, 1);
  std::vector<int> h_cl_off(B + 1, 0);
  int total_cells = 0;

  for (int b = 0; b < B; ++b) {
    const std::array<bool, 3> pbc_b = {g.pbcs[b][0] != 0, g.pbcs[b][1] != 0, g.pbcs[b][2] != 0};
    const bool any_pbc_b = (pbc_b[0] || pbc_b[1] || pbc_b[2]);
    if (any_pbc_b) {
      const auto aug_cell = augment_cell_for_pbc(g.cells[b], pbc_b);
      std::array<double, 9> aug_rcell{};
      double aug_vol = 0.0;
      cell_inverse_and_volume(aug_cell, aug_rcell, aug_vol);
      if (aug_vol > 1e-12) {
        const double inv2pi = 1.0 / (2.0 * kPi);
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) h_inv_cells[9 * b + r * 3 + c] = aug_rcell[c * 3 + r] * inv2pi;
      }
    }
    int n_img[3] = {0, 0, 0};
    image_ranges_centered(g.cells[b], pbc_b, r_cut, n_img);
    for (int d = 0; d < 3; ++d) {
      h_pbc[3 * b + d] = g.pbcs[b][d];
      h_nimg[3 * b + d] = n_img[d];
    }
    h_cl_off[b] = total_cells;
    if (pbc_b[0] && pbc_b[1] && pbc_b[2] && g.n_atoms_per_graph[b] >= 128 && g.volumes[b] > 1e-12) {
      double hp[3];
      compute_perp_widths(g.cells[b], hp);
      const double r_cut_safe = r_cut * (1.0 + 1e-9);
      int nc0 = static_cast<int>(std::min(32.0, std::floor(hp[0] / r_cut_safe)));
      int nc1 = static_cast<int>(std::min(32.0, std::floor(hp[1] / r_cut_safe)));
      int nc2 = static_cast<int>(std::min(32.0, std::floor(hp[2] / r_cut_safe)));
      if (nc0 >= 3 && nc1 >= 3 && nc2 >= 3) {
        h_use_cl[b] = 1;
        h_cl_dims[3 * b + 0] = nc0;
        h_cl_dims[3 * b + 1] = nc1;
        h_cl_dims[3 * b + 2] = nc2;
        total_cells += nc0 * nc1 * nc2;
      }
    }
  }
  h_cl_off[B] = total_cells;

  IView1D d_aoff = ws.i1("ng:aoff", B + 1);
  RView2D d_icells = ws.r2("ng:icells", B, 9);
  IView2D d_pbc = ws.i2("ng:pbc", B, 3);
  IView2D d_nimg = ws.i2("ng:nimg", B, 3);
  IView1D d_use_cl = ws.i1("ng:use_cl", B);
  IView2D d_cl_dims = ws.i2("ng:cl_dims", B, 3);
  IView1D d_cl_off = ws.i1("ng:cl_off", B + 1);
  upload_into_1d(d_aoff, g.atom_offsets);
  upload_into_2d(d_icells, h_inv_cells, B, 9);
  upload_into_2d(d_pbc, h_pbc, B, 3);
  upload_into_2d(d_nimg, h_nimg, B, 3);
  upload_into_1d(d_use_cl, h_use_cl);
  upload_into_2d(d_cl_dims, h_cl_dims, B, 3);
  upload_into_1d(d_cl_off, h_cl_off);

  IView1D cand_src_off, cand_dst;
  IView2D cand_shift;
  int total_cand = 0;
  build_candidates_on_device(ws, Ntot, total_cells, pos, sid, d_aoff,
                             scell, d_icells, d_pbc, d_nimg, d_use_cl, d_cl_dims, d_cl_off,
                             r_cut, cache != nullptr && skin > 0.0,
                             cand_src_off, cand_dst, cand_shift, total_cand);

  if (cache && skin > 0.0) {
    cache->valid = true;
    cache->device_refs_valid = true;
    cache->r_max = r_max;
    cache->skin = skin;
    cache->n_graphs = B;
    cache->n_atoms = Ntot;
    cache->n_cand = total_cand;
    cache->atom_offsets = g.atom_offsets;
    cache->n_atoms_per_graph = g.n_atoms_per_graph;
    cache->atomic_numbers.clear();
    cache->pbcs = g.pbcs;
    cache->ref_cells = g.cells;

    if (static_cast<int>(cache->d_ref_pos.extent(0)) != Ntot)
      cache->d_ref_pos = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dpos"), Ntot, 3);
    if (static_cast<int>(cache->d_ref_cells.extent(0)) != B) {
      cache->d_ref_cells = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dcell"), B, 9);
      cache->d_ref_inv_cells = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dicell"), B, 9);
      cache->d_ref_diam = RView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:ddiam"), B);
      cache->d_soff = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dsoff"), B);
      cache->d_scnt = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dscnt"), B);
      cache->d_sper = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:dsper"), B);
    }
    if (static_cast<int>(cache->species.extent(0)) != Ntot)
      cache->species = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:spec"), Ntot);
    if (static_cast<int>(cache->batch.extent(0)) != Ntot)
      cache->batch = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "nc:batch"), Ntot);

    Kokkos::deep_copy(ExecSpace(), cache->d_ref_pos, pos);
    Kokkos::deep_copy(ExecSpace(), cache->d_ref_cells, scell);
    Kokkos::deep_copy(ExecSpace(), cache->d_ref_inv_cells, d_icells);
    Kokkos::deep_copy(ExecSpace(), cache->d_soff, soff);
    Kokkos::deep_copy(ExecSpace(), cache->d_scnt, scnt);
    Kokkos::deep_copy(ExecSpace(), cache->d_sper, sper);
    Kokkos::deep_copy(ExecSpace(), cache->species, spec);
    Kokkos::deep_copy(ExecSpace(), cache->batch, sid);

    // Compute per-graph bounding diameter upper bound on device: 2 * max_i |pos(i) - pos(a0)|
    auto d_diam = cache->d_ref_diam;
    Kokkos::parallel_for(
        "mp::ng_dev_diam", TeamPolicy(B, (kWarpSize > 1) ? 128 : 1),
        KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
          const int b = team.league_rank();
          const int a0 = soff(b), na = scnt(b);
          if (na <= 1) {
            Kokkos::single(Kokkos::PerTeam(team), [&]() { d_diam(b) = 0.0; });
            return;
          }
          const double x0 = pos(a0, 0), y0 = pos(a0, 1), z0 = pos(a0, 2);
          double rmax2 = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, na),
              [&](const int k, double& loc) {
                const double dx = pos(a0 + k, 0) - x0;
                const double dy = pos(a0 + k, 1) - y0;
                const double dz = pos(a0 + k, 2) - z0;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > loc) loc = d2;
              },
              Kokkos::Max<double>(rmax2));
          Kokkos::single(Kokkos::PerTeam(team), [&]() { d_diam(b) = 2.0 * Kokkos::sqrt(rmax2); });
        });

    cache->cand_src_off = cand_src_off;
    cache->cand_dst = cand_dst;
    cache->cand_shift = cand_shift;
  }

  filter_candidates_to_graph(ws, g, cand_src_off, cand_dst, cand_shift, scell, r_max);
  return g;
}

}  // namespace mace_polar
