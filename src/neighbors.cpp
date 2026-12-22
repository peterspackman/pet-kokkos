#include "mace_polar/neighbors.hpp"

#include <cmath>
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

// Minimum-image-centered image bounds: when fractional difference df is shifted by
// round(df) into [-0.5, +0.5], the remaining integer shift range is ceil(cutoff / h_perp + 0.5).
void image_ranges_centered(const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                           double cutoff, int n_img[3]) {
  n_img[0] = n_img[1] = n_img[2] = 0;
  if (!pbc[0] && !pbc[1] && !pbc[2]) return;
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
  // +0.5 accounts for |df| <= 0.5 after rounding fractional displacement
  if (pbc[0]) n_img[0] = static_cast<int>(std::ceil(cutoff / (vol / nbc) + 0.5));
  if (pbc[1]) n_img[1] = static_cast<int>(std::ceil(cutoff / (vol / nca) + 0.5));
  if (pbc[2]) n_img[2] = static_cast<int>(std::ceil(cutoff / (vol / nab) + 0.5));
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

}  // namespace

BatchedGraph build_batched_graph(Workspace& ws,
                                 const std::vector<System>& systems,
                                 const std::vector<int>& z_to_species,
                                 double r_max) {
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

  std::vector<int> h_species(total_atoms);
  std::vector<int> h_batch(total_atoms);
  std::vector<double> h_pos(std::size_t(total_atoms) * 3);
  std::vector<double> h_cells(std::size_t(g.n_graphs) * 9, 0.0);
  std::vector<double> h_inv_cells(std::size_t(g.n_graphs) * 9, 0.0);
  std::vector<int> h_pbc(std::size_t(g.n_graphs) * 3, 0);
  std::vector<int> h_nimg(std::size_t(g.n_graphs) * 3, 0);

  for (int b = 0; b < g.n_graphs; ++b) {
    const auto& sys = systems[b];
    const int off = g.atom_offsets[b];
    const int na = sys.n_atoms;
    g.cells[b] = sys.cell;
    g.pbcs[b] = {sys.pbc[0] ? 1 : 0, sys.pbc[1] ? 1 : 0, sys.pbc[2] ? 1 : 0};
    g.total_charges[b] = sys.total_charge;
    g.total_spins[b] = sys.total_spin;
    g.external_fields[b] = sys.external_field;
    cell_inverse_and_volume(sys.cell, g.rcells[b], g.volumes[b]);

    for (int k = 0; k < 9; ++k) h_cells[9 * b + k] = sys.cell[k];
    if (g.volumes[b] > 1e-12) {
      const double inv2pi = 1.0 / (2.0 * kPi);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
          h_inv_cells[9 * b + r * 3 + c] = g.rcells[b][c * 3 + r] * inv2pi;
    }
    int n_img[3] = {0, 0, 0};
    image_ranges_centered(sys.cell, sys.pbc, r_max, n_img);
    for (int d = 0; d < 3; ++d) {
      h_pbc[3 * b + d] = g.pbcs[b][d];
      h_nimg[3 * b + d] = n_img[d];
    }

    for (int i = 0; i < na; ++i) {
      const int z = sys.atomic_numbers.at(i);
      if (z < 0 || z >= static_cast<int>(z_to_species.size()) || z_to_species[z] < 0)
        throw std::runtime_error("Unsupported atomic number Z=" + std::to_string(z));
      h_species[off + i] = z_to_species[z];
      h_batch[off + i] = b;
      h_pos[3 * (off + i) + 0] = sys.positions[3 * i + 0];
      h_pos[3 * (off + i) + 1] = sys.positions[3 * i + 1];
      h_pos[3 * (off + i) + 2] = sys.positions[3 * i + 2];
    }
  }

  g.species = ws.i1("ng:spec", total_atoms);
  g.batch = ws.i1("ng:batch", total_atoms);
  g.positions = ws.r2("ng:pos", total_atoms, 3);
  IView1D d_aoff = ws.i1("ng:aoff", g.n_graphs + 1);
  RView2D d_cells = ws.r2("ng:cells", g.n_graphs, 9);
  RView2D d_icells = ws.r2("ng:icells", g.n_graphs, 9);
  IView2D d_pbc = ws.i2("ng:pbc", g.n_graphs, 3);
  IView2D d_nimg = ws.i2("ng:nimg", g.n_graphs, 3);

  upload_into_1d(g.species, h_species);
  upload_into_1d(g.batch, h_batch);
  upload_into_2d(g.positions, h_pos, total_atoms, 3);
  upload_into_1d(d_aoff, g.atom_offsets);
  upload_into_2d(d_cells, h_cells, g.n_graphs, 9);
  upload_into_2d(d_icells, h_inv_cells, g.n_graphs, 9);
  upload_into_2d(d_pbc, h_pbc, g.n_graphs, 3);
  upload_into_2d(d_nimg, h_nimg, g.n_graphs, 3);

  // Precompute fractional coordinates per atom on device
  RView2D d_frac = ws.r2("ng:frac", total_atoms, 3);
  auto pos = g.positions;
  auto batch = g.batch;
  Kokkos::parallel_for(
      "mp::ng_frac", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
        const int b = batch(i);
        const double rx = pos(i, 0), ry = pos(i, 1), rz = pos(i, 2);
        for (int k = 0; k < 3; ++k) {
          d_frac(i, k) = d_pbc(b, k) ? (rx * d_icells(b, 0 * 3 + k) +
                                        ry * d_icells(b, 1 * 3 + k) +
                                        rz * d_icells(b, 2 * 3 + k))
                                     : 0.0;
        }
      });

  // Pass 1: team-parallel count of directed edges per sender atom (saturates all SMs!)
  // Uses fast float pre-filter before exact FP64 check for 64x higher throughput on consumer GPUs.
  const double r_max2 = r_max * r_max;
  const float r_max2_pad = static_cast<float>((r_max + 1e-3) * (r_max + 1e-3));
  IView1D d_counts = ws.i1("ng:counts", total_atoms);
  IView1D d_dst_counts = ws.i1("ng:dcounts", total_atoms, true);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  constexpr int kNgTeam = 64;
#else
  constexpr int kNgTeam = 1;
#endif

  Kokkos::parallel_for(
      "mp::ng_count", TeamPolicy(total_atoms, kNgTeam),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int i = team.league_rank();
        const int b = batch(i);
        const int a0 = d_aoff(b), a1 = d_aoff(b + 1);
        const int na = a1 - a0;
        const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);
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
                const float fdx = static_cast<float>(dx0);
                const float fdy = static_cast<float>(dy0);
                const float fdz = static_cast<float>(dz0);
                for (int s0 = s0b - ni0; s0 <= s0b + ni0; ++s0) {
                  for (int s1 = s1b - ni1; s1 <= s1b + ni1; ++s1) {
                    const float bx = fdx + s0 * fc0 + s1 * fc3;
                    const float by = fdy + s0 * fc1 + s1 * fc4;
                    const float bz = fdz + s0 * fc2 + s1 * fc5;
                    for (int s2 = s2b - ni2; s2 <= s2b + ni2; ++s2) {
                      if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                      const float fvx = bx + s2 * fc6;
                      const float fvy = by + s2 * fc7;
                      const float fvz = bz + s2 * fc8;
                      if (fvx * fvx + fvy * fvy + fvz * fvz > r_max2_pad) continue;
                      const double vx = dx0 + s0 * d_cells(b, 0) + s1 * d_cells(b, 3) + s2 * d_cells(b, 6);
                      const double vy = dy0 + s0 * d_cells(b, 1) + s1 * d_cells(b, 4) + s2 * d_cells(b, 7);
                      const double vz = dz0 + s0 * d_cells(b, 2) + s1 * d_cells(b, 5) + s2 * d_cells(b, 8);
                      const double d2 = vx * vx + vy * vy + vz * vz;
                      if (d2 > 0.0 && d2 <= r_max2) ++lcnt;
                    }
                  }
                }
              } else {
                if (i != j) {
                  const double d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                  if (d2 > 0.0 && d2 <= r_max2) ++lcnt;
                }
              }
            },
            cnt);
        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_counts(i) = cnt; });
      });

  // Exclusive prefix sum -> src_offsets[0..N] + total edge count
  g.src_offsets = ws.i1("ng:src_off", total_atoms + 1);
  auto src_off = g.src_offsets;
  int total_edges = 0;
  if (total_atoms > 0) {
    Kokkos::parallel_scan(
        "mp::ng_scan", RangePolicy(0, total_atoms),
        KOKKOS_LAMBDA(const int i, int& update, const bool final_pass) {
          const int c = d_counts(i);
          if (final_pass) src_off(i) = update;
          update += c;
        },
        total_edges);
  }
  Kokkos::parallel_for(
      "mp::ng_src_end", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
        src_off(total_atoms) = total_edges;
      });
  g.n_edges = total_edges;

  g.edge_src = ws.i1("ng:esrc", total_edges);
  g.edge_dst = ws.i1("ng:edst", total_edges);
  g.edge_vec = ws.r2("ng:evec", total_edges, 3);
  g.edge_dist = ws.r1("ng:edist", total_edges);
  g.dst_offsets = ws.i1("ng:dst_off", total_atoms + 1, true);
  g.dst_edges = ws.i1("ng:dst_e", total_edges);

  if (total_edges == 0) return g;

  // Pass 2: team-parallel edge fill with atomic write cursor per atom (within team's atom slice)
  // AND count incoming edges per receiver atom!
  IView1D d_cursor = ws.i1("ng:cursor", total_atoms);
  Kokkos::parallel_for(
      "mp::ng_cur_init", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
        d_cursor(i) = src_off(i);
      });

  auto esrc = g.edge_src;
  auto edst = g.edge_dst;
  auto evec = g.edge_vec;
  auto edist = g.edge_dist;

  Kokkos::parallel_for(
      "mp::ng_fill", TeamPolicy(total_atoms, kNgTeam),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int i = team.league_rank();
        const int b = batch(i);
        const int a0 = d_aoff(b), a1 = d_aoff(b + 1);
        const int na = a1 - a0;
        const double xi = pos(i, 0), yi = pos(i, 1), zi = pos(i, 2);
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
            const float fdx = static_cast<float>(dx0);
            const float fdy = static_cast<float>(dy0);
            const float fdz = static_cast<float>(dz0);
            for (int s0 = s0b - ni0; s0 <= s0b + ni0; ++s0) {
              for (int s1 = s1b - ni1; s1 <= s1b + ni1; ++s1) {
                const float bx = fdx + s0 * fc0 + s1 * fc3;
                const float by = fdy + s0 * fc1 + s1 * fc4;
                const float bz = fdz + s0 * fc2 + s1 * fc5;
                for (int s2 = s2b - ni2; s2 <= s2b + ni2; ++s2) {
                  if (i == j && s0 == 0 && s1 == 0 && s2 == 0) continue;
                  const float fvx = bx + s2 * fc6;
                  const float fvy = by + s2 * fc7;
                  const float fvz = bz + s2 * fc8;
                  if (fvx * fvx + fvy * fvy + fvz * fvz > r_max2_pad) continue;
                  const double vx = dx0 + s0 * d_cells(b, 0) + s1 * d_cells(b, 3) + s2 * d_cells(b, 6);
                  const double vy = dy0 + s0 * d_cells(b, 1) + s1 * d_cells(b, 4) + s2 * d_cells(b, 7);
                  const double vz = dz0 + s0 * d_cells(b, 2) + s1 * d_cells(b, 5) + s2 * d_cells(b, 8);
                  const double d2 = vx * vx + vy * vy + vz * vz;
                  if (d2 > 0.0 && d2 <= r_max2) {
                    const int e = Kokkos::atomic_fetch_add(&d_cursor(i), 1);
                    esrc(e) = i;
                    edst(e) = j;
                    evec(e, 0) = vx;
                    evec(e, 1) = vy;
                    evec(e, 2) = vz;
                    edist(e) = Kokkos::sqrt(d2);
                    Kokkos::atomic_add(&d_dst_counts(j), 1);
                  }
                }
              }
            }
          } else {
            if (i != j) {
              const double d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
              if (d2 > 0.0 && d2 <= r_max2) {
                const int e = Kokkos::atomic_fetch_add(&d_cursor(i), 1);
                esrc(e) = i;
                edst(e) = j;
                evec(e, 0) = dx0;
                evec(e, 1) = dy0;
                evec(e, 2) = dz0;
                edist(e) = Kokkos::sqrt(d2);
                Kokkos::atomic_add(&d_dst_counts(j), 1);
              }
            }
          }
        });
      });

  // Build receiver CSR (dst_offsets, dst_edges) in O(N + E) on device
  auto dst_off = g.dst_offsets;
  auto dst_edges = g.dst_edges;
  Kokkos::parallel_scan(
      "mp::ng_dscan", RangePolicy(0, total_atoms),
      KOKKOS_LAMBDA(const int i, int& update, const bool final_pass) {
        const int c = d_dst_counts(i);
        if (final_pass) dst_off(i) = update;
        update += c;
      });
  Kokkos::parallel_for(
      "mp::ng_dst_end", RangePolicy(0, 1), KOKKOS_LAMBDA(const int) {
        dst_off(total_atoms) = total_edges;
      });
  Kokkos::parallel_for(
      "mp::ng_dcur_init", RangePolicy(0, total_atoms), KOKKOS_LAMBDA(const int i) {
        d_cursor(i) = dst_off(i);
      });
  Kokkos::parallel_for(
      "mp::ng_dfill", RangePolicy(0, total_edges), KOKKOS_LAMBDA(const int e) {
        const int j = edst(e);
        const int pos_idx = Kokkos::atomic_fetch_add(&d_cursor(j), 1);
        dst_edges(pos_idx) = e;
      });

  return g;
}

}  // namespace mace_polar
