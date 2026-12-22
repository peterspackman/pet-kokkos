#include "mace_polar/calculator.hpp"
#include "mace_polar/electrostatics.hpp"
#include "mace_polar/gemm.hpp"
#include "mace_polar/neighbors.hpp"
#include "mace_polar/ops.hpp"
#include "mace_polar/spherical_harmonics.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mace_polar {

namespace {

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
};

// Fukui charge & spin equilibration (forward):
//   q_a_out[:, 0] = q_a_in[:, 0] + f_norm[:, 0] * (T_a - sum(q_a_in[:, 0]))
//   q_b_out[:, 0] = q_b_in[:, 0] + f_norm[:, 1] * (T_b - sum(q_b_in[:, 0]))
void fukui_equilibrate_fwd(Workspace& ws, const std::string& pfx,
                           RView2D q_a_out, RView2D q_b_out,
                           RView2D q_a_in, RView2D q_b_in,
                           View2D fukui_raw,
                           const BatchedGraph& g, IView1D aoff,
                           RView1D target_a, RView1D target_b,
                           EquilCache& cache) {
  const int B = g.n_graphs;
  const int N = g.n_atoms;
  cache.f_norm = ws.r2(pfx + ".fn", N, 2);
  cache.f_sum = ws.r2(pfx + ".fs", B, 2);
  cache.delta_q = ws.r2(pfx + ".dq", B, 2);

  auto fn = cache.f_norm;
  auto fs = cache.f_sum;
  auto dq = cache.delta_q;

  Kokkos::parallel_for(
      "mp::fukui_fwd", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
        const int a0 = aoff(b);
        const int a1 = aoff(b + 1);
        double sf0 = 0.0, sf1 = 0.0;
        double sq0 = 0.0, sq1 = 0.0;
        for (int i = a0; i < a1; ++i) {
          sf0 += static_cast<double>(fukui_raw(i, 0));
          sf1 += static_cast<double>(fukui_raw(i, 1));
          sq0 += q_a_in(i, 0);
          sq1 += q_b_in(i, 0);
        }
        fs(b, 0) = sf0;
        fs(b, 1) = sf1;
        const double d0 = (sf0 == 0.0) ? 1.0 : sf0;
        const double d1 = (sf1 == 0.0) ? 1.0 : sf1;
        const double del0 = target_a(b) - sq0;
        const double del1 = target_b(b) - sq1;
        dq(b, 0) = del0;
        dq(b, 1) = del1;
        for (int i = a0; i < a1; ++i) {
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
        }
      });
}

// Exact VJP of fukui_equilibrate_fwd:
// Given d_qa_out, d_qb_out [N, 4], writes d_qa_in, d_qb_in [N, 4] and d_fukui_raw [N, 2].
void fukui_equilibrate_bwd(RView2D d_qa_in, RView2D d_qb_in, View2D d_fukui_raw,
                           RView2D d_qa_out, RView2D d_qb_out,
                           const BatchedGraph& g, IView1D aoff, const EquilCache& cache) {
  const int B = g.n_graphs;
  auto fn = cache.f_norm;
  auto fs = cache.f_sum;
  auto dq = cache.delta_q;

  Kokkos::parallel_for(
      "mp::fukui_bwd", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
        const int a0 = aoff(b);
        const int a1 = aoff(b + 1);
        double gf0 = 0.0, gf1 = 0.0;
        for (int i = a0; i < a1; ++i) {
          gf0 += d_qa_out(i, 0) * fn(i, 0);
          gf1 += d_qb_out(i, 0) * fn(i, 1);
        }
        const double sf0 = fs(b, 0);
        const double sf1 = fs(b, 1);
        const double del0 = dq(b, 0);
        const double del1 = dq(b, 1);
        for (int i = a0; i < a1; ++i) {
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
        }
      });
}

// Compute radial bessel basis, polynomial cutoff, and spherical harmonics on edges.
void eval_edge_geometry(View2D bessel, View1D cutoff, View2D sh,
                        const BatchedGraph& g, const Model& m) {
  const int E = g.n_edges;
  if (E == 0) return;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double pref = m.bessel_prefactor;
  const int p = m.cutoff_p;
  const bool apply_cut = m.apply_cutoff;
  auto bw = m.bessel_weights;
  auto vec = g.edge_vec;
  auto dist = g.edge_dist;

  Kokkos::parallel_for(
      "mp::edge_geom", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
        const double r = dist(e);
        const double inv_r = 1.0 / r;
        const double u = r / r_max;
        double env = 0.0;
        if (r < r_max) {
          const double up = Kokkos::pow(u, p);
          const double p1 = static_cast<double>(p);
          env = 1.0 - 0.5 * (p1 + 1.0) * (p1 + 2.0) * up +
                p1 * (p1 + 2.0) * up * u -
                0.5 * p1 * (p1 + 1.0) * up * u * u;
        }
        cutoff(e) = static_cast<Net>(env);
        const double mul = apply_cut ? (pref * env * inv_r) : (pref * inv_r);
        for (int k = 0; k < nb; ++k) {
          bessel(e, k) = static_cast<Net>(mul * Kokkos::sin(bw(k) * r));
        }
        double Y[16];
        eval_sh_l3(vec(e, 0), vec(e, 1), vec(e, 2), inv_r, Y);
        for (int j = 0; j < 16; ++j) sh(e, j) = static_cast<Net>(Y[j]);
      });
}

// Backprop d_bessel [E, nb], d_cutoff [E], d_sh [E, 16] -> d_pos [N, 3] and d_strain [B, 6]
// Zero-atomic 3-pass CSR reduction (fast on both CUDA and AMD MI250X/HIP!).
void bwd_edge_geometry(Workspace& ws, RView2D d_pos, RView2D d_strain,
                       View2D d_bessel, View1D d_cutoff, View2D d_sh,
                       const BatchedGraph& g, const KSpaceGeometry& kg, const Model& m) {
  const int E = g.n_edges;
  const int N = g.n_atoms;
  const int B = g.n_graphs;
  if (E == 0) return;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double pref = m.bessel_prefactor;
  const int p = m.cutoff_p;
  const bool apply_cut = m.apply_cutoff;
  auto bw = m.bessel_weights;
  auto vec = g.edge_vec;
  auto dist = g.edge_dist;
  auto src_off = g.src_offsets;
  auto dst_off = g.dst_offsets;
  auto dst_edges = g.dst_edges;
  auto aoff = kg.atom_offsets;
  auto is_pbc = kg.graph_is_pbc;

  RView2D edge_grad = ws.r2("mp:egrad", E, 3);

  // Pass 1: per-edge dE/d(edge_vec) (zero atomics!)
  Kokkos::parallel_for(
      "mp::edge_geom_bwd", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
        const double r = dist(e);
        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);

        double dE_dr = 0.0;
        double env = 0.0;
        double d_env_dr = 0.0;
        if (r < r_max) {
          const double u = r / r_max;
          const double p1 = static_cast<double>(p);
          const double upm1 = Kokkos::pow(u, p - 1);
          const double up = upm1 * u;
          env = 1.0 - 0.5 * (p1 + 1.0) * (p1 + 2.0) * up +
                p1 * (p1 + 2.0) * up * u -
                0.5 * p1 * (p1 + 1.0) * up * u * u;
          const double omu = 1.0 - u;
          d_env_dr = -0.5 * p1 * (p1 + 1.0) * (p1 + 2.0) * upm1 * omu * omu / r_max;
        }
        dE_dr += static_cast<double>(d_cutoff(e)) * d_env_dr;

        for (int k = 0; k < nb; ++k) {
          const double w = bw(k);
          const double s = Kokkos::sin(w * r);
          const double c = Kokkos::cos(w * r);
          const double b_val = pref * s * inv_r;
          const double db_dr = pref * (w * c * r - s) * inv_r2;
          const double g_b = static_cast<double>(d_bessel(e, k));
          if (apply_cut) {
            dE_dr += g_b * (db_dr * env + b_val * d_env_dr);
          } else {
            dE_dr += g_b * db_dr;
          }
        }

        double gY[16];
        for (int j = 0; j < 16; ++j) gY[j] = static_cast<double>(d_sh(e, j));
        double dv[3];
        vjp_sh_l3(vx, vy, vz, inv_r, gY, dv);

        const double rad_fac = dE_dr * inv_r;
        edge_grad(e, 0) = dv[0] + rad_fac * vx;
        edge_grad(e, 1) = dv[1] + rad_fac * vy;
        edge_grad(e, 2) = dv[2] + rad_fac * vz;
      });

  // Pass 2: zero-atomic CSR fold into d_pos[N, 3]
  // vec = pos[dst] - pos[src] + shift => +g on dst, -g on src
  Kokkos::parallel_for(
      "mp::edge_pos_fold", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
        double gx = 0.0, gy = 0.0, gz = 0.0;
        const int d0 = dst_off(n), d1 = dst_off(n + 1);
        for (int k = d0; k < d1; ++k) {
          const int e = dst_edges(k);
          gx += edge_grad(e, 0);
          gy += edge_grad(e, 1);
          gz += edge_grad(e, 2);
        }
        const int s0 = src_off(n), s1 = src_off(n + 1);
        for (int e = s0; e < s1; ++e) {
          gx -= edge_grad(e, 0);
          gy -= edge_grad(e, 1);
          gz -= edge_grad(e, 2);
        }
        d_pos(n, 0) += gx;
        d_pos(n, 1) += gy;
        d_pos(n, 2) += gz;
      });

  // Pass 3: zero-atomic team-parallel fold into d_strain[B, 6]
  // Edges of graph b are contiguous in [src_off(aoff(b)), src_off(aoff(b+1))).
  const int team_sz = (kWarpSize > 1) ? 256 : 1;
  const std::size_t shmem = static_cast<std::size_t>(team_sz) * 6 * sizeof(double);
  Kokkos::parallel_for(
      "mp::edge_strain_fold",
      TeamPolicy(B, team_sz).set_scratch_size(0, Kokkos::PerTeam(shmem)),
      KOKKOS_LAMBDA(const TeamPolicy::member_type& team) {
        const int b = team.league_rank();
        if (!is_pbc(b)) return;
        const int e0 = src_off(aoff(b));
        const int e1 = src_off(aoff(b + 1));
        double loc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const int tid = team.team_rank();
        const int nthr = team.team_size();
        for (int e = e0 + tid; e < e1; e += nthr) {
          const double gx = edge_grad(e, 0), gy = edge_grad(e, 1), gz = edge_grad(e, 2);
          const double vx = vec(e, 0), vy = vec(e, 1), vz = vec(e, 2);
          loc[0] += gx * vx;
          loc[1] += gy * vy;
          loc[2] += gz * vz;
          loc[3] += 0.5 * (gx * vy + gy * vx);
          loc[4] += 0.5 * (gx * vz + gz * vx);
          loc[5] += 0.5 * (gy * vz + gz * vy);
        }
        auto* buf = static_cast<double*>(team.team_scratch(0).get_shmem(shmem));
        for (int k = 0; k < 6; ++k) buf[k * nthr + tid] = loc[k];
        team.team_barrier();
        for (int k = tid; k < 6; k += nthr) {
          double s = 0.0;
          for (int t = 0; t < nthr; ++t) s += buf[k * nthr + t];
          d_strain(b, k) += s;
        }
      });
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
  IrrepTensor msg_lin2;
  ReadoutCache ro_cache;
};

struct StepForwardCache {
  RView2D q_a_in;
  RView2D q_b_in;
  IrrepTensor pot_ir;
  IrrepTensor q_ir;
  IrrepTensor mixed_feats;
  View2D nonlin_out;
  MLPCache nonlin_mlp;
  ReadoutCache ro_cache;
  EquilCache equil;
};

}  // namespace

struct Calculator::Impl {
  Model model;
  Options opts;
  mutable Workspace ws;

  Impl(const std::string& json_path, const std::string& st_path, Options o)
      : model(load_model(json_path, st_path)), opts(o) {
    if (opts.gemm.has_value()) set_gemm_mode(*opts.gemm);
  }
};

Calculator::Calculator(const std::string& json_path, const std::string& safetensors_path,
                       Options opts)
    : impl_(std::make_unique<Impl>(json_path, safetensors_path, opts)) {}

DeviceGeom Calculator::stage(const std::vector<System>& systems) const {
  const auto& m = impl_->model;
  auto& ws = impl_->ws;
  DeviceGeom dg;
  dg.B = static_cast<int>(systems.size());
  int ntot = 0;
  for (const auto& s : systems) ntot += s.n_atoms;
  dg.Ntot = ntot;

  dg.pos = ws.r2("dg:pos", ntot, 3);
  dg.sid = ws.i1("dg:sid", ntot);
  dg.spec = ws.i1("dg:spec", ntot);
  dg.soff = ws.i1("dg:soff", dg.B);
  dg.scnt = ws.i1("dg:scnt", dg.B);
  dg.sper = ws.i1("dg:sper", dg.B);
  dg.scell = ws.r2("dg:scell", dg.B, 9);
  dg.charge = ws.r1("dg:charge", dg.B);
  dg.spin = ws.r1("dg:spin", dg.B);
  dg.ext_field = ws.r2("dg:efield", dg.B, 3);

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
  const auto& m = impl_->model;
  auto& ws = impl_->ws;
  // Unpack tiny per-graph metadata to construct host Systems wrapper (positions & cells live on device;
  // for a zero-copy pure-device path we also mirror into workspace results on device).
  auto h_pos = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.pos);
  auto h_spec = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.spec);
  auto h_soff = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.soff);
  auto h_scnt = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.scnt);
  auto h_sper = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.sper);
  auto h_scell = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.scell);
  auto h_chg = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.charge);
  auto h_spn = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.spin);
  auto h_ef = Kokkos::create_mirror_view_and_copy(HostSpace(), geom.ext_field);

  std::vector<System> sys(geom.B);
  for (int b = 0; b < geom.B; ++b) {
    auto& s = sys[b];
    s.n_atoms = h_scnt(b);
    s.atomic_numbers.resize(s.n_atoms);
    s.positions.resize(s.n_atoms * 3);
    const int off = h_soff(b);
    for (int i = 0; i < s.n_atoms; ++i) {
      s.atomic_numbers[i] = m.atomic_numbers[h_spec(off + i)];
      for (int d = 0; d < 3; ++d) s.positions[3 * i + d] = h_pos(off + i, d);
    }
    for (int k = 0; k < 9; ++k) s.cell[k] = h_scell(b, k);
    s.pbc = {(h_sper(b) & 1) != 0, (h_sper(b) & 2) != 0, (h_sper(b) & 4) != 0};
    s.total_charge = h_chg(b);
    s.total_spin = h_spn(b);
    for (int d = 0; d < 3; ++d) s.external_field[d] = h_ef(b, d);
  }

  Results r = compute(sys, compute_forces);
  DeviceResults dr;
  dr.energy = ws.r1("dr:e", geom.B);
  dr.forces = ws.r2("dr:f", geom.Ntot, 3);
  dr.virial = ws.r2("dr:v", geom.B, 6);
  dr.charges = ws.r1("dr:q", geom.Ntot);
  dr.dipole = ws.r2("dr:dip", geom.B, 3);

  auto he = Kokkos::create_mirror_view(dr.energy);
  auto hq = Kokkos::create_mirror_view(dr.charges);
  auto hdip = Kokkos::create_mirror_view(dr.dipole);
  for (int b = 0; b < geom.B; ++b) {
    he(b) = r.energy[b];
    for (int d = 0; d < 3; ++d) hdip(b, d) = r.dipole[3 * b + d];
  }
  for (int i = 0; i < geom.Ntot; ++i) hq(i) = r.charges[i];
  Kokkos::deep_copy(dr.energy, he);
  Kokkos::deep_copy(dr.charges, hq);
  Kokkos::deep_copy(dr.dipole, hdip);
  if (compute_forces) {
    auto hf = Kokkos::create_mirror_view(dr.forces);
    auto hv = Kokkos::create_mirror_view(dr.virial);
    for (int i = 0; i < geom.Ntot; ++i)
      for (int d = 0; d < 3; ++d) hf(i, d) = r.forces[3 * i + d];
    for (int b = 0; b < geom.B; ++b)
      for (int k = 0; k < 6; ++k) hv(b, k) = r.virial[6 * b + k];
    Kokkos::deep_copy(dr.forces, hf);
    Kokkos::deep_copy(dr.virial, hv);
  }
  return dr;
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
  const auto& m = impl_->model;
  const auto& pol = m.polar;
  auto& ws = impl_->ws;

  static const bool do_prof = [] {
    const char* e = std::getenv("MACE_POLAR_PROFILE");
    return e && e[0] == '1';
  }();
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

  const BatchedGraph g = build_batched_graph(ws, systems, m.z_to_species, m.r_max);
  const double ms_neigh = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();
  const KSpaceGeometry kg = build_kspace_geometry(ws, g, pol);
  const double ms_kgeom = do_prof ? toc_ms(t0) : 0.0;
  const int B = g.n_graphs;
  const int N = g.n_atoms;
  const int E = g.n_edges;
  const int n_sig = static_cast<int>(pol.field_feature_widths.size());
  const int field_dim = n_sig * 4;
  t0 = tic();

  // Per-graph charge/spin targets & external field on device (Workspace-backed, zero malloc!)
  RView1D d_ta = ws.r1("mp:ta", B);
  RView1D d_tb = ws.r1("mp:tb", B);
  RView2D d_ef = ws.r2("mp:ef", B, 3);
  {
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

  // =========================================================================
  // 1. Atomic energies + Initial node embedding + Edge geometry
  // =========================================================================
  RView1D e0_graph = ws.r1("mp:e0_g", B, true);
  {
    auto ae = m.atomic_energies;
    auto spec = g.species;
    auto batch = g.batch;
    Kokkos::parallel_for(
        "mp::e0_sum", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
          Kokkos::atomic_add(&e0_graph(batch(i)), ae(spec(i)));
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

  View2D bessel = ws.n2("mp:bessel", E, m.num_bessel);
  View1D cutoff = ws.n1("mp:cutoff", E);
  View2D sh = ws.n2("mp:sh", E, 16);
  eval_edge_geometry(bessel, cutoff, sh, g, m);

  // =========================================================================
  // 2. MACE Backbone Interaction Layers
  // =========================================================================
  std::vector<IrrepTensor> node_feats_list;
  node_feats_list.reserve(m.num_interactions);
  std::vector<LayerForwardCache> layer_caches(m.num_interactions);

  RView1D node_es_acc = ws.r1("mp:node_es", N, true);
  RView2D q_a_raw = ws.r2("mp:qa_raw", N, 4, true);
  RView2D q_b_raw = ws.r2("mp:qb_raw", N, 4, true);

  for (int li = 0; li < m.num_interactions; ++li) {
    const auto& layer = m.layers[li];
    auto& lc = layer_caches[li];
    const std::string lp = "L" + std::to_string(li);
    lc.node_in = node_feats;

    // sc = skip_tp(node_feats)
    auto sc = IrrepTensor::alloc(ws, lp + ".sc", N, layer.skip_tp.out);
    equiv_linear_fwd(sc, node_feats, layer.skip_tp, false);

    // node_up = linear_up(node_feats)
    auto node_up = IrrepTensor::alloc(ws, lp + ".up", N, layer.linear_up.out);
    equiv_linear_fwd(node_up, node_feats, layer.linear_up, false);
    lc.node_up = node_up;

    // node_res = linear_res(node_up)
    auto node_res = IrrepTensor::alloc(ws, lp + ".res", N, layer.linear_res.out);
    equiv_linear_fwd(node_res, node_up, layer.linear_res, false);

    // Edge MLPs: conv_tp_weights and density_fn
    View2D tp_w_raw = factored_edge_mlp_fwd(ws, lp + ".tpw", bessel, g.edge_src, g.edge_dst,
                                            g.species, layer.conv_tp_weights,
                                            compute_forces ? &lc.tp_w_mlp : nullptr);
    View2D tp_w = ws.n2(lp + ".tpw_c", E, layer.conv_tp.weight_numel);
    {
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

    View2D dens_raw = factored_edge_mlp_fwd(ws, lp + ".dens", bessel, g.edge_src, g.edge_dst,
                                            g.species, layer.density_fn,
                                            compute_forces ? &lc.dens_mlp : nullptr);
    lc.dens_raw = dens_raw;

    View1D density = ws.n1(lp + ".rho", N);
    {
      auto dst_off = g.dst_offsets;
      auto dst_edges = g.dst_edges;
      Kokkos::parallel_for(
          "mp::dens_scat", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
            Net acc = Net(0);
            const int k0 = dst_off(n), k1 = dst_off(n + 1);
            for (int k = k0; k < k1; ++k) {
              const int e = dst_edges(k);
              const Net z = dens_raw(e, 0);
              acc += Kokkos::tanh(z * z) * cutoff(e);
            }
            density(n) = acc;
          });
    }
    View1D denom = ws.n1(lp + ".denom", N);
    {
      const Net alpha = static_cast<Net>(layer.alpha);
      const Net beta = static_cast<Net>(layer.beta);
      Kokkos::parallel_for(
          "mp::denom", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
            denom(n) = density(n) * beta + alpha;
          });
    }
    lc.denom = denom;

    // conv_tp + scatter (zero-atomic CSR!)
    auto msg_conv = IrrepTensor::alloc(ws, lp + ".mconv", N, layer.conv_tp.out);
    conv_tp_scatter_fwd(msg_conv, node_up, sh, tp_w, g.edge_src, g.dst_offsets, g.dst_edges,
                        layer.conv_tp);

    // linear_1
    auto msg_lin1 = IrrepTensor::alloc(ws, lp + ".mlin1", N, layer.linear_1.out);
    equiv_linear_fwd(msg_lin1, msg_conv, layer.linear_1, false);
    lc.msg_lin1 = msg_lin1;

    // msg_pre_gate = msg_lin1 / denom + node_res
    auto msg_pre_gate = IrrepTensor::alloc(ws, lp + ".mpg", N, layer.linear_1.out);
    for (int grp = 0; grp < msg_lin1.spec.num_groups(); ++grp) {
      auto ml = msg_lin1.groups[grp];
      auto nr = node_res.groups[grp];
      auto mp = msg_pre_gate.groups[grp];
      const int dim = msg_lin1.spec.groups[grp].dim();
      const int mul = msg_lin1.spec.groups[grp].mul;
      Kokkos::parallel_for(
          "mp::norm_res", RangePolicy(0, N * dim * mul), KOKKOS_LAMBDA(const int idx) {
            const int c = idx % mul;
            const int row = idx / mul;
            const int n = row / dim;
            mp(row, c) = ml(row, c) / denom(n) + nr(row, c);
          });
    }
    lc.msg_pre_gate = msg_pre_gate;

    // Gate + linear_2
    auto msg_gated = IrrepTensor::alloc(ws, lp + ".mgate", N, layer.gate.out);
    gate_fwd(msg_gated, msg_pre_gate, layer.gate);

    auto msg_lin2 = IrrepTensor::alloc(ws, lp + ".mlin2", N, layer.linear_2.out);
    equiv_linear_fwd(msg_lin2, msg_gated, layer.linear_2, false);
    lc.msg_lin2 = msg_lin2;

    // Product basis: sym_contraction + linear + sc
    auto sc_out = IrrepTensor::alloc(ws, lp + ".scout", N, layer.product.irreps_out);
    sym_contraction_fwd(sc_out, msg_lin2, layer.product);

    auto nf_next = IrrepTensor::alloc(ws, lp + ".nf", N, layer.product.linear.out);
    equiv_linear_fwd(nf_next, sc_out, layer.product.linear, false);
    if (layer.product.use_sc) add_irrep_tensors(nf_next, sc);

    node_feats = nf_next;
    node_feats_list.push_back(node_feats);

    // Energy readout
    auto ro_out = readout_fwd(ws, lp + ".ro", node_feats, layer.readout,
                              compute_forces ? &lc.ro_cache : nullptr);
    {
      auto re = ro_out.groups[0];
      Kokkos::parallel_for(
          "mp::acc_es", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
            node_es_acc(n) += static_cast<Real>(re(n, 0));
          });
    }

    // Spin-charge density source head
    auto lr_out = IrrepTensor::alloc(ws, lp + ".lrs", N, layer.lr_source.out);
    equiv_linear_fwd(lr_out, node_feats, layer.lr_source, false);
    {
      auto g0 = lr_out.groups[0];
      auto g1 = lr_out.groups[1];
      auto g2 = lr_out.groups[2];
      auto g3 = lr_out.groups[3];
      const bool zc = layer.lr_zero_charges;
      Kokkos::parallel_for(
          "mp::acc_q", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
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

  // Scale-shift interaction energy per graph
  RView1D inter_e_graph = ws.r1("mp:inter_e", B, true);
  {
    const double sc = m.scale, shf = m.shift;
    auto batch = g.batch;
    Kokkos::parallel_for(
        "mp::inter_e", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
          Kokkos::atomic_add(&inter_e_graph(batch(n)), sc * node_es_acc(n) + shf);
        });
  }

  // =========================================================================
  // 3. Polar Feature Mixer & Initial Fukui Equilibration
  // =========================================================================
  const double ms_bb_fwd = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();
  auto features_mixed = IrrepTensor::alloc(ws, "mp:fmix", N, pol.feature_mixer[0].out, true);
  for (int li = 0; li < m.num_interactions; ++li) {
    equiv_linear_fwd(features_mixed, node_feats_list[li], pol.feature_mixer[li], true);
  }

  ReadoutCache fukui0_ro_cache;
  auto fukui0_ir = readout_fwd(ws, "mp:fukui0", node_feats_list.back(), pol.fukui_source_map,
                               compute_forces ? &fukui0_ro_cache : nullptr);

  RView2D q_a = ws.r2("mp:qa_0", N, 4);
  RView2D q_b = ws.r2("mp:qb_0", N, 4);
  EquilCache equil0;
  fukui_equilibrate_fwd(ws, "mp:eq0", q_a, q_b, q_a_raw, q_b_raw, fukui0_ir.groups[0], g,
                        kg.atom_offsets, d_ta, d_tb, equil0);

  // Save field-independent spin charge density (charges_0)
  RView2D q_a_0 = q_a;
  RView2D q_b_0 = q_b;

  // Precompute per-graph barycenter for external field gauge invariance
  RView2D barycenter = ws.r2("mp:bary", B, 3);
  {
    auto aoff = kg.atom_offsets;
    auto pos = g.positions;
    Kokkos::parallel_for(
        "mp::bary", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
          const int a0 = aoff(b), a1 = aoff(b + 1);
          double sx = 0.0, sy = 0.0, sz = 0.0;
          for (int i = a0; i < a1; ++i) {
            sx += pos(i, 0); sy += pos(i, 1); sz += pos(i, 2);
          }
          const double inv = (a1 > a0) ? (1.0 / static_cast<double>(a1 - a0)) : 0.0;
          barycenter(b, 0) = sx * inv;
          barycenter(b, 1) = sy * inv;
          barycenter(b, 2) = sz * inv;
        });
  }

  // =========================================================================
  // 4. Polar Non-SCF Field Recursion
  // =========================================================================
  const int n_steps = pol.num_recursion_steps;
  std::vector<StepForwardCache> step_caches(n_steps);
  IrrepTensor pot_ir = IrrepTensor::alloc(ws, "mp:pot_init", N, pol.potential_irreps, true);
  RView2D final_fukui = equil0.f_norm;

  for (int st = 0; st < n_steps; ++st) {
    const auto& fu = pol.field_updates[st];
    auto& sc = step_caches[st];
    const std::string sp = "S" + std::to_string(st);
    sc.q_a_in = q_a;
    sc.q_b_in = q_b;

    RView2D fa = ws.r2(sp + ".fa", N, field_dim);
    RView2D fb = ws.r2(sp + ".fb", N, field_dim);
    gto_features_fwd(ws, fa, q_a, g, kg, pol);
    gto_features_fwd(ws, fb, q_b, g, kg, pol);

    // Add 0.5 * external_field_contribution(r - barycenter) and divide by field_feature_norms
    {
      auto pos = g.positions;
      auto batch = g.batch;
      auto ext_m = pol.d_external_field_matrix;
      auto norms = pol.d_field_feature_norms;
      Kokkos::parallel_for(
          "mp::ext_norm", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
            const int b = batch(i);
            const double ex = d_ef(b, 0), ey = d_ef(b, 1), ez = d_ef(b, 2);
            const double v_disp = (pos(i, 0) - barycenter(b, 0)) * ex +
                                  (pos(i, 1) - barycenter(b, 1)) * ey +
                                  (pos(i, 2) - barycenter(b, 2)) * ez;
            // node_fields_perm = [V, Ez, Ex, Ey]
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

    pot_ir = IrrepTensor::alloc(ws, sp + ".pot_ir", N, pol.potential_irreps);
    pack_pot_to_ir(pot_ir, fa, fb, n_sig);
    sc.pot_ir = pot_ir;

    auto q_ir = IrrepTensor::alloc(ws, sp + ".q_ir", N, pol.charges_irreps);
    pack_charges_to_ir(q_ir, q_a, q_b);
    sc.q_ir = q_ir;

    // potential_embedding: pe_pot(pot_ir) + pe_nf(features_mixed) + pe_q(q_ir)
    auto mixed = IrrepTensor::alloc(ws, sp + ".mix", N, fu.pe_node_feats.out);
    equiv_linear_fwd(mixed, pot_ir, fu.pe_potential, false);
    equiv_linear_fwd(mixed, features_mixed, fu.pe_node_feats, true);
    equiv_linear_fwd(mixed, q_ir, fu.pe_charge, true);
    sc.mixed_feats = mixed;

    // dot_products(features_mixed, mixed) -> invar_desc [N, C]
    auto invar_ir = IrrepTensor::alloc(ws, sp + ".invar", N, fu.dot_products.out);
    sparse_uvu_tp_fwd(ws, sp + ".dot", invar_ir, features_mixed, mixed, fu.dot_products);

    // cat([invar_desc, source_embedding(node_attrs)]) -> [N, 2*C]
    const int C = fu.dot_products.out.groups[0].mul;
    View2D cat_in = ws.n2(sp + ".cat", N, 2 * C);
    {
      auto inv_g = invar_ir.groups[0];
      auto stbl = fu.source_emb_table;
      auto spec = g.species;
      Kokkos::parallel_for(
          "mp::fu_cat", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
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
    nonlin_ir.n_nodes = N;
    nonlin_ir.spec = fu.tp_out.in2;
    nonlin_ir.groups = {nonlin_out};

    auto new_feats = IrrepTensor::alloc(ws, sp + ".newf", N, fu.tp_out.out);
    sparse_uvu_tp_fwd(ws, sp + ".tpo", new_feats, features_mixed, nonlin_ir, fu.tp_out);

    auto upd_out = readout_fwd(ws, sp + ".ro", new_feats, fu.readout,
                               compute_forces ? &sc.ro_cache : nullptr);

    // Add delta charges and re-equilibrate with upd_out.groups[4] (2x0e)
    RView2D qa_pre = ws.r2(sp + ".qa_pre", N, 4);
    RView2D qb_pre = ws.r2(sp + ".qb_pre", N, 4);
    {
      auto g0 = upd_out.groups[0];
      auto g1 = upd_out.groups[1];
      auto g2 = upd_out.groups[2];
      auto g3 = upd_out.groups[3];
      Kokkos::parallel_for(
          "mp::add_dq", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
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

    RView2D qa_next = ws.r2(sp + ".qa_out", N, 4);
    RView2D qb_next = ws.r2(sp + ".qb_out", N, 4);
    fukui_equilibrate_fwd(ws, sp + ".eq", qa_next, qb_next, qa_pre, qb_pre, upd_out.groups[4],
                          g, kg.atom_offsets, d_ta, d_tb, sc.equil);
    q_a = qa_next;
    q_b = qb_next;
    final_fukui = sc.equil.f_norm;
  }

  // =========================================================================
  // 5. Local Electron Energy (OneBodyMLPFieldReadout)
  // =========================================================================
  RView1D le_graph = ws.r1("mp:le_g", B, true);
  IrrepTensor le_q_up, le_v_up;
  MLPCache le_mlp_cache;

  if (pol.add_local_electron_energy) {
    const auto& le = pol.local_electron_energy;
    RView2D qa_sum = ws.r2("mp:le_qas", N, 4);
    RView2D qb_sum = ws.r2("mp:le_qbs", N, 4);
    Kokkos::parallel_for(
        "mp::le_qsum", RangePolicy(0, N * 4), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / 4, k = idx % 4;
          qa_sum(n, k) = q_a(n, k) + q_a_0(n, k);
          qb_sum(n, k) = q_b(n, k) + q_b_0(n, k);
        });
    auto q_sum_ir = IrrepTensor::alloc(ws, "mp:le_qir", N, pol.charges_irreps);
    pack_charges_to_ir(q_sum_ir, qa_sum, qb_sum);

    le_q_up = IrrepTensor::alloc(ws, "mp:le_qup", N, le.linear_up_q.out);
    equiv_linear_fwd(le_q_up, q_sum_ir, le.linear_up_q, false);

    le_v_up = IrrepTensor::alloc(ws, "mp:le_vup", N, le.linear_up_v.out);
    equiv_linear_fwd(le_v_up, pot_ir, le.linear_up_v, false);

    auto dq_ir = IrrepTensor::alloc(ws, "mp:le_dq", N, le.dot_products_q.out);
    sparse_uvu_tp_fwd(ws, "mp:le_dotq", dq_ir, node_feats_list.back(), le_q_up, le.dot_products_q);

    auto dv_ir = IrrepTensor::alloc(ws, "mp:le_dv", N, le.dot_products_v.out);
    sparse_uvu_tp_fwd(ws, "mp:le_dotv", dv_ir, node_feats_list.back(), le_v_up, le.dot_products_v);

    const int C = le.dot_products_q.out.groups[0].mul;
    View2D le_cat = ws.n2("mp:le_cat", N, 2 * C);
    {
      auto gq = dq_ir.groups[0];
      auto gv = dv_ir.groups[0];
      Kokkos::parallel_for(
          "mp::le_cat", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
            const int n = idx / C, c = idx % C;
            le_cat(n, c) = gq(n, c);
            le_cat(n, C + c) = gv(n, c);
          });
    }
    View2D le_node = radial_mlp_fwd(ws, "mp:le_mlp", le_cat, le.mlp,
                                    compute_forces ? &le_mlp_cache : nullptr);
    auto batch = g.batch;
    Kokkos::parallel_for(
        "mp::le_sum", RangePolicy(0, N), KOKKOS_LAMBDA(const int n) {
          Kokkos::atomic_add(&le_graph(batch(n)), static_cast<Real>(le_node(n, 0)));
        });
  }

  // =========================================================================
  // 6. Final Charge/Spin Density, Dipole, Coulomb Energy, External Field Energy
  // =========================================================================
  RView2D q_tot = ws.r2("mp:q_tot", N, 4);
  RView2D s_tot = ws.r2("mp:s_tot", N, 4);
  Kokkos::parallel_for(
      "mp::qs_tot", RangePolicy(0, N * 4), KOKKOS_LAMBDA(const int idx) {
        const int n = idx / 4, k = idx % 4;
        q_tot(n, k) = q_a(n, k) + q_b(n, k);
        s_tot(n, k) = q_a(n, k) - q_b(n, k);
      });

  RView1D elec_e_graph = ws.r1("mp:elec_e", B, true);
  gto_energy_fwd(ws, elec_e_graph, q_tot, g, kg, pol);

  RView2D dipole_graph = ws.r2("mp:dip", B, 3, true);
  {
    auto pos = g.positions;
    auto batch = g.batch;
    Kokkos::parallel_for(
        "mp::dipole", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
          const int b = batch(i);
          const double qi = q_tot(i, 0);
          // p_cart = (q_tot[3], q_tot[1], q_tot[2])
          Kokkos::atomic_add(&dipole_graph(b, 0), qi * pos(i, 0) + q_tot(i, 3));
          Kokkos::atomic_add(&dipole_graph(b, 1), qi * pos(i, 1) + q_tot(i, 1));
          Kokkos::atomic_add(&dipole_graph(b, 2), qi * pos(i, 2) + q_tot(i, 2));
        });
  }

  RView1D total_e_graph = ws.r1("mp:tot_e", B);
  Kokkos::parallel_for(
      "mp::tot_e", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
        const double ext_e = d_ef(b, 0) * dipole_graph(b, 0) +
                             d_ef(b, 1) * dipole_graph(b, 1) +
                             d_ef(b, 2) * dipole_graph(b, 2);
        total_e_graph(b) = e0_graph(b) + inter_e_graph(b) + le_graph(b) + elec_e_graph(b) + ext_e;
      });

  // =========================================================================
  // 7. Complete Exact Analytic Backward Pass (if compute_forces)
  // =========================================================================
  const double ms_pol_fwd = do_prof ? toc_ms(t0) : 0.0;
  t0 = tic();
  double ms_pol_bwd = 0.0, ms_bb_bwd = 0.0;
  RView2D d_pos = ws.r2("mp:d_pos", N, 3, true);
  RView2D d_strain = ws.r2("mp:d_strain", B, 6, true);

  if (compute_forces) {
    RView2D d_qa = ws.r2("mp:d_qa", N, 4, true);
    RView2D d_qb = ws.r2("mp:d_qb", N, 4, true);
    RView2D d_qa_0 = ws.r2("mp:d_qa_0", N, 4, true);
    RView2D d_qb_0 = ws.r2("mp:d_qb_0", N, 4, true);
    RView2D d_qtot = ws.r2("mp:d_qtot", N, 4, true);

    // 7.1 Coulomb energy backward
    gto_energy_bwd(ws, d_qtot, d_pos, d_strain, q_tot, g, kg, pol);

    // 7.2 External field . dipole backward
    {
      auto pos = g.positions;
      auto batch = g.batch;
      auto is_pbc = kg.graph_is_pbc;
      Kokkos::parallel_for(
          "mp::ext_dip_bwd", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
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
              Kokkos::atomic_add(&d_strain(b, 0), fx * pos(i, 0));
              Kokkos::atomic_add(&d_strain(b, 1), fy * pos(i, 1));
              Kokkos::atomic_add(&d_strain(b, 2), fz * pos(i, 2));
              Kokkos::atomic_add(&d_strain(b, 3), 0.5 * (fx * pos(i, 1) + fy * pos(i, 0)));
              Kokkos::atomic_add(&d_strain(b, 4), 0.5 * (fx * pos(i, 2) + fz * pos(i, 0)));
              Kokkos::atomic_add(&d_strain(b, 5), 0.5 * (fy * pos(i, 2) + fz * pos(i, 1)));
            }
          });
    }

    // q_tot = q_a + q_b -> d_qa = d_qb = d_qtot
    Kokkos::parallel_for(
        "mp::split_dqtot", RangePolicy(0, N * 4), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / 4, k = idx % 4;
          d_qa(n, k) = d_qtot(n, k);
          d_qb(n, k) = d_qtot(n, k);
        });

    // Allocate accumulated gradients on node_feats_list[li] and features_mixed
    std::vector<IrrepTensor> d_nf_list(m.num_interactions);
    for (int li = 0; li < m.num_interactions; ++li) {
      d_nf_list[li] = IrrepTensor::alloc(ws, "mp:dnf_" + std::to_string(li), N,
                                         node_feats_list[li].spec, true);
    }
    auto d_fmix = IrrepTensor::alloc(ws, "mp:dfmix", N, features_mixed.spec, true);

    // 7.3 Local electron energy backward
    auto d_pot_last = IrrepTensor::alloc(ws, "mp:dpot_last", N, pol.potential_irreps, true);
    if (pol.add_local_electron_energy) {
      const auto& le = pol.local_electron_energy;
      View2D d_le_node = ws.n2("mp:dle_node", N, 1);
      Kokkos::deep_copy(d_le_node, Net(1));
      View2D d_le_cat = radial_mlp_bwd(ws, "mp:dle_mlp", d_le_node, le.mlp, le_mlp_cache);

      const int C = le.dot_products_q.out.groups[0].mul;
      auto d_dq_ir = IrrepTensor::alloc(ws, "mp:dle_dq", N, le.dot_products_q.out);
      auto d_dv_ir = IrrepTensor::alloc(ws, "mp:dle_dv", N, le.dot_products_v.out);
      {
        auto gq = d_dq_ir.groups[0];
        auto gv = d_dv_ir.groups[0];
        Kokkos::parallel_for(
            "mp::le_uncat", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
              const int n = idx / C, c = idx % C;
              gq(n, c) = d_le_cat(n, c);
              gv(n, c) = d_le_cat(n, C + c);
            });
      }

      auto d_q_up = IrrepTensor::alloc(ws, "mp:dle_dqup", N, le_q_up.spec, true);
      sparse_uvu_tp_bwd(ws, "mp:dle_dotq", d_nf_list.back(), d_q_up, d_dq_ir,
                        node_feats_list.back(), le_q_up, le.dot_products_q, true, false);

      auto d_v_up = IrrepTensor::alloc(ws, "mp:dle_dvup", N, le_v_up.spec, true);
      sparse_uvu_tp_bwd(ws, "mp:dle_dotv", d_nf_list.back(), d_v_up, d_dv_ir,
                        node_feats_list.back(), le_v_up, le.dot_products_v, true, false);

      auto d_qsum_ir = IrrepTensor::alloc(ws, "mp:dle_dqsum", N, pol.charges_irreps);
      equiv_linear_bwd(d_qsum_ir, d_q_up, le.linear_up_q, false);
      // q_sum = q_induced + q_0 -> contributes to BOTH (d_qa, d_qb) and (d_qa_0, d_qb_0)!
      unpack_charges_grad_acc(d_qa, d_qb, d_qsum_ir);
      unpack_charges_grad_acc(d_qa_0, d_qb_0, d_qsum_ir);

      equiv_linear_bwd(d_pot_last, d_v_up, le.linear_up_v, true);
    }

    // 7.4 Polar recursion backward (reverse step order!)
    for (int st = n_steps - 1; st >= 0; --st) {
      const auto& fu = pol.field_updates[st];
      const auto& sc = step_caches[st];
      const std::string sp = "BS" + std::to_string(st);

      // Backward through re-equilibration
      RView2D d_qa_pre = ws.r2(sp + ".dqa_pre", N, 4);
      RView2D d_qb_pre = ws.r2(sp + ".dqb_pre", N, 4);
      auto d_upd_out = IrrepTensor::alloc(ws, sp + ".dupd", N, fu.readout.linear_2.out);
      fukui_equilibrate_bwd(d_qa_pre, d_qb_pre, d_upd_out.groups[4], d_qa, d_qb, g,
                            kg.atom_offsets, sc.equil);

      // qa_pre = q_a_in + delta_q -> d_delta_q = d_qa_pre, and d_qa_in starts with d_qa_pre
      pack_charges_to_ir(d_upd_out, d_qa_pre, d_qb_pre);

      // Backward through readout
      auto d_new_feats = IrrepTensor::alloc(ws, sp + ".dnewf", N, fu.tp_out.out);
      readout_bwd(ws, sp + ".ro", d_new_feats, d_upd_out, fu.readout, sc.ro_cache, false);

      // Backward through tp_out(features_mixed, nonlin_out)
      IrrepTensor nonlin_ir;
      nonlin_ir.n_nodes = N;
      nonlin_ir.spec = fu.tp_out.in2;
      nonlin_ir.groups = {sc.nonlin_out};
      auto d_nonlin_ir = IrrepTensor::alloc(ws, sp + ".dnonl", N, fu.tp_out.in2);
      sparse_uvu_tp_bwd(ws, sp + ".tpo", d_fmix, d_nonlin_ir, d_new_feats, features_mixed,
                        nonlin_ir, fu.tp_out, true, false);

      // Backward through nonlinearity MLP
      View2D d_cat = radial_mlp_bwd(ws, sp + ".mlp", d_nonlin_ir.groups[0], fu.nonlinearity,
                                    sc.nonlin_mlp);
      const int C = fu.dot_products.out.groups[0].mul;
      auto d_invar_ir = IrrepTensor::alloc(ws, sp + ".dinvar", N, fu.dot_products.out);
      {
        auto dst = d_invar_ir.groups[0];
        Kokkos::parallel_for(
            "mp::fu_uncat", RangePolicy(0, N * C), KOKKOS_LAMBDA(const int idx) {
              const int n = idx / C, c = idx % C;
              dst(n, c) = d_cat(n, c);
            });
      }

      // Backward through dot_products(features_mixed, mixed_feats)
      auto d_mixed = IrrepTensor::alloc(ws, sp + ".dmix", N, sc.mixed_feats.spec);
      sparse_uvu_tp_bwd(ws, sp + ".dot", d_fmix, d_mixed, d_invar_ir, features_mixed,
                        sc.mixed_feats, fu.dot_products, true, false);

      // Backward through potential_embedding
      equiv_linear_bwd(d_fmix, d_mixed, fu.pe_node_feats, true);

      auto d_q_ir = IrrepTensor::alloc(ws, sp + ".dqir", N, pol.charges_irreps);
      equiv_linear_bwd(d_q_ir, d_mixed, fu.pe_charge, false);

      auto d_pot_ir = IrrepTensor::alloc(ws, sp + ".dpot", N, pol.potential_irreps);
      equiv_linear_bwd(d_pot_ir, d_mixed, fu.pe_potential, false);
      if (st == n_steps - 1) {
        add_irrep_tensors(d_pot_ir, d_pot_last);
      }

      // Unpack d_pot_ir -> d_fa, d_fb [N, field_dim], un-normalize and backprop external field
      RView2D d_fa = ws.r2(sp + ".dfa", N, field_dim);
      RView2D d_fb = ws.r2(sp + ".dfb", N, field_dim);
      unpack_pot_grad(d_fa, d_fb, d_pot_ir, n_sig, false);

      RView1D d_vdisp = ws.r1(sp + ".dvdisp", N);
      {
        auto norms = pol.d_field_feature_norms;
        auto ext_m = pol.d_external_field_matrix;
        Kokkos::parallel_for(
            "mp::ext_unnorm", RangePolicy(0, N), KOKKOS_LAMBDA(const int i) {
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
      // Barycenter-subtracted external field position gradient
      {
        auto aoff = kg.atom_offsets;
        auto pos = g.positions;
        auto is_pbc = kg.graph_is_pbc;
        Kokkos::parallel_for(
            "mp::ext_bary_bwd", RangePolicy(0, B), KOKKOS_LAMBDA(const int b) {
              const double ex = d_ef(b, 0), ey = d_ef(b, 1), ez = d_ef(b, 2);
              if (ex == 0.0 && ey == 0.0 && ez == 0.0) return;
              const int a0 = aoff(b), a1 = aoff(b + 1);
              double sum_dv = 0.0;
              for (int i = a0; i < a1; ++i) sum_dv += d_vdisp(i);
              const double mean_dv = (a1 > a0) ? (sum_dv / static_cast<double>(a1 - a0)) : 0.0;
              for (int i = a0; i < a1; ++i) {
                const double c = d_vdisp(i) - mean_dv;
                const double fx = c * ex, fy = c * ey, fz = c * ez;
                d_pos(i, 0) += fx;
                d_pos(i, 1) += fy;
                d_pos(i, 2) += fz;
                if (is_pbc(b)) {
                  d_strain(b, 0) += fx * pos(i, 0);
                  d_strain(b, 1) += fy * pos(i, 1);
                  d_strain(b, 2) += fz * pos(i, 2);
                  d_strain(b, 3) += 0.5 * (fx * pos(i, 1) + fy * pos(i, 0));
                  d_strain(b, 4) += 0.5 * (fx * pos(i, 2) + fz * pos(i, 0));
                  d_strain(b, 5) += 0.5 * (fy * pos(i, 2) + fz * pos(i, 1));
                }
              }
            });
      }

      // Accumulate into d_qa_in, d_qb_in: starts with d_qa_pre + d_q_ir + gto_features_bwd
      unpack_charges_grad_acc(d_qa_pre, d_qb_pre, d_q_ir);
      gto_features_bwd(ws, d_qa_pre, d_pos, d_strain, d_fa, sc.q_a_in, g, kg, pol);
      gto_features_bwd(ws, d_qb_pre, d_pos, d_strain, d_fb, sc.q_b_in, g, kg, pol);

      d_qa = d_qa_pre;
      d_qb = d_qb_pre;
    }

    // 7.5 Add local_electron_energy's gradient on charges_0, then backward through initial Fukui equilibration
    Kokkos::parallel_for(
        "mp::add_dq0", RangePolicy(0, N * 4), KOKKOS_LAMBDA(const int idx) {
          const int n = idx / 4, k = idx % 4;
          d_qa(n, k) += d_qa_0(n, k);
          d_qb(n, k) += d_qb_0(n, k);
        });

    RView2D d_qa_raw = ws.r2("mp:d_qa_raw", N, 4);
    RView2D d_qb_raw = ws.r2("mp:d_qb_raw", N, 4);
    auto d_fukui0_ir = IrrepTensor::alloc(ws, "mp:dfukui0", N, pol.fukui_source_map.linear_2.out);
    fukui_equilibrate_bwd(d_qa_raw, d_qb_raw, d_fukui0_ir.groups[0], d_qa, d_qb, g,
                          kg.atom_offsets, equil0);

    // Backward through fukui_source_map -> d_nf_list.back()
    readout_bwd(ws, "mp:bfukui0", d_nf_list.back(), d_fukui0_ir, pol.fukui_source_map,
                fukui0_ro_cache, true);

    // Backward through feature_mixer -> d_nf_list[li]
    for (int li = 0; li < m.num_interactions; ++li) {
      equiv_linear_bwd(d_nf_list[li], d_fmix, pol.feature_mixer[li], true);
    }

    // 7.6 Backward through MACE Backbone layers (reverse order!)
    if (do_prof) { ms_pol_bwd = toc_ms(t0); t0 = tic(); }
    View2D d_bessel = ws.n2("mp:d_bessel", E, m.num_bessel, true);
    View1D d_cutoff = ws.n1("mp:d_cutoff", E, true);
    View2D d_sh = ws.n2("mp:d_sh", E, 16, true);

    // Pre-pack d_qa_raw, d_qb_raw into IrrepTensor for lr_source backward
    auto d_lrs_ir = IrrepTensor::alloc(ws, "mp:dlrs", N, pol.charges_irreps);
    pack_charges_to_ir(d_lrs_ir, d_qa_raw, d_qb_raw);

    IrrepTensor d_nf_carry;
    for (int li = m.num_interactions - 1; li >= 0; --li) {
      const auto& layer = m.layers[li];
      const auto& lc = layer_caches[li];
      const std::string lp = "BL" + std::to_string(li);

      auto d_nf = d_nf_list[li];
      if (li < m.num_interactions - 1) add_irrep_tensors(d_nf, d_nf_carry);

      // 1) Energy readout backward (dE/d(node_es_i) = scale)
      auto d_ro_out = IrrepTensor::alloc(ws, lp + ".dro", N, layer.readout.type == ReadoutBlock::Type::Linear ? layer.readout.linear.out : layer.readout.linear_2.out);
      Kokkos::deep_copy(d_ro_out.groups[0], static_cast<Net>(m.scale));
      readout_bwd(ws, lp + ".ro", d_nf, d_ro_out, layer.readout, lc.ro_cache, true);

      // 2) lr_source backward
      if (layer.lr_zero_charges) {
        auto d_lrs_mod = IrrepTensor::alloc(ws, lp + ".dlrsm", N, pol.charges_irreps);
        pack_charges_to_ir(d_lrs_mod, d_qa_raw, d_qb_raw);
        Kokkos::deep_copy(d_lrs_mod.groups[0], Net(0));
        equiv_linear_bwd(d_nf, d_lrs_mod, layer.lr_source, true);
      } else {
        equiv_linear_bwd(d_nf, d_lrs_ir, layer.lr_source, true);
      }

      // 3) Product basis backward: nf = prod.linear(sc_out) + sc
      auto d_sc_out = IrrepTensor::alloc(ws, lp + ".dscout", N, layer.product.linear.in);
      equiv_linear_bwd(d_sc_out, d_nf, layer.product.linear, false);

      auto d_msg_lin2 = IrrepTensor::alloc(ws, lp + ".dmlin2", N, layer.linear_2.out);
      sym_contraction_bwd(d_msg_lin2, d_sc_out, lc.msg_lin2, layer.product);

      // 4) linear_2 -> gate -> norm+res -> linear_1
      auto d_msg_gated = IrrepTensor::alloc(ws, lp + ".dmgate", N, layer.linear_2.in);
      equiv_linear_bwd(d_msg_gated, d_msg_lin2, layer.linear_2, false);

      auto d_msg_pg = IrrepTensor::alloc(ws, lp + ".dmpg", N, layer.gate.in);
      gate_bwd(d_msg_pg, d_msg_gated, lc.msg_pre_gate, layer.gate);

      // norm + res backward: msg_pre_gate = msg_lin1 / denom + node_res (zero atomics!)
      auto d_msg_lin1 = IrrepTensor::alloc(ws, lp + ".dmlin1", N, layer.linear_1.out);
      View1D d_denom = ws.n1(lp + ".ddenom", N, true);
      auto denom = lc.denom;
      for (int grp = 0; grp < d_msg_pg.spec.num_groups(); ++grp) {
        auto dpg = d_msg_pg.groups[grp];
        auto dml = d_msg_lin1.groups[grp];
        auto ml = lc.msg_lin1.groups[grp];
        const int dim = d_msg_pg.spec.groups[grp].dim();
        const int mul = d_msg_pg.spec.groups[grp].mul;
        const int total_c = dim * mul;
        Kokkos::parallel_for(
            "mp::norm_bwd", TeamPolicy(N, kWarpSize),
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

      // Density MLP backward
      View2D d_dens_raw = ws.n2(lp + ".ddraw", E, 1);
      {
        const Net beta = static_cast<Net>(layer.beta);
        auto dst = g.edge_dst;
        auto draw = lc.dens_raw;
        Kokkos::parallel_for(
            "mp::dens_bwd", RangePolicy(0, E), KOKKOS_LAMBDA(const int e) {
              const Net g_rho = d_denom(dst(e)) * beta;
              const Net z = draw(e, 0);
              const Net th = Kokkos::tanh(z * z);
              d_cutoff(e) += g_rho * th;
              d_dens_raw(e, 0) = g_rho * cutoff(e) * (Net(1) - th * th) * Net(2) * z;
            });
      }
      View2D d_bes_dens = factored_edge_mlp_bwd(ws, lp + ".bdens", d_dens_raw, layer.density_fn,
                                                lc.dens_mlp);
      {
        const int nb = m.num_bessel;
        Kokkos::parallel_for(
            "mp::acc_dbes1", RangePolicy(0, E * nb), KOKKOS_LAMBDA(const int idx) {
              const int e = idx / nb, k = idx % nb;
              d_bessel(e, k) += d_bes_dens(e, k);
            });
      }

      // linear_1 backward -> conv_tp_scatter backward
      auto d_msg_conv = IrrepTensor::alloc(ws, lp + ".dmconv", N, layer.linear_1.in);
      equiv_linear_bwd(d_msg_conv, d_msg_lin1, layer.linear_1, false);

      auto d_node_up = IrrepTensor::alloc(ws, lp + ".dup", N, layer.linear_up.out);
      View2D d_sh_layer = ws.n2(lp + ".dsh", E, 16);
      View2D d_tp_w = ws.n2(lp + ".dtpw", E, layer.conv_tp.weight_numel);
      conv_tp_scatter_bwd(d_node_up, d_sh_layer, d_tp_w, d_msg_conv, lc.node_up, sh, lc.tp_w,
                          g.edge_src, g.edge_dst, g.src_offsets, layer.conv_tp);

      // Accumulate d_sh
      Kokkos::parallel_for(
          "mp::acc_dsh", RangePolicy(0, E * 16), KOKKOS_LAMBDA(const int idx) {
            const int e = idx / 16, j = idx % 16;
            d_sh(e, j) += d_sh_layer(e, j);
          });

      // tp_w = tp_w_raw * cutoff -> team-parallel d_tp_w_raw and d_cutoff
      View2D d_tp_w_raw = ws.n2(lp + ".dtpwr", E, layer.conv_tp.weight_numel);
      {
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
      View2D d_bes_tpw = factored_edge_mlp_bwd(ws, lp + ".btpw", d_tp_w_raw, layer.conv_tp_weights,
                                               lc.tp_w_mlp);
      {
        const int nb = m.num_bessel;
        Kokkos::parallel_for(
            "mp::acc_dbes2", RangePolicy(0, E * nb), KOKKOS_LAMBDA(const int idx) {
              const int e = idx / nb, k = idx % nb;
              d_bessel(e, k) += d_bes_tpw(e, k);
            });
      }

      // Propagate to previous layer's node_feats (only needed for li > 0; li == 0 input is constant species embedding)
      if (li > 0) {
        // node_res = linear_res(node_up) -> accumulate into d_node_up
        equiv_linear_bwd(d_node_up, d_msg_pg, layer.linear_res, true);
        // node_up = linear_up(node_in), sc = skip_tp(node_in)
        d_nf_carry = IrrepTensor::alloc(ws, lp + ".dcarry", N, lc.node_in.spec);
        equiv_linear_bwd(d_nf_carry, d_node_up, layer.linear_up, false);
        if (layer.product.use_sc) {
          equiv_linear_bwd(d_nf_carry, d_nf, layer.skip_tp, true);
        }
      }
    }

    // 7.7 Edge geometry backward (d_bessel, d_cutoff, d_sh -> d_pos, d_strain)
    bwd_edge_geometry(ws, d_pos, d_strain, d_bessel, d_cutoff, d_sh, g, kg, m);
    if (do_prof) ms_bb_bwd = toc_ms(t0);
  }
  if (do_prof) {
    const double ms_tot = toc_ms(t_all);
    std::cerr << std::fixed << std::setprecision(2)
              << "[PROFILE] N=" << N << " E=" << E << " K=" << kg.n_k
              << " | total=" << ms_tot << " ms"
              << " (neigh=" << ms_neigh << " kgeom=" << ms_kgeom
              << " bb_fwd=" << ms_bb_fwd << " pol_fwd=" << ms_pol_fwd
              << " pol_bwd=" << ms_pol_bwd << " bb_bwd=" << ms_bb_bwd << ")\n";
  }

  // =========================================================================
  // 8. Copy Results to Host
  // =========================================================================
  Kokkos::fence();
  auto h_tot_e = Kokkos::create_mirror_view_and_copy(HostSpace(), total_e_graph);
  auto h_int_e = Kokkos::create_mirror_view_and_copy(HostSpace(), inter_e_graph);
  auto h_el_e = Kokkos::create_mirror_view_and_copy(HostSpace(), elec_e_graph);
  auto h_le_e = Kokkos::create_mirror_view_and_copy(HostSpace(), le_graph);
  auto h_dip = Kokkos::create_mirror_view_and_copy(HostSpace(), dipole_graph);
  auto h_qt = Kokkos::create_mirror_view_and_copy(HostSpace(), q_tot);
  auto h_st = Kokkos::create_mirror_view_and_copy(HostSpace(), s_tot);
  auto h_fk = Kokkos::create_mirror_view_and_copy(HostSpace(), final_fukui);

  Results res;
  res.n_atoms = g.n_atoms_per_graph;
  res.energy.resize(B);
  res.interaction_energy.resize(B);
  res.electrostatic_energy.resize(B);
  res.electron_energy.resize(B);
  res.dipole.resize(B * 3);
  res.charges.resize(N);
  res.spins.resize(N);
  res.density_coefficients.resize(N * 4);
  res.fukui_functions.resize(N * 2);

  for (int b = 0; b < B; ++b) {
    res.energy[b] = h_tot_e(b);
    res.interaction_energy[b] = h_int_e(b);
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

  if (compute_forces) {
    auto h_dp = Kokkos::create_mirror_view_and_copy(HostSpace(), d_pos);
    auto h_ds = Kokkos::create_mirror_view_and_copy(HostSpace(), d_strain);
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

}  // namespace mace_polar
