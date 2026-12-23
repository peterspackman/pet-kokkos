#include "mlip/calculator.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "mlip/workspace.hpp"

#if defined(MLIP_HAVE_PET)
#include "pet/calculator.hpp"
#include "pet/d3.hpp"
#endif

#if defined(MLIP_HAVE_MACE)
#include "mace_polar/calculator.hpp"
#endif

#if !defined(MLIP_HAVE_PET)
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif
#endif

namespace mlip {

namespace {

double cell_volume(const std::array<double, 9>& c) {
  const double bx = c[4] * c[8] - c[5] * c[7];
  const double by = c[5] * c[6] - c[3] * c[8];
  const double bz = c[3] * c[7] - c[4] * c[6];
  return std::fabs(c[0] * bx + c[1] * by + c[2] * bz);
}

void resolve_model_paths(const std::string& spec, std::string& json_out, std::string& st_out) {
  namespace fs = std::filesystem;
  const fs::path p_json = spec + ".json";
  const fs::path p_st = spec + ".safetensors";
  if (fs::exists(p_json) && fs::exists(p_st)) {
    json_out = p_json.string();
    st_out = p_st.string();
    return;
  }
  if (spec.size() > 5 && spec.substr(spec.size() - 5) == ".json") {
    const std::string base = spec.substr(0, spec.size() - 5);
    if (fs::exists(spec) && fs::exists(base + ".safetensors")) {
      json_out = spec;
      st_out = base + ".safetensors";
      return;
    }
  }
#if defined(MLIP_HAVE_PET)
  pet::resolve_model(spec, json_out, st_out);
  return;
#else
  throw std::runtime_error("mlip: could not find model files '" + p_json.string() + "' and '" +
                           p_st.string() + "'");
#endif
}

#if defined(MLIP_HAVE_PET)
pet::D3Settings make_d3_settings(const D3Options& d) {
  auto s = pet::D3Settings::functional(d.functional, pet::d3_damping(d.damping), d.atm);
  s.cutoffs.pair = d.pair_cutoff;
  s.cutoffs.cn = d.cn_cutoff;
  s.cutoffs.atm = d.atm_cutoff;
  s.cutoffs.pair_taper = d.taper;
  s.cutoffs.cn_taper = d.taper;
  s.cutoffs.atm_taper = d.taper;
  s.cutoffs.tail = d.tail;
  if (!d.precision.empty()) s.precision = pet::d3_precision(d.precision);
  return s;
}
#endif

}  // namespace

std::string device_identity() {
#if defined(MLIP_HAVE_PET)
  return pet::device_identity();
#elif defined(KOKKOS_ENABLE_CUDA)
  int dev = 0;
  char bus[64] = {0};
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) == cudaSuccess) {
    return std::string(bus);
  }
  return {};
#elif defined(KOKKOS_ENABLE_HIP)
  int dev = 0;
  char bus[64] = {0};
  if (hipGetDevice(&dev) == hipSuccess &&
      hipDeviceGetPCIBusId(bus, sizeof(bus), dev) == hipSuccess) {
    return std::string(bus);
  }
  return {};
#else
  return {};
#endif
}

Architecture detect_architecture(const std::string& json_path) {
  std::ifstream in(json_path);
  if (!in) throw std::runtime_error("mlip: cannot open model JSON '" + json_path + "'");
  const auto j = nlohmann::json::parse(in);

  if (j.contains("architecture") && j.at("architecture").is_string()) {
    const std::string arch = j.at("architecture").get<std::string>();
    if (arch == "pet") return Architecture::PET;
    if (arch == "mace") return Architecture::MACE;
    if (arch == "mace-polar" || arch == "polar_mace") return Architecture::PolarMACE;
  }
  if (j.contains("format") && j.at("format").is_string() &&
      j.at("format").get<std::string>() == "mace-polar-kokkos") {
    const bool has_polar =
        j.contains("has_polar") ? j.at("has_polar").get<bool>() : j.contains("polar");
    return has_polar ? Architecture::PolarMACE : Architecture::MACE;
  }
  if (j.contains("hypers") && j.at("hypers").is_object() && j.at("hypers").contains("d_pet")) {
    return Architecture::PET;
  }
  if (j.contains("num_interactions") && j.contains("interactions")) {
    const bool has_polar =
        j.contains("has_polar") ? j.at("has_polar").get<bool>() : j.contains("polar");
    return has_polar ? Architecture::PolarMACE : Architecture::MACE;
  }
  throw std::runtime_error("mlip: unable to detect architecture from '" + json_path + "'");
}

#if defined(MLIP_HAVE_MACE)
namespace detail {

// MD-engine neighbor session for MACE / PolarMACE.
// Kept in namespace mlip::detail with public methods so NVCC/HIPCC accept device lambdas.
struct MaceEdgeSession {
  Workspace ws{false};
  bool valid = false;
  bool shifted = false;
  int n_atoms = 0;
  int n_local = 0;
  int n_raw = 0;
  int periodic = 0;
  PolarComm* polar_comm = nullptr;
  Exchange* node_exchange = nullptr;

  IView1D z_to_spec;
  int z_to_spec_len = 0;

  // Topology from the last set_neighbors() rebuild
  IView1D spec;       // [N]
  IView1D raw_src;    // [E_raw] neighbor (sender in MACE)
  IView1D raw_dst;    // [E_raw] center (receiver in MACE)
  IView2D raw_shift;  // [E_raw, 3] shift so vec = pos[dst] - pos[src] + shift @ cell

  // Single-structure metadata for mace_polar::DeviceGeom
  IView1D sid;        // [N] all 0
  IView1D soff;       // [1] = 0
  IView1D scnt;       // [1] = N
  IView1D sper;       // [1] = periodic (for PolarMACE / images)
  IView1D d3_sper;    // [1] = shifted ? periodic : 0 (never wrap explicit ghosts in D3)
  RView2D scell;      // [1, 9]
  RView1D charge;     // [1]
  RView1D spin;       // [1]
  RView2D ext_field;  // [1, 3]
  RView2D pos_buf;    // [N, 3] for host compute_step or fp32 cast

  // Pinned host staging buffers (avoid synchronous pageable copies)
  Kokkos::View<Real*, Kokkos::SharedHostPinnedSpace> h_cell;
  Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> h_totals;
  Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> h_eact;
  Kokkos::View<double*, LR, MemSpace> d_totals;
  IView1D d_eact;
  IView1D d_err;

  void init_tables(const mace_polar::Model& model) {
    z_to_spec_len = static_cast<int>(model.z_to_species.size());
    z_to_spec = upload_int1("mlip:mace_z2s", model.z_to_species);
    soff = IView1D("mlip:ms_soff", 1);
    scnt = IView1D("mlip:ms_scnt", 1);
    sper = IView1D("mlip:ms_sper", 1);
    d3_sper = IView1D("mlip:ms_d3sper", 1);
    scell = RView2D("mlip:ms_scell", 1, 9);
    charge = RView1D("mlip:ms_chg", 1);
    spin = RView1D("mlip:ms_spn", 1);
    ext_field = RView2D("mlip:ms_ef", 1, 3);
    h_cell = decltype(h_cell)("mlip:ms_hcell", 9);
    h_totals = decltype(h_totals)("mlip:ms_htot", 7);
    h_eact = decltype(h_eact)("mlip:ms_heact", 1);
    d_totals = Kokkos::View<double*, LR, MemSpace>("mlip:ms_dtot", 7);
    d_eact = IView1D("mlip:ms_deact", 1);
    d_err = IView1D("mlip:ms_derr", 1);
  }

  void set_meta(int N, int nloc, int per, bool use_shifts, double q, double s,
                const std::array<double, 3>& ef, PolarComm* pcomm, Exchange* exch) {
    n_atoms = N;
    n_local = (nloc < 0) ? N : nloc;
    periodic = per;
    shifted = use_shifts;
    polar_comm = pcomm;
    node_exchange = exch;
    const int d3_per = use_shifts ? per : 0;
    if (static_cast<int>(sid.extent(0)) < N) {
      sid = IView1D("mlip:ms_sid", N);
    }
    if (N > 0) Kokkos::deep_copy(ExecSpace(), Kokkos::subview(sid, std::make_pair(0, N)), 0);
    auto d_soff = soff;
    auto d_scnt = scnt;
    auto d_sper = sper;
    auto d_d3sper = d3_sper;
    auto d_chg = charge;
    auto d_spn = spin;
    auto d_ef = ext_field;
    const double ef0 = ef[0], ef1 = ef[1], ef2 = ef[2];
    Kokkos::parallel_for(
        "mlip:ms_meta", RangePolicy(0, 1), KOKKOS_LAMBDA(int) {
          d_soff(0) = 0;
          d_scnt(0) = N;
          d_sper(0) = per;
          d_d3sper(0) = d3_per;
          d_chg(0) = static_cast<Real>(q);
          d_spn(0) = static_cast<Real>(s);
          d_ef(0, 0) = static_cast<Real>(ef0);
          d_ef(0, 1) = static_cast<Real>(ef1);
          d_ef(0, 2) = static_cast<Real>(ef2);
        });
  }

  void set_host(const EngineEdgeListView& v, const mace_polar::Model& model) {
    const int N = v.n_atoms;
    const bool use_shifts = (v.shifts != nullptr);
    const int per = (v.periodic >= 0) ? v.periodic : (use_shifts ? 7 : 0);
    set_meta(N, v.n_local, per, use_shifts, v.total_charge, v.total_spin, v.external_field,
             v.polar_comm, v.exchange);

    // Map atomic numbers -> species on host
    std::vector<int> h_spec_vec(N);
    for (int i = 0; i < N; ++i) {
      const int z = v.atomic_numbers[i];
      if (z < 0 || z >= static_cast<int>(model.z_to_species.size()) || model.z_to_species[z] < 0) {
        throw std::runtime_error("mlip: unsupported atomic number Z=" + std::to_string(z));
      }
      h_spec_vec[i] = model.z_to_species[z];
    }
    spec = upload_int1("mlip:ms_spec", h_spec_vec);

    const int E_in = (N > 0 && v.offsets) ? v.offsets[N] : 0;
    const int E_raw = v.half ? (2 * E_in) : E_in;
    n_raw = E_raw;
    raw_src = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rsrc"), E_raw);
    raw_dst = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rdst"), E_raw);
    raw_shift = shifted ? IView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rsh"),
                                  E_raw, 3)
                        : IView2D();

    if (E_raw > 0) {
      auto h_src = Kokkos::create_mirror_view(raw_src);
      auto h_dst = Kokkos::create_mirror_view(raw_dst);
      auto h_sh = shifted ? Kokkos::create_mirror_view(raw_shift)
                          : decltype(Kokkos::create_mirror_view(raw_shift))();
      int pos = 0;
      for (int i = 0; i < N; ++i) {
        for (int e = v.offsets[i]; e < v.offsets[i + 1]; ++e) {
          const int j = v.neighbors[e];
          const int s0 = shifted ? v.shifts[3 * e + 0] : 0;
          const int s1 = shifted ? v.shifts[3 * e + 1] : 0;
          const int s2 = shifted ? v.shifts[3 * e + 2] : 0;
          // MACE convention: dst = center (i), src = neighbor (j),
          // vec = r[dst] - (r[src] + s @ cell) = r[i] - r[j] - s @ cell => shift = -s.
          h_dst(pos) = i;
          h_src(pos) = j;
          if (shifted) {
            h_sh(pos, 0) = -s0;
            h_sh(pos, 1) = -s1;
            h_sh(pos, 2) = -s2;
          }
          ++pos;
          if (v.half) {
            h_dst(pos) = j;
            h_src(pos) = i;
            if (shifted) {
              h_sh(pos, 0) = s0;
              h_sh(pos, 1) = s1;
              h_sh(pos, 2) = s2;
            }
            ++pos;
          }
        }
      }
      Kokkos::deep_copy(raw_src, h_src);
      Kokkos::deep_copy(raw_dst, h_dst);
      if (shifted) Kokkos::deep_copy(raw_shift, h_sh);
    }
    valid = true;
  }

  void set_device(const DeviceEdgeListView& v, const mace_polar::Model& model) {
    const int N = v.n_atoms;
    const int NC = v.n_centres;
    const bool use_images = (v.image_of != nullptr);
    const int per = (v.periodic >= 0) ? v.periodic : (use_images ? 7 : 0);
    set_meta(N, v.n_local, per, use_images, v.total_charge, v.total_spin, v.external_field,
             v.polar_comm, v.exchange);

    // 1) Map atomic_numbers -> species on device
    spec = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_spec"), N);
    if (N > 0) {
      Kokkos::deep_copy(ExecSpace(), d_err, 0);
      const int* z_ptr = v.atomic_numbers;
      auto z2s = z_to_spec;
      const int zlen = z_to_spec_len;
      auto d_spec = spec;
      auto err = d_err;
      Kokkos::parallel_for(
          "mlip:ms_map_z", RangePolicy(0, N), KOKKOS_LAMBDA(int i) {
            const int z = z_ptr[i];
            const int sp = (z >= 0 && z < zlen) ? z2s(z) : -1;
            if (sp < 0) err(0) = z ? z : -1;
            d_spec(i) = sp >= 0 ? sp : 0;
          });
      int bad_z = 0;
      Kokkos::deep_copy(bad_z, Kokkos::subview(d_err, 0));
      if (bad_z != 0) {
        throw std::runtime_error("mlip: unsupported atomic number Z=" + std::to_string(bad_z));
      }
    }

    // 2) Scan center neighbor counts to flatten 2D strided list -> raw_dst/raw_src/raw_shift
    IView1D c_off = ws.i1("ms:coff", NC + 1);
    const int* ilist = v.ilist;
    const int* numneigh = v.numneigh;
    int E_raw = 0;
    if (NC > 0) {
      Kokkos::parallel_scan(
          "mlip:ms_cscan", RangePolicy(0, NC + 1),
          KOKKOS_LAMBDA(int ii, int& acc, bool final) {
            if (final) c_off(ii) = acc;
            if (ii < NC) acc += numneigh[ilist[ii]];
          });
      Kokkos::deep_copy(E_raw, Kokkos::subview(c_off, NC));
    }
    n_raw = E_raw;
    raw_src = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rsrc"), E_raw);
    raw_dst = IView1D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rdst"), E_raw);
    raw_shift = shifted ? IView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_rsh"),
                                  E_raw, 3)
                        : IView2D();

    if (E_raw > 0) {
      // Precompute inverse transpose of cell rows on host for general triclinic cells:
      // s_k = (d . inv_col[k]) / det
      double ic0 = 0, ic1 = 0, ic2 = 0, ic3 = 0, ic4 = 0, ic5 = 0, ic6 = 0, ic7 = 0, ic8 = 0;
      if (use_images && v.cell) {
        const double* c = v.cell;
        const double cx0 = c[4] * c[8] - c[5] * c[7];
        const double cx1 = c[5] * c[6] - c[3] * c[8];
        const double cx2 = c[3] * c[7] - c[4] * c[6];
        const double det = c[0] * cx0 + c[1] * cx1 + c[2] * cx2;
        if (std::fabs(det) > 1e-12) {
          const double inv = 1.0 / det;
          ic0 = cx0 * inv;
          ic1 = cx1 * inv;
          ic2 = cx2 * inv;
          ic3 = (c[7] * c[2] - c[8] * c[1]) * inv;
          ic4 = (c[8] * c[0] - c[6] * c[2]) * inv;
          ic5 = (c[6] * c[1] - c[7] * c[0]) * inv;
          ic6 = (c[1] * c[5] - c[2] * c[4]) * inv;
          ic7 = (c[2] * c[3] - c[0] * c[5]) * inv;
          ic8 = (c[0] * c[4] - c[1] * c[3]) * inv;
        }
      }
      const int* nbr = v.neighbors;
      const long si = v.stride_i;
      const long sk = v.stride_k;
      const int mask = v.mask;
      const int* img_of = v.image_of;
      const double* pos = v.positions;
      auto rsrc = raw_src;
      auto rdst = raw_dst;
      auto rsh = raw_shift;
      Kokkos::parallel_for(
          "mlip:ms_flatten", RangePolicy(0, NC), KOKKOS_LAMBDA(int ii) {
            const int i = ilist[ii];
            const int base = c_off(ii);
            const int cnt = numneigh[i];
            for (int k = 0; k < cnt; ++k) {
              const int j = nbr[i * si + k * sk] & mask;
              const int e = base + k;
              rdst(e) = i;
              if (use_images) {
                const int o = img_of[j];
                rsrc(e) = o;
                const double dx = pos[3 * j + 0] - pos[3 * o + 0];
                const double dy = pos[3 * j + 1] - pos[3 * o + 1];
                const double dz = pos[3 * j + 2] - pos[3 * o + 2];
                const int s0 = static_cast<int>(Kokkos::round(dx * ic0 + dy * ic1 + dz * ic2));
                const int s1 = static_cast<int>(Kokkos::round(dx * ic3 + dy * ic4 + dz * ic5));
                const int s2 = static_cast<int>(Kokkos::round(dx * ic6 + dy * ic7 + dz * ic8));
                // vec = r[dst] - (r[o] + s @ cell) => shift = -s
                rsh(e, 0) = -s0;
                rsh(e, 1) = -s1;
                rsh(e, 2) = -s2;
              } else {
                rsrc(e) = j;
              }
            }
          });
    }
    valid = true;
  }

  // Filter active edges (0 < r < r_max) on device and build sender+receiver CSR for MACE.
  mace_polar::DeviceGeom build_step_geom(RView2D pos, const double* cell, double r_max,
                                         bool compute_atom_virial, bool has_polar) {
    const int N = n_atoms;
    const int E_raw = n_raw;
    const ExecSpace exec;

    for (int k = 0; k < 9; ++k) h_cell(k) = cell ? static_cast<Real>(cell[k]) : Real(0);
    Kokkos::deep_copy(exec, Kokkos::subview(scell, 0, Kokkos::ALL), h_cell);

    IView1D src_off = ws.i1("ms:soff", N + 1, true);
    IView1D dst_off = ws.i1("ms:doff", N + 1, true);
    IView1D edge_src, edge_dst, dst_edges;
    RView2D edge_vec;
    RView1D edge_dist;
    int E_act = 0;

    if (E_raw > 0 && N > 0) {
      IView1D src_cnt = ws.i1("ms:scnt", N, true);
      IView1D dst_cnt = ws.i1("ms:dcnt", N, true);
      IView1D active = ws.i1("ms:act", E_raw);
      RView2D cand_vec = ws.r2("ms:cvec", E_raw, 3);
      RView1D cand_dist = ws.r1("ms:cdist", E_raw);

      const double r_max2 = r_max * r_max;
      const bool use_sh = shifted;
      auto rsrc = raw_src;
      auto rdst = raw_dst;
      auto rsh = raw_shift;
      auto dcell = scell;

      Kokkos::parallel_for(
          "mlip:ms_filter", RangePolicy(0, E_raw), KOKKOS_LAMBDA(int e) {
            const int s = rsrc(e);
            const int d = rdst(e);
            double vx = static_cast<double>(pos(d, 0)) - static_cast<double>(pos(s, 0));
            double vy = static_cast<double>(pos(d, 1)) - static_cast<double>(pos(s, 1));
            double vz = static_cast<double>(pos(d, 2)) - static_cast<double>(pos(s, 2));
            if (use_sh) {
              const double sh0 = static_cast<double>(rsh(e, 0));
              const double sh1 = static_cast<double>(rsh(e, 1));
              const double sh2 = static_cast<double>(rsh(e, 2));
              vx += sh0 * dcell(0, 0) + sh1 * dcell(0, 3) + sh2 * dcell(0, 6);
              vy += sh0 * dcell(0, 1) + sh1 * dcell(0, 4) + sh2 * dcell(0, 7);
              vz += sh0 * dcell(0, 2) + sh1 * dcell(0, 5) + sh2 * dcell(0, 8);
            }
            const double r2 = vx * vx + vy * vy + vz * vz;
            if (r2 > 1e-24 && r2 < r_max2) {
              active(e) = 1;
              cand_vec(e, 0) = static_cast<Real>(vx);
              cand_vec(e, 1) = static_cast<Real>(vy);
              cand_vec(e, 2) = static_cast<Real>(vz);
              cand_dist(e) = static_cast<Real>(Kokkos::sqrt(r2));
              Kokkos::atomic_add(&src_cnt(s), 1);
              Kokkos::atomic_add(&dst_cnt(d), 1);
            } else {
              active(e) = 0;
            }
          });

      auto deact = d_eact;
      Kokkos::parallel_scan(
          "mlip:ms_sscan", RangePolicy(0, N),
          KOKKOS_LAMBDA(int i, int& upd, bool final) {
            const int c = src_cnt(i);
            if (final) src_off(i) = upd;
            upd += c;
            if (final && i == N - 1) {
              src_off(N) = upd;
              deact(0) = upd;
            }
          });
      Kokkos::parallel_scan(
          "mlip:ms_dscan", RangePolicy(0, N),
          KOKKOS_LAMBDA(int i, int& upd, bool final) {
            const int c = dst_cnt(i);
            if (final) dst_off(i) = upd;
            upd += c;
            if (final && i == N - 1) dst_off(N) = upd;
          });

      Kokkos::deep_copy(exec, h_eact, d_eact);
      exec.fence();
      E_act = h_eact(0);

      edge_src = ws.i1("ms:esrc", E_act);
      edge_dst = ws.i1("ms:edst", E_act);
      edge_vec = ws.r2("ms:evec", E_act, 3);
      edge_dist = ws.r1("ms:edist", E_act);
      dst_edges = ws.i1("ms:dedges", E_act);

      if (E_act > 0) {
        IView1D src_cur = ws.i1("ms:scur", N);
        IView1D dst_cur = ws.i1("ms:dcur", N);
        Kokkos::parallel_for(
            "mlip:ms_cur", RangePolicy(0, N), KOKKOS_LAMBDA(int i) {
              src_cur(i) = src_off(i);
              dst_cur(i) = dst_off(i);
            });
        Kokkos::parallel_for(
            "mlip:ms_scatter", RangePolicy(0, E_raw), KOKKOS_LAMBDA(int e) {
              if (!active(e)) return;
              const int s = rsrc(e);
              const int d = rdst(e);
              const int idx = Kokkos::atomic_fetch_add(&src_cur(s), 1);
              edge_src(idx) = s;
              edge_dst(idx) = d;
              edge_vec(idx, 0) = cand_vec(e, 0);
              edge_vec(idx, 1) = cand_vec(e, 1);
              edge_vec(idx, 2) = cand_vec(e, 2);
              edge_dist(idx) = cand_dist(e);
              const int didx = Kokkos::atomic_fetch_add(&dst_cur(d), 1);
              dst_edges(didx) = idx;
            });
      }
    }

    mace_polar::DeviceGeom mg;
    mg.pos = pos;
    mg.sid = Kokkos::subview(sid, std::make_pair(0, N));
    mg.spec = spec;
    mg.soff = soff;
    mg.scnt = scnt;
    mg.sper = sper;
    mg.scell = scell;
    mg.charge = charge;
    mg.spin = spin;
    mg.ext_field = ext_field;
    mg.edges.edge_src = edge_src;
    mg.edges.edge_dst = edge_dst;
    mg.edges.edge_vec = edge_vec;
    mg.edges.edge_dist = edge_dist;
    mg.edges.src_offsets = src_off;
    mg.edges.dst_offsets = dst_off;
    mg.edges.dst_edges = dst_edges;
    mg.edges.n_edges = E_act;
    mg.edges.provided = true;
    mg.Ntot = N;
    mg.B = 1;
    mg.n_local = n_local;
    mg.polar_comm = polar_comm;
    mg.node_exchange = node_exchange;
    mg.compute_atom_virial = compute_atom_virial;
    mg.force_virial = !has_polar;
    mg.staged = true;
    return mg;
  }

  Totals run_device_step(const mace_polar::Calculator& calc,
#if defined(MLIP_HAVE_PET)
                         const pet::D3* d3, IView1D ztab,
#endif
                         const DeviceArrays& arrays, const double* cell) {
    Totals tot;
    if (!valid) {
      throw std::runtime_error("mlip: compute_step called before set_neighbors");
    }
    const int N = n_atoms;
    const int nloc = n_local;
    const bool dist_comm =
        (polar_comm != nullptr && polar_comm->num_ranks() > 1) || (node_exchange != nullptr);
    if (N == 0 && !dist_comm) return tot;

    const bool compute_forces = (arrays.forces != nullptr);
    const bool want_vatom = compute_forces && (arrays.per_atom_virial != nullptr);
    const bool has_polar = calc.model().has_polar;

    // Wrap or convert device positions -> RView2D [N, 3]
    RView2D pos;
    if (N > 0) {
      if constexpr (std::is_same_v<Real, double>) {
        pos = RView2D(const_cast<double*>(arrays.positions), N, 3);
      } else {
        if (static_cast<int>(pos_buf.extent(0)) < N) {
          pos_buf = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_pos"), N, 3);
        }
        pos = Kokkos::subview(pos_buf, std::make_pair(0, N), Kokkos::ALL);
        const double* src_p = arrays.positions;
        Kokkos::parallel_for(
            "mlip:ms_pos_cast", RangePolicy(0, N * 3), KOKKOS_LAMBDA(int idx) {
              pos(idx / 3, idx % 3) = static_cast<Real>(src_p[idx]);
            });
      }
    }

    mace_polar::DeviceGeom mg =
        build_step_geom(pos, cell, calc.cutoff(), want_vatom, has_polar);
    mace_polar::DeviceResults mr = calc.compute_device(mg, compute_forces);

    // Optional D3 dispersion
    bool have_d3 = false;
#if defined(MLIP_HAVE_PET)
    pet::D3::Out d3o;
    if (d3 != nullptr && (N > 0 || (!shifted && node_exchange != nullptr))) {
      pet::D3::Atoms at;
      at.pos = pos;
      at.type = spec;
      at.ztab = ztab;
      at.sid = mg.sid;
      at.soff = soff;
      at.scnt = scnt;
      at.sper = d3_sper;
      at.scell = scell;
      at.N = N;
      at.B = 1;
      at.n_local = (!shifted) ? nloc : -1;
      at.exchange = (!shifted) ? node_exchange : nullptr;
      d3o = d3->evaluate(at, compute_forces, true);
      if (N > 0 && d3->overflowed()) {
        d3->reset_grid();
        d3o = d3->evaluate(at, compute_forces, false);
      }
      have_d3 = (N > 0);
    }
#endif

    // Accumulate forces (+=) into device array
    if (compute_forces && N > 0) {
      double* f_out = arrays.forces;
      auto mf = mr.forces;
#if defined(MLIP_HAVE_PET)
      auto d3f = d3o.forces;
#endif
      Kokkos::parallel_for(
          "mlip:ms_acc_f", RangePolicy(0, N * 3), KOKKOS_LAMBDA(int idx) {
            const int i = idx / 3, c = idx % 3;
            double v = static_cast<double>(mf(i, c));
#if defined(MLIP_HAVE_PET)
            if (have_d3) v += d3f(i, c);
#endif
            f_out[idx] += v;
          });
    }

    // Accumulate per-atom energy (+=) on owned atoms [0, nloc)
    if (arrays.per_atom_energy != nullptr && nloc > 0) {
      double* ea_out = arrays.per_atom_energy;
      auto mea = mr.per_atom_energy;
#if defined(MLIP_HAVE_PET)
      auto d3ea = d3o.per_atom;
#endif
      Kokkos::parallel_for(
          "mlip:ms_acc_ea", RangePolicy(0, nloc), KOKKOS_LAMBDA(int i) {
            double v = static_cast<double>(mea(i));
#if defined(MLIP_HAVE_PET)
            if (have_d3) v += d3ea(i);
#endif
            ea_out[i] += v;
          });
    }

    // Accumulate per-atom virial (+= virial_scale * v_atom) on all N atoms (incl. ghosts)
    if (want_vatom && N > 0) {
      double* va_out = arrays.per_atom_virial;
      const double vscale = arrays.virial_scale;
      auto mva = mr.atom_virial;
#if defined(MLIP_HAVE_PET)
      auto d3va = d3o.atom_virial;
#endif
      Kokkos::parallel_for(
          "mlip:ms_acc_va", RangePolicy(0, N * 6), KOKKOS_LAMBDA(int idx) {
            const int i = idx / 6, k = idx % 6;
            double v = static_cast<double>(mva(i, k));
#if defined(MLIP_HAVE_PET)
            if (have_d3) v += d3va(i, k);
#endif
            va_out[idx] += vscale * v;
          });
    }

    // Pack {energy, dEdstrain[0..5]} into 7 doubles -> single small D2H sync
    auto dtot = d_totals;
    auto me = mr.energy;
    auto mds = mr.dEdstrain;
#if defined(MLIP_HAVE_PET)
    auto d3e = d3o.energy;
    auto d3v = d3o.virial;
#endif
    Kokkos::parallel_for(
        "mlip:ms_pack_tot", RangePolicy(0, 1), KOKKOS_LAMBDA(int) {
          double e_tot = static_cast<double>(me(0));
#if defined(MLIP_HAVE_PET)
          if (have_d3) e_tot += d3e(0);
#endif
          dtot(0) = e_tot;
          for (int k = 0; k < 6; ++k) {
            double ds = compute_forces ? static_cast<double>(mds(0, k)) : 0.0;
#if defined(MLIP_HAVE_PET)
            if (have_d3 && compute_forces) ds += d3v(0, k);
#endif
            dtot(1 + k) = ds;
          }
        });

    const ExecSpace exec;
    Kokkos::deep_copy(exec, h_totals, d_totals);
    exec.fence();
    tot.energy = h_totals(0);
    for (int k = 0; k < 6; ++k) {
      tot.dEdstrain[k] = h_totals(1 + k);
      tot.virial[k] = -tot.dEdstrain[k];
    }
    return tot;
  }

  Results run_host_step(const mace_polar::Calculator& calc,
#if defined(MLIP_HAVE_PET)
                        const pet::D3* d3, IView1D ztab,
#endif
                        const double* positions, const double* cell, bool compute_forces,
                        bool want_atom_virial) {
    if (!valid) {
      throw std::runtime_error("mlip: compute_step called before set_neighbors");
    }
    const int N = n_atoms;
    const int nloc = n_local;
    Results out;
    out.n_atoms = {nloc};
    out.energy = {0.0};
    out.per_atom_energy.assign(nloc, 0.0);
    out.interaction_energy = {0.0};
    out.electrostatic_energy = {0.0};
    out.electron_energy = {0.0};
    if (compute_forces) {
      out.forces.assign(std::size_t(N) * 3, 0.0);
      out.dEdstrain.assign(6, 0.0);
      out.virial.assign(6, 0.0);
      if (want_atom_virial) out.atom_virial.assign(std::size_t(N) * 6, 0.0);
    }
    const bool dist_comm =
        (polar_comm != nullptr && polar_comm->num_ranks() > 1) || (node_exchange != nullptr);
    if (N == 0 && !dist_comm) return out;

    // Upload host positions -> device pos_buf
    RView2D pos;
    if (N > 0) {
      if (static_cast<int>(pos_buf.extent(0)) < N) {
        pos_buf = RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:ms_pos"), N, 3);
      }
      pos = Kokkos::subview(pos_buf, std::make_pair(0, N), Kokkos::ALL);
      auto h_pos = Kokkos::create_mirror_view(pos);
      for (int i = 0; i < N; ++i) {
        h_pos(i, 0) = static_cast<Real>(positions[3 * i + 0]);
        h_pos(i, 1) = static_cast<Real>(positions[3 * i + 1]);
        h_pos(i, 2) = static_cast<Real>(positions[3 * i + 2]);
      }
      Kokkos::deep_copy(pos, h_pos);
    }

    const bool has_polar = calc.model().has_polar;
    mace_polar::DeviceGeom mg =
        build_step_geom(pos, cell, calc.cutoff(), compute_forces && want_atom_virial, has_polar);
    mace_polar::DeviceResults mr = calc.compute_device(mg, compute_forces);

    // Optional D3
    bool have_d3 = false;
#if defined(MLIP_HAVE_PET)
    pet::D3::Out d3o;
    if (d3 != nullptr && (N > 0 || (!shifted && node_exchange != nullptr))) {
      pet::D3::Atoms at;
      at.pos = pos;
      at.type = spec;
      at.ztab = ztab;
      at.sid = mg.sid;
      at.soff = soff;
      at.scnt = scnt;
      at.sper = d3_sper;
      at.scell = scell;
      at.N = N;
      at.B = 1;
      at.n_local = (!shifted) ? nloc : -1;
      at.exchange = (!shifted) ? node_exchange : nullptr;
      d3o = d3->evaluate(at, compute_forces, true);
      if (N > 0 && d3->overflowed()) {
        d3->reset_grid();
        d3o = d3->evaluate(at, compute_forces, false);
      }
      have_d3 = (N > 0);
    }
#endif

    Kokkos::fence();
    auto h_e = Kokkos::create_mirror_view_and_copy(HostSpace(), mr.energy);
    auto h_ea = Kokkos::create_mirror_view_and_copy(HostSpace(), mr.per_atom_energy);
    out.energy[0] = h_e(0);
    out.interaction_energy[0] = h_e(0);
    for (int i = 0; i < nloc; ++i) out.per_atom_energy[i] = h_ea(i);

    if (compute_forces) {
      auto h_f = Kokkos::create_mirror_view_and_copy(HostSpace(), mr.forces);
      auto h_ds = Kokkos::create_mirror_view_and_copy(HostSpace(), mr.dEdstrain);
      for (int i = 0; i < N; ++i) {
        out.forces[3 * i + 0] = h_f(i, 0);
        out.forces[3 * i + 1] = h_f(i, 1);
        out.forces[3 * i + 2] = h_f(i, 2);
      }
      for (int k = 0; k < 6; ++k) out.dEdstrain[k] = h_ds(0, k);
      if (want_atom_virial) {
        auto h_va = Kokkos::create_mirror_view_and_copy(HostSpace(), mr.atom_virial);
        for (int i = 0; i < N; ++i)
          for (int k = 0; k < 6; ++k) out.atom_virial[6 * i + k] = h_va(i, k);
      }
    }

#if defined(MLIP_HAVE_PET)
    if (have_d3) {
      auto h_d3e = Kokkos::create_mirror_view_and_copy(HostSpace(), d3o.energy);
      auto h_d3ea = Kokkos::create_mirror_view_and_copy(HostSpace(), d3o.per_atom);
      out.energy[0] += h_d3e(0);
      out.interaction_energy[0] += h_d3e(0);
      for (int i = 0; i < nloc; ++i) out.per_atom_energy[i] += h_d3ea(i);
      if (compute_forces) {
        auto h_d3f = Kokkos::create_mirror_view_and_copy(HostSpace(), d3o.forces);
        auto h_d3v = Kokkos::create_mirror_view_and_copy(HostSpace(), d3o.virial);
        for (int i = 0; i < N; ++i) {
          out.forces[3 * i + 0] += h_d3f(i, 0);
          out.forces[3 * i + 1] += h_d3f(i, 1);
          out.forces[3 * i + 2] += h_d3f(i, 2);
        }
        for (int k = 0; k < 6; ++k) out.dEdstrain[k] += h_d3v(0, k);
        if (want_atom_virial) {
          auto h_d3va = Kokkos::create_mirror_view_and_copy(HostSpace(), d3o.atom_virial);
          for (int i = 0; i < N; ++i)
            for (int k = 0; k < 6; ++k) out.atom_virial[6 * i + k] += h_d3va(i, k);
        }
      }
    }
#endif

    if (compute_forces) {
      for (int k = 0; k < 6; ++k) out.virial[k] = -out.dEdstrain[k];
    }
    return out;
  }
};

}  // namespace detail
#endif  // MLIP_HAVE_MACE

struct Calculator::Impl {
  Architecture arch = Architecture::Auto;
#if defined(MLIP_HAVE_PET)
  std::unique_ptr<pet::Calculator> pet_calc;
  mutable RView2D pet_neg_virial;
  std::unique_ptr<pet::D3> mace_d3;
  IView1D mace_ztab;
#endif
#if defined(MLIP_HAVE_MACE)
  std::unique_ptr<mace_polar::Calculator> mace_calc;
  mutable std::unique_ptr<detail::MaceEdgeSession> mace_session;
#endif
};

Calculator::Calculator(const std::string& json_path, const std::string& safetensors_path,
                       Options opts)
    : impl_(std::make_unique<Impl>()) {
  const Architecture detected = detect_architecture(json_path);
  const Architecture target =
      (opts.architecture == Architecture::Auto) ? detected : opts.architecture;
  impl_->arch = target;

  if (target == Architecture::PET) {
#if defined(MLIP_HAVE_PET)
    pet::Options po;
    po.device_neighbors = opts.device_neighbors;
    if (opts.cache_neighbors.has_value()) po.cache_neighbors = *opts.cache_neighbors;
    po.graphs = opts.graphs;
    po.non_conservative = opts.non_conservative;
    po.smooth_cutoff = opts.smooth_cutoff;
    po.device_share = opts.device_share;
    po.md_fixed_shapes = opts.md_fixed_shapes;
    if (opts.gemm.has_value()) {
      switch (*opts.gemm) {
        case GemmMode::Native: po.gemm = pet::GemmMode::Native; break;
        case GemmMode::TF32:   po.gemm = pet::GemmMode::TF32; break;
        case GemmMode::BF16:   po.gemm = pet::GemmMode::BF16; break;
        case GemmMode::FP16:   po.gemm = pet::GemmMode::FP16; break;
        case GemmMode::TF32x3: po.gemm = pet::GemmMode::TF32x3; break;
        case GemmMode::FP8:    po.gemm = pet::GemmMode::FP8; break;
        case GemmMode::Ozaki:  po.gemm = pet::GemmMode::Ozaki; break;
      }
    }
    if (opts.attention.has_value()) {
      switch (*opts.attention) {
        case AttentionMode::Native: po.attention = pet::AttentionMode::Native; break;
        case AttentionMode::TF32:   po.attention = pet::AttentionMode::TF32; break;
        case AttentionMode::TF32x3: po.attention = pet::AttentionMode::TF32x3; break;
        case AttentionMode::FP16:   po.attention = pet::AttentionMode::FP16; break;
      }
    }
    if (opts.d3.has_value()) {
      po.d3 = make_d3_settings(*opts.d3);
    }
    impl_->pet_calc = std::make_unique<pet::Calculator>(json_path, safetensors_path, po);
#else
    throw std::runtime_error(
        "mlip: model '" + json_path +
        "' requires PET support, but mlip-kk was built with MLIP_ENABLE_PET=OFF");
#endif
  } else if (target == Architecture::MACE || target == Architecture::PolarMACE) {
#if defined(MLIP_HAVE_MACE)
    mace_polar::Options mo;
    if (opts.cache_neighbors.has_value()) mo.cache_neighbors = *opts.cache_neighbors;
    mo.neighbor_skin = opts.neighbor_skin;
    if (opts.gemm.has_value()) {
      switch (*opts.gemm) {
        case GemmMode::Native: mo.gemm = mace_polar::GemmMode::Native; break;
        case GemmMode::TF32:   mo.gemm = mace_polar::GemmMode::TF32; break;
        case GemmMode::BF16:   mo.gemm = mace_polar::GemmMode::BF16; break;
        case GemmMode::FP16:   mo.gemm = mace_polar::GemmMode::FP16; break;
        default:               mo.gemm = mace_polar::GemmMode::Native; break;
      }
    }
    impl_->mace_calc = std::make_unique<mace_polar::Calculator>(json_path, safetensors_path, mo);
    // Keep exact PolarMACE vs MACE distinction from loaded model config
    impl_->arch = impl_->mace_calc->model().has_polar ? Architecture::PolarMACE : Architecture::MACE;
    if (opts.d3.has_value()) {
#if defined(MLIP_HAVE_PET)
      impl_->mace_d3 = std::make_unique<pet::D3>(make_d3_settings(*opts.d3));
      impl_->mace_ztab = upload_int1("mlip:mace_ztab", impl_->mace_calc->model().atomic_numbers);
#else
      throw std::runtime_error(
          "mlip: Options::d3 requires MLIP_ENABLE_PET=ON in this build");
#endif
    }
#else
    throw std::runtime_error(
        "mlip: model '" + json_path +
        "' requires MACE support, but mlip-kk was built with MLIP_ENABLE_MACE=OFF");
#endif
  } else {
    throw std::runtime_error("mlip: unsupported architecture");
  }
}

Calculator::Calculator(const std::string& model_spec, Options opts) {
  std::string json_path, st_path;
  resolve_model_paths(model_spec, json_path, st_path);
  *this = Calculator(json_path, st_path, std::move(opts));
}

Calculator::~Calculator() = default;
Calculator::Calculator(Calculator&&) noexcept = default;
Calculator& Calculator::operator=(Calculator&&) noexcept = default;

Results Calculator::compute(const System& system, bool compute_forces) const {
  return compute(std::vector<System>{system}, compute_forces);
}

Results Calculator::compute(const std::vector<System>& systems, bool compute_forces) const {
  Results out;
  const int B = static_cast<int>(systems.size());
  if (B == 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    std::vector<pet::System> psys;
    psys.reserve(B);
    for (const auto& s : systems) {
      pet::System p;
      p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      p.atomic_numbers = s.atomic_numbers;
      p.positions = s.positions;
      p.cell = s.cell;
      p.pbc = s.pbc;
      p.charge = static_cast<int>(std::llround(s.total_charge));
      p.spin_multiplicity = static_cast<int>(std::llround(s.total_spin));
      psys.push_back(std::move(p));
    }
    const pet::Results pr =
        (B == 1) ? impl_->pet_calc->compute(psys[0], compute_forces)
                 : impl_->pet_calc->compute(psys, compute_forces);

    out.energy = pr.energy;
    out.per_atom_energy = pr.per_atom_energy;
    out.interaction_energy = pr.energy;
    out.electrostatic_energy.assign(B, 0.0);
    out.electron_energy.assign(B, 0.0);
    out.forces = pr.forces;
    out.n_atoms = pr.n_atoms;

    if (compute_forces && static_cast<int>(pr.virial.size()) == B * 6) {
      // pet::Results::virial is +V * stress = +dE/d(strain) in Voigt [xx, yy, zz, xy, xz, yz].
      out.dEdstrain = pr.virial;
      out.virial.resize(std::size_t(B) * 6, 0.0);
      out.stress_ase_voigt.resize(std::size_t(B) * 6, 0.0);
      for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 6; ++k)
          out.virial[std::size_t(b) * 6 + k] = -out.dEdstrain[std::size_t(b) * 6 + k];
        const bool any_pbc = systems[b].pbc[0] || systems[b].pbc[1] || systems[b].pbc[2];
        const double vol = any_pbc ? cell_volume(systems[b].cell) : 0.0;
        if (vol > 1e-12) {
          const double inv_v = 1.0 / vol;
          const double* d = &out.dEdstrain[std::size_t(b) * 6];
          double* st = &out.stress_ase_voigt[std::size_t(b) * 6];
          // Voigt [xx, yy, zz, xy, xz, yz] -> ASE Voigt [xx, yy, zz, yz, xz, xy]
          st[0] = d[0] * inv_v;
          st[1] = d[1] * inv_v;
          st[2] = d[2] * inv_v;
          st[3] = d[5] * inv_v;
          st[4] = d[4] * inv_v;
          st[5] = d[3] * inv_v;
        }
      }
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    std::vector<mace_polar::System> msys;
    msys.reserve(B);
    for (const auto& s : systems) {
      mace_polar::System m;
      m.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      m.atomic_numbers = s.atomic_numbers;
      m.positions = s.positions;
      m.cell = s.cell;
      m.pbc = s.pbc;
      m.total_charge = s.total_charge;
      m.total_spin = s.total_spin;
      m.external_field = s.external_field;
      msys.push_back(std::move(m));
    }
    mace_polar::Results mr = impl_->mace_calc->compute(msys, compute_forces);
    out.energy = std::move(mr.energy);
    out.per_atom_energy = std::move(mr.per_atom_energy);
    out.interaction_energy = std::move(mr.interaction_energy);
    out.electrostatic_energy = std::move(mr.electrostatic_energy);
    out.electron_energy = std::move(mr.electron_energy);
    out.forces = std::move(mr.forces);
    out.dEdstrain = std::move(mr.dEdstrain);
    out.virial = std::move(mr.virial);
    out.stress_ase_voigt = std::move(mr.stress_ase_voigt);
    out.charges = std::move(mr.charges);
    out.spins = std::move(mr.spins);
    out.dipole = std::move(mr.dipole);
    out.n_atoms = std::move(mr.n_atoms);
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) {
      std::vector<pet::System> psys;
      psys.reserve(B);
      for (const auto& s : systems) {
        pet::System p;
        p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
        p.atomic_numbers = s.atomic_numbers;
        p.positions = s.positions;
        p.cell = s.cell;
        p.pbc = s.pbc;
        psys.push_back(std::move(p));
      }
      const pet::Results d3r = impl_->mace_d3->compute(psys, compute_forces);
      for (int b = 0; b < B; ++b) {
        out.energy[b] += d3r.energy[b];
        if (b < static_cast<int>(out.interaction_energy.size()))
          out.interaction_energy[b] += d3r.energy[b];
      }
      if (out.per_atom_energy.size() == d3r.per_atom_energy.size()) {
        for (std::size_t i = 0; i < d3r.per_atom_energy.size(); ++i)
          out.per_atom_energy[i] += d3r.per_atom_energy[i];
      }
      if (compute_forces) {
        for (std::size_t i = 0; i < d3r.forces.size(); ++i) out.forces[i] += d3r.forces[i];
        for (int b = 0; b < B; ++b) {
          for (int k = 0; k < 6; ++k) {
            out.dEdstrain[std::size_t(b) * 6 + k] += d3r.virial[std::size_t(b) * 6 + k];
            out.virial[std::size_t(b) * 6 + k] = -out.dEdstrain[std::size_t(b) * 6 + k];
          }
          const bool any_pbc = systems[b].pbc[0] || systems[b].pbc[1] || systems[b].pbc[2];
          const double vol = any_pbc ? cell_volume(systems[b].cell) : 0.0;
          if (vol > 1e-12) {
            const double inv_v = 1.0 / vol;
            const double* d = &out.dEdstrain[std::size_t(b) * 6];
            double* st = &out.stress_ase_voigt[std::size_t(b) * 6];
            st[0] = d[0] * inv_v;
            st[1] = d[1] * inv_v;
            st[2] = d[2] * inv_v;
            st[3] = d[5] * inv_v;
            st[4] = d[4] * inv_v;
            st[5] = d[3] * inv_v;
          }
        }
      }
    }
#endif
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

DeviceGeom Calculator::stage(const std::vector<System>& systems) const {
  DeviceGeom out;
  const int B = static_cast<int>(systems.size());
  if (B == 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    std::vector<pet::System> psys;
    psys.reserve(B);
    for (const auto& s : systems) {
      pet::System p;
      p.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      p.atomic_numbers = s.atomic_numbers;
      p.positions = s.positions;
      p.cell = s.cell;
      p.pbc = s.pbc;
      p.charge = static_cast<int>(std::llround(s.total_charge));
      p.spin_multiplicity = static_cast<int>(std::llround(s.total_spin));
      psys.push_back(std::move(p));
    }
    pet::DeviceGeom pg = impl_->pet_calc->stage(psys);
    out.pos = pg.pos;
    out.sid = pg.sid;
    out.spec = pg.spec;
    out.soff = pg.soff;
    out.scnt = pg.scnt;
    out.sper = pg.sper;
    out.scell = pg.scell;
    out.int_charge = pg.charge;
    out.int_spin = pg.spin;
    out.staged = pg.staged;
    out.Ntot = pg.Ntot;
    out.B = pg.B;
    out.is_staged = true;
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    std::vector<mace_polar::System> msys;
    msys.reserve(B);
    for (const auto& s : systems) {
      mace_polar::System m;
      m.n_atoms = s.n_atoms > 0 ? s.n_atoms : static_cast<int>(s.atomic_numbers.size());
      m.atomic_numbers = s.atomic_numbers;
      m.positions = s.positions;
      m.cell = s.cell;
      m.pbc = s.pbc;
      m.total_charge = s.total_charge;
      m.total_spin = s.total_spin;
      m.external_field = s.external_field;
      msys.push_back(std::move(m));
    }
    mace_polar::DeviceGeom mg = impl_->mace_calc->stage(msys);
    out.pos = mg.pos;
    out.sid = mg.sid;
    out.spec = mg.spec;
    out.soff = mg.soff;
    out.scnt = mg.scnt;
    out.sper = mg.sper;
    out.scell = mg.scell;
    out.charge = mg.charge;
    out.spin = mg.spin;
    out.ext_field = mg.ext_field;
    out.Ntot = mg.Ntot;
    out.B = mg.B;
    out.is_staged = mg.staged;
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

DeviceResults Calculator::compute_device(const DeviceGeom& geom, bool compute_forces) const {
  DeviceResults out;
  if (geom.B <= 0 || geom.Ntot <= 0) return out;

#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    pet::DeviceGeom pg;
    pg.pos = geom.pos;
    pg.sid = geom.sid;
    pg.spec = geom.spec;
    pg.soff = geom.soff;
    pg.scnt = geom.scnt;
    pg.sper = geom.sper;
    pg.scell = geom.scell;
    pg.charge = geom.int_charge;
    pg.spin = geom.int_spin;
    pg.staged = geom.staged;
    pg.Ntot = geom.Ntot;
    pg.B = geom.B;
    pet::BatchResult pr = impl_->pet_calc->compute_device(pg, compute_forces);
    out.energy = pr.energy;
    out.per_atom_energy = pr.per_atom;
    out.forces = pr.forces;
    out.dEdstrain = pr.virial;  // pet::BatchResult::virial is +V * stress = +dE/d(strain)
    if (compute_forces && pr.virial.extent(0) >= static_cast<std::size_t>(geom.B)) {
      if (static_cast<int>(impl_->pet_neg_virial.extent(0)) < geom.B) {
        impl_->pet_neg_virial =
            RView2D(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlip:pet_virial"), geom.B, 6);
      }
      auto dst = Kokkos::subview(impl_->pet_neg_virial, std::make_pair(0, geom.B), Kokkos::ALL);
      auto src = pr.virial;
      Kokkos::parallel_for(
          "mlip:neg_virial",
          Kokkos::RangePolicy<ExecSpace>(0, geom.B * 6),
          KOKKOS_LAMBDA(int idx) {
            const int b = idx / 6;
            const int k = idx % 6;
            dst(b, k) = -src(b, k);
          });
      out.virial = dst;
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    mace_polar::DeviceGeom mg;
    mg.pos = geom.pos;
    mg.sid = geom.sid;
    mg.spec = geom.spec;
    mg.soff = geom.soff;
    mg.scnt = geom.scnt;
    mg.sper = geom.sper;
    mg.scell = geom.scell;
    mg.charge = geom.charge;
    mg.spin = geom.spin;
    mg.ext_field = geom.ext_field;
    mg.edges.edge_src = geom.edges.edge_src;
    mg.edges.edge_dst = geom.edges.edge_dst;
    mg.edges.edge_vec = geom.edges.edge_vec;
    mg.edges.edge_dist = geom.edges.edge_dist;
    mg.edges.src_offsets = geom.edges.src_offsets;
    mg.edges.dst_offsets = geom.edges.dst_offsets;
    mg.edges.dst_edges = geom.edges.dst_edges;
    mg.edges.n_edges = geom.edges.n_edges;
    mg.edges.provided = geom.edges.provided;
    mg.Ntot = geom.Ntot;
    mg.B = geom.B;
    mg.staged = geom.is_staged;

    mace_polar::DeviceResults mr = impl_->mace_calc->compute_device(mg, compute_forces);
    out.energy = mr.energy;
    out.per_atom_energy = mr.per_atom_energy;
    out.forces = mr.forces;
    out.dEdstrain = mr.dEdstrain;
    out.virial = mr.virial;
    out.charges = mr.charges;
    out.dipole = mr.dipole;
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) {
      pet::D3::Atoms at;
      at.pos = geom.pos;
      at.type = geom.spec;
      at.ztab = impl_->mace_ztab;
      at.sid = geom.sid;
      at.soff = geom.soff;
      at.scnt = geom.scnt;
      at.sper = geom.sper;
      at.scell = geom.scell;
      at.N = geom.Ntot;
      at.B = geom.B;
      const pet::D3::Out d3o = impl_->mace_d3->evaluate(at, compute_forces, false);
      auto e = out.energy;
      auto d3e = d3o.energy;
      Kokkos::parallel_for(
          "mlip:add_d3_e", RangePolicy(0, geom.B),
          KOKKOS_LAMBDA(int b) { e(b) += static_cast<Real>(d3e(b)); });
      if (out.per_atom_energy.extent(0) >= static_cast<std::size_t>(geom.Ntot)) {
        auto ea = out.per_atom_energy;
        auto d3ea = d3o.per_atom;
        Kokkos::parallel_for(
            "mlip:add_d3_ea", RangePolicy(0, geom.Ntot),
            KOKKOS_LAMBDA(int i) { ea(i) += static_cast<Real>(d3ea(i)); });
      }
      if (compute_forces) {
        auto f = out.forces;
        auto d3f = d3o.forces;
        Kokkos::parallel_for(
            "mlip:add_d3_f", RangePolicy(0, geom.Ntot * 3), KOKKOS_LAMBDA(int idx) {
              const int i = idx / 3, d = idx % 3;
              f(i, d) += static_cast<Real>(d3f(i, d));
            });
        auto ds = out.dEdstrain;
        auto v = out.virial;
        auto d3v = d3o.virial;
        Kokkos::parallel_for(
            "mlip:add_d3_v", RangePolicy(0, geom.B * 6), KOKKOS_LAMBDA(int idx) {
              const int b = idx / 6, k = idx % 6;
              const Real dv = static_cast<Real>(d3v(b, k));
              ds(b, k) += dv;
              v(b, k) = -ds(b, k);
            });
      }
    }
#endif
    return out;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

void Calculator::set_neighbors(const EngineEdgeListView& list) {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    pet::EdgeListView pv;
    pv.n_atoms = list.n_atoms;
    pv.n_local = list.n_local;
    pv.positions = list.positions;
    pv.atomic_numbers = list.atomic_numbers;
    pv.offsets = list.offsets;
    pv.neighbors = list.neighbors;
    pv.shifts = list.shifts;
    pv.cell = list.cell;
    pv.half = list.half;
    pv.charge = static_cast<int>(std::llround(list.total_charge));
    pv.spin_multiplicity = static_cast<int>(std::llround(list.total_spin));
    pv.exchange = list.exchange;
    pv.periodic = list.periodic;
    impl_->pet_calc->set_neighbors(pv);
    return;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    if (!impl_->mace_session) {
      impl_->mace_session = std::make_unique<detail::MaceEdgeSession>();
      impl_->mace_session->init_tables(impl_->mace_calc->model());
    }
    impl_->mace_session->set_host(list, impl_->mace_calc->model());
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) impl_->mace_d3->reset_grid();
#endif
    return;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

void Calculator::set_neighbors(const DeviceEdgeListView& list) {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    pet::DeviceEdgeListView pv;
    pv.n_atoms = list.n_atoms;
    pv.n_local = list.n_local;
    pv.n_centres = list.n_centres;
    pv.ilist = list.ilist;
    pv.numneigh = list.numneigh;
    pv.neighbors = list.neighbors;
    pv.stride_i = list.stride_i;
    pv.stride_k = list.stride_k;
    pv.mask = list.mask;
    pv.atomic_numbers = list.atomic_numbers;
    pv.image_of = list.image_of;
    pv.positions = list.positions;
    pv.cell = list.cell;
    pv.charge = static_cast<int>(std::llround(list.total_charge));
    pv.spin_multiplicity = static_cast<int>(std::llround(list.total_spin));
    pv.exchange = list.exchange;
    pv.periodic = list.periodic;
    impl_->pet_calc->set_neighbors(pv);
    return;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    if (!impl_->mace_session) {
      impl_->mace_session = std::make_unique<detail::MaceEdgeSession>();
      impl_->mace_session->init_tables(impl_->mace_calc->model());
    }
    impl_->mace_session->set_device(list, impl_->mace_calc->model());
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) impl_->mace_d3->reset_grid();
#endif
    return;
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

Results Calculator::compute_step(const double* positions, const double* cell, bool compute_forces,
                                 bool atom_virial) const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    const pet::Results pr =
        impl_->pet_calc->compute_step(positions, cell, compute_forces, compute_forces && atom_virial);
    Results out;
    out.energy = pr.energy;
    out.per_atom_energy = pr.per_atom_energy;
    out.interaction_energy = pr.energy;
    out.forces = pr.forces;
    out.n_atoms = pr.n_atoms;
    out.edge_gradient = pr.edge_gradient;
    out.atom_virial = pr.atom_virial;
    if (compute_forces && pr.virial.size() >= 6) {
      out.dEdstrain = pr.virial;
      out.virial.resize(pr.virial.size());
      for (std::size_t k = 0; k < pr.virial.size(); ++k) out.virial[k] = -pr.virial[k];
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    if (!impl_->mace_session) {
      throw std::runtime_error("mlip: compute_step called before set_neighbors");
    }
    return impl_->mace_session->run_host_step(*impl_->mace_calc,
#if defined(MLIP_HAVE_PET)
                                              impl_->mace_d3.get(), impl_->mace_ztab,
#endif
                                              positions, cell, compute_forces, atom_virial);
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

Totals Calculator::compute_step(const DeviceArrays& arrays, const double* cell) const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    pet::Calculator::DeviceArrays pa;
    pa.positions = arrays.positions;
    pa.forces = arrays.forces;
    pa.per_atom_energy = arrays.per_atom_energy;
    pa.per_atom_virial = arrays.per_atom_virial;
    pa.virial_scale = arrays.virial_scale;
    const pet::Calculator::Totals pt = impl_->pet_calc->compute_step(pa, cell);
    Totals out;
    out.energy = pt.energy;
    for (int k = 0; k < 6; ++k) {
      out.dEdstrain[k] = pt.virial[k];
      out.virial[k] = -pt.virial[k];
    }
    return out;
  }
#endif

#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    if (!impl_->mace_session) {
      throw std::runtime_error("mlip: compute_step called before set_neighbors");
    }
    return impl_->mace_session->run_device_step(*impl_->mace_calc,
#if defined(MLIP_HAVE_PET)
                                                impl_->mace_d3.get(), impl_->mace_ztab,
#endif
                                                arrays, cell);
  }
#endif

  throw std::runtime_error("mlip: Calculator has no active backend");
}

double Calculator::ghost_cutoff() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->ghost_cutoff();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    double c = impl_->mace_calc->model().num_interactions * impl_->mace_calc->cutoff();
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) c = std::max(c, impl_->mace_d3->ghost_cutoff(/*exchange=*/false));
#endif
    return c;
  }
#endif
  return 0.0;
}

double Calculator::exchange_ghost_cutoff() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->exchange_ghost_cutoff();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    double c = impl_->mace_calc->cutoff();
#if defined(MLIP_HAVE_PET)
    if (impl_->mace_d3) c = std::max(c, impl_->mace_d3->ghost_cutoff(/*exchange=*/true));
#endif
    return c;
  }
#endif
  return 0.0;
}

int Calculator::max_node_comm_width() const {
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    const auto& m = impl_->mace_calc->model();
    int w = 1;
    for (int li = 1; li < m.num_interactions; ++li) {
      w = std::max(w, m.layers[li].linear_up.out.total_dim());
    }
    return w;
  }
#endif
  return 1;
}

void Calculator::set_md_fixed_shapes(bool fixed) {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) impl_->pet_calc->options().md_fixed_shapes = fixed;
#else
  (void)fixed;
#endif
}

bool Calculator::supports_exchange() const {
  return impl_->arch == Architecture::PET || impl_->arch == Architecture::MACE ||
         impl_->arch == Architecture::PolarMACE;
}

bool Calculator::supports_ghosts() const {
  return impl_->arch == Architecture::PET || impl_->arch == Architecture::MACE ||
         impl_->arch == Architecture::PolarMACE;
}

bool Calculator::has_d3() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->d3() != nullptr;
  if (impl_->mace_d3) return true;
#endif
  return false;
}

std::string Calculator::memory_plan_summary(int& last_tier) const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) {
    const pet::MemoryPlan p = impl_->pet_calc->memory_plan();
    if (int(p.tier) == last_tier) return {};
    last_tier = int(p.tier);
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(2);
    oss << "rank 0, " << p.atoms << " atoms, " << p.edges << " edges: recompute "
        << pet::recompute_name(p.tier);
    if (p.estimate) {
      oss << " (estimated " << (p.estimate / GiB) << " GiB";
      if (p.budget) oss << " of a " << (p.budget / GiB) << " GiB budget)";
      else oss << ")";
    }
    return oss.str();
  }
#else
  (void)last_tier;
#endif
  return {};
}

Architecture Calculator::architecture() const { return impl_->arch; }

double Calculator::cutoff() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->cutoff();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->cutoff();
#endif
  return 0.0;
}

std::vector<int> Calculator::atomic_types() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->atomic_types();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->model().atomic_numbers;
#endif
  return {};
}

bool Calculator::supports(int atomic_number) const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->supports(atomic_number);
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) {
    const auto& zs = impl_->mace_calc->model().atomic_numbers;
    return std::find(zs.begin(), zs.end(), atomic_number) != zs.end();
  }
#endif
  return false;
}

std::size_t Calculator::workspace_bytes() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->workspace_bytes();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->workspace_bytes();
#endif
  return 0;
}

std::vector<std::pair<std::string, std::size_t>> Calculator::workspace_breakdown() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) return impl_->pet_calc->workspace_breakdown();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) return impl_->mace_calc->workspace_breakdown();
#endif
  return {};
}

void Calculator::release_workspace() const {
#if defined(MLIP_HAVE_PET)
  if (impl_->pet_calc) impl_->pet_neg_virial = RView2D();
#endif
#if defined(MLIP_HAVE_MACE)
  if (impl_->mace_calc) impl_->mace_calc->release_workspace();
  if (impl_->mace_session) impl_->mace_session->ws.release();
#endif
}

#if defined(MLIP_HAVE_PET)
pet::Calculator* Calculator::as_pet() const { return impl_->pet_calc.get(); }
#endif

#if defined(MLIP_HAVE_MACE)
mace_polar::Calculator* Calculator::as_mace() const { return impl_->mace_calc.get(); }
#endif

}  // namespace mlip
