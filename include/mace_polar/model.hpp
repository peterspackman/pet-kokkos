#pragma once

#include <array>
#include <string>
#include <vector>

#include "mace_polar/kokkos.hpp"

namespace mace_polar {

struct IrrepGroup {
  int mul = 0;
  int l = 0;
  int p = 1;
  int dim() const { return 2 * l + 1; }
  int total() const { return mul * (2 * l + 1); }
};

struct IrrepsSpec {
  std::vector<IrrepGroup> groups;
  int num_groups() const { return static_cast<int>(groups.size()); }
  int total_dim() const {
    int d = 0;
    for (const auto& g : groups) d += g.total();
    return d;
  }
};

// Multi-irrep tensor stored in ir_mul layout:
// group g has shape [N * (2*l_g + 1), mul_g], contiguous along mul_g.
struct IrrepTensor {
  int n_nodes = 0;
  IrrepsSpec spec;
  std::vector<View2D> groups;

  static IrrepTensor alloc(Workspace& ws, const std::string& prefix, int n_nodes,
                           const IrrepsSpec& spec, bool zero = false) {
    IrrepTensor t;
    t.n_nodes = n_nodes;
    t.spec = spec;
    t.groups.reserve(spec.groups.size());
    for (int g = 0; g < spec.num_groups(); ++g) {
      const int rows = n_nodes * spec.groups[g].dim();
      const int cols = spec.groups[g].mul;
      t.groups.push_back(ws.n2(prefix + ".g" + std::to_string(g), rows, cols, zero));
    }
    return t;
  }
};

struct LinearInstr {
  int i_in = 0;
  int i_out = 0;
  int l = 0;
  int mul_in = 0;
  int mul_out = 0;
  View2D weight;  // [mul_out, mul_in], path_weight already folded
};

struct BiasInstr {
  int i_out = 0;
  View1D bias;  // [mul_out]
};

struct EquivLinear {
  IrrepsSpec in;
  IrrepsSpec out;
  std::vector<LinearInstr> instrs;
  std::vector<BiasInstr> biases;
};

struct SpeciesLinearInstr {
  int i_in = 0;
  int i_out = 0;
  int l = 0;
  int mul_in = 0;
  int mul_out = 0;
  int num_elements = 0;
  View2D weight;    // [num_elements * mul_out, mul_in] (coalesced for bwd along mul_in)
  View2D weight_t;  // [num_elements * mul_in, mul_out] (coalesced for fwd along mul_out)
};

struct SpeciesEquivLinear {
  IrrepsSpec in;
  IrrepsSpec out;
  int num_elements = 0;
  std::vector<SpeciesLinearInstr> instrs;
};

struct MLPLayer {
  enum class Type { Linear, LayerNorm, SiLU };
  Type type = Type::Linear;
  int in_dim = 0;
  int out_dim = 0;
  bool has_bias = true;
  double act_cst = 1.0;
  double eps = 1e-5;
  View2D weight;  // Linear: [out, in]
  View1D bias;    // Linear: [out] (if has_bias), LayerNorm: [dim]
  View1D gamma;   // LayerNorm: [dim]
};

struct RadialMLP {
  std::vector<MLPLayer> layers;
  int in_dim = 0;
  int out_dim = 0;
};

// Factored first layer for edge MLPs that take [bessel(E, nb), src_emb(Z_src), dst_emb(Z_dst)]:
//   h0[e, o] = (W_bessel @ bessel[e])[o] + src_table[spec_src, o] + dst_table[spec_dst, o] + bias[o]
// followed by layers[1..] of the RadialMLP.
struct FactoredEdgeMLP {
  View2D w_bessel;   // [hidden0, num_bessel]
  View2D src_table;  // [num_elements, hidden0]
  View2D dst_table;  // [num_elements, hidden0]
  View1D bias0;      // [hidden0]
  int hidden0 = 0;
  int out_dim = 0;
  std::vector<MLPLayer> tail;  // LayerNorm, SiLU, Linear, ... starting from original layer 1
};

struct GateSpec {
  IrrepsSpec in;
  IrrepsSpec out;
  int n_scalars = 0;
  int n_gates = 0;
  std::vector<IrrepGroup> gated;
  double scalar_cst = 1.0;
  double gate_cst = 1.0;
};

// Sparse CG triplets for conv_tp: flattened across all instructions.
struct ConvTPInstr {
  int i_in1 = 0;
  int i_in2 = 0;
  int i_out = 0;
  int out_col_offset = 0;
  int l1 = 0;
  int l2 = 0;
  int l3 = 0;
  int mul = 0;
  int w_offset = 0;
  int cg_begin = 0;
  int cg_end = 0;
};

struct ConvTP {
  IrrepsSpec in1;
  IrrepsSpec in2;
  IrrepsSpec out;
  int weight_numel = 0;
  bool uniform_mul = false;
  int common_mul = 0;
  bool is_layer0_scalar = false;
  bool is_canonical_l1 = false;
  double l1_pw_scale[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  bool is_canonical_l2 = false;
  double l2_pw_scale[17] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<ConvTPInstr> instrs;
  // Flattened device CG table across all instructions
  IView1D cg_m1;
  IView1D cg_m2;
  IView1D cg_m3;
  View1D cg_val;
  // Per-instruction device metadata for fused multi-instruction kernels
  IView1D d_i_in1;
  IView1D d_l1;
  IView1D d_l2;
  IView1D d_i_out;
  IView1D d_l3;
  IView1D d_out_col_off;
  IView1D d_w_off;
  IView1D d_cg_begin;
  IView1D d_cg_end;
};

// 1D clamped cubic Hermite spline for radial conv_tp_weights(r) or edge_density(r) on [0, r_max].
// coeff has shape [n_pairs * K * W, 4] where row ((pair * K + k) * W + col) holds (c0, c1, c2, c3)
// contiguously (16-byte aligned float4 in FP32/mixed for single LDG.E.128 vector loads).
// When compact_ym == true (FP32/mixed builds, W >= 16), coeff_ym stores exact lossless C^1
// Hermite knot pairs (y_k, m_k) at k = 0..K as FP32 float2 [n_pairs * (K + 1) * W, 2]
// (8 bytes/knot = 2x smaller table to fit in GPU L2 cache, zero quantization error!).
struct RadialSpline {
  bool enabled = false;
  bool sqrt_grid = false;  // if true, knots uniform in u = sqrt(r / r_max) (denser at small r!)
  bool compact_ym = false;
  int n_pairs = 1;
  int K = 0;
  int W = 0;
  double r_max = 0.0;
  double inv_h = 0.0;
  View2D coeff;     // [n_pairs * K * W, 4] (FP64 or float4 mode)
  View2D coeff_ym;  // [n_pairs * (K + 1) * W, 2] (compact float2 (y_k, m_k) mode)
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
  View2D coeff_cpu_soa;  // [(n_pairs * K) * 4, W] SoA layout for CPU AVX2/AVX-512 SIMD
#endif
};

// Pre-contracted symmetric contraction (agnostic when num_elements == 1,
// species-indexed when num_elements > 1).
// Each order nu in {1, 2, 3} has T terms:
//   term t specifies output component m = m[t], input angular indices
//   (i0[, i1[, i2]]) in 0..num_ell-1, and effective weight w_eff[s * n_terms + t, c].
struct SymOrder {
  int nu = 0;
  int n_terms = 0;
  int num_elements = 1;
  IView1D m;
  IView1D i0;
  IView1D i1;
  IView1D i2;
  IView1D packed;  // m | (i0 << 8) | (i1 << 16) | (i2 << 24)
  View2D w_eff;  // [num_elements * n_terms, C]
};

struct SymContractionOut {
  int l_out = 0;
  int m_dim = 1;
  int num_ell = 16;
  int num_features = 0;
  int correlation = 3;
  std::vector<SymOrder> orders;  // nu = 1..correlation
};

struct ProductBasisBlock {
  bool use_agnostic_product = true;
  bool use_sc = true;
  IrrepsSpec irreps_in;
  IrrepsSpec irreps_out;
  std::vector<SymContractionOut> contractions;
  EquivLinear linear;

  // Fused register-resident coupled CG basis (lmax_in==3, correlation==3, l_out==0..Lmax)
  // Projects 94/410/888 flat monomial weights onto exact 13/29/49 CG basis weights (14-18x smaller!).
  bool has_coupled_basis = false;
  int coupled_lmax_out = -1;  // 0 (13), 1 (29), or 2 (49)
  int coupled_P = 0;
  int coupled_C = 0;
  bool coupled_agnostic = false;
  View2D coupled_w;  // [E * coupled_P, C] (E=1 if agnostic)
};

struct ReadoutBlock {
  enum class Type { Linear, NonLinear, NonLinearBias, GeneralNonLinearBias };
  Type type = Type::Linear;
  EquivLinear linear;
  EquivLinear linear_1;
  EquivLinear linear_mid;
  EquivLinear linear_2;
  bool has_mid = false;
  double act_cst = 1.0;
  GateSpec gate;
};

struct SparseUvuPath {
  enum class Mode { Dot, Scale };  // Dot: l x l -> 0, Scale: l x 0 -> l
  Mode mode = Mode::Dot;
  int i_in1 = 0;
  int i_in2 = 0;
  int i_out = 0;
  int l = 0;
  int mul1 = 0;
  int mul2 = 0;
  View2D weight;  // [mul1, mul2], path_weight / sqrt(2l+1) already folded
};

struct SparseUvuTP {
  IrrepsSpec in1;
  IrrepsSpec in2;
  IrrepsSpec out;
  std::vector<SparseUvuPath> paths;
};

struct InteractionLayer {
  enum class Kind {
    Agnostic,
    AgnosticResidual,
    AgnosticDensity,
    AgnosticDensityResidual,
    AgnosticResidualNonLinear,
  };
  Kind kind = Kind::AgnosticResidualNonLinear;
  double avg_num_neighbors = 1.0;
  double alpha = 20.0;
  double beta = 0.0;

  bool has_factored_edge_mlp = true;
  bool has_density = true;
  bool has_gate = true;
  bool has_species_skip_tp = false;
  bool fused_lin1_into_skip = false;

  EquivLinear linear_up;
  EquivLinear skip_tp;
  SpeciesEquivLinear species_skip_tp;
  EquivLinear linear_res;
  ConvTP conv_tp;
  FactoredEdgeMLP conv_tp_weights;
  RadialMLP plain_tp_weights;
  RadialSpline tp_w_spline;
  FactoredEdgeMLP density_fn;
  RadialMLP plain_density_fn;
  EquivLinear linear_1;
  GateSpec gate;
  EquivLinear linear_2;

  ProductBasisBlock product;
  ReadoutBlock readout;

  bool has_lr_source = false;
  bool lr_zero_charges = false;
  EquivLinear lr_source;
};

struct FieldUpdateBlock {
  EquivLinear pe_potential;
  EquivLinear pe_node_feats;
  EquivLinear pe_charge;
  View2D source_emb_table;  // [num_elements, C], pre-evaluated from source_embedding
  SparseUvuTP dot_products;
  RadialMLP nonlinearity;
  SparseUvuTP tp_out;
  ReadoutBlock readout;  // GeneralNonLinearBiasReadoutBlock
};

struct LocalElectronReadout {
  EquivLinear linear_up_q;
  EquivLinear linear_up_v;
  SparseUvuTP dot_products_q;
  SparseUvuTP dot_products_v;
  RadialMLP mlp;
};

struct PolarParams {
  double kspace_cutoff_factor = 1.5;
  double kspace_cutoff = 1.8467166423797607;
  int atomic_multipoles_max_l = 1;
  double atomic_multipoles_smearing_width = 1.5;
  int field_feature_max_l = 1;
  std::vector<double> field_feature_widths;
  std::vector<double> field_feature_norms;
  RView1D d_field_feature_norms;
  int num_recursion_steps = 2;
  bool field_si = false;
  bool include_electrostatic_self_interaction = true;
  bool add_local_electron_energy = true;
  bool quadrupole_feature_corrections = false;
  double realspace_energy_offset = 0.02;
  double realspace_features_offset = 0.1;

  std::vector<double> coulomb_self_constants;   // [(l_s+1)^2]
  std::vector<double> features_self_constants;  // [n_sigma * (l_r+1)^2]
  RView1D d_coulomb_self_constants;
  RView1D d_features_self_constants;

  // External field matrix [field_dim, 4] in row-major
  std::vector<double> external_field_matrix;
  RView2D d_external_field_matrix;

  IrrepsSpec charges_irreps;
  IrrepsSpec field_irreps;
  IrrepsSpec potential_irreps;

  std::vector<EquivLinear> feature_mixer;
  ReadoutBlock fukui_source_map;
  std::vector<FieldUpdateBlock> field_updates;
  LocalElectronReadout local_electron_energy;
};

struct ZBLParams {
  bool enabled = false;
  int p = 6;
  double c[4] = {0.1818, 0.5099, 0.2802, 0.02817};
  double a_exp = 0.300;
  double a_prefactor = 0.4543;
  RView1D covalent_radii;
};

struct Model {
  enum class RadialType { Bessel, Gaussian, Chebyshev };
  enum class DistanceTransform { None, Agnesi, Soft };

  bool has_polar = true;
  double r_max = 6.0;
  std::vector<int> atomic_numbers;
  IView1D atomic_numbers_dev;
  std::vector<int> z_to_species;  // Z -> species index, -1 if unsupported
  int num_elements = 0;
  int num_interactions = 0;
  int sh_lmax = 3;
  double scale = 1.0;
  double shift = 0.0;
  RView1D scale_per_species;
  RView1D shift_per_species;

  // Atomic energies [num_elements]
  std::vector<double> atomic_energies_h;
  RView1D atomic_energies;

  // Radial basis & optional distance transform
  RadialType radial_type = RadialType::Bessel;
  int num_bessel = 8;
  double bessel_prefactor = 0.0;
  double gaussian_coeff = 0.0;
  int cutoff_p = 5;
  bool apply_cutoff = false;
  RView1D bessel_weights;

  DistanceTransform distance_transform = DistanceTransform::None;
  double dt_a = 1.0;
  double dt_q = 1.0;
  double dt_p = 1.0;
  double dt_alpha = 1.0;
  RView1D dt_covalent_radii;
  std::vector<double> dt_covalent_radii_h;

  ZBLParams zbl;

  // Node embedding lookup table [num_elements, C0]
  int node_emb_dim = 0;
  View2D node_emb_table;

  std::vector<InteractionLayer> layers;
  PolarParams polar;
};

// Load a converted model (<model>.json + <model>.safetensors) onto MemSpace.
Model load_model(const std::string& json_path, const std::string& safetensors_path);

// Build a pair-indexed 1D cubic Hermite spline for a given list of symmetric (Zu, Zv) pairs
// (used on-the-fly for AgnesiTransform / SoftTransform models like MACE-OMAT-0).
// If is_density_tanh_sq == true, splines tanh(mlp(r)^2) * (post_cut ? env(r) : 1).
RadialSpline build_pair_radial_spline(const Model& m, const RadialMLP& mlp,
                                      const std::vector<std::pair<int, int>>& z_pairs,
                                      bool is_density_tanh_sq, const std::string& label);

// Build an ordered-pair 1D cubic Hermite spline for a FactoredEdgeMLP (e.g. PolarMACE)
// over ordered species index pairs (sp_src, sp_dst).
RadialSpline build_factored_pair_radial_spline(const Model& m, const FactoredEdgeMLP& mlp,
                                               const std::vector<std::pair<int, int>>& sp_pairs,
                                               bool is_density_tanh_sq, const std::string& label);

}  // namespace mace_polar
