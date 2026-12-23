#include "mace_polar/model.hpp"
#include "mace_polar/safetensors.hpp"
#include "sym_coupled_cg.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace mace_polar {

namespace {

using json = nlohmann::json;

IrrepsSpec parse_irreps(const json& j) {
  IrrepsSpec s;
  for (const auto& g : j) {
    IrrepGroup ig;
    ig.mul = g.at("mul").get<int>();
    ig.l = g.at("l").get<int>();
    ig.p = g.at("p").get<int>();
    s.groups.push_back(ig);
  }
  return s;
}

EquivLinear parse_linear(const json& j, const SafeTensors& st, const std::string& label) {
  EquivLinear lin;
  lin.in = parse_irreps(j.at("irreps_in"));
  lin.out = parse_irreps(j.at("irreps_out"));
  for (const auto& ins_j : j.at("instructions")) {
    LinearInstr ins;
    ins.i_in = ins_j.at("i_in").get<int>();
    ins.i_out = ins_j.at("i_out").get<int>();
    ins.l = ins_j.at("l").get<int>();
    ins.mul_in = ins_j.at("mul_in").get<int>();
    ins.mul_out = ins_j.at("mul_out").get<int>();
    const auto& wt = st.at(ins_j.at("weight").get<std::string>());
    ins.weight = upload_net2(label + ".w", wt.data, ins.mul_out, ins.mul_in);
    lin.instrs.push_back(std::move(ins));
  }
  if (j.contains("biases")) {
    for (const auto& b_j : j.at("biases")) {
      BiasInstr bi;
      bi.i_out = b_j.at("i_out").get<int>();
      const auto& bt = st.at(b_j.at("bias").get<std::string>());
      bi.bias = upload_net1(label + ".b", bt.data);
      lin.biases.push_back(std::move(bi));
    }
  }
  return lin;
}

SpeciesEquivLinear parse_species_linear(const json& j, const SafeTensors& st,
                                        const std::string& label) {
  SpeciesEquivLinear lin;
  lin.in = parse_irreps(j.at("irreps_in"));
  lin.out = parse_irreps(j.at("irreps_out"));
  lin.num_elements = j.at("num_elements").get<int>();
  for (std::size_t idx = 0; idx < j.at("instructions").size(); ++idx) {
    const auto& ins_j = j.at("instructions")[idx];
    SpeciesLinearInstr ins;
    ins.i_in = ins_j.at("i_in").get<int>();
    ins.i_out = ins_j.at("i_out").get<int>();
    ins.l = ins_j.at("l").get<int>();
    ins.mul_in = ins_j.at("mul_in").get<int>();
    ins.mul_out = ins_j.at("mul_out").get<int>();
    ins.num_elements = ins_j.at("num_elements").get<int>();
    const auto& wt = st.at(ins_j.at("weight").get<std::string>());  // [E, mul_out, mul_in]
    const int E = ins.num_elements;
    const int mo = ins.mul_out;
    const int mi = ins.mul_in;
    // weight: [E * mul_out, mul_in] (coalesced along mul_in for backward)
    ins.weight = upload_net2(label + ".sw" + std::to_string(idx), wt.data, E * mo, mi);
    // weight_t: [E * mul_in, mul_out] (coalesced along mul_out for forward)
    std::vector<double> wt_t(std::size_t(E) * mi * mo);
    for (int s = 0; s < E; ++s) {
      for (int o = 0; o < mo; ++o) {
        for (int i = 0; i < mi; ++i) {
          wt_t[(std::size_t(s) * mi + i) * mo + o] =
              wt.data[(std::size_t(s) * mo + o) * mi + i];
        }
      }
    }
    ins.weight_t = upload_net2(label + ".swt" + std::to_string(idx), wt_t, E * mi, mo);
    lin.instrs.push_back(std::move(ins));
  }
  return lin;
}

// Extract a [num_elements, C] lookup table from an EquivLinear mapping [num_elements x 0e] -> [C x 0e].
std::vector<double> extract_species_table_host(const json& j, const SafeTensors& st,
                                               int num_elements, int& out_dim) {
  const auto& instrs = j.at("instructions");
  if (instrs.size() != 1)
    throw std::runtime_error("Expected 1 instruction in species embedding linear");
  const auto& ins = instrs.at(0);
  const int mul_in = ins.at("mul_in").get<int>();
  const int mul_out = ins.at("mul_out").get<int>();
  if (mul_in != num_elements)
    throw std::runtime_error("Species embedding mul_in mismatch");
  out_dim = mul_out;
  // Stored weight is [mul_out, mul_in]; transpose to [num_elements, mul_out]
  const auto& wt = st.at(ins.at("weight").get<std::string>());
  std::vector<double> tbl(std::size_t(num_elements) * mul_out, 0.0);
  for (int o = 0; o < mul_out; ++o) {
    for (int e = 0; e < num_elements; ++e) {
      tbl[std::size_t(e) * mul_out + o] = wt.data[std::size_t(o) * num_elements + e];
    }
  }
  return tbl;
}

RadialMLP parse_radial_mlp(const json& j, const SafeTensors& st, const std::string& label) {
  RadialMLP mlp;
  const auto& layers = j.at("layers");
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto& lj = layers[i];
    const std::string t = lj.at("type").get<std::string>();
    MLPLayer layer;
    if (t == "linear") {
      layer.type = MLPLayer::Type::Linear;
      layer.in_dim = lj.at("in").get<int>();
      layer.out_dim = lj.at("out").get<int>();
      layer.has_bias = lj.value("has_bias", lj.contains("bias"));
      const auto& wt = st.at(lj.at("weight").get<std::string>());
      layer.weight = upload_net2(label + ".w" + std::to_string(i), wt.data, layer.out_dim, layer.in_dim);
      if (layer.has_bias) {
        const auto& bt = st.at(lj.at("bias").get<std::string>());
        layer.bias = upload_net1(label + ".b" + std::to_string(i), bt.data);
      }
      if (mlp.in_dim == 0) mlp.in_dim = layer.in_dim;
      mlp.out_dim = layer.out_dim;
    } else if (t == "layer_norm") {
      layer.type = MLPLayer::Type::LayerNorm;
      layer.in_dim = layer.out_dim = lj.at("dim").get<int>();
      layer.eps = lj.at("eps").get<double>();
      const auto& wt = st.at(lj.at("weight").get<std::string>());
      const auto& bt = st.at(lj.at("bias").get<std::string>());
      layer.gamma = upload_net1(label + ".ln_w" + std::to_string(i), wt.data);
      layer.bias = upload_net1(label + ".ln_b" + std::to_string(i), bt.data);
    } else if (t == "silu") {
      layer.type = MLPLayer::Type::SiLU;
      layer.act_cst = lj.value("cst", 1.0);
    } else {
      throw std::runtime_error("Unknown RadialMLP layer type: " + t);
    }
    mlp.layers.push_back(std::move(layer));
  }
  return mlp;
}

// Pre-factor [bessel (nb), src_emb (C), dst_emb (C)] -> first Linear(H, nb + 2*C).
FactoredEdgeMLP parse_factored_edge_mlp(const json& mlp_j, const SafeTensors& st,
                                        const std::vector<double>& src_emb,
                                        const std::vector<double>& dst_emb,
                                        int num_elements, int emb_dim, int num_bessel,
                                        const std::string& label) {
  FactoredEdgeMLP fm;
  const auto& layers = mlp_j.at("layers");
  const auto& l0 = layers.at(0);
  if (l0.at("type").get<std::string>() != "linear")
    throw std::runtime_error("Expected Linear as layer 0 of FactoredEdgeMLP");
  const int in0 = l0.at("in").get<int>();
  const int out0 = l0.at("out").get<int>();
  if (in0 != num_bessel + 2 * emb_dim)
    throw std::runtime_error("FactoredEdgeMLP input dim mismatch");
  fm.hidden0 = out0;

  const auto& wt0 = st.at(l0.at("weight").get<std::string>());  // [out0, in0]
  const auto& bt0 = st.at(l0.at("bias").get<std::string>());    // [out0]

  // Split W0 into W_bessel [out0, num_bessel], W_src [out0, emb_dim], W_dst [out0, emb_dim]
  std::vector<double> wb(std::size_t(out0) * num_bessel);
  std::vector<double> stbl(std::size_t(num_elements) * out0, 0.0);
  std::vector<double> dtbl(std::size_t(num_elements) * out0, 0.0);

  for (int o = 0; o < out0; ++o) {
    const double* row = wt0.data.data() + std::size_t(o) * in0;
    for (int k = 0; k < num_bessel; ++k) wb[std::size_t(o) * num_bessel + k] = row[k];
    const double* w_src = row + num_bessel;
    const double* w_dst = row + num_bessel + emb_dim;
    for (int e = 0; e < num_elements; ++e) {
      const double* se = src_emb.data() + std::size_t(e) * emb_dim;
      const double* de = dst_emb.data() + std::size_t(e) * emb_dim;
      double acc_s = 0.0, acc_d = 0.0;
      for (int c = 0; c < emb_dim; ++c) {
        acc_s += w_src[c] * se[c];
        acc_d += w_dst[c] * de[c];
      }
      stbl[std::size_t(e) * out0 + o] = acc_s;
      dtbl[std::size_t(e) * out0 + o] = acc_d;
    }
  }

  fm.w_bessel = upload_net2(label + ".w_bessel", wb, out0, num_bessel);
  fm.src_table = upload_net2(label + ".src_tbl", stbl, num_elements, out0);
  fm.dst_table = upload_net2(label + ".dst_tbl", dtbl, num_elements, out0);
  fm.bias0 = upload_net1(label + ".b0", bt0.data);
  fm.out_dim = out0;

  for (std::size_t i = 1; i < layers.size(); ++i) {
    const auto& lj = layers[i];
    const std::string t = lj.at("type").get<std::string>();
    MLPLayer layer;
    if (t == "linear") {
      layer.type = MLPLayer::Type::Linear;
      layer.in_dim = lj.at("in").get<int>();
      layer.out_dim = lj.at("out").get<int>();
      const auto& wt = st.at(lj.at("weight").get<std::string>());
      layer.weight = upload_net2(label + ".w" + std::to_string(i), wt.data, layer.out_dim, layer.in_dim);
      layer.has_bias = lj.value("has_bias", lj.contains("bias"));
      if (layer.has_bias) {
        const auto& bt = st.at(lj.at("bias").get<std::string>());
        layer.bias = upload_net1(label + ".b" + std::to_string(i), bt.data);
      }
      fm.out_dim = layer.out_dim;
    } else if (t == "layer_norm") {
      layer.type = MLPLayer::Type::LayerNorm;
      layer.in_dim = layer.out_dim = lj.at("dim").get<int>();
      layer.eps = lj.at("eps").get<double>();
      const auto& wt = st.at(lj.at("weight").get<std::string>());
      const auto& bt = st.at(lj.at("bias").get<std::string>());
      layer.gamma = upload_net1(label + ".ln_w" + std::to_string(i), wt.data);
      layer.bias = upload_net1(label + ".ln_b" + std::to_string(i), bt.data);
    } else if (t == "silu") {
      layer.type = MLPLayer::Type::SiLU;
      layer.act_cst = lj.value("cst", 1.0);
    } else {
      throw std::runtime_error("Unknown tail layer type: " + t);
    }
    fm.tail.push_back(std::move(layer));
  }
  return fm;
}

GateSpec parse_gate(const json& j) {
  GateSpec g;
  g.in = parse_irreps(j.at("irreps_in"));
  g.out = parse_irreps(j.at("irreps_out"));
  g.n_scalars = j.at("n_scalars").get<int>();
  g.n_gates = j.at("n_gates").get<int>();
  g.gated = parse_irreps(j.at("gated")).groups;
  g.scalar_cst = j.at("scalar_cst").get<double>();
  g.gate_cst = j.at("gate_cst").get<double>();
  return g;
}

ConvTP parse_conv_tp(const json& j, const std::string& label) {
  ConvTP tp;
  tp.in1 = parse_irreps(j.at("irreps_in1"));
  tp.in2 = parse_irreps(j.at("irreps_in2"));
  tp.out = parse_irreps(j.at("irreps_out"));
  tp.weight_numel = j.at("weight_numel").get<int>();

  std::vector<int> m1, m2, m3;
  std::vector<double> val;
  for (const auto& ij : j.at("instructions")) {
    ConvTPInstr ins;
    ins.i_in1 = ij.at("i_in1").get<int>();
    ins.i_in2 = ij.at("i_in2").get<int>();
    ins.i_out = ij.at("i_out").get<int>();
    ins.l1 = ij.at("l1").get<int>();
    ins.l2 = ij.at("l2").get<int>();
    ins.l3 = ij.at("l3").get<int>();
    ins.mul = ij.at("mul").get<int>();
    ins.w_offset = ij.at("w_offset").get<int>();
    ins.cg_begin = static_cast<int>(m1.size());
    for (const auto& tr : ij.at("cg")) {
      m1.push_back(tr.at(0).get<int>());
      m2.push_back(tr.at(1).get<int>());
      m3.push_back(tr.at(2).get<int>());
      val.push_back(tr.at(3).get<double>());
    }
    ins.cg_end = static_cast<int>(m1.size());
    tp.instrs.push_back(ins);
  }
  tp.cg_m1 = upload_int1(label + ".m1", m1);
  tp.cg_m2 = upload_int1(label + ".m2", m2);
  tp.cg_m3 = upload_int1(label + ".m3", m3);
  tp.cg_val = upload_net1(label + ".cg", val);
  return tp;
}

// Merge adjacent identical (l, p) input groups of an EquivLinear so its input irreps
// are simplified (e.g. PolarMACE L1 linear_1: 10 groups -> 4 groups, turning 10 small
// GEMMs into 4 big GEMMs and guaranteeing <= 4 output groups for fused conv_tp!).
void simplify_linear_in(EquivLinear& lin, const std::string& label) {
  const int G_old = lin.in.num_groups();
  if (G_old <= 1) return;
  IrrepsSpec new_in;
  std::vector<int> map_g(G_old, 0);
  std::vector<int> map_off(G_old, 0);
  for (int g = 0; g < G_old; ++g) {
    const auto& src = lin.in.groups[g];
    if (!new_in.groups.empty() && new_in.groups.back().l == src.l &&
        new_in.groups.back().p == src.p) {
      map_g[g] = static_cast<int>(new_in.groups.size()) - 1;
      map_off[g] = new_in.groups.back().mul;
      new_in.groups.back().mul += src.mul;
    } else {
      map_g[g] = static_cast<int>(new_in.groups.size());
      map_off[g] = 0;
      new_in.groups.push_back(src);
    }
  }
  if (new_in.num_groups() == G_old) return;

  const int G_new = new_in.num_groups();
  const int G_out = lin.out.num_groups();
  std::vector<LinearInstr> new_instrs;
  for (int og = 0; og < G_out; ++og) {
    for (int ng = 0; ng < G_new; ++ng) {
      std::vector<const LinearInstr*> matches;
      for (const auto& ins : lin.instrs) {
        if (ins.i_out == og && map_g[ins.i_in] == ng) matches.push_back(&ins);
      }
      if (matches.empty()) continue;
      const int mul_out = lin.out.groups[og].mul;
      const int mul_in = new_in.groups[ng].mul;
      std::vector<double> w_merged(std::size_t(mul_out) * mul_in, 0.0);
      for (const auto* ins : matches) {
        auto h_w = Kokkos::create_mirror_view_and_copy(HostSpace(), ins->weight);
        const int off = map_off[ins->i_in];
        for (int o = 0; o < mul_out; ++o) {
          for (int i = 0; i < ins->mul_in; ++i) {
            w_merged[std::size_t(o) * mul_in + off + i] += static_cast<double>(h_w(o, i));
          }
        }
      }
      LinearInstr merged;
      merged.i_in = ng;
      merged.i_out = og;
      merged.l = new_in.groups[ng].l;
      merged.mul_in = mul_in;
      merged.mul_out = mul_out;
      merged.weight = upload_net2(label + ".mw_" + std::to_string(og) + "_" + std::to_string(ng),
                                  w_merged, mul_out, mul_in);
      new_instrs.push_back(std::move(merged));
    }
  }
  lin.in = std::move(new_in);
  lin.instrs = std::move(new_instrs);
}

// Align conv_tp output groups to linear_1.in when linear_1 simplified adjacent identical irreps
// (e.g. [128x0e, 128x0e, 128x1o, 128x1o, 128x1o, ...] -> [256x0e, 384x1o, ...]),
// and upload compact device per-instruction arrays for fused multi-instruction kernels.
void align_conv_tp_output(ConvTP& tp, const IrrepsSpec& target, const std::string& label) {
  const int G_tp = tp.out.num_groups();
  const int G_tgt = target.num_groups();
  std::vector<int> map_g(G_tp, 0);
  std::vector<int> map_off(G_tp, 0);
  int tg = 0;
  int cur_off = 0;
  for (int g = 0; g < G_tp; ++g) {
    const auto& src_g = tp.out.groups[g];
    if (tg >= G_tgt) throw std::runtime_error("align_conv_tp_output: target irreps too short");
    const auto& dst_g = target.groups[tg];
    if (src_g.l != dst_g.l || src_g.p != dst_g.p || cur_off + src_g.mul > dst_g.mul)
      throw std::runtime_error("align_conv_tp_output: incompatible conv_tp.out vs linear_1.in");
    map_g[g] = tg;
    map_off[g] = cur_off;
    cur_off += src_g.mul;
    if (cur_off == dst_g.mul) {
      ++tg;
      cur_off = 0;
    }
  }
  if (tg != G_tgt || cur_off != 0)
    throw std::runtime_error("align_conv_tp_output: target irreps total dim mismatch");
  for (auto& ins : tp.instrs) {
    ins.out_col_offset = map_off[ins.i_out];
    ins.i_out = map_g[ins.i_out];
  }
  tp.out = target;

  // Populate device per-instruction metadata
  const int n_ins = static_cast<int>(tp.instrs.size());
  tp.uniform_mul = (n_ins > 0);
  tp.common_mul = (n_ins > 0) ? tp.instrs[0].mul : 0;
  std::vector<int> v_in1(n_ins), v_l1(n_ins), v_l2(n_ins), v_iout(n_ins), v_l3(n_ins);
  std::vector<int> v_col(n_ins), v_woff(n_ins), v_cgb(n_ins), v_cge(n_ins);
  for (int i = 0; i < n_ins; ++i) {
    const auto& ins = tp.instrs[i];
    if (ins.mul != tp.common_mul) tp.uniform_mul = false;
    v_in1[i] = ins.i_in1;
    v_l1[i] = ins.l1;
    v_l2[i] = ins.l2;
    v_iout[i] = ins.i_out;
    v_l3[i] = ins.l3;
    v_col[i] = ins.out_col_offset;
    v_woff[i] = ins.w_offset;
    v_cgb[i] = ins.cg_begin;
    v_cge[i] = ins.cg_end;
  }
  tp.d_i_in1 = upload_int1(label + ".in1", v_in1);
  tp.d_l1 = upload_int1(label + ".l1", v_l1);
  tp.d_l2 = upload_int1(label + ".l2", v_l2);
  tp.d_i_out = upload_int1(label + ".iout", v_iout);
  tp.d_l3 = upload_int1(label + ".l3", v_l3);
  tp.d_out_col_off = upload_int1(label + ".col", v_col);
  tp.d_w_off = upload_int1(label + ".wo", v_woff);
  tp.d_cg_begin = upload_int1(label + ".cgb", v_cgb);
  tp.d_cg_end = upload_int1(label + ".cge", v_cge);

  // Strict detection of Layer-0 scalar conv_tp (4 diagonal paths 0e x l -> l, l=0..3)
  if (n_ins == 4 && tp.uniform_mul && tp.in1.num_groups() == 1 && tp.in1.groups[0].l == 0 &&
      tp.in1.groups[0].mul == tp.common_mul && tp.out.num_groups() == 4) {
    bool match = true;
    auto h_m1 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m1);
    auto h_m2 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m2);
    auto h_m3 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m3);
    auto h_cg = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_val);
    for (int k = 0; k < 4; ++k) {
      const auto& ins = tp.instrs[k];
      if (tp.out.groups[k].l != k || ins.l1 != 0 || ins.l2 != k || ins.l3 != k ||
          ins.i_in1 != 0 || ins.i_out != k || ins.out_col_offset != 0 ||
          ins.cg_end - ins.cg_begin != 2 * k + 1) {
        match = false;
        break;
      }
      const double c0 = static_cast<double>(h_cg(ins.cg_begin));
      for (int m = 0; m < 2 * k + 1; ++m) {
        const int t = ins.cg_begin + m;
        if (h_m1(t) != 0 || h_m2(t) != m || h_m3(t) != m ||
            std::fabs(static_cast<double>(h_cg(t)) - c0) > 1e-6 * std::max(1.0, std::fabs(c0))) {
          match = false;
          break;
        }
      }
      if (!match) break;
    }
    tp.is_layer0_scalar = match;
  }

  // Detect canonical 10-path L=1 MACE conv_tp (l1 in {0,1}, l2 in {0..3}, l3 in {0..3})
  static constexpr int kL1Pairs[10][3] = {
      {0, 0, 0}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {1, 2, 1},
      {0, 2, 2}, {1, 1, 2}, {1, 3, 2}, {0, 3, 3}, {1, 2, 3},
  };
  static constexpr int kL1NTrip[10] = {1, 3, 3, 3, 11, 5, 11, 21, 7, 21};
  static constexpr int kL1M0[10][3] = {
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 2},
      {0, 0, 0}, {0, 0, 2}, {0, 0, 4}, {0, 0, 0}, {0, 0, 4},
  };
  // Reference first nonzero triplet (m1, m2, m3) value in wigner_3j(l1,l2,l3)*sqrt(2*l3+1)
  static constexpr double kL1Ref0[10] = {
      1.0,
      0.57735026918962573,   // (1,1->0): (0,0,0) = 1/sqrt(3)
      1.0,                   // (0,1->1): (0,0,0) = 1
      1.0,                   // (1,0->1): (0,0,0) = 1
      0.54772255750516611,   // (1,2->1): (0,0,2) = sqrt(3/10)
      1.0,                   // (0,2->2): (0,0,0) = 1
      -0.40824829046386302,  // (1,1->2): (0,0,2) = -sqrt(1/6)
      0.59761430466719678,   // (1,3->2): (0,0,4) = sqrt(5/14)
      1.0,                   // (0,3->3): (0,0,0) = 1
      -0.18257418583505536,  // (1,2->3): (0,0,4) = -sqrt(1/30)
  };
  if (n_ins == 10 && tp.uniform_mul && tp.in1.num_groups() == 2 && tp.out.num_groups() == 4 &&
      tp.in1.groups[0].l == 0 && tp.in1.groups[1].l == 1 &&
      tp.in1.groups[0].mul == tp.common_mul && tp.in1.groups[1].mul == tp.common_mul &&
      tp.out.groups[0].l == 0 && tp.out.groups[1].l == 1 && tp.out.groups[2].l == 2 &&
      tp.out.groups[3].l == 3) {
    bool match = true;
    auto h_m1 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m1);
    auto h_m2 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m2);
    auto h_m3 = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_m3);
    auto h_cg = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_val);
    for (int i = 0; i < 10; ++i) {
      const auto& ins = tp.instrs[i];
      if (ins.l1 != kL1Pairs[i][0] || ins.l2 != kL1Pairs[i][1] || ins.l3 != kL1Pairs[i][2] ||
          ins.i_in1 != ins.l1 || ins.i_in2 != ins.l2 || ins.i_out != ins.l3 ||
          ins.cg_end - ins.cg_begin != kL1NTrip[i] ||
          h_m1(ins.cg_begin) != kL1M0[i][0] || h_m2(ins.cg_begin) != kL1M0[i][1] ||
          h_m3(ins.cg_begin) != kL1M0[i][2]) {
        match = false;
        break;
      }
      const double scale = static_cast<double>(h_cg(ins.cg_begin)) / kL1Ref0[i];
      if (std::fabs(scale) < 1e-12) { match = false; break; }
      // Verify Frobenius norm of CG tensor matches exact e3nn wigner_3j * sqrt(2*l3+1) * scale
      double sum_sq = 0.0;
      for (int t = ins.cg_begin; t < ins.cg_end; ++t) {
        const double v = static_cast<double>(h_cg(t)) / scale;
        sum_sq += v * v;
      }
      const double expected_sq = static_cast<double>(2 * ins.l3 + 1);
      if (std::fabs(sum_sq - expected_sq) > 1e-4 * expected_sq) { match = false; break; }
      tp.l1_pw_scale[i] = scale;
    }
    tp.is_canonical_l1 = match;
  }

  // Detect canonical 17-path L=2 MACE conv_tp (OFF23-large, Polar-1-L, etc.)
  static constexpr int kL2Pairs[17][3] = {
      {0, 0, 0}, {1, 1, 0}, {2, 2, 0},
      {0, 1, 1}, {1, 0, 1}, {1, 2, 1}, {2, 1, 1}, {2, 3, 1},
      {0, 2, 2}, {1, 1, 2}, {1, 3, 2}, {2, 0, 2}, {2, 2, 2},
      {0, 3, 3}, {1, 2, 3}, {2, 1, 3}, {2, 3, 3},
  };
  static constexpr int kL2NTrip[17] = {
      1, 3, 5, 3, 3, 11, 11, 21, 5, 11, 21, 5, 25, 7, 21, 21, 41,
  };
  static constexpr double kL2Ref0[17] = {
      1.0,
      0.57735026918962573,
      0.44721359549995793,
      1.0,
      1.0,
      0.54772255750516611,
      0.54772255750516611,
      0.46291004988627572,
      1.0,
      -0.40824829046386302,
      0.59761430466719678,
      1.0,
      -0.53452248382484879,
      1.0,
      -0.18257418583505536,
      -0.18257418583505536,
      -0.28867513459481287,
  };
  if (n_ins == 17 && tp.uniform_mul && tp.in1.num_groups() == 3 && tp.out.num_groups() == 4 &&
      tp.in1.groups[0].l == 0 && tp.in1.groups[1].l == 1 && tp.in1.groups[2].l == 2 &&
      tp.in1.groups[0].mul == tp.common_mul && tp.in1.groups[1].mul == tp.common_mul &&
      tp.in1.groups[2].mul == tp.common_mul && tp.out.groups[0].l == 0 && tp.out.groups[1].l == 1 &&
      tp.out.groups[2].l == 2 && tp.out.groups[3].l == 3) {
    bool match = true;
    auto h_cg = Kokkos::create_mirror_view_and_copy(HostSpace(), tp.cg_val);
    for (int i = 0; i < 17; ++i) {
      const auto& ins = tp.instrs[i];
      if (ins.l1 != kL2Pairs[i][0] || ins.l2 != kL2Pairs[i][1] || ins.l3 != kL2Pairs[i][2] ||
          ins.i_in1 != ins.l1 || ins.i_in2 != ins.l2 || ins.i_out != ins.l3 ||
          ins.cg_end - ins.cg_begin != kL2NTrip[i]) {
        match = false;
        break;
      }
      const double scale = static_cast<double>(h_cg(ins.cg_begin)) / kL2Ref0[i];
      if (std::fabs(scale) < 1e-12) { match = false; break; }
      double sum_sq = 0.0;
      for (int t = ins.cg_begin; t < ins.cg_end; ++t) {
        const double v = static_cast<double>(h_cg(t)) / scale;
        sum_sq += v * v;
      }
      const double expected_sq = static_cast<double>(2 * ins.l3 + 1);
      if (std::fabs(sum_sq - expected_sq) > 1e-4 * expected_sq) { match = false; break; }
      tp.l2_pw_scale[i] = scale;
    }
    tp.is_canonical_l2 = match;
  }
}

// Upload spline coefficients either as FP64/FP32 [n_pairs*K*W, 4] or, in FP32/mixed builds
// with W >= 16 (unless MACE_POLAR_SPLINE_FLOAT4=1), as lossless 8-byte FP32 float2 Hermite
// knot pairs (y_k, m_k) at k = 0..K [n_pairs*(K+1)*W, 2] (2x smaller table, fits in MI250X 8MB L2,
// zero quantization error, exact C^1 continuity!).
void finalize_spline(RadialSpline& sp, const std::vector<double>& coeff_h, const std::string& label) {
  const int n_pairs = sp.n_pairs;
  const int K = sp.K;
  const int W = sp.W;
  bool use_ym = false;
#if !defined(MACE_POLAR_FP64)
  if (W >= 16) {
#if defined(KOKKOS_ENABLE_HIP)
    use_ym = true;  // MI250X 8 MB L2 benefits from 2x smaller float2(y_k, m_k) table
#endif
    if (const char* e = std::getenv("MACE_POLAR_SPLINE_FLOAT2"); e && e[0] == '1') use_ym = true;
    if (const char* e = std::getenv("MACE_POLAR_SPLINE_FLOAT4"); e && e[0] == '1') use_ym = false;
  }
#endif
  if (!use_ym) {
    sp.compact_ym = false;
    sp.coeff = upload_net2(label + ".spline", coeff_h, n_pairs * K * W, 4);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (W >= 16) {
      View2D soa(Kokkos::view_alloc(Kokkos::WithoutInitializing, label + ".spline_soa"),
                 std::size_t(n_pairs) * K * 4, W);
#pragma omp parallel for schedule(static)
      for (int pk = 0; pk < n_pairs * K; ++pk) {
        const std::size_t src_base = std::size_t(pk) * W;
        const int r0 = pk * 4;
        for (int w = 0; w < W; ++w) {
          const double* src = coeff_h.data() + (src_base + w) * 4;
          soa(r0 + 0, w) = static_cast<Net>(src[0]);
          soa(r0 + 1, w) = static_cast<Net>(src[1]);
          soa(r0 + 2, w) = static_cast<Net>(src[2]);
          soa(r0 + 3, w) = static_cast<Net>(src[3]);
        }
      }
      sp.coeff_cpu_soa = soa;
    }
#endif
    return;
  }

  std::vector<double> ym_h(std::size_t(2) * n_pairs * (K + 1) * W);
#pragma omp parallel for schedule(static)
  for (int p = 0; p < n_pairs; ++p) {
    for (int k = 0; k < K; ++k) {
      const std::size_t src_base = std::size_t(p * K + k) * W;
      const std::size_t dst_base = std::size_t(p * (K + 1) + k) * W;
      for (int w = 0; w < W; ++w) {
        const double* src = coeff_h.data() + (src_base + w) * 4;
        double* dst = ym_h.data() + (dst_base + w) * 2;
        dst[0] = src[0];
        dst[1] = src[1];
        if (k == K - 1) {
          double* dstK = ym_h.data() + (dst_base + W + w) * 2;
          dstK[0] = src[0] + src[1] + src[2] + src[3];
          dstK[1] = src[1] + 2.0 * src[2] + 3.0 * src[3];
        }
      }
    }
  }

  sp.compact_ym = true;
  sp.coeff_ym = upload_net2(label + ".spline_ym", ym_h, n_pairs * (K + 1) * W, 2);
}

// Fuse (1/avg_num_neighbors * linear_1) directly into species_skip_tp (or skip_tp) for non-residual
// layers without gate or density normalization (e.g. Layer 0 of OFF23 / OMAT-0).
// Eliminates 4 forward + 4 backward GEMMs and 2 [N, 16, C] intermediate buffers with exact math.
void try_fuse_linear1_into_skip(InteractionLayer& layer, const std::string& lp) {
  const bool is_residual =
      (layer.kind == InteractionLayer::Kind::AgnosticResidual ||
       layer.kind == InteractionLayer::Kind::AgnosticDensityResidual ||
       layer.kind == InteractionLayer::Kind::AgnosticResidualNonLinear);
  if (is_residual || layer.has_gate || layer.has_density || !layer.linear_1.biases.empty()) return;
  const double inv_avg = 1.0 / layer.avg_num_neighbors;

  // Map each output group of linear_1 to its unique instruction (if 1-to-1)
  const int n_mid = layer.linear_1.out.num_groups();
  std::vector<const LinearInstr*> lin1_by_out(n_mid, nullptr);
  for (const auto& ins1 : layer.linear_1.instrs) {
    if (ins1.i_out < 0 || ins1.i_out >= n_mid || lin1_by_out[ins1.i_out] != nullptr) return;
    lin1_by_out[ins1.i_out] = &ins1;
  }

  if (layer.has_species_skip_tp && !layer.species_skip_tp.instrs.empty()) {
    const int E = layer.species_skip_tp.num_elements;
    for (const auto& ins2 : layer.species_skip_tp.instrs) {
      if (ins2.i_in < 0 || ins2.i_in >= n_mid || !lin1_by_out[ins2.i_in]) return;
      if (lin1_by_out[ins2.i_in]->mul_out != ins2.mul_in) return;
    }
    for (auto& ins2 : layer.species_skip_tp.instrs) {
      const auto& ins1 = *lin1_by_out[ins2.i_in];
      auto h_w1 = Kokkos::create_mirror_view_and_copy(HostSpace(), ins1.weight);
      auto h_w2 = Kokkos::create_mirror_view_and_copy(HostSpace(), ins2.weight);
      const int mo = ins2.mul_out, mk = ins2.mul_in, mi = ins1.mul_in;
      std::vector<double> wf(std::size_t(E) * mo * mi, 0.0);
      std::vector<double> wft(std::size_t(E) * mi * mo, 0.0);
      for (int s = 0; s < E; ++s) {
        for (int o = 0; o < mo; ++o) {
          for (int i = 0; i < mi; ++i) {
            double acc = 0.0;
            for (int k = 0; k < mk; ++k) {
              acc += static_cast<double>(h_w2(s * mo + o, k)) * static_cast<double>(h_w1(k, i));
            }
            acc *= inv_avg;
            wf[std::size_t(s * mo + o) * mi + i] = acc;
            wft[std::size_t(s * mi + i) * mo + o] = acc;
          }
        }
      }
      ins2.i_in = ins1.i_in;
      ins2.mul_in = mi;
      ins2.weight = upload_net2(lp + ".fskip_w", wf, E * mo, mi);
      ins2.weight_t = upload_net2(lp + ".fskip_wt", wft, E * mi, mo);
    }
    layer.species_skip_tp.in = layer.linear_1.in;
    layer.fused_lin1_into_skip = true;
  } else if (!layer.has_species_skip_tp && !layer.skip_tp.instrs.empty() &&
             layer.skip_tp.biases.empty()) {
    for (const auto& ins2 : layer.skip_tp.instrs) {
      if (ins2.i_in < 0 || ins2.i_in >= n_mid || !lin1_by_out[ins2.i_in]) return;
      if (lin1_by_out[ins2.i_in]->mul_out != ins2.mul_in) return;
    }
    for (auto& ins2 : layer.skip_tp.instrs) {
      const auto& ins1 = *lin1_by_out[ins2.i_in];
      auto h_w1 = Kokkos::create_mirror_view_and_copy(HostSpace(), ins1.weight);
      auto h_w2 = Kokkos::create_mirror_view_and_copy(HostSpace(), ins2.weight);
      const int mo = ins2.mul_out, mk = ins2.mul_in, mi = ins1.mul_in;
      std::vector<double> wf(std::size_t(mo) * mi, 0.0);
      for (int o = 0; o < mo; ++o) {
        for (int i = 0; i < mi; ++i) {
          double acc = 0.0;
          for (int k = 0; k < mk; ++k) {
            acc += static_cast<double>(h_w2(o, k)) * static_cast<double>(h_w1(k, i));
          }
          wf[std::size_t(o) * mi + i] = acc * inv_avg;
        }
      }
      ins2.i_in = ins1.i_in;
      ins2.mul_in = mi;
      ins2.weight = upload_net2(lp + ".fskip_w", wf, mo, mi);
    }
    layer.skip_tp.in = layer.linear_1.in;
    layer.fused_lin1_into_skip = true;
  }
}

// Build exact 1D clamped cubic Hermite spline of R(r) = plain_tp_weights(radial_basis(x(r)))
// (or tanh(density_fn(r)^2) when is_density_tanh_sq == true) on [0, r_max] for each symmetric (Zu, Zv) pair.
RadialSpline build_pair_radial_spline_impl(const Model& m, const RadialMLP& mlp,
                                           const std::vector<std::pair<int, int>>& z_pairs,
                                           bool is_density_tanh_sq, const std::string& label) {
  RadialSpline sp;
  const char* env_spl = std::getenv("MACE_POLAR_RADIAL_SPLINE");
  if (env_spl && env_spl[0] == '0') return sp;
  if (z_pairs.empty()) return sp;

  const bool use_sqrt_grid = (m.distance_transform != Model::DistanceTransform::None);
#if defined(MACE_POLAR_FP64)
  int K = 2048;
#else
  int K = 256;
#endif
  if (const char* env_k = std::getenv("MACE_POLAR_SPLINE_K")) {
    const int kv = std::atoi(env_k);
    if (kv >= 32 && kv <= 8192) K = kv;
  }

  const int n_pairs = static_cast<int>(z_pairs.size());
  const int W = mlp.out_dim;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double h = use_sqrt_grid ? (1.0 / static_cast<double>(K)) : (r_max / static_cast<double>(K));

  auto h_bw = Kokkos::create_mirror_view_and_copy(HostSpace(), m.bessel_weights);
  struct HostLayer {
    MLPLayer::Type type;
    int in_dim = 0, out_dim = 0;
    bool has_bias = false;
    double act_cst = 1.0, eps = 1e-5;
    std::vector<double> w, b, gamma;
  };
  std::vector<HostLayer> hlayers;
  hlayers.reserve(mlp.layers.size());
  for (const auto& l : mlp.layers) {
    HostLayer hl;
    hl.type = l.type;
    hl.in_dim = l.in_dim;
    hl.out_dim = l.out_dim;
    hl.has_bias = l.has_bias;
    hl.act_cst = l.act_cst;
    hl.eps = l.eps;
    if (l.type == MLPLayer::Type::Linear) {
      auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), l.weight);
      hl.w.resize(std::size_t(l.out_dim) * l.in_dim);
      for (int o = 0; o < l.out_dim; ++o)
        for (int i = 0; i < l.in_dim; ++i)
          hl.w[std::size_t(o) * l.in_dim + i] = static_cast<double>(hw(o, i));
      if (l.has_bias) {
        auto hb = Kokkos::create_mirror_view_and_copy(HostSpace(), l.bias);
        hl.b.resize(l.out_dim);
        for (int o = 0; o < l.out_dim; ++o) hl.b[o] = static_cast<double>(hb(o));
      }
    } else if (l.type == MLPLayer::Type::LayerNorm) {
      auto hg = Kokkos::create_mirror_view_and_copy(HostSpace(), l.gamma);
      auto hb = Kokkos::create_mirror_view_and_copy(HostSpace(), l.bias);
      hl.gamma.resize(l.out_dim);
      hl.b.resize(l.out_dim);
      for (int o = 0; o < l.out_dim; ++o) {
        hl.gamma[o] = static_cast<double>(hg(o));
        hl.b[o] = static_cast<double>(hb(o));
      }
    }
    hlayers.push_back(std::move(hl));
  }

  auto eval_knot = [&](double r, int Zu, int Zv, std::vector<double>& y_out,
                       std::vector<double>& dy_out) {
    double env = 0.0, denv = 0.0;
    if (r < r_max) {
      const double u = r / r_max;
      const double p1 = static_cast<double>(m.cutoff_p);
      const double upm1 = (u == 0.0) ? ((m.cutoff_p == 1) ? 1.0 : 0.0) : std::pow(u, m.cutoff_p - 1);
      const double up = upm1 * u;
      env = 1.0 - 0.5 * (p1 + 1.0) * (p1 + 2.0) * up +
            p1 * (p1 + 2.0) * up * u -
            0.5 * p1 * (p1 + 1.0) * up * u * u;
      const double omu = 1.0 - u;
      denv = -0.5 * p1 * (p1 + 1.0) * (p1 + 2.0) * upm1 * omu * omu / r_max;
    }

    double xv = r, dx_dr = 1.0;
    if (m.distance_transform == Model::DistanceTransform::Agnesi) {
      const double r0 = 0.5 * (m.dt_covalent_radii_h[Zu] + m.dt_covalent_radii_h[Zv]);
      const double t = std::max(r / r0, 1e-6);
      const double tq = std::pow(t, m.dt_q);
      const double tqp = std::pow(t, m.dt_q - m.dt_p);
      const double denom = 1.0 + tqp;
      const double f = m.dt_a * tq / denom;
      xv = 1.0 / (1.0 + f);
      const double df_dt = m.dt_a * (tq / t) * (m.dt_q + m.dt_p * tqp) / (denom * denom);
      dx_dr = -(xv * xv) * df_dt / r0;
    } else if (m.distance_transform == Model::DistanceTransform::Soft) {
      const double r0 = m.dt_covalent_radii_h[Zu] + m.dt_covalent_radii_h[Zv];
      const double p0 = 0.75 * r0;
      const double p1 = (4.0 / 3.0) * r0;
      const double mid = 0.5 * (p0 + p1);
      const double al = m.dt_alpha / (p1 - p0);
      const double th = std::tanh(al * (r - mid));
      const double s = 0.5 * (1.0 + th);
      const double ds_dr = 0.5 * al * (1.0 - th * th);
      xv = p0 + (r - p0) * s;
      dx_dr = s + (r - p0) * ds_dr;
    }

    std::vector<double> x(nb), dx(nb);
    if (m.radial_type == Model::RadialType::Bessel) {
      for (int k = 0; k < nb; ++k) {
        const double w = h_bw(k);
        double bv, dbv;
        if (xv < 1e-8) {
          bv = m.bessel_prefactor * (w - (w * w * w * xv * xv) / 6.0);
          dbv = m.bessel_prefactor * (-w * w * w * xv / 3.0) * dx_dr;
        } else {
          const double s = std::sin(w * xv);
          const double c = std::cos(w * xv);
          bv = m.bessel_prefactor * s / xv;
          dbv = m.bessel_prefactor * (w * c * xv - s) / (xv * xv) * dx_dr;
        }
        if (m.apply_cutoff) {
          x[k] = bv * env;
          dx[k] = dbv * env + bv * denv;
        } else {
          x[k] = bv;
          dx[k] = dbv;
        }
      }
    } else if (m.radial_type == Model::RadialType::Gaussian) {
      for (int k = 0; k < nb; ++k) {
        const double d = xv - h_bw(k);
        const double bv = std::exp(m.gaussian_coeff * d * d);
        const double dbv = bv * (2.0 * m.gaussian_coeff * d) * dx_dr;
        if (m.apply_cutoff) {
          x[k] = bv * env;
          dx[k] = dbv * env + bv * denv;
        } else {
          x[k] = bv;
          dx[k] = dbv;
        }
      }
    } else {
      double t2 = 1.0, dt2 = 0.0;
      double t1 = xv, dt1 = 1.0;
      for (int k = 0; k < nb; ++k) {
        double bv, db_dx;
        if (k == 0) {
          bv = t1; db_dx = dt1;
        } else {
          bv = 2.0 * xv * t1 - t2;
          db_dx = 2.0 * t1 + 2.0 * xv * dt1 - dt2;
          t2 = t1; dt2 = dt1; t1 = bv; dt1 = db_dx;
        }
        const double dbv = db_dx * dx_dr;
        if (m.apply_cutoff) {
          x[k] = bv * env;
          dx[k] = dbv * env + bv * denv;
        } else {
          x[k] = bv;
          dx[k] = dbv;
        }
      }
    }

    for (const auto& hl : hlayers) {
      if (hl.type == MLPLayer::Type::Linear) {
        std::vector<double> nx(hl.out_dim, 0.0), ndx(hl.out_dim, 0.0);
        for (int o = 0; o < hl.out_dim; ++o) {
          const double* row = hl.w.data() + std::size_t(o) * hl.in_dim;
          double sv = hl.has_bias ? hl.b[o] : 0.0;
          double sd = 0.0;
          for (int i = 0; i < hl.in_dim; ++i) {
            sv += row[i] * x[i];
            sd += row[i] * dx[i];
          }
          nx[o] = sv;
          ndx[o] = sd;
        }
        x.swap(nx);
        dx.swap(ndx);
      } else if (hl.type == MLPLayer::Type::SiLU) {
        for (std::size_t i = 0; i < x.size(); ++i) {
          const double v = x[i];
          const double sig = 1.0 / (1.0 + std::exp(-v));
          const double dsilu = sig * (1.0 + v * (1.0 - sig));
          x[i] = hl.act_cst * v * sig;
          dx[i] = hl.act_cst * dsilu * dx[i];
        }
      } else if (hl.type == MLPLayer::Type::LayerNorm) {
        const int D = hl.out_dim;
        double mean = 0.0, dmean = 0.0;
        for (int i = 0; i < D; ++i) { mean += x[i]; dmean += dx[i]; }
        mean /= D; dmean /= D;
        double var = 0.0, dvar = 0.0;
        for (int i = 0; i < D; ++i) {
          const double c = x[i] - mean;
          const double dc = dx[i] - dmean;
          var += c * c;
          dvar += 2.0 * c * dc;
        }
        var /= D; dvar /= D;
        const double invs = 1.0 / std::sqrt(var + hl.eps);
        const double dinvs = -0.5 * dvar * invs * invs * invs;
        for (int i = 0; i < D; ++i) {
          const double c = x[i] - mean;
          const double dc = dx[i] - dmean;
          const double xhat = c * invs;
          const double dxhat = dc * invs + c * dinvs;
          x[i] = xhat * hl.gamma[i] + hl.b[i];
          dx[i] = dxhat * hl.gamma[i];
        }
      }
    }

    y_out.resize(W);
    dy_out.resize(W);
    for (int w = 0; w < W; ++w) {
      double yv = x[w];
      double dyv = dx[w];
      if (is_density_tanh_sq) {
        const double th = std::tanh(yv * yv);
        const double dth = (1.0 - th * th) * 2.0 * yv * dyv;
        yv = th;
        dyv = dth;
      }
      if (!m.apply_cutoff) {
        y_out[w] = yv * env;
        dy_out[w] = dyv * env + yv * denv;
      } else {
        y_out[w] = yv;
        dy_out[w] = dyv;
      }
    }
  };

  std::vector<double> coeff_h(std::size_t(4) * n_pairs * K * W);
  for (int p = 0; p < n_pairs; ++p) {
    const int Zu = z_pairs[p].first;
    const int Zv = z_pairs[p].second;
    std::vector<std::vector<double>> vals(K + 1), derivs(K + 1);
#pragma omp parallel for schedule(static)
    for (int k = 0; k <= K; ++k) {
      if (use_sqrt_grid) {
        const double uk = (k == K) ? 1.0 : (static_cast<double>(k) * h);
        const double rk = r_max * uk * uk;
        eval_knot(rk, Zu, Zv, vals[k], derivs[k]);
        const double dr_du = 2.0 * r_max * uk;
        for (int w = 0; w < W; ++w) derivs[k][w] *= dr_du;
      } else {
        const double rk = (k == K) ? r_max : (k * h);
        eval_knot(rk, Zu, Zv, vals[k], derivs[k]);
      }
    }
#pragma omp parallel for schedule(static)
    for (int k = 0; k < K; ++k) {
      const auto& y0 = vals[k];
      const auto& y1 = vals[k + 1];
      const auto& d0 = derivs[k];
      const auto& d1 = derivs[k + 1];
      const std::size_t row_base = std::size_t(p * K + k) * W;
      for (int w = 0; w < W; ++w) {
        const double m0 = h * d0[w];
        const double m1 = h * d1[w];
        const double dy = y1[w] - y0[w];
        double* dst = coeff_h.data() + (row_base + w) * 4;
        dst[0] = y0[w];
        dst[1] = m0;
        dst[2] = 3.0 * dy - 2.0 * m0 - m1;
        dst[3] = -2.0 * dy + m0 + m1;
      }
    }
  }

  sp.enabled = true;
  sp.sqrt_grid = use_sqrt_grid;
  sp.n_pairs = n_pairs;
  sp.K = K;
  sp.W = W;
  sp.r_max = r_max;
  sp.inv_h = use_sqrt_grid ? static_cast<double>(K) : (static_cast<double>(K) / r_max);
  finalize_spline(sp, coeff_h, label);
  return sp;
}

ProductBasisBlock parse_product(const json& j, const SafeTensors& st, const std::string& label) {
  ProductBasisBlock pb;
  pb.use_agnostic_product = j.at("use_agnostic_product").get<bool>();
  pb.use_sc = j.at("use_sc").get<bool>();
  pb.irreps_in = parse_irreps(j.at("irreps_in"));
  pb.irreps_out = parse_irreps(j.at("irreps_out"));

  for (const auto& cj : j.at("contractions")) {
    SymContractionOut sc;
    sc.l_out = cj.at("l_out").get<int>();
    sc.m_dim = cj.at("m_dim").get<int>();
    sc.num_ell = cj.at("num_ell").get<int>();
    sc.num_features = cj.at("num_features").get<int>();
    sc.correlation = cj.at("correlation").get<int>();
    const int C = sc.num_features;

    for (const auto& oj : cj.at("orders")) {
      SymOrder ord;
      ord.nu = oj.at("nu").get<int>();
      const int K = oj.at("num_params").get<int>();
      const auto& wt = st.at(oj.at("weight").get<std::string>());  // [E, K, C]
      const int E = oj.value("num_elements", static_cast<int>(wt.dim(0)));
      ord.num_elements = E;
      const auto& terms = oj.at("terms");
      ord.n_terms = static_cast<int>(terms.size());

      std::vector<int> vm(ord.n_terms), vi0(ord.n_terms), vi1(ord.n_terms, 0), vi2(ord.n_terms, 0);
      std::vector<double> weff(std::size_t(E) * ord.n_terms * C, 0.0);

      for (int t = 0; t < ord.n_terms; ++t) {
        const auto& tj = terms[t];
        vm[t] = tj.at("m").get<int>();
        const auto& idxs = tj.at("idx");
        vi0[t] = idxs.at(0).get<int>();
        if (ord.nu >= 2) vi1[t] = idxs.at(1).get<int>();
        if (ord.nu >= 3) vi2[t] = idxs.at(2).get<int>();
        const auto& ks = tj.at("k");
        const auto& us = tj.at("u");
        for (int s = 0; s < E; ++s) {
          double* dst = weff.data() + (std::size_t(s) * ord.n_terms + t) * C;
          const double* w_species = wt.data.data() + std::size_t(s) * K * C;
          for (std::size_t j_k = 0; j_k < ks.size(); ++j_k) {
            const int k = ks[j_k].get<int>();
            const double u = us[j_k].get<double>();
            const double* wrow = w_species + std::size_t(k) * C;
            for (int c = 0; c < C; ++c) dst[c] += u * wrow[c];
          }
        }
      }

      std::vector<int> vpk(ord.n_terms);
      for (int t = 0; t < ord.n_terms; ++t) {
        vpk[t] = (vm[t] & 0xFF) | ((vi0[t] & 0xFF) << 8) | ((vi1[t] & 0xFF) << 16) |
                 ((vi2[t] & 0xFF) << 24);
      }

      const std::string pfx = label + ".l" + std::to_string(sc.l_out) + ".nu" + std::to_string(ord.nu);
      ord.m = upload_int1(pfx + ".m", vm);
      ord.i0 = upload_int1(pfx + ".i0", vi0);
      ord.i1 = upload_int1(pfx + ".i1", vi1);
      ord.i2 = upload_int1(pfx + ".i2", vi2);
      ord.packed = upload_int1(pfx + ".pk", vpk);
      ord.w_eff = upload_net2(pfx + ".w", weff, E * ord.n_terms, C);
      sc.orders.push_back(std::move(ord));
    }
    pb.contractions.push_back(std::move(sc));
  }
  pb.linear = parse_linear(j.at("linear"), st, label + ".linear");

  // Try projecting onto exact universal coupled CG basis (13/29/49 weights vs 94/410/888!)
  const char* env_cb = std::getenv("MACE_POLAR_COUPLED_SYM");
  const bool allow_cb = !(env_cb && env_cb[0] == '0');
  const int n_con = static_cast<int>(pb.contractions.size());
  if (allow_cb && n_con >= 1 && n_con <= 3 && pb.irreps_in.num_groups() == 4) {
    bool elig = true;
    const int C0 = pb.contractions[0].num_features;
    int E_eff = pb.contractions[0].orders[0].num_elements;
    for (int ci = 0; ci < n_con; ++ci) {
      const auto& sc = pb.contractions[ci];
      if (sc.l_out != ci || sc.m_dim != 2 * ci + 1 || sc.num_ell != 16 ||
          sc.num_features != C0 || sc.correlation != 3 || sc.orders.size() != 3) {
        elig = false;
        break;
      }
      for (int oi = 0; oi < 3; ++oi) {
        if (sc.orders[oi].nu != oi + 1 || sc.orders[oi].num_elements != E_eff) {
          elig = false;
          break;
        }
      }
      if (!elig) break;
    }

    if (elig) {
      constexpr int kNSamp = 48;
      // Deterministic pseudo-random normal-like probe points in [-1.5, 1.5]
      double X[kNSamp][16];
      uint64_t rng = 0x9e3779b97f4a7c15ull;
      auto next_u = [&]() -> double {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<double>((rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
      };
      for (int s = 0; s < kNSamp; ++s) {
        for (int k = 0; k < 16; ++k) {
          // Sum of 3 uniforms centered at 0 -> smooth bounded distribution
          X[s][k] = (next_u() + next_u() + next_u() - 1.5) * 1.1;
        }
      }

      // Evaluate universal coupled basis at all probe points
      std::vector<double> B0(kNSamp * 13), B1(kNSamp * 3 * 16), B2(kNSamp * 5 * 20);
      for (int s = 0; s < kNSamp; ++s) {
        double b0[13], b1[3][16], b2[5][20];
        detail::eval_coupled_basis_host(X[s], b0, b1, b2);
        for (int p = 0; p < 13; ++p) B0[s * 13 + p] = b0[p];
        for (int m = 0; m < 3; ++m)
          for (int p = 0; p < 16; ++p) B1[(s * 3 + m) * 16 + p] = b1[m][p];
        for (int m = 0; m < 5; ++m)
          for (int p = 0; p < 20; ++p) B2[(s * 5 + m) * 20 + p] = b2[m][p];
      }

      // Tiny dense Gaussian elimination with partial pivoting: solve A[P, P] @ Sol[P, K] = Rhs[P, K]
      auto solve_ls = [](const std::vector<double>& B, int M, int P,
                         const std::vector<double>& Y, int K,
                         std::vector<double>& coef_out, double& max_rel_res) -> bool {
        std::vector<double> A(P * P, 0.0), R(P * K, 0.0);
        for (int r = 0; r < M; ++r) {
          const double* brow = B.data() + r * P;
          const double* yrow = Y.data() + r * K;
          for (int i = 0; i < P; ++i) {
            const double bi = brow[i];
            for (int j = 0; j < P; ++j) A[i * P + j] += bi * brow[j];
            for (int k = 0; k < K; ++k) R[i * K + k] += bi * yrow[k];
          }
        }
        // Pivoted Gaussian elimination
        for (int i = 0; i < P; ++i) {
          int piv = i;
          double maxv = std::fabs(A[i * P + i]);
          for (int r = i + 1; r < P; ++r) {
            const double v = std::fabs(A[r * P + i]);
            if (v > maxv) { maxv = v; piv = r; }
          }
          if (maxv < 1e-14) return false;
          if (piv != i) {
            for (int j = i; j < P; ++j) std::swap(A[i * P + j], A[piv * P + j]);
            for (int k = 0; k < K; ++k) std::swap(R[i * K + k], R[piv * K + k]);
          }
          const double inv = 1.0 / A[i * P + i];
          for (int r = i + 1; r < P; ++r) {
            const double f = A[r * P + i] * inv;
            for (int j = i + 1; j < P; ++j) A[r * P + j] -= f * A[i * P + j];
            for (int k = 0; k < K; ++k) R[r * K + k] -= f * R[i * K + k];
          }
        }
        coef_out.assign(P * K, 0.0);
        for (int i = P - 1; i >= 0; --i) {
          const double inv = 1.0 / A[i * P + i];
          for (int k = 0; k < K; ++k) {
            double s = R[i * K + k];
            for (int j = i + 1; j < P; ++j) s -= A[i * P + j] * coef_out[j * K + k];
            coef_out[i * K + k] = s * inv;
          }
        }
        double err2 = 0.0, ref2 = 0.0;
        for (int r = 0; r < M; ++r) {
          const double* brow = B.data() + r * P;
          const double* yrow = Y.data() + r * K;
          for (int k = 0; k < K; ++k) {
            double pred = 0.0;
            for (int p = 0; p < P; ++p) pred += brow[p] * coef_out[p * K + k];
            const double d = pred - yrow[k];
            err2 += d * d;
            ref2 += yrow[k] * yrow[k];
          }
        }
        max_rel_res = std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-12);
        return (max_rel_res < 1e-6);
      };

      const int P_arr[3] = {13, 16, 20};
      const int P_off[3] = {0, 13, 29};
      const int P_tot = (n_con == 1) ? 13 : ((n_con == 2) ? 29 : 49);
      std::vector<double> w_coupled(std::size_t(E_eff) * P_tot * C0, 0.0);
      bool all_ok = true;

      for (int ci = 0; ci < n_con && all_ok; ++ci) {
        const auto& cj = j.at("contractions").at(ci);
        const int m_dim = 2 * ci + 1;
        const int P = P_arr[ci];
        const auto& Bmat = (ci == 0) ? B0 : ((ci == 1) ? B1 : B2);
        const int M = kNSamp * m_dim;

        for (int oi = 0; oi < 3 && all_ok; ++oi) {
          const auto& oj = cj.at("orders").at(oi);
          const int K = oj.at("num_params").get<int>();
          const int nu = oi + 1;
          std::vector<double> Y(M * K, 0.0);
          for (const auto& tj : oj.at("terms")) {
            const int m = tj.at("m").get<int>();
            const auto& idxs = tj.at("idx");
            const int i0 = idxs.at(0).get<int>();
            const int i1 = (nu >= 2) ? idxs.at(1).get<int>() : 0;
            const int i2 = (nu >= 3) ? idxs.at(2).get<int>() : 0;
            const auto& ks = tj.at("k");
            const auto& us = tj.at("u");
            for (int s = 0; s < kNSamp; ++s) {
              double val = X[s][i0];
              if (nu >= 2) val *= X[s][i1];
              if (nu >= 3) val *= X[s][i2];
              double* yrow = Y.data() + (s * m_dim + m) * K;
              for (std::size_t jk = 0; jk < ks.size(); ++jk) {
                yrow[ks[jk].get<int>()] += us[jk].get<double>() * val;
              }
            }
          }
          std::vector<double> C_proj;
          double rel_res = 1.0;
          if (!solve_ls(Bmat, M, P, Y, K, C_proj, rel_res)) {
            all_ok = false;
            break;
          }
          const auto& wt = st.at(oj.at("weight").get<std::string>());  // [E_eff, K, C0]
          for (int e = 0; e < E_eff; ++e) {
            const double* w_sp = wt.data.data() + std::size_t(e) * K * C0;
            for (int p = 0; p < P; ++p) {
              double* dst = w_coupled.data() + (std::size_t(e) * P_tot + P_off[ci] + p) * C0;
              for (int k = 0; k < K; ++k) {
                const double cp = C_proj[p * K + k];
                if (std::fabs(cp) < 1e-15) continue;
                const double* wrow = w_sp + std::size_t(k) * C0;
                for (int c = 0; c < C0; ++c) dst[c] += cp * wrow[c];
              }
            }
          }
        }
      }

      if (all_ok) {
        pb.has_coupled_basis = true;
        pb.coupled_lmax_out = n_con - 1;
        pb.coupled_P = P_tot;
        pb.coupled_C = C0;
        pb.coupled_agnostic = pb.use_agnostic_product || (E_eff == 1);
        pb.coupled_w = upload_net2(label + ".coupled_w", w_coupled, E_eff * P_tot, C0);
      }
    }
  }

  return pb;
}

ReadoutBlock parse_readout(const json& j, const SafeTensors& st, const std::string& label) {
  ReadoutBlock r;
  const std::string t = j.at("type").get<std::string>();
  if (t == "linear") {
    r.type = ReadoutBlock::Type::Linear;
    r.linear = parse_linear(j.at("linear"), st, label + ".linear");
  } else if (t == "nonlinear" || t == "nonlinear_bias") {
    r.type = (t == "nonlinear_bias") ? ReadoutBlock::Type::NonLinearBias
                                     : ReadoutBlock::Type::NonLinear;
    r.linear_1 = parse_linear(j.at("linear_1"), st, label + ".l1");
    r.linear_2 = parse_linear(j.at("linear_2"), st, label + ".l2");
    r.act_cst = j.at("act_cst").get<double>();
    if (j.contains("linear_mid")) {
      r.has_mid = true;
      r.linear_mid = parse_linear(j.at("linear_mid"), st, label + ".lmid");
    }
  } else if (t == "general_nonlinear_bias") {
    r.type = ReadoutBlock::Type::GeneralNonLinearBias;
    r.linear_1 = parse_linear(j.at("linear_1"), st, label + ".l1");
    r.linear_mid = parse_linear(j.at("linear_mid"), st, label + ".lmid");
    r.linear_2 = parse_linear(j.at("linear_2"), st, label + ".l2");
    r.has_mid = true;
    r.gate = parse_gate(j.at("gate"));
  } else {
    throw std::runtime_error("Unknown readout type: " + t);
  }
  return r;
}

SparseUvuTP parse_sparse_uvu_tp(const json& j, const SafeTensors& st, const std::string& label) {
  SparseUvuTP tp;
  tp.in1 = parse_irreps(j.at("irreps_in1"));
  tp.in2 = parse_irreps(j.at("irreps_in2"));
  tp.out = parse_irreps(j.at("irreps_out"));
  for (std::size_t idx = 0; idx < j.at("paths").size(); ++idx) {
    const auto& pj = j.at("paths")[idx];
    SparseUvuPath p;
    const std::string m = pj.at("mode").get<std::string>();
    p.mode = (m == "dot") ? SparseUvuPath::Mode::Dot : SparseUvuPath::Mode::Scale;
    p.i_in1 = pj.at("i_in1").get<int>();
    p.i_in2 = pj.at("i_in2").get<int>();
    p.i_out = pj.at("i_out").get<int>();
    p.l = pj.at("l").get<int>();
    p.mul1 = pj.at("mul1").get<int>();
    p.mul2 = pj.at("mul2").get<int>();
    const auto& wt = st.at(pj.at("weight").get<std::string>());
    p.weight = upload_net2(label + ".p" + std::to_string(idx), wt.data, p.mul1, p.mul2);
    tp.paths.push_back(std::move(p));
  }
  return tp;
}

}  // namespace

Model load_model(const std::string& json_path, const std::string& safetensors_path) {
  std::ifstream in(json_path);
  if (!in) throw std::runtime_error("load_model: cannot open " + json_path);
  const json j = json::parse(in);
  SafeTensors st(safetensors_path);

  Model m;
  m.has_polar = j.value("has_polar", j.contains("polar"));
  m.r_max = j.at("r_max").get<double>();
  m.atomic_numbers = j.at("atomic_numbers").get<std::vector<int>>();
  m.atomic_numbers_dev = upload_int1("mp:z", m.atomic_numbers);
  m.num_elements = static_cast<int>(m.atomic_numbers.size());
  int max_z = 0;
  for (int z : m.atomic_numbers) max_z = std::max(max_z, z);
  m.z_to_species.assign(static_cast<std::size_t>(max_z + 1), -1);
  for (int i = 0; i < m.num_elements; ++i) m.z_to_species[m.atomic_numbers[i]] = i;

  m.num_interactions = j.at("num_interactions").get<int>();
  m.sh_lmax = j.at("sh_lmax").get<int>();
  if (m.sh_lmax < 0 || m.sh_lmax > 3)
    throw std::runtime_error("load_model: unsupported sh_lmax=" + std::to_string(m.sh_lmax) + " (supported: 0..3)");
  m.scale = j.value("scale", 1.0);
  m.shift = j.value("shift", 0.0);
  if (j.contains("scale_per_species")) {
    m.scale_per_species = upload_real1("mp:scale_sp", st.at(j.at("scale_per_species").get<std::string>()).data);
  } else {
    m.scale_per_species = upload_real1("mp:scale_sp", std::vector<double>(m.num_elements, m.scale));
  }
  if (j.contains("shift_per_species")) {
    m.shift_per_species = upload_real1("mp:shift_sp", st.at(j.at("shift_per_species").get<std::string>()).data);
  } else {
    m.shift_per_species = upload_real1("mp:shift_sp", std::vector<double>(m.num_elements, m.shift));
  }

  const auto& e0t = st.at("atomic_energies");
  m.atomic_energies_h = e0t.data;
  m.atomic_energies = upload_real1("mp:e0", e0t.data);

  const auto& rj = j.at("radial");
  m.num_bessel = rj.at("num_bessel").get<int>();
  m.cutoff_p = rj.at("cutoff_p").get<int>();
  m.apply_cutoff = rj.at("apply_cutoff").get<bool>();
  const std::string rtype = rj.value("radial_type", "bessel");
  if (rtype == "bessel") {
    m.radial_type = Model::RadialType::Bessel;
    m.bessel_prefactor = rj.at("bessel_prefactor").get<double>();
  } else if (rtype == "gaussian") {
    m.radial_type = Model::RadialType::Gaussian;
    m.gaussian_coeff = rj.at("gaussian_coeff").get<double>();
  } else if (rtype == "chebyshev") {
    m.radial_type = Model::RadialType::Chebyshev;
  } else {
    throw std::runtime_error("Unknown radial_type: " + rtype);
  }
  m.bessel_weights = upload_real1("mp:bessel_w", st.at(rj.at("bessel_weights").get<std::string>()).data);

  const std::string dt_str = rj.value("distance_transform", "none");
  if (dt_str == "none") {
    m.distance_transform = Model::DistanceTransform::None;
  } else if (dt_str == "agnesi") {
    m.distance_transform = Model::DistanceTransform::Agnesi;
    m.dt_a = rj.at("dt_a").get<double>();
    m.dt_q = rj.at("dt_q").get<double>();
    m.dt_p = rj.at("dt_p").get<double>();
    m.dt_covalent_radii_h = st.at(rj.at("covalent_radii").get<std::string>()).data;
    m.dt_covalent_radii = upload_real1("mp:dt_cov", m.dt_covalent_radii_h);
  } else if (dt_str == "soft") {
    m.distance_transform = Model::DistanceTransform::Soft;
    m.dt_alpha = rj.at("dt_alpha").get<double>();
    m.dt_covalent_radii_h = st.at(rj.at("covalent_radii").get<std::string>()).data;
    m.dt_covalent_radii = upload_real1("mp:dt_cov", m.dt_covalent_radii_h);
  } else {
    throw std::runtime_error("Unknown distance_transform: " + dt_str);
  }

  if (j.contains("zbl") && j.at("zbl").value("enabled", false)) {
    const auto& zj = j.at("zbl");
    m.zbl.enabled = true;
    m.zbl.p = zj.at("p").get<int>();
    for (int k = 0; k < 4; ++k) m.zbl.c[k] = zj.at("c").at(k).get<double>();
    m.zbl.a_exp = zj.at("a_exp").get<double>();
    m.zbl.a_prefactor = zj.at("a_prefactor").get<double>();
    m.zbl.covalent_radii = upload_real1("mp:zbl_cov", st.at(zj.at("covalent_radii").get<std::string>()).data);
  }

  // Node embedding lookup table
  auto ne_tbl = extract_species_table_host(j.at("node_embedding"), st, m.num_elements, m.node_emb_dim);
  m.node_emb_table = upload_net2("mp:node_emb", ne_tbl, m.num_elements, m.node_emb_dim);

  // Backbone layers
  for (int i = 0; i < m.num_interactions; ++i) {
    const auto& lj = j.at("layers").at(i);
    const auto& ij = lj.at("interaction");
    const std::string lp = "L" + std::to_string(i);
    InteractionLayer layer;
    const std::string kind_str = ij.value("kind", "agnostic_residual_nonlinear");
    if (kind_str == "agnostic_residual_nonlinear") {
      layer.kind = InteractionLayer::Kind::AgnosticResidualNonLinear;
      layer.has_factored_edge_mlp = true;
      layer.has_density = true;
      layer.has_gate = true;
    } else if (kind_str == "agnostic") {
      layer.kind = InteractionLayer::Kind::Agnostic;
      layer.has_factored_edge_mlp = false;
      layer.has_density = false;
      layer.has_gate = false;
    } else if (kind_str == "agnostic_residual") {
      layer.kind = InteractionLayer::Kind::AgnosticResidual;
      layer.has_factored_edge_mlp = false;
      layer.has_density = false;
      layer.has_gate = false;
    } else if (kind_str == "agnostic_density") {
      layer.kind = InteractionLayer::Kind::AgnosticDensity;
      layer.has_factored_edge_mlp = false;
      layer.has_density = true;
      layer.has_gate = false;
    } else if (kind_str == "agnostic_density_residual") {
      layer.kind = InteractionLayer::Kind::AgnosticDensityResidual;
      layer.has_factored_edge_mlp = false;
      layer.has_density = true;
      layer.has_gate = false;
    } else {
      throw std::runtime_error("Unknown interaction kind: " + kind_str);
    }

    layer.avg_num_neighbors = ij.at("avg_num_neighbors").get<double>();
    layer.linear_up = parse_linear(ij.at("linear_up"), st, lp + ".lin_up");
    layer.conv_tp = parse_conv_tp(ij.at("conv_tp"), lp + ".conv_tp");
    for (const auto& ins : layer.conv_tp.instrs) {
      if (ins.l1 < 0 || ins.l1 > 3 || ins.l2 < 0 || ins.l2 > 3 || ins.l3 < 0 || ins.l3 > 3)
        throw std::runtime_error("load_model: unsupported conv_tp angular momentum > 3 in " + lp);
    }
    layer.linear_1 = parse_linear(ij.at("linear_1"), st, lp + ".lin1");
    simplify_linear_in(layer.linear_1, lp + ".lin1");
    align_conv_tp_output(layer.conv_tp, layer.linear_1.in, lp + ".conv_tp");

    const std::string skip_type = ij.value("skip_tp_type", "linear");
    if (skip_type == "species_linear") {
      layer.has_species_skip_tp = true;
      layer.species_skip_tp = parse_species_linear(ij.at("skip_tp"), st, lp + ".skip_tp");
    } else {
      layer.has_species_skip_tp = false;
      layer.skip_tp = parse_linear(ij.at("skip_tp"), st, lp + ".skip_tp");
    }
    try_fuse_linear1_into_skip(layer, lp);

    if (layer.has_factored_edge_mlp) {
      layer.alpha = ij.at("alpha").get<double>();
      layer.beta = ij.at("beta").get<double>();
      int emb_dim_s = 0, emb_dim_t = 0;
      auto src_emb = extract_species_table_host(ij.at("source_embedding"), st, m.num_elements, emb_dim_s);
      auto dst_emb = extract_species_table_host(ij.at("target_embedding"), st, m.num_elements, emb_dim_t);
      if (emb_dim_s != emb_dim_t) throw std::runtime_error("source/target embedding dim mismatch");

      layer.linear_res = parse_linear(ij.at("linear_res"), st, lp + ".lin_res");
      layer.conv_tp_weights = parse_factored_edge_mlp(
          ij.at("conv_tp_weights"), st, src_emb, dst_emb, m.num_elements, emb_dim_s, m.num_bessel,
          lp + ".tp_w");
      layer.density_fn = parse_factored_edge_mlp(
          ij.at("density_fn"), st, src_emb, dst_emb, m.num_elements, emb_dim_s, m.num_bessel,
          lp + ".dens");
      layer.gate = parse_gate(ij.at("gate"));
      layer.linear_2 = parse_linear(ij.at("linear_2"), st, lp + ".lin2");
    } else {
      layer.plain_tp_weights = parse_radial_mlp(ij.at("conv_tp_weights"), st, lp + ".tp_w");
      if (m.distance_transform == Model::DistanceTransform::None) {
        layer.tp_w_spline =
            build_pair_radial_spline_impl(m, layer.plain_tp_weights, {{0, 0}}, false, lp + ".tp_w");
      }
      if (layer.has_density) {
        layer.alpha = ij.value("alpha", 1.0);
        layer.beta = ij.value("beta", 1.0);
        layer.plain_density_fn = parse_radial_mlp(ij.at("density_fn"), st, lp + ".dens");
      }
    }

    layer.product = parse_product(lj.at("product"), st, lp + ".prod");
    for (const auto& sc : layer.product.contractions) {
      if (sc.l_out < 0 || sc.l_out > 3 || sc.m_dim < 1 || sc.m_dim > 7)
        throw std::runtime_error("load_model: unsupported sym_contraction l_out=" + std::to_string(sc.l_out));
      if (sc.orders.empty() || sc.orders.size() > 3)
        throw std::runtime_error("load_model: unsupported sym_contraction correlation > 3");
    }
    layer.readout = parse_readout(lj.at("readout"), st, lp + ".ro");
    if (lj.contains("lr_source")) {
      layer.has_lr_source = true;
      layer.lr_zero_charges = lj.at("lr_source").at("zero_charges").get<bool>();
      layer.lr_source = parse_linear(lj.at("lr_source").at("linear"), st, lp + ".lr_src");
    }

    m.layers.push_back(std::move(layer));
  }

  // Polar parameters (only for PolarMACE checkpoints)
  if (!m.has_polar) return m;
  const auto& pj = j.at("polar");
  auto& p = m.polar;
  p.kspace_cutoff_factor = pj.at("kspace_cutoff_factor").get<double>();
  p.kspace_cutoff = pj.at("kspace_cutoff").get<double>();
  p.atomic_multipoles_max_l = pj.at("atomic_multipoles_max_l").get<int>();
  p.atomic_multipoles_smearing_width = pj.at("atomic_multipoles_smearing_width").get<double>();
  p.field_feature_max_l = pj.at("field_feature_max_l").get<int>();
  p.field_feature_widths = pj.at("field_feature_widths").get<std::vector<double>>();
  p.field_feature_norms = pj.at("field_feature_norms").get<std::vector<double>>();
  p.d_field_feature_norms = upload_real1("mp:field_norms", p.field_feature_norms);
  p.num_recursion_steps = pj.at("num_recursion_steps").get<int>();
  p.field_si = pj.at("field_si").get<bool>();
  p.include_electrostatic_self_interaction = pj.at("include_electrostatic_self_interaction").get<bool>();
  p.add_local_electron_energy = pj.at("add_local_electron_energy").get<bool>();
  p.quadrupole_feature_corrections = pj.at("quadrupole_feature_corrections").get<bool>();
  p.realspace_energy_offset = pj.at("realspace_energy_offset").get<double>();
  p.realspace_features_offset = pj.at("realspace_features_offset").get<double>();
  if (p.quadrupole_feature_corrections)
    throw std::runtime_error("load_model: quadrupole_feature_corrections=true is not yet implemented");
  if (p.atomic_multipoles_max_l != 1 || p.field_feature_max_l != 1)
    throw std::runtime_error("load_model: PolarMACE currently requires atomic_multipoles_max_l == field_feature_max_l == 1");
  if (p.field_feature_widths.size() > 8)
    throw std::runtime_error("load_model: PolarMACE supports at most 8 field_feature_widths");
  if (p.realspace_energy_offset <= 0.0 || p.realspace_features_offset <= 0.0)
    throw std::runtime_error("load_model: PolarMACE realspace offsets must be positive");

  p.coulomb_self_constants = pj.at("coulomb_self_interaction_constants").get<std::vector<double>>();
  p.features_self_constants = pj.at("features_self_interaction_constants").get<std::vector<double>>();
  p.d_coulomb_self_constants = upload_real1("mp:coul_si", p.coulomb_self_constants);
  p.d_features_self_constants = upload_real1("mp:feat_si", p.features_self_constants);

  const auto& ext_t = st.at(pj.at("external_field_matrix").get<std::string>());
  p.external_field_matrix = ext_t.data;
  p.d_external_field_matrix =
      upload_real2("mp:ext_mat", ext_t.data, static_cast<int>(ext_t.dim(0)), static_cast<int>(ext_t.dim(1)));

  p.charges_irreps = parse_irreps(pj.at("charges_irreps"));
  p.field_irreps = parse_irreps(pj.at("field_irreps"));
  p.potential_irreps = parse_irreps(pj.at("potential_irreps"));

  for (std::size_t i = 0; i < pj.at("feature_mixer").size(); ++i) {
    p.feature_mixer.push_back(
        parse_linear(pj.at("feature_mixer")[i], st, "polar.mix." + std::to_string(i)));
  }
  p.fukui_source_map = parse_readout(pj.at("fukui_source_map"), st, "polar.fukui");

  for (std::size_t i = 0; i < pj.at("field_updates").size(); ++i) {
    const auto& uj = pj.at("field_updates")[i];
    const std::string up = "polar.upd." + std::to_string(i);
    FieldUpdateBlock fu;
    fu.pe_potential = parse_linear(uj.at("potential_embedding").at("potential_linear"), st, up + ".pe_p");
    fu.pe_node_feats = parse_linear(uj.at("potential_embedding").at("node_feats_linear"), st, up + ".pe_n");
    fu.pe_charge = parse_linear(uj.at("potential_embedding").at("charge_embedding"), st, up + ".pe_c");
    int se_dim = 0;
    auto se_tbl = extract_species_table_host(uj.at("source_embedding"), st, m.num_elements, se_dim);
    fu.source_emb_table = upload_net2(up + ".src_emb", se_tbl, m.num_elements, se_dim);
    fu.dot_products = parse_sparse_uvu_tp(uj.at("dot_products"), st, up + ".dot");
    fu.nonlinearity = parse_radial_mlp(uj.at("nonlinearity"), st, up + ".mlp");
    fu.tp_out = parse_sparse_uvu_tp(uj.at("tp_out"), st, up + ".tp_out");
    fu.readout = parse_readout(uj.at("readout"), st, up + ".ro");
    p.field_updates.push_back(std::move(fu));
  }

  const auto& lej = pj.at("local_electron_energy");
  p.local_electron_energy.linear_up_q = parse_linear(lej.at("linear_up_q"), st, "polar.le.q");
  p.local_electron_energy.linear_up_v = parse_linear(lej.at("linear_up_v"), st, "polar.le.v");
  p.local_electron_energy.dot_products_q = parse_sparse_uvu_tp(lej.at("dot_products_q"), st, "polar.le.dq");
  p.local_electron_energy.dot_products_v = parse_sparse_uvu_tp(lej.at("dot_products_v"), st, "polar.le.dv");
  p.local_electron_energy.mlp = parse_radial_mlp(lej.at("mlp"), st, "polar.le.mlp");

  return m;
}

RadialSpline build_pair_radial_spline(const Model& m, const RadialMLP& mlp,
                                      const std::vector<std::pair<int, int>>& z_pairs,
                                      bool is_density_tanh_sq, const std::string& label) {
  return build_pair_radial_spline_impl(m, mlp, z_pairs, is_density_tanh_sq, label);
}

RadialSpline build_factored_pair_radial_spline(const Model& m, const FactoredEdgeMLP& mlp,
                                               const std::vector<std::pair<int, int>>& sp_pairs,
                                               bool is_density_tanh_sq, const std::string& label) {
  RadialSpline sp;
  const char* env_spl = std::getenv("MACE_POLAR_RADIAL_SPLINE");
  if (env_spl && env_spl[0] == '0') return sp;
  if (sp_pairs.empty()) return sp;

  const bool use_sqrt_grid = (m.distance_transform != Model::DistanceTransform::None);
#if defined(MACE_POLAR_FP64)
  int K = 2048;
#else
  int K = 256;
#endif
  if (const char* env_k = std::getenv("MACE_POLAR_SPLINE_K")) {
    const int kv = std::atoi(env_k);
    if (kv >= 32 && kv <= 8192) K = kv;
  }

  const int n_pairs = static_cast<int>(sp_pairs.size());
  const int H = mlp.hidden0;
  const int W = mlp.out_dim;
  const int nb = m.num_bessel;
  const double r_max = m.r_max;
  const double h = use_sqrt_grid ? (1.0 / static_cast<double>(K)) : (r_max / static_cast<double>(K));

  auto h_bw = Kokkos::create_mirror_view_and_copy(HostSpace(), m.bessel_weights);
  auto h_wb = Kokkos::create_mirror_view_and_copy(HostSpace(), mlp.w_bessel);
  auto h_st = Kokkos::create_mirror_view_and_copy(HostSpace(), mlp.src_table);
  auto h_dt = Kokkos::create_mirror_view_and_copy(HostSpace(), mlp.dst_table);
  auto h_b0 = Kokkos::create_mirror_view_and_copy(HostSpace(), mlp.bias0);

  struct HostLayer {
    MLPLayer::Type type;
    int in_dim = 0, out_dim = 0;
    bool has_bias = false;
    double act_cst = 1.0, eps = 1e-5;
    std::vector<double> w, b, gamma;
  };
  std::vector<HostLayer> hlayers;
  hlayers.reserve(mlp.tail.size());
  for (const auto& l : mlp.tail) {
    HostLayer hl;
    hl.type = l.type;
    hl.in_dim = l.in_dim;
    hl.out_dim = l.out_dim;
    hl.has_bias = l.has_bias;
    hl.act_cst = l.act_cst;
    hl.eps = l.eps;
    if (l.type == MLPLayer::Type::Linear) {
      auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), l.weight);
      hl.w.resize(std::size_t(l.out_dim) * l.in_dim);
      for (int o = 0; o < l.out_dim; ++o)
        for (int i = 0; i < l.in_dim; ++i) hl.w[std::size_t(o) * l.in_dim + i] = hw(o, i);
      if (l.has_bias) {
        auto hb = Kokkos::create_mirror_view_and_copy(HostSpace(), l.bias);
        hl.b.resize(l.out_dim);
        for (int o = 0; o < l.out_dim; ++o) hl.b[o] = hb(o);
      }
    } else if (l.type == MLPLayer::Type::LayerNorm) {
      auto hg = Kokkos::create_mirror_view_and_copy(HostSpace(), l.gamma);
      auto hb = Kokkos::create_mirror_view_and_copy(HostSpace(), l.bias);
      hl.gamma.resize(l.out_dim);
      hl.b.resize(l.out_dim);
      for (int o = 0; o < l.out_dim; ++o) {
        hl.gamma[o] = hg(o);
        hl.b[o] = hb(o);
      }
    }
    hlayers.push_back(std::move(hl));
  }

  auto eval_knot = [&](double r, int sp_src, int sp_dst, std::vector<double>& y_out,
                       std::vector<double>& dy_out) {
    double env = 0.0, denv = 0.0;
    if (r < r_max) {
      const double u = r / r_max;
      const double p1 = static_cast<double>(m.cutoff_p);
      const double upm1 = (u == 0.0) ? ((m.cutoff_p == 1) ? 1.0 : 0.0) : std::pow(u, m.cutoff_p - 1);
      const double up = upm1 * u;
      env = 1.0 - 0.5 * (p1 + 1.0) * (p1 + 2.0) * up +
            p1 * (p1 + 2.0) * up * u -
            0.5 * p1 * (p1 + 1.0) * up * u * u;
      const double omu = 1.0 - u;
      denv = -0.5 * p1 * (p1 + 1.0) * (p1 + 2.0) * upm1 * omu * omu / r_max;
    }

    const int Zu = m.atomic_numbers[sp_src];
    const int Zv = m.atomic_numbers[sp_dst];
    double xv = r, dx_dr = 1.0;
    if (m.distance_transform == Model::DistanceTransform::Agnesi) {
      const double r0 = 0.5 * (m.dt_covalent_radii_h[Zu] + m.dt_covalent_radii_h[Zv]);
      const double t = std::max(r / r0, 1e-6);
      const double tq = std::pow(t, m.dt_q);
      const double tqp = std::pow(t, m.dt_q - m.dt_p);
      const double denom = 1.0 + tqp;
      const double f = m.dt_a * tq / denom;
      xv = 1.0 / (1.0 + f);
      const double df_dt = m.dt_a * (tq / t) * (m.dt_q + m.dt_p * tqp) / (denom * denom);
      dx_dr = -(xv * xv) * df_dt / r0;
    } else if (m.distance_transform == Model::DistanceTransform::Soft) {
      const double r0 = m.dt_covalent_radii_h[Zu] + m.dt_covalent_radii_h[Zv];
      const double p0 = 0.75 * r0;
      const double p1 = (4.0 / 3.0) * r0;
      const double mid = 0.5 * (p0 + p1);
      const double al = m.dt_alpha / (p1 - p0);
      const double th = std::tanh(al * (r - mid));
      const double s = 0.5 * (1.0 + th);
      const double ds_dr = 0.5 * al * (1.0 - th * th);
      xv = p0 + (r - p0) * s;
      dx_dr = s + (r - p0) * ds_dr;
    }

    std::vector<double> bvec(nb), dbvec(nb);
    if (m.radial_type == Model::RadialType::Bessel) {
      for (int k = 0; k < nb; ++k) {
        const double w = h_bw(k);
        double bv, dbv;
        if (xv < 1e-8) {
          bv = m.bessel_prefactor * (w - (w * w * w * xv * xv) / 6.0);
          dbv = m.bessel_prefactor * (-w * w * w * xv / 3.0) * dx_dr;
        } else {
          const double s = std::sin(w * xv);
          const double c = std::cos(w * xv);
          bv = m.bessel_prefactor * s / xv;
          dbv = m.bessel_prefactor * (w * c * xv - s) / (xv * xv) * dx_dr;
        }
        if (m.apply_cutoff) {
          bvec[k] = bv * env;
          dbvec[k] = dbv * env + bv * denv;
        } else {
          bvec[k] = bv;
          dbvec[k] = dbv;
        }
      }
    } else if (m.radial_type == Model::RadialType::Gaussian) {
      for (int k = 0; k < nb; ++k) {
        const double d = xv - h_bw(k);
        const double bv = std::exp(m.gaussian_coeff * d * d);
        const double dbv = bv * (2.0 * m.gaussian_coeff * d) * dx_dr;
        if (m.apply_cutoff) {
          bvec[k] = bv * env;
          dbvec[k] = dbv * env + bv * denv;
        } else {
          bvec[k] = bv;
          dbvec[k] = dbv;
        }
      }
    } else {
      double t2 = 1.0, dt2 = 0.0;
      double t1 = xv, dt1 = 1.0;
      for (int k = 0; k < nb; ++k) {
        double bv, db_dx;
        if (k == 0) {
          bv = t1; db_dx = dt1;
        } else {
          bv = 2.0 * xv * t1 - t2;
          db_dx = 2.0 * t1 + 2.0 * xv * dt1 - dt2;
          t2 = t1; dt2 = dt1; t1 = bv; dt1 = db_dx;
        }
        const double dbv = db_dx * dx_dr;
        if (m.apply_cutoff) {
          bvec[k] = bv * env;
          dbvec[k] = dbv * env + bv * denv;
        } else {
          bvec[k] = bv;
          dbvec[k] = dbv;
        }
      }
    }

    // Layer 0: h0 = bvec @ W_bessel^T + src_table[sp_src] + dst_table[sp_dst] + bias0
    std::vector<double> x(H), dx(H);
    for (int o = 0; o < H; ++o) {
      double acc = static_cast<double>(h_st(sp_src, o)) +
                   static_cast<double>(h_dt(sp_dst, o)) +
                   static_cast<double>(h_b0(o));
      double dacc = 0.0;
      for (int k = 0; k < nb; ++k) {
        const double w = static_cast<double>(h_wb(o, k));
        acc += w * bvec[k];
        dacc += w * dbvec[k];
      }
      x[o] = acc;
      dx[o] = dacc;
    }

    for (const auto& hl : hlayers) {
      if (hl.type == MLPLayer::Type::Linear) {
        std::vector<double> nx(hl.out_dim, 0.0), ndx(hl.out_dim, 0.0);
        for (int o = 0; o < hl.out_dim; ++o) {
          const double* row = hl.w.data() + std::size_t(o) * hl.in_dim;
          double acc = hl.has_bias ? hl.b[o] : 0.0;
          double dacc = 0.0;
          for (int i = 0; i < hl.in_dim; ++i) {
            acc += row[i] * x[i];
            dacc += row[i] * dx[i];
          }
          nx[o] = acc;
          ndx[o] = dacc;
        }
        x.swap(nx);
        dx.swap(ndx);
      } else if (hl.type == MLPLayer::Type::SiLU) {
        for (std::size_t i = 0; i < x.size(); ++i) {
          const double v = x[i];
          const double sig = 1.0 / (1.0 + std::exp(-v));
          const double dsilu = sig * (1.0 + v * (1.0 - sig));
          x[i] = hl.act_cst * v * sig;
          dx[i] = hl.act_cst * dsilu * dx[i];
        }
      } else if (hl.type == MLPLayer::Type::LayerNorm) {
        const int D = hl.out_dim;
        double mean = 0.0, dmean = 0.0;
        for (int i = 0; i < D; ++i) { mean += x[i]; dmean += dx[i]; }
        mean /= D; dmean /= D;
        double var = 0.0, dvar = 0.0;
        for (int i = 0; i < D; ++i) {
          const double c = x[i] - mean;
          const double dc = dx[i] - dmean;
          var += c * c;
          dvar += 2.0 * c * dc;
        }
        var /= D; dvar /= D;
        const double invs = 1.0 / std::sqrt(var + hl.eps);
        const double dinvs = -0.5 * dvar * invs * invs * invs;
        for (int i = 0; i < D; ++i) {
          const double c = x[i] - mean;
          const double dc = dx[i] - dmean;
          const double xhat = c * invs;
          const double dxhat = dc * invs + c * dinvs;
          x[i] = xhat * hl.gamma[i] + hl.b[i];
          dx[i] = dxhat * hl.gamma[i];
        }
      }
    }

    y_out.resize(W);
    dy_out.resize(W);
    for (int w = 0; w < W; ++w) {
      double yv = x[w];
      double dyv = dx[w];
      if (is_density_tanh_sq) {
        const double th = std::tanh(yv * yv);
        const double dth = (1.0 - th * th) * 2.0 * yv * dyv;
        yv = th;
        dyv = dth;
      }
      if (!m.apply_cutoff) {
        y_out[w] = yv * env;
        dy_out[w] = dyv * env + yv * denv;
      } else {
        y_out[w] = yv;
        dy_out[w] = dyv;
      }
    }
  };

  std::vector<double> coeff_h(std::size_t(4) * n_pairs * K * W);
  for (int p = 0; p < n_pairs; ++p) {
    const int sp_src = sp_pairs[p].first;
    const int sp_dst = sp_pairs[p].second;
    std::vector<std::vector<double>> vals(K + 1), derivs(K + 1);
#pragma omp parallel for schedule(static)
    for (int k = 0; k <= K; ++k) {
      if (use_sqrt_grid) {
        const double uk = (k == K) ? 1.0 : (static_cast<double>(k) * h);
        const double rk = r_max * uk * uk;
        eval_knot(rk, sp_src, sp_dst, vals[k], derivs[k]);
        const double dr_du = 2.0 * r_max * uk;
        for (int w = 0; w < W; ++w) derivs[k][w] *= dr_du;
      } else {
        const double rk = (k == K) ? r_max : (k * h);
        eval_knot(rk, sp_src, sp_dst, vals[k], derivs[k]);
      }
    }
#pragma omp parallel for schedule(static)
    for (int k = 0; k < K; ++k) {
      const auto& y0 = vals[k];
      const auto& y1 = vals[k + 1];
      const auto& d0 = derivs[k];
      const auto& d1 = derivs[k + 1];
      const std::size_t row_base = std::size_t(p * K + k) * W;
      for (int w = 0; w < W; ++w) {
        const double m0 = h * d0[w];
        const double m1 = h * d1[w];
        const double dy = y1[w] - y0[w];
        double* dst = coeff_h.data() + (row_base + w) * 4;
        dst[0] = y0[w];
        dst[1] = m0;
        dst[2] = 3.0 * dy - 2.0 * m0 - m1;
        dst[3] = -2.0 * dy + m0 + m1;
      }
    }
  }

  sp.enabled = true;
  sp.sqrt_grid = use_sqrt_grid;
  sp.n_pairs = n_pairs;
  sp.K = K;
  sp.W = W;
  sp.r_max = r_max;
  sp.inv_h = use_sqrt_grid ? static_cast<double>(K) : (static_cast<double>(K) / r_max);
  finalize_spline(sp, coeff_h, label);
  return sp;
}

}  // namespace mace_polar
