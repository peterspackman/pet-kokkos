#include "mace_polar/model.hpp"
#include "mace_polar/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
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
      const auto& wt = st.at(lj.at("weight").get<std::string>());
      const auto& bt = st.at(lj.at("bias").get<std::string>());
      layer.weight = upload_net2(label + ".w" + std::to_string(i), wt.data, layer.out_dim, layer.in_dim);
      layer.bias = upload_net1(label + ".b" + std::to_string(i), bt.data);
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
      const auto& bt = st.at(lj.at("bias").get<std::string>());
      layer.weight = upload_net2(label + ".w" + std::to_string(i), wt.data, layer.out_dim, layer.in_dim);
      layer.bias = upload_net1(label + ".b" + std::to_string(i), bt.data);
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

ProductBasisBlock parse_product(const json& j, const SafeTensors& st, const std::string& label) {
  ProductBasisBlock pb;
  pb.use_agnostic_product = j.at("use_agnostic_product").get<bool>();
  pb.use_sc = j.at("use_sc").get<bool>();
  pb.irreps_in = parse_irreps(j.at("irreps_in"));
  pb.irreps_out = parse_irreps(j.at("irreps_out"));
  if (!pb.use_agnostic_product)
    throw std::runtime_error("Non-agnostic SymmetricContraction not yet implemented");

  for (const auto& cj : j.at("contractions")) {
    SymContractionOut sc;
    sc.l_out = cj.at("l_out").get<int>();
    sc.m_dim = cj.at("m_dim").get<int>();
    sc.num_ell = cj.at("num_ell").get<int>();
    sc.num_features = cj.at("num_features").get<int>();
    sc.correlation = cj.at("correlation").get<int>();
    const int C = sc.num_features;

    for (const auto& oj : cj.at("orders")) {
      SymOrderAgnostic ord;
      ord.nu = oj.at("nu").get<int>();
      const int K = oj.at("num_params").get<int>();
      const auto& wt = st.at(oj.at("weight").get<std::string>());  // [1, K, C]
      const auto& terms = oj.at("terms");
      ord.n_terms = static_cast<int>(terms.size());

      std::vector<int> vm(ord.n_terms), vi0(ord.n_terms), vi1(ord.n_terms, 0), vi2(ord.n_terms, 0);
      std::vector<double> weff(std::size_t(ord.n_terms) * C, 0.0);

      for (int t = 0; t < ord.n_terms; ++t) {
        const auto& tj = terms[t];
        vm[t] = tj.at("m").get<int>();
        const auto& idxs = tj.at("idx");
        vi0[t] = idxs.at(0).get<int>();
        if (ord.nu >= 2) vi1[t] = idxs.at(1).get<int>();
        if (ord.nu >= 3) vi2[t] = idxs.at(2).get<int>();
        const auto& ks = tj.at("k");
        const auto& us = tj.at("u");
        for (std::size_t j_k = 0; j_k < ks.size(); ++j_k) {
          const int k = ks[j_k].get<int>();
          const double u = us[j_k].get<double>();
          const double* wrow = wt.data.data() + std::size_t(k) * C;
          double* dst = weff.data() + std::size_t(t) * C;
          for (int c = 0; c < C; ++c) dst[c] += u * wrow[c];
        }
        (void)K;
      }

      const std::string pfx = label + ".l" + std::to_string(sc.l_out) + ".nu" + std::to_string(ord.nu);
      ord.m = upload_int1(pfx + ".m", vm);
      ord.i0 = upload_int1(pfx + ".i0", vi0);
      ord.i1 = upload_int1(pfx + ".i1", vi1);
      ord.i2 = upload_int1(pfx + ".i2", vi2);
      ord.w_eff = upload_net2(pfx + ".w", weff, ord.n_terms, C);
      sc.orders.push_back(std::move(ord));
    }
    pb.contractions.push_back(std::move(sc));
  }
  pb.linear = parse_linear(j.at("linear"), st, label + ".linear");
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
  m.r_max = j.at("r_max").get<double>();
  m.atomic_numbers = j.at("atomic_numbers").get<std::vector<int>>();
  m.num_elements = static_cast<int>(m.atomic_numbers.size());
  int max_z = 0;
  for (int z : m.atomic_numbers) max_z = std::max(max_z, z);
  m.z_to_species.assign(static_cast<std::size_t>(max_z + 1), -1);
  for (int i = 0; i < m.num_elements; ++i) m.z_to_species[m.atomic_numbers[i]] = i;

  m.num_interactions = j.at("num_interactions").get<int>();
  m.sh_lmax = j.at("sh_lmax").get<int>();
  m.scale = j.at("scale").get<double>();
  m.shift = j.at("shift").get<double>();

  const auto& e0t = st.at("atomic_energies");
  m.atomic_energies_h = e0t.data;
  m.atomic_energies = upload_real1("mp:e0", e0t.data);

  const auto& rj = j.at("radial");
  m.num_bessel = rj.at("num_bessel").get<int>();
  m.bessel_prefactor = rj.at("bessel_prefactor").get<double>();
  m.cutoff_p = rj.at("cutoff_p").get<int>();
  m.apply_cutoff = rj.at("apply_cutoff").get<bool>();
  m.bessel_weights = upload_real1("mp:bessel_w", st.at(rj.at("bessel_weights").get<std::string>()).data);

  // Node embedding lookup table
  auto ne_tbl = extract_species_table_host(j.at("node_embedding"), st, m.num_elements, m.node_emb_dim);
  m.node_emb_table = upload_net2("mp:node_emb", ne_tbl, m.num_elements, m.node_emb_dim);

  // Backbone layers
  for (int i = 0; i < m.num_interactions; ++i) {
    const auto& lj = j.at("layers").at(i);
    const auto& ij = lj.at("interaction");
    const std::string lp = "L" + std::to_string(i);
    InteractionLayer layer;
    layer.avg_num_neighbors = ij.at("avg_num_neighbors").get<double>();
    layer.alpha = ij.at("alpha").get<double>();
    layer.beta = ij.at("beta").get<double>();

    int emb_dim_s = 0, emb_dim_t = 0;
    auto src_emb = extract_species_table_host(ij.at("source_embedding"), st, m.num_elements, emb_dim_s);
    auto dst_emb = extract_species_table_host(ij.at("target_embedding"), st, m.num_elements, emb_dim_t);
    if (emb_dim_s != emb_dim_t) throw std::runtime_error("source/target embedding dim mismatch");

    layer.linear_up = parse_linear(ij.at("linear_up"), st, lp + ".lin_up");
    layer.skip_tp = parse_linear(ij.at("skip_tp"), st, lp + ".skip_tp");
    layer.linear_res = parse_linear(ij.at("linear_res"), st, lp + ".lin_res");
    layer.conv_tp = parse_conv_tp(ij.at("conv_tp"), lp + ".conv_tp");
    layer.conv_tp_weights = parse_factored_edge_mlp(
        ij.at("conv_tp_weights"), st, src_emb, dst_emb, m.num_elements, emb_dim_s, m.num_bessel,
        lp + ".tp_w");
    layer.density_fn = parse_factored_edge_mlp(
        ij.at("density_fn"), st, src_emb, dst_emb, m.num_elements, emb_dim_s, m.num_bessel,
        lp + ".dens");
    layer.linear_1 = parse_linear(ij.at("linear_1"), st, lp + ".lin1");
    layer.gate = parse_gate(ij.at("gate"));
    layer.linear_2 = parse_linear(ij.at("linear_2"), st, lp + ".lin2");

    layer.product = parse_product(lj.at("product"), st, lp + ".prod");
    layer.readout = parse_readout(lj.at("readout"), st, lp + ".ro");
    layer.lr_zero_charges = lj.at("lr_source").at("zero_charges").get<bool>();
    layer.lr_source = parse_linear(lj.at("lr_source").at("linear"), st, lp + ".lr_src");

    m.layers.push_back(std::move(layer));
  }

  // Polar parameters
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

}  // namespace mace_polar
