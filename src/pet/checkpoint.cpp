#include "pet/checkpoint.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace pet {

namespace {

template <class E>
E parse(const std::string& key, const std::string& s, std::initializer_list<std::pair<const char*, E>> names) {
  for (const auto& [n, e] : names)
    if (s == n) return e;
  throw std::runtime_error("checkpoint: unknown " + key + " '" + s + "'");
}

}  // namespace

Checkpoint::Checkpoint(const std::string& json_path, const std::string& safetensors_path)
    : weights(safetensors_path) {
  std::ifstream f(json_path);
  if (!f) throw std::runtime_error("checkpoint: cannot open '" + json_path + "'");
  nlohmann::json j;
  f >> j;

  const auto& h = j.at("hypers");
  Hypers& p = hypers;
  p.d_pet = h.at("d_pet");
  p.d_head = h.at("d_head");
  p.d_node = h.at("d_node");
  p.d_feedforward = h.at("d_feedforward");
  p.num_heads = h.at("num_heads");
  p.head_dim = h.at("head_dim");
  p.num_attention_layers = h.at("num_attention_layers");
  p.num_gnn_layers = h.at("num_gnn_layers");
  p.attention_temperature = h.at("attention_temperature");
  p.smooth_attention_cutoff = h.value("smooth_attention_cutoff", false);
  p.cutoff = h.at("cutoff");
  p.cutoff_width = h.at("cutoff_width");
  if (!h.at("num_neighbors_adaptive").is_null()) p.num_neighbors_adaptive = h.at("num_neighbors_adaptive");
  // Older checkpoints predate these keys: Grid, and one taper width.
  p.adaptive_cutoff_method = parse<AdaptiveCutoffMethod>(
      "adaptive_cutoff_method", h.value("adaptive_cutoff_method", "grid"),
      {{"grid", AdaptiveCutoffMethod::Grid}, {"solver", AdaptiveCutoffMethod::Solver}});
  p.cutoff_width_adaptive = h.value("cutoff_width_adaptive", p.cutoff_width);
  p.zbl = h.value("zbl", false);
  p.system_conditioning = h.value("system_conditioning", false);
  p.max_charge = h.value("max_charge", 10);
  p.max_spin_multiplicity = h.value("max_spin_multiplicity", 10);
  p.long_range_enabled = h.value("long_range_enabled", false);
  p.normalization = parse<Normalization>("normalization", h.at("normalization"),
                                         {{"RMSNorm", Normalization::RMSNorm}, {"LayerNorm", Normalization::LayerNorm}});
  p.activation = parse<Activation>("activation", h.at("activation"),
                                   {{"SwiGLU", Activation::SwiGLU}, {"SiLU", Activation::SiLU}});
  p.transformer_type = parse<TransformerType>("transformer_type", h.at("transformer_type"),
                                              {{"PreLN", TransformerType::PreLN}, {"PostLN", TransformerType::PostLN}});
  p.featurizer_type = parse<FeaturizerType>("featurizer_type", h.at("featurizer_type"),
                                            {{"feedforward", FeaturizerType::FeedForward},
                                             {"residual", FeaturizerType::Residual}});
  p.cutoff_function = parse<CutoffFunction>("cutoff_function", h.at("cutoff_function"),
                                            {{"Bump", CutoffFunction::Bump}, {"Cosine", CutoffFunction::Cosine}});
  // Feedforward reads out once, residual after every GNN layer.
  p.num_readout_layers =
      h.value("num_readout_layers", p.featurizer_type == FeaturizerType::FeedForward ? 1 : p.num_gnn_layers);

  energy_scale = j.at("energy_scale");
  n_species = j.at("n_species");
  length_unit = j.value("length_unit", "angstrom");
  energy_unit = j.value("energy_unit", "eV");
  species_to_index = j.at("species_to_index").get<std::vector<int>>();
  composition_energies = j.at("composition_energies").get<std::vector<double>>();
  if (j.contains("non_conservative")) {
    const auto& nc = j.at("non_conservative");
    if (nc.contains("force")) nc_force_scale = nc.at("force").at("scale").get<std::vector<double>>();
    if (nc.contains("stress")) nc_stress_scale = nc.at("stress").at("scale").get<std::vector<double>>();
    if (!nc_force_scale.empty() && nc_force_scale.size() != 1 && (int) nc_force_scale.size() != n_species)
      throw std::runtime_error("checkpoint: non-conservative force scale is neither one number nor one per species");
  }

  if (j.contains("uncertainty") && j.at("uncertainty").contains("energy")) {
    const auto& u = j.at("uncertainty").at("energy");
    llpr_features = u.at("features").get<int>();
    llpr_multiplier = u.at("multiplier").get<double>();
    llpr_ensemble = u.value("ensemble", 0);
  }

  if (p.long_range_enabled) throw std::runtime_error("checkpoint: long-range models not yet supported");
  if (p.zbl) throw std::runtime_error("checkpoint: ZBL term not yet supported");
}

}  // namespace pet
