// The feedforward featurizer (PreLN, RMSNorm, SwiGLU, expanded central token):
// one GNN layer forward and backward, and the whole evaluation.
//
// A GNN layer:
//   et        = compress(input_edge, geometry, species)          [E, D]
//   A blocks  of centre contraction, attention over each atom's tokens [node; et],
//             centre expansion + MLP, edge residual + MLP        -> node, out_edge
//   input_edge += out_edge + comb_mlp(layernorm([out_edge | out_edge reversed]))
// The backward walks the same steps in reverse, turning node_adj and edge_adj --
// the adjoints of a step's outputs -- into those of its inputs, in place: a
// residual connection is then just leaving the value where it is.
#include "ops.hpp"

#include <algorithm>

namespace pet {

namespace {

// Rows [r0, r1) of a row-major view, as a view of their own.
View2D rows(const View2D& v, int r0, int r1) {
  return View2D(v.data() + std::size_t(r0) * v.extent(1), r1 - r0, v.extent(1));
}

// f(r0, r1) over [0, R) in runs of at most C rows (all at once for C = 0).
template <class F>
void by_rows(int R, int C, F&& f) {
  if (C <= 0 || C >= R) return f(0, R);
  for (int r0 = 0; r0 < R; r0 += C) f(r0, std::min(R, r0 + C));
}

}  // namespace

void PetModel::ff_layer(const DeviceEdgeData& dev, const PackedEdges& pk, int L, View2D& node,
                        View2D input_edge, View2D cond, LayerSaves* sav, bool save_wide, View2D remote_in,
                        bool share) {
  const int N = dev.centres(), S = dev.max_neighbors + 1, E = pk.E;
  const int D = h_.d_pet, Dn = h_.d_node, A = h_.num_attention_layers;
  const bool save = sav != nullptr;
  const std::string g = "gnn_layers." + std::to_string(L), ls = std::to_string(L);
  auto off = pk.off, rev = pk.reverse;
  const Tokens tk{off, N, dev.edge_capacity};
  const int T = N + E;  // token rows (Tokens): the atoms', then the edges'
  const bool ln = h_.normalization == Normalization::LayerNorm;
  auto nweight = [&](const std::string& key) { return vec(key + ".weight"); };
  auto nbias = [&](const std::string& key) { return ln ? vec(key + ".bias") : View1D(); };
  if (save)
    for (auto* v : {&sav->tokens, &sav->qkv, &sav->node_new, &sav->tmp_center, &sav->eps, &sav->tmp_edge})
      v->assign(A, View2D());
  // A saved activation: named, per block, under the layer's tag.
  auto keep = [&](View2D& slot, const std::string& name, int a, int r, int c) {
    return slot = ws_.n2("s_" + name + (a < 0 ? "" : std::to_string(a)) + "_" + sav->tag, r, c);
  };
  Workspace::Scope layer_scope(ws_);
  const bool remote = dev.exchange != nullptr;  // every rank, rows or not: the exchange is collective
  // When saving, block 0's tokens [input_node ; et] are written in place by the
  // two GEMMs that make them, so its norm gathers nothing; and the combination
  // norm's input is kept as the last block's edge output alone (LayerSaves).
  const bool tok_in_place = save;
  const bool keep_out_edge = save && !remote && !sav->keep_concat;
  if (save) sav->out_edge_kept = keep_out_edge;
  View2D tok0 = tok_in_place ? keep(sav->tokens[0], "tok", 0, T, D) : View2D();

  View2D cpre = ws_.tmp(E, D), et = tok_in_place ? View2D(tok0.data() + std::size_t(N) * D, E, D) : ws_.tmp(E, D);
  compress_fwd(cpre, save ? keep(sav->cpre, "cpre", -1, E, D) : View2D(), compress_fold(L), input_edge, pk);
  linear(et, cpre, mat(g + ".compress.2.weight"), vec(g + ".compress.2.bias"));

  View2D node_cur = node, edge_cur = et;
  for (int a = 0; a < A; ++a) {
    const std::string tl = g + ".trans.layers." + std::to_string(a);
    const std::string key = "attn_" + (save ? sav->tag : ls) + "_" + std::to_string(a);
    // The node output leaves the layer, so it is named: two names, alternating
    // block to block. The edge output lives in the layer's scope, but for the
    // last block's when it is kept for the combination norm's backward.
    View2D node_next = ws_.n2("node_new_" + std::to_string((L * A + a) % 2), N, Dn);
    View2D edge_next = keep_out_edge && a == A - 1 ? keep(sav->out_edge, "oe", -1, E, D) : ws_.tmp(E, D);
    Workspace::Scope block_scope(ws_);
    const bool in_place = tok_in_place && a == 0;

    View2D input_node = in_place ? View2D(tok0.data(), N, D) : ws_.tmp(N, D);
    linear(input_node, node_cur, mat(tl + ".center_contraction.weight"), vec(tl + ".center_contraction.bias"));

    // Attention over the tokens [input_node ; edge_cur], gathered as the norm
    // reads them (into attn_in itself when tokens are not kept). Its output's
    // atom rows go to the centre expansion, and its edge rows onto the edge
    // residual, eps = attn + edge_in, gathered as eps's norm reads them. The
    // block's edge output is eps + mlp(norm(eps)), accumulated onto a copy of
    // eps -- or, when nothing is saved, onto eps itself. On AMD CDNA with
    // RMSNorm, the norm writes only a per-row inv_rms and the immediately
    // following GEMM scales on load via RmsNormRows, saving a full [T, D] and
    // [E, D] DRAM write/read trip.
    View2D eps = save ? keep(sav->eps[a], "eps", a, E, D) : edge_next;
    View2D tokens_saved = in_place ? tok0 : save ? keep(sav->tokens[a], "tok", a, T, D) : View2D();
    const WeightRef w_qkv = mat(tl + ".attention.input_linear.weight");
    const View1D b_qkv = vec(tl + ".attention.input_linear.bias");
    const View1D nw_attn = nweight(tl + ".norm_attention");
    const WeightRef w_emlp_in = mat(tl + ".mlp.w_in.weight");
    const View1D b_emlp_in = vec(tl + ".mlp.w_in.bias");
    const View1D nw_mlp = nweight(tl + ".norm_mlp");
    const bool fuse_tok =
        !ln && save && save_wide && !w_qkv.split && rmsnorm_gemm_ready(tokens_saved, w_qkv.v, nw_attn, b_qkv);
    const bool fuse_eps = !ln && save && save_wide && h_.activation == Activation::SwiGLU && !w_emlp_in.split &&
                          rmsnorm_gemm_ready(eps, w_emlp_in.v, nw_mlp, b_emlp_in);
    View2D normed = (!fuse_tok || !fuse_eps) ? ws_.tmp(T, D) : View2D();
    View2D edge_norm = !fuse_eps ? View2D(normed.data(), E, D) : View2D();
    View1D eps_inv = fuse_eps ? ws_.tmp1(E) : View1D();
    View2D node_exp = ws_.tmp(N, Dn);
    {
      Workspace::Scope attn_scope(ws_);
      View2D attn_out = ws_.tmp(T, D);
      {
        Workspace::Scope qkv_scope(ws_);
        if (fuse_tok) {
          View2D tokens = tokens_saved;
          View1D tok_inv = ws_.tmp1(T);
          if (in_place)
            norm_rows_inv("norm_tok", tok_inv, tokens, KOKKOS_LAMBDA(int, int){});
          else
            norm_rows_inv("norm_tok", tok_inv, tokens,
                          KOKKOS_LAMBDA(int row, int d) { return row < N ? input_node(row, d) : edge_cur(row - N, d); });
          View2D qkv = keep(sav->qkv[a], "qkv", a, T, 3 * D);
          linear_rmsnorm_fused(qkv, tokens, tok_inv, nw_attn, w_qkv.v, b_qkv);
          attention(ws_, key, attn_out, qkv, dev.cf_seq, mat(tl + ".attention.output_linear.weight"),
                    vec(tl + ".attention.output_linear.bias"), tk, S, h_.num_heads, h_.head_dim,
                    h_.attention_temperature, save, h_.smooth_attention_cutoff);
        } else {
          View2D attn_in = normed;
          View2D tokens = save ? tokens_saved : attn_in;
          if (in_place)
            norm_rows("norm_tok", attn_in, tokens, nw_attn, nbias(tl + ".norm_attention"), KOKKOS_LAMBDA(int, int){});
          else
            norm_rows("norm_tok", attn_in, tokens, nw_attn, nbias(tl + ".norm_attention"),
                      KOKKOS_LAMBDA(int row, int d) { return row < N ? input_node(row, d) : edge_cur(row - N, d); });
          // Not kept: under Wide and Layers, made a run of atoms at a time.
          const bool chunked = !(save && save_wide) && chunk_rows_ > 0 && !h_.smooth_attention_cutoff &&
                               attention_chunked(
                                   ws_, key, attn_out,
                                   [&](View2D q, int r0, int r1) { linear(q, rows(attn_in, r0, r1), w_qkv, b_qkv); },
                                   dev.cf_seq, mat(tl + ".attention.output_linear.weight"),
                                   vec(tl + ".attention.output_linear.bias"), tk, S, h_.num_heads, h_.head_dim,
                                   h_.attention_temperature, save, chunk_rows_);
          if (!chunked) {
            View2D qkv = save && save_wide ? keep(sav->qkv[a], "qkv", a, T, 3 * D) : ws_.tmp(T, 3 * D);
            linear(qkv, attn_in, w_qkv, b_qkv);
            attention(ws_, key, attn_out, qkv, dev.cf_seq, mat(tl + ".attention.output_linear.weight"),
                      vec(tl + ".attention.output_linear.bias"), tk, S, h_.num_heads, h_.head_dim,
                      h_.attention_temperature, save, h_.smooth_attention_cutoff);
          }
        }
      }
      linear(node_exp, View2D(attn_out.data(), N, D), mat(tl + ".center_expansion.weight"),
             vec(tl + ".center_expansion.bias"));
      if (fuse_eps) {
        norm_rows_inv("norm_eps", eps_inv, eps, KOKKOS_LAMBDA(int k, int d) {
          const Net v = (k < off(N) ? attn_out(N + k, d) : Net(0)) + edge_cur(k, d);
          edge_next(k, d) = v;
          return v;
        });
      } else {
        norm_rows("norm_eps", edge_norm, eps, nw_mlp, nbias(tl + ".norm_mlp"),
                  KOKKOS_LAMBDA(int k, int d) {  // a capacity's dead rows: no atom's, no attention
                    const Net v = (k < off(N) ? attn_out(N + k, d) : Net(0)) + edge_cur(k, d);
                    if (save) edge_next(k, d) = v;
                    return v;
                  });
      }
    }

    // The node side the same way: node_res = node_in + expansion(atom row), the
    // block's node output node_res + mlp(norm(node_res)).
    View2D node_res = save ? keep(sav->node_new[a], "nn", a, N, Dn) : node_next;
    const int cw = ffn_pre_width(tl + ".center_mlp"), ew = ffn_pre_width(tl + ".mlp");
    View2D node_norm = ws_.tmp(N, Dn);
    norm_rows("norm_nres", node_norm, node_res, nweight(tl + ".norm_center_features"),
              nbias(tl + ".norm_center_features"), KOKKOS_LAMBDA(int n, int d) {
                const Net v = node_cur(n, d) + node_exp(n, d);
                if (save) node_next(n, d) = v;
                return v;
              });
    View2D pre_center = save ? keep(sav->tmp_center[a], "tc", a, N, cw) : ws_.tmp(N, cw);
    feedforward(node_next, node_norm, tl + ".center_mlp", pre_center, save, 1);
    if (fuse_eps) {
      Workspace::Scope mlp_scope(ws_);
      View2D pre = keep(sav->tmp_edge[a], "te", a, E, ew);
      View2D h = ws_.tmp(E, ew / 2);
      swiglu_in_rmsnorm_fused(pre, h, eps, eps_inv, nw_mlp, w_emlp_in.v, b_emlp_in);
      linear(edge_next, h, mat(tl + ".mlp.w_out.weight"), vec(tl + ".mlp.w_out.bias"), 1);
    } else if (save && save_wide) {
      Workspace::Scope mlp_scope(ws_);
      feedforward(edge_next, edge_norm, tl + ".mlp", keep(sav->tmp_edge[a], "te", a, E, ew), save, 1);
    } else {  // the pre-activation is scratch: a chunk of rows at a time under Wide and Layers
      by_rows(E, chunk_rows_, [&](int r0, int r1) {
        Workspace::Scope mlp_scope(ws_);
        feedforward(rows(edge_next, r0, r1), rows(edge_norm, r0, r1), tl + ".mlp", ws_.tmp(r1 - r0, ew), save, 1);
      });
    }
    node_cur = node_next;
    edge_cur = edge_next;
  }

  if (cond.extent(0) == (std::size_t) N)
    Kokkos::parallel_for(
        "cond_add", RangePolicy(0, N * Dn), KOKKOS_LAMBDA(int i) { node_cur(i / Dn, i % Dn) += cond(i / Dn, i % Dn); });
  node = node_cur;

  // input_edge += out_edge + comb_mlp(layernorm(concat)), concat = [out_edge |
  // out_edge of the reverse edge]; the MLP's last linear accumulates onto it. An
  // edge to a ghost reads its reverse from the rank owning the ghost.
  const View2D out_edge = edge_cur;
  auto ro = pk.remote_of, lp = pk.live_packed;
  if (remote && share) {
    View2D out = ws_.tmp(pk.n_live, D);
    Kokkos::parallel_for(
        "remote_rows", RangePolicy(0, pk.n_live * D), KOKKOS_LAMBDA(int i) {
          const int k = lp(i / D);  // -1: a capacity's padding
          out(i / D, i % D) = k >= 0 ? out_edge(k, i % D) : Net(0);
        });
    dev.exchange->edges(out, remote_in);
  }
  // The concat is gathered as its norm reads it (into the norm's output itself
  // when it is not kept), adding out_edge onto input_edge on the way.
  View2D comb_norm = ws_.tmp(E, 2 * D), cph = ws_.tmp(E, 2 * D);
  View2D concat = save && !keep_out_edge ? keep(sav->concat, "cc", -1, E, 2 * D) : comb_norm;
  norm_rows("norm_cat", comb_norm, concat, vec("combination_norms." + ls + ".weight"),
            vec("combination_norms." + ls + ".bias"), KOKKOS_LAMBDA(int k, int d) {
              if (d < D) {
                const Net v = out_edge(k, d);
                input_edge(k, d) += v;
                return v;
              }
              const int r = rev(k), c = d - D;
              return r >= 0 ? out_edge(r, c) : remote && ro(k) >= 0 ? remote_in(ro(k), c) : Net(0);
            });
  linear_silu(cph, save ? keep(sav->cph, "cph", -1, E, 2 * D) : View2D(), comb_norm,
              mat("combination_mlps." + ls + ".0.weight"), vec("combination_mlps." + ls + ".0.bias"));
  linear(input_edge, cph, mat("combination_mlps." + ls + ".2.weight"), vec("combination_mlps." + ls + ".2.bias"), 1);
}

void PetModel::ff_layer_bwd(const DeviceEdgeData& dev, const PackedEdges& pk, int L, const LayerSaves& sav,
                            bool kept_wide, View2D node_adj, View2D input_edge_adj, View2D x4_adj,
                            View2D cf_seq_adj) {
  const int N = dev.centres(), S = dev.max_neighbors + 1, E = pk.E;
  const int D = h_.d_pet, Dn = h_.d_node, A = h_.num_attention_layers;
  const std::string g = "gnn_layers." + std::to_string(L), ls = std::to_string(L);
  auto off = pk.off, rev = pk.reverse;
  const Tokens tk{off, N, dev.edge_capacity};
  const int T = N + E;
  // lin(norm(in)): a wide activation the forward did not keep, by the forward's
  // own route.
  auto rebuild = [&](View2D in, const std::string& norm_key, const std::string& lin, bool swiglu_pre) {
    View2D x = ws_.tmp(in.extent(0), in.extent(1));
    norm(x, in, norm_key);
    View2D out = ws_.tmp(in.extent(0), mat(lin + ".weight").extent(0));
    if (swiglu_pre) swiglu_in(out, {}, x, mat(lin + ".weight"), vec(lin + ".bias"));
    else linear(out, x, mat(lin + ".weight"), vec(lin + ".bias"));
    return out;
  };
  Workspace::Scope layer_scope(ws_);
  // edge_adj is the edge rows of the attention output's adjoint (Tokens), so
  // the attention reads it where it is -- unless a capacity's dead rows, which
  // the attention must see as zeros, are among them.
  const bool alias_ao = !tk.dead;
  View2D tok_adj = alias_ao ? ws_.tmp(T, D) : View2D();
  View2D edge_adj = alias_ao ? View2D(tok_adj.data() + std::size_t(N) * D, E, D) : ws_.tmp(E, D);

  // The combination MLP. input_edge_adj passes through to the layer's input
  // unchanged, and out_edge gathers its own concat slot and its reverse's.
  if (sav.out_edge_kept) {  // kept as out_edge: the norm and the gather in one pass
    Workspace::Scope scope(ws_);
    View2D cph_adj = ws_.tmp(E, 2 * D), cnorm_adj = ws_.tmp(E, 2 * D);
    linear_silu_bwd(cph_adj, input_edge_adj, mat("combination_mlps." + ls + ".2.weight"), sav.cph);
    linear_bwd(cnorm_adj, cph_adj, mat("combination_mlps." + ls + ".0.weight"), 0);
    concat_norm_bwd(edge_adj, cnorm_adj, sav.out_edge, vec("combination_norms." + ls + ".weight"), true,
                    input_edge_adj, rev);
  } else {
    Workspace::Scope scope(ws_);
    View2D cph_adj = ws_.tmp(E, 2 * D), cnorm_adj = ws_.tmp(E, 2 * D), concat_adj = ws_.tmp(E, 2 * D);
    linear_silu_bwd(cph_adj, input_edge_adj, mat("combination_mlps." + ls + ".2.weight"), sav.cph);
    linear_bwd(cnorm_adj, cph_adj, mat("combination_mlps." + ls + ".0.weight"), 0);
    pet::norm_bwd(concat_adj, cnorm_adj, sav.concat, vec("combination_norms." + ls + ".weight"), true, false);
    // An edge to a ghost: its partner's rank has the adjoint of this edge's row,
    // and wants the adjoint of the row this edge read.
    const bool remote = dev.exchange != nullptr;
    auto ro = pk.remote_of, lp = pk.live_packed;
    View2D remote_adj = ws_.tmp(remote ? pk.n_live : 0, D);
    if (remote) {
      View2D out = ws_.tmp(pk.n_live, D);
      Kokkos::parallel_for(
          "remote_adj", RangePolicy(0, pk.n_live * D),
          KOKKOS_LAMBDA(int i) {
            const int k = lp(i / D);
            out(i / D, i % D) = k >= 0 ? concat_adj(k, D + i % D) : Net(0);
          });
      dev.exchange->edges(out, remote_adj);
    }
    Kokkos::parallel_for(
        "bw_concat", RangePolicy(0, E * D), KOKKOS_LAMBDA(int i) {
          const int k = i / D, d = i % D, r = rev(k);
          const Net back = r >= 0 ? concat_adj(r, D + d) : remote && ro(k) >= 0 ? remote_adj(ro(k), d) : Net(0);
          edge_adj(k, d) = input_edge_adj(k, d) + concat_adj(k, d) + back;
        });
  }

  for (int a = A - 1; a >= 0; --a) {
    const std::string tl = g + ".trans.layers." + std::to_string(a);
    const std::string key = "attn_" + sav.tag + "_" + std::to_string(a);
    // The two MLPs: afterwards edge_adj and node_adj are eps's and node_res's.
    {
      Workspace::Scope scope(ws_);
      if (kept_wide) {
        View2D enorm_adj = ws_.tmp(E, D);
        feedforward_bwd(enorm_adj, edge_adj, tl + ".mlp", sav.tmp_edge[a], 0);
        norm_bwd(edge_adj, enorm_adj, sav.eps[a], tl + ".norm_mlp");
      } else {  // the pre-activation rebuilt, a chunk of rows at a time under Wide and Layers
        by_rows(E, chunk_rows_, [&](int r0, int r1) {
          Workspace::Scope chunk(ws_);
          const View2D eps = rows(sav.eps[a], r0, r1), adj = rows(edge_adj, r0, r1), enorm_adj = ws_.tmp(r1 - r0, D);
          feedforward_bwd(enorm_adj, adj, tl + ".mlp", rebuild(eps, tl + ".norm_mlp", tl + ".mlp.w_in", true), 0);
          norm_bwd(adj, enorm_adj, eps, tl + ".norm_mlp");
        });
      }
      View2D cnorm_adj = ws_.tmp(N, Dn);
      feedforward_bwd(cnorm_adj, node_adj, tl + ".center_mlp", sav.tmp_center[a], 0);
      norm_bwd(node_adj, cnorm_adj, sav.node_new[a], tl + ".norm_center_features");
    }
    Workspace::Scope block_scope(ws_);

    // Attention: its output's adjoint is the expansion's input adjoint on the
    // central row and eps's on the edge rows. Its input's, through the norm, goes
    // where the tokens came from: edge rows onto edge_in's residual share, the
    // central row back through the contraction onto node_in's.
    View2D input_node_adj = ws_.tmp(N, D);
    {
      Workspace::Scope scope(ws_);
      View2D attn_out_adj = alias_ao ? tok_adj : ws_.tmp(T, D), attn_in_adj = ws_.tmp(T, D);
      linear_bwd(View2D(attn_out_adj.data(), N, D), node_adj, mat(tl + ".center_expansion.weight"), 0);
      if (!alias_ao)
        Kokkos::parallel_for(
            "bw_ao", RangePolicy(0, E * D), KOKKOS_LAMBDA(int i) {
              const int k = i / D, d = i % D;
              attn_out_adj(N + k, d) = k < off(N) ? edge_adj(k, d) : Net(0);
            });
      const WeightRef w_in = mat(tl + ".attention.input_linear.weight");
      const View1D b_in = vec(tl + ".attention.input_linear.bias");
      const View2D tokens = sav.tokens[a];
      // Not kept: under Wide and Layers, rebuilt a run of atoms at a time.
      const bool chunked = !kept_wide && chunk_rows_ > 0 && !h_.smooth_attention_cutoff &&
                           attention_bwd_chunked(
                               ws_, key, attn_in_adj, cf_seq_adj, attn_out_adj,
                               [&](View2D q, int r0, int r1) {
                                 Workspace::Scope s(ws_);
                                 View2D x = ws_.tmp(r1 - r0, D);
                                 norm(x, rows(tokens, r0, r1), tl + ".norm_attention");
                                 linear(q, x, w_in, b_in);
                               },
                               dev.cf_seq, w_in, mat(tl + ".attention.output_linear.weight"), tk, S, h_.num_heads,
                               h_.head_dim, h_.attention_temperature, 0, chunk_rows_);
      if (!chunked)
        attention_bwd(ws_, key, attn_in_adj, cf_seq_adj, attn_out_adj,
                      kept_wide ? sav.qkv[a]
                                : rebuild(sav.tokens[a], tl + ".norm_attention", tl + ".attention.input_linear", false),
                      dev.cf_seq, w_in, mat(tl + ".attention.output_linear.weight"), tk, S, h_.num_heads, h_.head_dim,
                      h_.attention_temperature, 0, h_.smooth_attention_cutoff);
      norm_rows_bwd("norm_tok_bwd", attn_in_adj, sav.tokens[a], vec(tl + ".norm_attention.weight"),
                    h_.normalization == Normalization::LayerNorm, KOKKOS_LAMBDA(int row, int d, Net g) {
                      if (row < N) input_node_adj(row, d) = g;
                      else if (row - N < off(N)) edge_adj(row - N, d) += g;  // not a capacity's dead row
                    });
    }
    linear_bwd(node_adj, input_node_adj, mat(tl + ".center_contraction.weight"));
  }

  // edge_adj is now et's.
  View2D cpre_adj = ws_.tmp(E, D);
  compress_bwd(cpre_adj, edge_adj, mat(g + ".compress.2.weight"), sav.cpre, compress_fold(L), x4_adj, input_edge_adj);
}

DeviceOut PetModel::ff_pass(const DeviceEdgeData& dev, bool grad) {
  // The non-conservative heads read forces and virial off the forward alone.
  const bool nc = grad && nc_;
  grad = grad && !nc_;
  const int N = dev.centres(), S = dev.max_neighbors + 1;  // the model's rows
  const int D = h_.d_pet, Dn = h_.d_node, G = h_.num_gnn_layers;
  Workspace::Scope scope(ws_);
  // Every buffer's first writer overwrites it; the few accumulators are zeroed
  // where they are taken.
  ws_.set_zero(false);

  const PackedEdges pk = pack_edges(dev);
  const int E = pk.E;
  View2D node = ws_.n2("node", N, Dn), input_edge = ws_.n2("input_edge", E, D);
  gather(node, mat("node_embedders.0.weight").v, dev.species);
  gather(input_edge, mat("edge_embedder.weight").v, pk.species);
  const View2D cond = conditioning(dev);

  // What the backward will have: every layer's saves; the same without the two
  // widest (rebuilt when needed); or only each layer's inputs, the backward then
  // re-running one layer's forward at a time.
  const Recompute rc = recompute_tier(N, S, E);
  const bool keep_wide = rc == Recompute::Never, ckpt = grad && rc == Recompute::Layers;
  // Under Wide and Layers the edge MLP's pre-activation and the attention's qkv
  // are scratch, made (and in the backward remade) a chunk of rows -- of atoms,
  // for the attention -- at a time, so the widest of the temporaries are a
  // chunk's. The GEMMs are batch invariant, so the bits are those of the whole
  // at once (the tiers agree to the bit).
  struct Reset {
    int& v;
    ~Reset() { v = 0; }
  } reset{chunk_rows_};
  chunk_rows_ = rc != Recompute::Never && batch_invariant_gemms() ? edge_chunk_rows(E) : 0;
  check_index_range(dev.centres(), dev.max_neighbors, E, chunk_rows_);
  std::vector<LayerSaves> sav(grad && !ckpt ? G : 0);
  std::vector<std::pair<View2D, View2D>> inputs(ckpt ? G : 0);
  // Over several ranks, each layer's rows from the partners' ranks, kept so a
  // recompute need not ask again.
  std::vector<View2D> remote_in(dev.exchange ? G : 0);
  for (int L = 0; L < (int) remote_in.size(); ++L) remote_in[L] = ws_.n2("remote_in_" + std::to_string(L), pk.n_live, D);
  for (int L = 0; L < G; ++L) {
    if (ckpt) {
      inputs[L] = {ws_.n2("ck_node_" + std::to_string(L), N, Dn), ws_.n2("ck_ie_" + std::to_string(L), E, D)};
      copy(inputs[L].first, node);
      copy(inputs[L].second, input_edge);
    }
    if (!sav.empty()) sav[L].tag = std::to_string(L);
    ff_layer(dev, pk, L, node, input_edge, cond, sav.empty() ? nullptr : &sav[L], grad && keep_wide,
             remote_in.empty() ? View2D() : remote_in[L], true);
  }

  View1D net = ws_.n1("per_atom_net", N);
  ReadoutSaves rs;
  const View2D ll = ll_features(N, "");
  readout({node}, {input_edge}, View2D(net.data(), N, 1), pk, grad ? &rs : nullptr, "", "energy", ll);
  RView1D per_atom = ws_.r1("per_atom", dev.n_atoms);  // every atom's, 0 past n_local
  assemble_energy(per_atom, net, dev.species, comp_view_, energy_scale_, pk.n_local);
  const Uncertainty uq = uq_ ? energy_uncertainty(dev, pk, ll, per_atom, "") : Uncertainty{};
  if (nc) {
    DeviceOut o = nc_outputs(dev, pk, {node}, {input_edge}, per_atom, "");
    o.uq = uq;
    return o;
  }
  if (!grad) return {per_atom, {}, {}, {}, uq};

  View2D x4_adj = ws_.n2("x4_adj", E, 4), cf_seq_adj = ws_.n2("cf_seq_adj", N, S);
  Kokkos::deep_copy(ExecSpace(), x4_adj, Net(0));
  Kokkos::deep_copy(ExecSpace(), cf_seq_adj, Net(0));
  View2D node_adj = ws_.n2("node_adj", N, Dn), input_edge_adj = ws_.n2("ie_adj", E, D);
  View1D cutoff_adj = ws_.n1("cutoff_adj", E);
  readout_bwd(rs, 0, pk, N, node_adj, input_edge_adj, cutoff_adj, false);
  for (int L = G - 1; L >= 0; --L) {
    Workspace::Scope layer_scope(ws_);
    LayerSaves one;
    if (ckpt) {
      View2D n = ws_.tmp(N, Dn), ie = ws_.tmp(E, D);
      copy(n, inputs[L].first);
      copy(ie, inputs[L].second);
      one.tag = "c";  // one shared set of saves
      ff_layer(dev, pk, L, n, ie, cond, &one, false, remote_in.empty() ? View2D() : remote_in[L], false);
    }
    ff_layer_bwd(dev, pk, L, ckpt ? one : sav[L], keep_wide, node_adj, input_edge_adj, x4_adj, cf_seq_adj);
  }

  DeviceOut out{per_atom, {}, {}, {}, uq};
  forces_and_virial(ws_, dev, pk, h_, probes_, n_probes_, energy_scale_, x4_adj, cutoff_adj, cf_seq_adj,
                    out.forces, out.vir9, out.edge_grad);
  return out;
}

}  // namespace pet
