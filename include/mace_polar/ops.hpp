#pragma once

#include <string>
#include <vector>

#include "mace_polar/kokkos.hpp"
#include "mace_polar/model.hpp"

namespace mace_polar {

// --- Equivariant Linear (ir_mul IrrepTensor) ---------------------------------
void equiv_linear_fwd(IrrepTensor& out, const IrrepTensor& in, const EquivLinear& lin,
                      bool accumulate = false);

void equiv_linear_bwd(IrrepTensor& d_in, const IrrepTensor& d_out, const EquivLinear& lin,
                      bool accumulate = false);

// --- RadialMLP & FactoredEdgeMLP (Linear / LayerNorm / SiLU) -----------------
struct MLPCache {
  std::vector<View2D> pre_acts;   // saved input to each LayerNorm / SiLU
  std::vector<View1D> ln_mean;    // saved LayerNorm mean [N]
  std::vector<View1D> ln_invstd;  // saved LayerNorm inv_std [N]
};

View2D radial_mlp_fwd(Workspace& ws, const std::string& pfx, View2D x, const RadialMLP& mlp,
                      MLPCache* cache = nullptr);

View2D radial_mlp_bwd(Workspace& ws, const std::string& pfx, View2D d_out, const RadialMLP& mlp,
                      const MLPCache& cache);

View2D factored_edge_mlp_fwd(Workspace& ws, const std::string& pfx, View2D bessel,
                             IView1D edge_src, IView1D edge_dst, IView1D species,
                             const FactoredEdgeMLP& mlp, MLPCache* cache = nullptr);

// Returns d_bessel [E, num_bessel]
View2D factored_edge_mlp_bwd(Workspace& ws, const std::string& pfx, View2D d_out,
                             const FactoredEdgeMLP& mlp, const MLPCache& cache);

// --- Equivariant Gate --------------------------------------------------------
void gate_fwd(IrrepTensor& out, const IrrepTensor& in, const GateSpec& g);

void gate_bwd(IrrepTensor& d_in, const IrrepTensor& d_out, const IrrepTensor& in,
              const GateSpec& g);

// --- SparseUvuTensorProduct (Dot: l x l -> 0, Scale: l x 0 -> l) -------------
void sparse_uvu_tp_fwd(Workspace& ws, const std::string& pfx, IrrepTensor& out,
                       const IrrepTensor& in1, const IrrepTensor& in2, const SparseUvuTP& tp);

void sparse_uvu_tp_bwd(Workspace& ws, const std::string& pfx, IrrepTensor& d_in1,
                       IrrepTensor& d_in2, const IrrepTensor& d_out, const IrrepTensor& in1,
                       const IrrepTensor& in2, const SparseUvuTP& tp,
                       bool acc_in1 = false, bool acc_in2 = false);

// --- ReadoutBlock (Linear, NonLinear, NonLinearBias, GeneralNonLinearBias) ---
struct ReadoutCache {
  IrrepTensor h1;
  IrrepTensor a1;
  IrrepTensor h2;
  IrrepTensor a2;
};

IrrepTensor readout_fwd(Workspace& ws, const std::string& pfx, const IrrepTensor& in,
                        const ReadoutBlock& ro, ReadoutCache* cache = nullptr);

void readout_bwd(Workspace& ws, const std::string& pfx, IrrepTensor& d_in,
                 const IrrepTensor& d_out, const ReadoutBlock& ro, const ReadoutCache& cache,
                 bool accumulate = false);

// --- Edge Convolution Tensor Product + Scatter to Receivers (Zero-Atomic CSR) -
// msg[dst] = sum_{e -> dst} conv_tp(node_up[src(e)], sh[e], tp_w[e])
void conv_tp_scatter_fwd(IrrepTensor& msg, const IrrepTensor& node_up, View2D sh, View2D tp_w,
                         IView1D edge_src, IView1D dst_offsets, IView1D dst_edges,
                         const ConvTP& tp);

// VJP of conv_tp_scatter_fwd (Zero-Atomic CSR for d_node_up via src_offsets!):
void conv_tp_scatter_bwd(IrrepTensor& d_node_up, View2D d_sh, View2D d_tp_w,
                         const IrrepTensor& d_msg, const IrrepTensor& node_up, View2D sh,
                         View2D tp_w, IView1D edge_src, IView1D edge_dst, IView1D src_offsets,
                         const ConvTP& tp);

// --- Symmetric Contraction (Agnostic, nu = 1..3) -----------------------------
// Input: message IrrepTensor with groups l = 0, 1, ..., lmax (same channel count C).
// Output: IrrepTensor matching product.irreps_out (one group per l_out).
void sym_contraction_fwd(IrrepTensor& out, const IrrepTensor& msg, const ProductBasisBlock& pb);

void sym_contraction_bwd(IrrepTensor& d_msg, const IrrepTensor& d_out, const IrrepTensor& msg,
                         const ProductBasisBlock& pb);

// --- Utility elementwise helpers ---------------------------------------------
void add_irrep_tensors(IrrepTensor& dst, const IrrepTensor& src);

}  // namespace mace_polar
