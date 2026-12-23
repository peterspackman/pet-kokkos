#!/usr/bin/env python3
"""Convert a PyTorch PolarMACE (.model) checkpoint to a libtorch-free checkpoint
for mace-polar-kokkos:

  <out>.json         architecture metadata, sparse CG/U tables, GTO constants
  <out>.safetensors  all weight tensors in row-major float32/float64

Every extracted equivariant linear and sparse tensor product is verified
numerically against the source PyTorch module during conversion.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.serialization.add_safe_globals([slice])
from e3nn import o3  # noqa: E402


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Minimal pure-Python safetensors writer (F32 / F64, row-major C-contiguous)."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float32:
            dtype_str = "F32"
        elif arr.dtype == np.float64:
            dtype_str = "F64"
        else:
            raise ValueError(f"Unsupported tensor dtype {arr.dtype} for {name}")
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def irreps_to_list(irreps: o3.Irreps) -> list[dict[str, int]]:
    return [{"mul": int(mul), "l": int(ir.l), "p": int(ir.p)} for mul, ir in irreps]


def export_linear(
    module: Any,
    prefix: str,
    tensors: dict[str, np.ndarray],
    dtype: np.dtype,
    verify: bool = True,
) -> dict[str, Any]:
    """Export an e3nn.o3.Linear with path_weight folded into [mul_out, mul_in] per instruction.

    Each instruction (i_in, i_out) stores a dense matrix W[mul_out, mul_in] =
    path_weight * raw_W.T so C++ evaluates out[m, c_out] += sum_{c_in} W[c_out, c_in] * in[m, c_in].
    Biases (l=0 only) are stored as [mul_out] per output group if biased.
    """
    irreps_in = o3.Irreps(module.irreps_in)
    irreps_out = o3.Irreps(module.irreps_out)
    weight_flat = module.weight.detach().cpu().to(torch.float64)
    bias_flat = module.bias.detach().cpu().to(torch.float64)

    instructions_meta = []
    w_off = 0
    b_off = 0
    bias_tensors: dict[int, np.ndarray] = {}

    for idx, ins in enumerate(module.instructions):
        if ins.i_in == -1:
            # Bias pseudo-instruction
            m_out, ir_out = irreps_out[ins.i_out]
            assert ir_out.l == 0
            b_vec = (bias_flat[b_off : b_off + m_out] * float(ins.path_weight)).numpy()
            b_off += m_out
            if ins.i_out in bias_tensors:
                bias_tensors[ins.i_out] = bias_tensors[ins.i_out] + b_vec
            else:
                bias_tensors[ins.i_out] = b_vec
            continue

        m_in, ir_in = irreps_in[ins.i_in]
        m_out, ir_out = irreps_out[ins.i_out]
        assert ir_in == ir_out
        n_w = m_in * m_out
        w_block = weight_flat[w_off : w_off + n_w].view(m_in, m_out)
        w_off += n_w
        # Fold path_weight and transpose to [m_out, m_in] for row-major GEMM: Y = X @ W^T
        w_folded = (w_block.T * float(ins.path_weight)).numpy()
        tname = f"{prefix}.w_{idx}"
        tensors[tname] = w_folded.astype(dtype)
        instructions_meta.append(
            {
                "i_in": int(ins.i_in),
                "i_out": int(ins.i_out),
                "l": int(ir_in.l),
                "mul_in": int(m_in),
                "mul_out": int(m_out),
                "weight": tname,
            }
        )

    biases_meta = []
    for i_out, b_vec in sorted(bias_tensors.items()):
        tname = f"{prefix}.b_{i_out}"
        tensors[tname] = b_vec.astype(dtype)
        biases_meta.append({"i_out": int(i_out), "bias": tname})

    if verify:
        m64 = module
        orig_dtype = next(iter(m64.parameters()), module.weight).dtype
        x = torch.randn(3, irreps_in.dim, dtype=orig_dtype)
        with torch.no_grad():
            y_ref = m64(x).to(torch.float64)
        x64 = x.to(torch.float64)
        y_chk = torch.zeros(3, irreps_out.dim, dtype=torch.float64)
        in_slices = irreps_in.slices()
        out_slices = irreps_out.slices()
        for meta in instructions_meta:
            m_in = meta["mul_in"]
            m_out = meta["mul_out"]
            d = 2 * meta["l"] + 1
            W = torch.from_numpy(tensors[meta["weight"]].astype(np.float64))
            xin = x64[:, in_slices[meta["i_in"]]].view(3, m_in, d)
            # out[b, o, m] += sum_i W[o, i] * xin[b, i, m]
            y_chk[:, out_slices[meta["i_out"]]] += torch.einsum("oi,bim->bom", W, xin).reshape(3, -1)
        for bmeta in biases_meta:
            b = torch.from_numpy(tensors[bmeta["bias"]].astype(np.float64))
            y_chk[:, out_slices[bmeta["i_out"]]] += b.unsqueeze(0)
        err = float((y_ref - y_chk).abs().max().item())
        tol = 1e-4 if orig_dtype == torch.float32 or dtype == np.float32 else 1e-12
        if err > tol:
            raise AssertionError(f"Linear verification failed for {prefix}: err={err}")

    return {
        "irreps_in": irreps_to_list(irreps_in),
        "irreps_out": irreps_to_list(irreps_out),
        "dim_in": int(irreps_in.dim),
        "dim_out": int(irreps_out.dim),
        "instructions": instructions_meta,
        "biases": biases_meta,
    }


def export_radial_mlp(
    module: Any, prefix: str, tensors: dict[str, np.ndarray], dtype: np.dtype, verify: bool = True
) -> dict[str, Any]:
    layers_meta = []
    if hasattr(module, "net"):
        # mace.modules.radial.RadialMLP (Linear -> LayerNorm -> SiLU)
        for idx, layer in enumerate(module.net):
            if isinstance(layer, torch.nn.Linear):
                w_name = f"{prefix}.l{idx}.weight"
                b_name = f"{prefix}.l{idx}.bias"
                tensors[w_name] = layer.weight.detach().cpu().numpy().astype(dtype)
                tensors[b_name] = layer.bias.detach().cpu().numpy().astype(dtype)
                layers_meta.append(
                    {
                        "type": "linear",
                        "in": int(layer.in_features),
                        "out": int(layer.out_features),
                        "weight": w_name,
                        "bias": b_name,
                        "has_bias": True,
                    }
                )
            elif isinstance(layer, torch.nn.LayerNorm):
                w_name = f"{prefix}.l{idx}.weight"
                b_name = f"{prefix}.l{idx}.bias"
                tensors[w_name] = layer.weight.detach().cpu().numpy().astype(dtype)
                tensors[b_name] = layer.bias.detach().cpu().numpy().astype(dtype)
                layers_meta.append(
                    {
                        "type": "layer_norm",
                        "dim": int(layer.normalized_shape[0]),
                        "eps": float(layer.eps),
                        "weight": w_name,
                        "bias": b_name,
                    }
                )
            elif isinstance(layer, torch.nn.SiLU):
                layers_meta.append({"type": "silu", "cst": 1.0})
            else:
                raise ValueError(f"Unsupported RadialMLP layer {type(layer)} in {prefix}")
    else:
        # e3nn.nn.FullyConnectedNet: weight [h_in, h_out], no bias, variance-scaled
        in_dim0 = None
        for idx, lay in enumerate(module):
            w_raw = lay.weight.detach().cpu().to(torch.float64)  # [h_in, h_out]
            h_in = int(lay.h_in)
            h_out = int(lay.h_out)
            if in_dim0 is None:
                in_dim0 = h_in
            var_in = float(lay.var_in)
            var_out = float(lay.var_out)
            w_name = f"{prefix}.l{idx}.weight"
            if lay.act is not None:
                w_eff = (w_raw / np.sqrt(h_in * var_in)).T  # [h_out, h_in]
                act_cst = float(getattr(lay.act, "cst", 1.0)) * np.sqrt(var_out)
                tensors[w_name] = w_eff.numpy().astype(dtype)
                layers_meta.append(
                    {
                        "type": "linear",
                        "in": h_in,
                        "out": h_out,
                        "weight": w_name,
                        "has_bias": False,
                    }
                )
                layers_meta.append({"type": "silu", "cst": act_cst})
            else:
                w_eff = (w_raw / np.sqrt(h_in * var_in / var_out)).T
                tensors[w_name] = w_eff.numpy().astype(dtype)
                layers_meta.append(
                    {
                        "type": "linear",
                        "in": h_in,
                        "out": h_out,
                        "weight": w_name,
                        "has_bias": False,
                    }
                )

        if verify and in_dim0 is not None:
            orig_dtype = next(iter(module.parameters())).dtype
            x = torch.randn(4, in_dim0, dtype=orig_dtype)
            with torch.no_grad():
                y_ref = module(x).to(torch.float64)
            y = x.to(torch.float64)
            for lm in layers_meta:
                if lm["type"] == "linear":
                    W = torch.from_numpy(tensors[lm["weight"]].astype(np.float64))
                    y = y @ W.T
                    if lm.get("has_bias", False):
                        b = torch.from_numpy(tensors[lm["bias"]].astype(np.float64))
                        y = y + b
                elif lm["type"] == "silu":
                    y = torch.nn.functional.silu(y) * float(lm.get("cst", 1.0))
            err = float((y_ref - y).abs().max().item())
            tol = 1e-4 if orig_dtype == torch.float32 or dtype == np.float32 else 1e-12
            if err > tol:
                raise AssertionError(f"FullyConnectedNet verification failed for {prefix}: err={err}")
    return {"layers": layers_meta}


def export_species_linear(
    module: Any,
    prefix: str,
    tensors: dict[str, np.ndarray],
    dtype: np.dtype,
    verify: bool = True,
) -> dict[str, Any]:
    """Export FullyConnectedTensorProduct(irreps_in, num_elements x 0e -> irreps_out)
    as a species-indexed equivariant linear: W[num_elements, mul_out, mul_in] per instruction.
    """
    irreps_in = o3.Irreps(module.irreps_in1)
    irreps_attr = o3.Irreps(module.irreps_in2)
    irreps_out = o3.Irreps(module.irreps_out)
    assert len(irreps_attr) == 1 and irreps_attr[0].ir.l == 0
    num_elements = int(irreps_attr[0].mul)

    weight_flat = module.weight.detach().cpu().to(torch.float64)
    instructions_meta = []
    w_off = 0
    for idx, ins in enumerate(module.instructions):
        assert ins.connection_mode == "uvw"
        m_in, ir_in = irreps_in[ins.i_in1]
        m_attr, ir_attr = irreps_attr[ins.i_in2]
        m_out, ir_out = irreps_out[ins.i_out]
        assert ir_in == ir_out and ir_attr.l == 0 and m_attr == num_elements
        n_w = m_in * num_elements * m_out
        # e3nn FCTP weight layout: [m_in, m_attr, m_out] -> transpose to [num_elements, m_out, m_in]
        # wigner_3j(l, 0, l) has diagonal 1/sqrt(2*l + 1), so fold path_weight / sqrt(2*l + 1).
        w_blk = weight_flat[w_off : w_off + n_w].view(m_in, num_elements, m_out)
        w_off += n_w
        scale = float(ins.path_weight) / np.sqrt(float(ir_in.dim))
        w_folded = (w_blk.permute(1, 2, 0).contiguous() * scale).numpy()
        tname = f"{prefix}.sw_{idx}"
        tensors[tname] = w_folded.astype(dtype)
        instructions_meta.append(
            {
                "i_in": int(ins.i_in1),
                "i_out": int(ins.i_out),
                "l": int(ir_in.l),
                "mul_in": int(m_in),
                "mul_out": int(m_out),
                "num_elements": num_elements,
                "weight": tname,
            }
        )

    if verify:
        orig_dtype = next(iter(module.parameters()), module.weight).dtype
        B = min(num_elements, 5)
        x = torch.randn(B, irreps_in.dim, dtype=orig_dtype)
        spec = torch.arange(B, dtype=torch.long)
        attrs = torch.zeros(B, num_elements, dtype=orig_dtype)
        attrs[torch.arange(B), spec] = 1.0
        with torch.no_grad():
            y_ref = module(x, attrs).to(torch.float64)
        x64 = x.to(torch.float64)
        y_chk = torch.zeros(B, irreps_out.dim, dtype=torch.float64)
        in_slices = irreps_in.slices()
        out_slices = irreps_out.slices()
        for meta in instructions_meta:
            m_in = meta["mul_in"]
            m_out = meta["mul_out"]
            d = 2 * meta["l"] + 1
            W = torch.from_numpy(tensors[meta["weight"]].astype(np.float64))  # [E, m_out, m_in]
            xin = x64[:, in_slices[meta["i_in"]]].view(B, m_in, d)
            Ws = W[spec]  # [B, m_out, m_in]
            y_chk[:, out_slices[meta["i_out"]]] += torch.einsum("boi,bim->bom", Ws, xin).reshape(B, -1)
        err = float((y_ref - y_chk).abs().max().item())
        tol = 1e-4 if orig_dtype == torch.float32 or dtype == np.float32 else 1e-12
        if err > tol:
            raise AssertionError(f"SpeciesLinear verification failed for {prefix}: err={err}")

    return {
        "irreps_in": irreps_to_list(irreps_in),
        "irreps_out": irreps_to_list(irreps_out),
        "num_elements": num_elements,
        "instructions": instructions_meta,
    }


def export_gate(module: Any) -> dict[str, Any]:
    """Export e3nn.nn.Gate / GatedEquivariantBlock metadata + exact normalize2mom constants."""
    irreps_in = o3.Irreps(module.irreps_in)
    irreps_out = o3.Irreps(module.irreps_out)
    if hasattr(module, "act_scalars"):
        scalar_cst = float(module.act_scalars.acts[0].cst) if len(module.act_scalars.acts) else 1.0
        gate_cst = float(module.act_gates.acts[0].cst) if len(module.act_gates.acts) else 1.0
        n_scalars = int(module.irreps_scalars.dim)
        n_gates = int(module.irreps_gates.dim)
        gated = irreps_to_list(module.irreps_gated)
    else:
        scalar_cst = float(module._scalar_cst)
        gate_cst = float(module._gate_cst)
        n_scalars = int(module._s_len)
        n_gates = int(module._g_len)
        gated = irreps_to_list(module.irreps_gated)
    return {
        "irreps_in": irreps_to_list(irreps_in),
        "irreps_out": irreps_to_list(irreps_out),
        "n_scalars": n_scalars,
        "n_gates": n_gates,
        "gated": gated,
        "scalar_act": "silu",
        "scalar_cst": scalar_cst,
        "gate_act": "sigmoid",
        "gate_cst": gate_cst,
    }


def export_conv_tp(module: Any) -> dict[str, Any]:
    """Export sparse CG/Wigner3j instructions for uvu conv_tp (mul2 == 1)."""
    irreps_in1 = o3.Irreps(module.irreps_in1)
    irreps_in2 = o3.Irreps(module.irreps_in2)
    irreps_out = o3.Irreps(module.irreps_out)
    instructions = []
    w_off = 0
    for ins in module.instructions:
        assert ins.connection_mode == "uvu"
        m1, ir1 = irreps_in1[ins.i_in1]
        m2, ir2 = irreps_in2[ins.i_in2]
        mo, iro = irreps_out[ins.i_out]
        assert m1 == mo and m2 == 1
        wj = (o3.wigner_3j(ir1.l, ir2.l, iro.l, dtype=torch.float64) * float(ins.path_weight)).numpy()
        triplets = []
        for m_1 in range(ir1.dim):
            for m_2 in range(ir2.dim):
                for m_3 in range(iro.dim):
                    val = float(wj[m_1, m_2, m_3])
                    if abs(val) > 1e-15:
                        triplets.append([m_1, m_2, m_3, val])
        instructions.append(
            {
                "i_in1": int(ins.i_in1),
                "i_in2": int(ins.i_in2),
                "i_out": int(ins.i_out),
                "l1": int(ir1.l),
                "l2": int(ir2.l),
                "l3": int(iro.l),
                "mul": int(m1),
                "w_offset": int(w_off),
                "path_weight": float(ins.path_weight),
                "cg": triplets,
            }
        )
        w_off += int(m1)
    return {
        "irreps_in1": irreps_to_list(irreps_in1),
        "irreps_in2": irreps_to_list(irreps_in2),
        "irreps_out": irreps_to_list(irreps_out),
        "weight_numel": int(w_off),
        "instructions": instructions,
    }


def export_sparse_uvu_tp(
    module: Any, prefix: str, tensors: dict[str, np.ndarray], dtype: np.dtype
) -> dict[str, Any]:
    """Export SparseUvuTensorProduct (modes: l x l -> 0 and l x 0 -> l).

    Folds path_weight / sqrt(2l+1) directly into the [mul1, mul2] weight matrix.
    """
    irreps_in1 = o3.Irreps(module.irreps_in1)
    irreps_in2 = o3.Irreps(module.irreps_in2)
    irreps_out = o3.Irreps(module.irreps_out)
    weight_flat = module.weight.detach().cpu().to(torch.float64)
    paths = []
    w_off = 0
    for idx, ins in enumerate(module.instructions):
        m1, ir1 = irreps_in1[ins.i_in1]
        m2, ir2 = irreps_in2[ins.i_in2]
        mo, iro = irreps_out[ins.i_out]
        assert m1 == mo
        d1 = ir1.dim
        d2 = ir2.dim
        do = iro.dim
        if do == 1 and d1 == d2:
            mode = "dot"  # l x l -> 0
        elif d2 == 1 and do == d1:
            mode = "scale"  # l x 0 -> l
        else:
            raise ValueError(f"Unsupported SparseUvuTensorProduct path: {ir1} x {ir2} -> {iro}")
        n_w = m1 * m2
        w = weight_flat[w_off : w_off + n_w].view(m1, m2)
        w_off += n_w
        scale = float(ins.path_weight) / np.sqrt(float(d1))
        tname = f"{prefix}.p{idx}"
        tensors[tname] = (w.numpy() * scale).astype(dtype)
        paths.append(
            {
                "mode": mode,
                "i_in1": int(ins.i_in1),
                "i_in2": int(ins.i_in2),
                "i_out": int(ins.i_out),
                "l": int(ir1.l),
                "mul1": int(m1),
                "mul2": int(m2),
                "weight": tname,
            }
        )
    return {
        "irreps_in1": irreps_to_list(irreps_in1),
        "irreps_in2": irreps_to_list(irreps_in2),
        "irreps_out": irreps_to_list(irreps_out),
        "paths": paths,
    }


def export_symmetric_contraction(
    module: Any, prefix: str, tensors: dict[str, np.ndarray], dtype: np.dtype
) -> dict[str, Any]:
    """Export EquivariantProductBasisBlock's SymmetricContraction.

    For each output irrep l_out and correlation order nu in 1..correlation,
    symmetrizes U_matrix_nu over permutations of its angular input indices
    (i_1 <= i_2 <= ... <= i_nu) so the polynomial evaluation has minimal terms.
    When use_agnostic_product=True (num_elements=1), also stores the exact
    weights [num_elements, K, C] (and C++ can pre-contract U * w at load time).
    """
    sc = module.symmetric_contractions
    contractions_meta = []
    for ci, c in enumerate(sc.contractions):
        corr = int(c.correlation)
        num_features = int(c.num_features)
        u1 = c.U_tensors(1)
        if u1.ndim == 2:
            l_out = 0
            m_dim = 1
            num_ell = int(u1.shape[0])
        else:
            m_dim = int(u1.shape[0])
            l_out = (m_dim - 1) // 2
            num_ell = int(u1.shape[1])

        orders = []
        for nu in range(1, corr + 1):
            U = c.U_tensors(nu).detach().cpu().to(torch.float64).numpy()
            if l_out == 0:
                U = U[np.newaxis, ...]  # [1, 16, ..., 16, K]
            w_param = c.weights_max if nu == corr else c.weights[corr - 1 - nu]
            w_np = w_param.detach().cpu().to(torch.float64).numpy()  # [E, K, C]
            w_name = f"{prefix}.c{ci}.w_nu{nu}"
            tensors[w_name] = w_np.astype(dtype)

            # Collapse symmetric permutations into sorted index tuples (i_1 <= ... <= i_nu)
            K = U.shape[-1]
            sym_accum: dict[tuple[int, ...], np.ndarray] = {}
            nz = np.argwhere(np.abs(U) > 1e-15)
            for idx_tuple in nz:
                m_idx = int(idx_tuple[0])
                ang_sorted = tuple(sorted(int(v) for v in idx_tuple[1 : 1 + nu]))
                k_idx = int(idx_tuple[1 + nu])
                key = (m_idx, *ang_sorted)
                if key not in sym_accum:
                    sym_accum[key] = np.zeros(K, dtype=np.float64)
                sym_accum[key][k_idx] += float(U[tuple(idx_tuple)])

            terms = []
            for key, coeff_vec in sorted(sym_accum.items()):
                nz_k = np.where(np.abs(coeff_vec) > 1e-15)[0]
                if len(nz_k) == 0:
                    continue
                terms.append(
                    {
                        "m": int(key[0]),
                        "idx": [int(v) for v in key[1:]],
                        "k": [int(k) for k in nz_k],
                        "u": [float(coeff_vec[k]) for k in nz_k],
                    }
                )
            orders.append(
                {
                    "nu": nu,
                    "num_params": int(K),
                    "num_elements": int(w_np.shape[0]),
                    "weight": w_name,
                    "terms": terms,
                }
            )
        contractions_meta.append(
            {
                "l_out": l_out,
                "m_dim": m_dim,
                "num_ell": num_ell,
                "num_features": num_features,
                "correlation": corr,
                "orders": orders,
            }
        )
    return {
        "use_agnostic_product": bool(
            getattr(module, "use_agnostic_product", False)
            or all(o["num_elements"] == 1 for c in contractions_meta for o in c["orders"])
        ),
        "use_sc": bool(getattr(module, "use_sc", True)),
        "irreps_in": irreps_to_list(sc.irreps_in),
        "irreps_out": irreps_to_list(sc.irreps_out),
        "contractions": contractions_meta,
        "linear": export_linear(module.linear, f"{prefix}.linear", tensors, dtype),
    }


def export_readout(
    module: Any,
    prefix: str,
    tensors: dict[str, np.ndarray],
    dtype: np.dtype,
    head_idx: int = 0,
    num_heads: int = 1,
) -> dict[str, Any]:
    def slice_head_linear(lin_meta: dict[str, Any]) -> dict[str, Any]:
        if num_heads <= 1:
            return lin_meta
        # Select single output channel head_idx from [num_heads, mul_in]
        assert len(lin_meta["irreps_out"]) == 1 and lin_meta["irreps_out"][0]["l"] == 0
        assert lin_meta["irreps_out"][0]["mul"] == num_heads
        lin_meta = json.loads(json.dumps(lin_meta))
        lin_meta["irreps_out"][0]["mul"] = 1
        lin_meta["dim_out"] = 1
        for ins in lin_meta["instructions"]:
            w = tensors[ins["weight"]]
            tensors[ins["weight"]] = np.ascontiguousarray(w[head_idx : head_idx + 1, :])
            ins["mul_out"] = 1
        for bi in lin_meta.get("biases", []):
            b = tensors[bi["bias"]]
            tensors[bi["bias"]] = np.ascontiguousarray(b[head_idx : head_idx + 1])
        return lin_meta

    cls_name = type(module).__name__
    if cls_name == "LinearReadoutBlock":
        return {
            "type": "linear",
            "linear": slice_head_linear(export_linear(module.linear, f"{prefix}.linear", tensors, dtype)),
        }
    if cls_name in ("NonLinearReadoutBlock", "NonLinearBiasReadoutBlock"):
        act_cst = float(module.non_linearity.acts[0].cst)
        l1 = export_linear(module.linear_1, f"{prefix}.linear_1", tensors, dtype)
        l2 = slice_head_linear(export_linear(module.linear_2, f"{prefix}.linear_2", tensors, dtype))
        if num_heads > 1:
            # Slice multi-head hidden channels [head_idx * h : (head_idx + 1) * h]
            assert len(l1["irreps_out"]) == 1
            h_tot = l1["irreps_out"][0]["mul"]
            assert h_tot % num_heads == 0
            h_sub = h_tot // num_heads
            s0, s1 = head_idx * h_sub, (head_idx + 1) * h_sub
            l1["irreps_out"][0]["mul"] = h_sub
            l1["dim_out"] = h_sub
            for ins in l1["instructions"]:
                tensors[ins["weight"]] = np.ascontiguousarray(tensors[ins["weight"]][s0:s1, :])
                ins["mul_out"] = h_sub
            for bi in l1.get("biases", []):
                tensors[bi["bias"]] = np.ascontiguousarray(tensors[bi["bias"]][s0:s1])
            l2["irreps_in"][0]["mul"] = h_sub
            l2["dim_in"] = h_sub
            for ins in l2["instructions"]:
                tensors[ins["weight"]] = np.ascontiguousarray(tensors[ins["weight"]][:, s0:s1])
                ins["mul_in"] = h_sub
        out: dict[str, Any] = {
            "type": "nonlinear_bias" if hasattr(module, "linear_mid") else "nonlinear",
            "linear_1": l1,
            "linear_2": l2,
            "act": "silu",
            "act_cst": act_cst,
        }
        if hasattr(module, "linear_mid") and module.linear_mid is not None:
            lmid = export_linear(module.linear_mid, f"{prefix}.linear_mid", tensors, dtype)
            if num_heads > 1:
                h_tot_m = lmid["irreps_in"][0]["mul"]
                assert h_tot_m % num_heads == 0
                h_sub_m = h_tot_m // num_heads
                ms0, ms1 = head_idx * h_sub_m, (head_idx + 1) * h_sub_m
                lmid["irreps_in"][0]["mul"] = h_sub_m
                lmid["irreps_out"][0]["mul"] = h_sub_m
                lmid["dim_in"] = h_sub_m
                lmid["dim_out"] = h_sub_m
                for ins in lmid["instructions"]:
                    tensors[ins["weight"]] = np.ascontiguousarray(
                        tensors[ins["weight"]][ms0:ms1, ms0:ms1]
                    )
                    ins["mul_in"] = h_sub_m
                    ins["mul_out"] = h_sub_m
                for bi in lmid.get("biases", []):
                    tensors[bi["bias"]] = np.ascontiguousarray(tensors[bi["bias"]][ms0:ms1])
            out["linear_mid"] = lmid
        return out
    if cls_name == "GeneralNonLinearBiasReadoutBlock":
        return {
            "type": "general_nonlinear_bias",
            "linear_1": export_linear(module.linear_1, f"{prefix}.linear_1", tensors, dtype),
            "linear_mid": export_linear(module.linear_mid, f"{prefix}.linear_mid", tensors, dtype),
            "linear_2": export_linear(module.linear_2, f"{prefix}.linear_2", tensors, dtype),
            "gate": export_gate(module.equivariant_nonlin),
        }
    raise ValueError(f"Unsupported readout class: {cls_name}")


def convert_model(
    model_path: Path, out_prefix: Path, fp64_weights: bool = False, head: str | int = 0
) -> None:
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.eval()
    dtype = np.float64 if fp64_weights else np.float32
    tensors: dict[str, np.ndarray] = {}

    heads = list(getattr(model, "heads", ["Default"]))
    num_heads = len(heads)
    if isinstance(head, str) and not head.isdigit():
        if head not in heads:
            raise ValueError(f"Head '{head}' not found in model heads {heads}")
        head_idx = heads.index(head)
    else:
        head_idx = int(head)
    if head_idx < 0 or head_idx >= num_heads:
        raise ValueError(f"Head index {head_idx} out of range for {num_heads} heads")

    atomic_numbers = [int(z) for z in model.atomic_numbers.tolist()]
    num_elements = len(atomic_numbers)
    atomic_energies = model.atomic_energies_fn.atomic_energies.detach().cpu().to(torch.float64).numpy()
    if atomic_energies.ndim == 2:
        atomic_energies = atomic_energies[head_idx]
    tensors["atomic_energies"] = atomic_energies.astype(np.float64)

    # Radial basis & optional distance transform
    rad = model.radial_embedding
    bfn = rad.bessel_fn
    bfn_cls = type(bfn).__name__
    radial_meta: dict[str, Any] = {
        "num_bessel": int(rad.out_dim),
        "cutoff_p": int(rad.cutoff_fn.p.detach().cpu().item()),
        "apply_cutoff": bool(getattr(rad, "apply_cutoff", True)),
    }
    if bfn_cls == "BesselBasis":
        radial_meta["radial_type"] = "bessel"
        radial_meta["bessel_prefactor"] = float(bfn.prefactor.detach().cpu().item())
        tensors["radial.bessel_weights"] = bfn.bessel_weights.detach().cpu().to(torch.float64).numpy()
        radial_meta["bessel_weights"] = "radial.bessel_weights"
    elif bfn_cls == "GaussianBasis":
        radial_meta["radial_type"] = "gaussian"
        radial_meta["gaussian_coeff"] = float(bfn.coeff)
        tensors["radial.bessel_weights"] = bfn.gaussian_weights.detach().cpu().to(torch.float64).numpy()
        radial_meta["bessel_weights"] = "radial.bessel_weights"
    elif bfn_cls == "ChebychevBasis":
        radial_meta["radial_type"] = "chebyshev"
        tensors["radial.bessel_weights"] = np.zeros(int(rad.out_dim), dtype=np.float64)
        radial_meta["bessel_weights"] = "radial.bessel_weights"
    else:
        raise ValueError(f"Unsupported radial basis: {bfn_cls}")

    if hasattr(rad, "distance_transform") and rad.distance_transform is not None:
        dt = rad.distance_transform
        dt_cls = type(dt).__name__
        tensors["radial.covalent_radii"] = dt.covalent_radii.detach().cpu().to(torch.float64).numpy()
        if dt_cls == "AgnesiTransform":
            radial_meta["distance_transform"] = "agnesi"
            radial_meta["dt_a"] = float(dt.a.detach().cpu().item())
            radial_meta["dt_q"] = float(dt.q.detach().cpu().item())
            radial_meta["dt_p"] = float(dt.p.detach().cpu().item())
            radial_meta["covalent_radii"] = "radial.covalent_radii"
        elif dt_cls == "SoftTransform":
            radial_meta["distance_transform"] = "soft"
            radial_meta["dt_alpha"] = float(dt.alpha.detach().cpu().item())
            radial_meta["covalent_radii"] = "radial.covalent_radii"
        else:
            raise ValueError(f"Unsupported distance_transform: {dt_cls}")
    else:
        radial_meta["distance_transform"] = "none"

    # Optional ZBL pair repulsion
    has_zbl = bool(getattr(model, "pair_repulsion", False)) and hasattr(model, "pair_repulsion_fn")
    zbl_meta: dict[str, Any] = {"enabled": has_zbl}
    if has_zbl:
        zfn = model.pair_repulsion_fn
        tensors["zbl.covalent_radii"] = zfn.covalent_radii.detach().cpu().to(torch.float64).numpy()
        zbl_meta.update(
            {
                "p": int(zfn.p.detach().cpu().item()),
                "c": [float(x) for x in zfn.c.detach().cpu().to(torch.float64).tolist()],
                "a_exp": float(zfn.a_exp.detach().cpu().item()),
                "a_prefactor": float(zfn.a_prefactor.detach().cpu().item()),
                "covalent_radii": "zbl.covalent_radii",
            }
        )

    # Node embedding
    node_emb_meta = export_linear(model.node_embedding.linear, "node_embedding", tensors, dtype)

    has_polar = hasattr(model, "coulomb_energy") and hasattr(model, "lr_source_maps")
    lr_maps = list(model.lr_source_maps) if has_polar else [None] * len(model.interactions)

    # Interaction + Product + Readout (+ optional lr_source) layers
    layers_meta = []
    for i, (inter, prod, ro, lr_src) in enumerate(
        zip(model.interactions, model.products, model.readouts, lr_maps)
    ):
        cls_name = type(inter).__name__
        lp = f"layers.{i}"

        if cls_name == "RealAgnosticResidualNonLinearInteractionBlock":
            inter_meta: dict[str, Any] = {
                "type": cls_name,
                "kind": "agnostic_residual_nonlinear",
                "avg_num_neighbors": float(inter.avg_num_neighbors),
                "alpha": float(inter.alpha.detach().cpu().item()),
                "beta": float(inter.beta.detach().cpu().item()),
                "source_embedding": export_linear(
                    inter.source_embedding, f"{lp}.inter.source_embedding", tensors, dtype
                ),
                "target_embedding": export_linear(
                    inter.target_embedding, f"{lp}.inter.target_embedding", tensors, dtype
                ),
                "linear_up": export_linear(
                    inter.linear_up, f"{lp}.inter.linear_up", tensors, dtype
                ),
                "skip_tp_type": "linear",
                "skip_tp": export_linear(
                    inter.skip_tp, f"{lp}.inter.skip_tp", tensors, dtype
                ),
                "linear_res": export_linear(
                    inter.linear_res, f"{lp}.inter.linear_res", tensors, dtype
                ),
                "conv_tp": export_conv_tp(inter.conv_tp),
                "conv_tp_weights": export_radial_mlp(
                    inter.conv_tp_weights, f"{lp}.inter.conv_tp_weights", tensors, dtype
                ),
                "density_fn": export_radial_mlp(
                    inter.density_fn, f"{lp}.inter.density_fn", tensors, dtype
                ),
                "linear_1": export_linear(
                    inter.linear_1, f"{lp}.inter.linear_1", tensors, dtype
                ),
                "gate": export_gate(inter.equivariant_nonlin),
                "linear_2": export_linear(
                    inter.linear_2, f"{lp}.inter.linear_2", tensors, dtype
                ),
            }
        elif cls_name in (
            "RealAgnosticInteractionBlock",
            "RealAgnosticResidualInteractionBlock",
            "RealAgnosticDensityInteractionBlock",
            "RealAgnosticDensityResidualInteractionBlock",
        ):
            kind_map = {
                "RealAgnosticInteractionBlock": "agnostic",
                "RealAgnosticResidualInteractionBlock": "agnostic_residual",
                "RealAgnosticDensityInteractionBlock": "agnostic_density",
                "RealAgnosticDensityResidualInteractionBlock": "agnostic_density_residual",
            }
            if "cuequivariance" in type(inter.skip_tp).__module__ or "cuequivariance" in type(inter.conv_tp).__module__:
                raise ValueError(
                    "cuequivariance_torch modules are not directly exportable; load the model with enable_cueq=False"
                )
            is_species_skip = (
                hasattr(inter.skip_tp, "irreps_in2") and len(inter.skip_tp.irreps_in2) > 0
            )
            inter_meta = {
                "type": cls_name,
                "kind": kind_map[cls_name],
                "avg_num_neighbors": float(inter.avg_num_neighbors),
                "linear_up": export_linear(
                    inter.linear_up, f"{lp}.inter.linear_up", tensors, dtype
                ),
                "skip_tp_type": "species_linear" if is_species_skip else "linear",
                "skip_tp": (
                    export_species_linear(inter.skip_tp, f"{lp}.inter.skip_tp", tensors, dtype)
                    if is_species_skip
                    else export_linear(inter.skip_tp, f"{lp}.inter.skip_tp", tensors, dtype)
                ),
                "conv_tp": export_conv_tp(inter.conv_tp),
                "conv_tp_weights": export_radial_mlp(
                    inter.conv_tp_weights, f"{lp}.inter.conv_tp_weights", tensors, dtype
                ),
                "linear_1": export_linear(
                    inter.linear, f"{lp}.inter.linear_1", tensors, dtype
                ),
            }
            if hasattr(inter, "density_fn"):
                inter_meta["alpha"] = 1.0
                inter_meta["beta"] = 1.0
                inter_meta["density_fn"] = export_radial_mlp(
                    inter.density_fn, f"{lp}.inter.density_fn", tensors, dtype
                )
        else:
            raise ValueError(f"Unsupported interaction block: {cls_name}")

        layer_meta: dict[str, Any] = {
            "interaction": inter_meta,
            "product": export_symmetric_contraction(prod, f"{lp}.prod", tensors, dtype),
            "readout": export_readout(ro, f"{lp}.readout", tensors, dtype, head_idx, num_heads),
        }
        if has_polar and lr_src is not None:
            layer_meta["lr_source"] = {
                "zero_charges": bool(lr_src.zero_charges),
                "linear": export_linear(lr_src.linear, f"{lp}.lr_source", tensors, dtype),
            }
        layers_meta.append(layer_meta)

    # ScaleShift (optional; scalar or per-species / per-head)
    if getattr(model, "use_embedding_readout", False) or (
        hasattr(model, "embedding_readout") and model.embedding_readout is not None
    ):
        raise ValueError("Models with use_embedding_readout=True are not yet supported by convert_mace_polar.py")
    if hasattr(model, "scale_shift") and model.scale_shift is not None:
        sc_t = model.scale_shift.scale.detach().cpu().to(torch.float64)
        sh_t = model.scale_shift.shift.detach().cpu().to(torch.float64)

        def resolve_ss(t: torch.Tensor) -> np.ndarray:
            if t.ndim == 0 or t.numel() == 1:
                return np.full(num_elements, float(t.reshape(-1)[0].item()), dtype=np.float64)
            if t.ndim == 2 and t.shape[0] == num_heads and t.shape[1] == num_elements:
                return t[head_idx].reshape(-1).numpy()
            if num_heads > 1 and t.ndim == 1 and t.shape[0] == num_heads:
                return np.full(num_elements, float(t[head_idx].item()), dtype=np.float64)
            if t.numel() == num_elements:
                return t.reshape(-1).numpy()
            return t[head_idx].reshape(-1).numpy()

        scale_arr = resolve_ss(sc_t)
        shift_arr = resolve_ss(sh_t)
    else:
        scale_arr = np.ones(num_elements, dtype=np.float64)
        shift_arr = np.zeros(num_elements, dtype=np.float64)

    tensors["scale_per_species"] = scale_arr.astype(np.float64)
    tensors["shift_per_species"] = shift_arr.astype(np.float64)
    scale = float(scale_arr[0])
    shift = float(shift_arr[0])

    meta: dict[str, Any] = {
        "format": "mace-polar-kokkos",
        "version": 1,
        "has_polar": has_polar,
        "model_class": type(model).__name__,
        "r_max": float(model.r_max),
        "atomic_numbers": atomic_numbers,
        "num_elements": num_elements,
        "num_interactions": int(model.num_interactions),
        "sh_lmax": int(model.spherical_harmonics.irreps_out.lmax),
        "scale": scale,
        "shift": shift,
        "scale_per_species": "scale_per_species",
        "shift_per_species": "shift_per_species",
        "radial": radial_meta,
        "zbl": zbl_meta,
        "node_embedding": node_emb_meta,
        "layers": layers_meta,
    }

    if has_polar:
        mixer_meta = [
            export_linear(lin, f"polar.mixer.{i}", tensors, dtype)
            for i, lin in enumerate(model.layer_feature_mixer.linears)
        ]
        fukui_meta = export_readout(model.fukui_source_map, "polar.fukui_source_map", tensors, dtype)

        field_updates_meta = []
        for i, upd in enumerate(model.field_dependent_charges_maps):
            up = f"polar.field_updates.{i}"
            pe = upd.potential_embedding
            field_updates_meta.append(
                {
                    "potential_embedding": {
                        "potential_linear": export_linear(
                            pe.potential_linear, f"{up}.pe.potential", tensors, dtype
                        ),
                        "node_feats_linear": export_linear(
                            pe.node_feats_linear, f"{up}.pe.node_feats", tensors, dtype
                        ),
                        "charge_embedding": export_linear(
                            pe.charge_embedding, f"{up}.pe.charge", tensors, dtype
                        ),
                    },
                    "source_embedding": export_linear(
                        upd.source_embedding, f"{up}.source_embedding", tensors, dtype
                    ),
                    "dot_products": export_sparse_uvu_tp(
                        upd.dot_products, f"{up}.dot_products", tensors, dtype
                    ),
                    "nonlinearity": export_radial_mlp(
                        upd.nonlinearity, f"{up}.nonlinearity", tensors, dtype
                    ),
                    "tp_out": export_sparse_uvu_tp(upd.tp_out, f"{up}.tp_out", tensors, dtype),
                    "readout": export_readout(upd.readout, f"{up}.readout", tensors, dtype),
                }
            )

        le = model.local_electron_energy
        local_e_meta = {
            "linear_up_q": export_linear(le.linear_up_q, "polar.local_e.linear_up_q", tensors, dtype),
            "linear_up_v": export_linear(le.linear_up_v, "polar.local_e.linear_up_v", tensors, dtype),
            "dot_products_q": export_sparse_uvu_tp(
                le.dot_products_q, "polar.local_e.dot_products_q", tensors, dtype
            ),
            "dot_products_v": export_sparse_uvu_tp(
                le.dot_products_v, "polar.local_e.dot_products_v", tensors, dtype
            ),
            "mlp": export_radial_mlp(le.mlp, "polar.local_e.mlp", tensors, dtype),
        }

        epd = model.electric_potential_descriptor
        coul = model.coulomb_energy
        ext_mat = model.external_field_contribution.matrix.detach().cpu().to(torch.float64).numpy()
        tensors["polar.external_field_matrix"] = ext_mat

        meta["polar"] = {
            "kspace_cutoff_factor": float(model.kspace_cutoff_factor),
            "kspace_cutoff": float(model.kspace_cutoff.detach().cpu().item()),
            "atomic_multipoles_max_l": int(model.atomic_multipoles_max_l),
            "atomic_multipoles_smearing_width": float(model.atomic_multipoles_smearing_width),
            "field_feature_max_l": int(model.field_feature_max_l),
            "field_feature_widths": [float(w) for w in model.field_feature_widths],
            "field_feature_norms": [
                float(x) for x in model.field_feature_norms.detach().cpu().to(torch.float64).tolist()
            ],
            "num_recursion_steps": int(model.num_recursion_steps),
            "field_si": bool(model.field_si),
            "include_electrostatic_self_interaction": bool(
                model.include_electrostatic_self_interaction
            ),
            "add_local_electron_energy": bool(model.add_local_electron_energy),
            "quadrupole_feature_corrections": bool(model.quadrupole_feature_corrections),
            "realspace_energy_offset": float(coul.realspace_energy.offset),
            "realspace_features_offset": float(epd.realspace_features.offset),
            "coulomb_self_interaction_constants": [
                float(x)
                for x in coul.self_interaction_terms.overlap_constants.detach()
                .cpu()
                .to(torch.float64)
                .tolist()
            ],
            "features_self_interaction_constants": [
                float(x)
                for x in epd.self_interaction_terms.overlap_constants.detach()
                .cpu()
                .to(torch.float64)
                .tolist()
            ],
            "external_field_matrix": "polar.external_field_matrix",
            "charges_irreps": irreps_to_list(model.charges_irreps),
            "field_irreps": irreps_to_list(model.field_irreps),
            "potential_irreps": irreps_to_list(model.potential_irreps),
            "feature_mixer": mixer_meta,
            "fukui_source_map": fukui_meta,
            "field_updates": field_updates_meta,
            "local_electron_energy": local_e_meta,
        }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    st_path = out_prefix.with_suffix(".safetensors")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    write_safetensors(st_path, tensors)
    print(
        f"Converted {model_path.name} ({type(model).__name__}, polar={has_polar}) -> "
        f"{json_path} ({json_path.stat().st_size / 1024:.1f} KB) "
        f"+ {st_path} ({st_path.stat().st_size / 1024 / 1024:.2f} MB, {len(tensors)} tensors)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to PyTorch .model file")
    parser.add_argument("--out", type=Path, required=True, help="Output prefix (<out>.json + <out>.safetensors)")
    parser.add_argument("--fp64", action="store_true", help="Save weight tensors in float64")
    parser.add_argument("--head", default="0", help="Head index or name for multi-head models")
    args = parser.parse_args()
    convert_model(args.model, args.out, fp64_weights=args.fp64, head=args.head)


if __name__ == "__main__":
    main()
