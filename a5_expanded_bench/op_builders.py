#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete Ascend 950 (A5) Operator Builders for all 118 operators in:
  《昇腾A5算子_按模型与Shape展开采集表.xlsx》

Every builder returns:
  (callable_fn, weight_fmt_expected, weight_fmt_actual, target_kernel_hint)
where:
  - callable_fn(): zero-arg callable executing ONLY the target operator
  - weight_fmt_expected: expected A5 layout ('FRACTAL_NZ' | 'FRACTAL_NZ_FP8' | 'FRACTAL_NZ_FP4' | 'ND' | 'N/A' | ...)
  - weight_fmt_actual: actual runtime format from torch_npu.get_npu_format(w)
  - target_kernel_hint: optional regex hint for identifying target kernel(s) in msprof op output
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Callable, Optional, Tuple

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

try:
    import torch_npu
except Exception:
    torch_npu = None

from weight_layout import (
    cast_fp4_packed_nz,
    cast_mxfp8_nz,
    cast_to_nz,
    expected_weight_layout,
    get_actual_fmt_label,
    normalize_mxfp_scale_2d,
    reshape_mxfp_weight_scale_2d,
    reshape_mxfp_weight_scale_3d,
)
from xlsx_loader import CaseSpec

BuilderResult = Tuple[Callable[[], Any], str, str, str]


def _float_dtype(dtype_str: str):
    return torch.bfloat16 if dtype_str == "BF16" else torch.float16


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _aligned(size: int, align: int) -> int:
    return ((size + align - 1) // align) * align


def _require_attr(mod: Any, name: str):
    if mod is None or not hasattr(mod, name):
        raise ImportError(f"Missing required attribute: {name}")
    return getattr(mod, name)


def _import_optional(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception as e:
        raise ImportError(f"Optional dependency '{mod_name}' not installed: {e}") from e


def _factor_even_hw(n: int) -> Tuple[int, int]:
    h = int(math.isqrt(max(4, n)))
    while h > 1:
        if n % h == 0 and h % 2 == 0 and (n // h) % 2 == 0:
            return h, n // h
        h -= 1
    return 2, max(2, n // 2)


# ==============================================================================
# 1. GEMM / Linear (with strict A5 ND vs FRACTAL_NZ weight layout)
# ==============================================================================

def _build_linear(M: int, N: int, K: int, dtype: str, device, op: str = "") -> BuilderResult:
    exp_fmt = expected_weight_layout("linear", dtype, N=N, K=K)

    # BF16 / FP16: FRACTAL_NZ(29) except N==1 or K==1 -> ND
    if dtype in ("BF16", "FP16"):
        dt = _float_dtype(dtype)
        x = torch.randn((M, K), dtype=dt, device=device)
        if op == "MoE 路由打分" and dtype == "BF16":
            # BF16 input & out=FP32 & no bias -> torch.mm (weight [K, N] ND/NZ)
            w = torch.randn((K, N), dtype=dt, device=device)
            w_nz, act_fmt = cast_to_nz(w, strict=False) if (N > 1 and K > 1) else (w, get_actual_fmt_label(w))
            return (lambda: torch.mm(x, w_nz)), exp_fmt, act_fmt, "MatMul"
        w = torch.randn((N, K), dtype=dt, device=device)
        if N > 1 and K > 1:
            w_nz, act_fmt = cast_to_nz(w, strict=(N >= 16 and K >= 16))
        else:
            w_nz, act_fmt = w, get_actual_fmt_label(w)
        return (lambda: F.linear(x, w_nz)), exp_fmt, act_fmt, "MatMul"

    # W8A8 (INT8): w (K, N) int8 -> FRACTAL_NZ(29) -> npu_quant_matmul
    if dtype == "W8A8":
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_quant(x)
        w = torch.randint(-127, 127, (N, K), dtype=torch.int8, device=device).transpose(0, 1).contiguous()
        w_nz, act_fmt = cast_to_nz(w, strict=True)
        w_scale = torch.randn((N,), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
        return (
            lambda: torch_npu.npu_quant_matmul(
                qx, w_nz, w_scale,
                pertoken_scale=x_scale,
                output_dtype=torch.bfloat16,
            )
        ), exp_fmt, act_fmt, "QuantBatchMatmul|MatMul"

    # MXFP8: w (K, N) fp8 -> FRACTAL_NZ(FP8 C0) -> npu_quant_matmul
    if dtype == "MXFP8":
        fp8_dt = _require_attr(torch, "float8_e4m3fn")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
        x_scale = normalize_mxfp_scale_2d(x_scale)

        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        qw, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp8_dt)
        qw_t = qw.transpose(0, 1).contiguous()
        ws_t = reshape_mxfp_weight_scale_2d(w_scale).contiguous()
        qw_nz, act_fmt = cast_mxfp8_nz(qw_t, strict=True)
        return (
            lambda: torch_npu.npu_quant_matmul(
                qx, qw_nz, ws_t,
                scale_dtype=scale_dt,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=scale_dt,
                output_dtype=torch.bfloat16,
                group_sizes=[1, 1, 32],
            )
        ), exp_fmt, act_fmt, "QuantBatchMatmul|MatMul"

    # W4A8-INT4: single-group npu_grouped_matmul with int4pack + FRACTAL_NZ(29)
    if dtype == "W4A8-INT4":
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_quant(x)
        w_i32 = torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
        w_int4 = torch_npu.npu_convert_weight_to_int4pack(w_i32).unsqueeze(0).contiguous()
        w_nz, act_fmt = cast_to_nz(w_int4, strict=True)
        k_groups = max(1, K // 256)
        ws_f32 = torch.randn((k_groups, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
        w_scale = torch_npu.npu_trans_quant_param(ws_f32.reshape(-1)).reshape(1, k_groups, N)
        w_bias = torch.zeros((1, N), dtype=torch.float32, device=device)
        group_list = torch.tensor([M], dtype=torch.int64, device=device)
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nz], bias=[w_bias], scale=[w_scale], per_token_scale=[x_scale],
                split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                output_dtype=torch.bfloat16,
            )
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # W4A8-MXFP (MXFP4 weight x MXFP8 activation):
    # Strictly matches vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py:L118-147
    # weight: (N, K//2) uint8 -> fp4_packed_nz().cast() -> .transpose(-1, -2)
    # group_sizes=[0, 0, 32], x2_dtype=float4_e2m1fn_x2
    if dtype == "W4A8-MXFP":
        fp8_dt = _require_attr(torch, "float8_e4m3fn")
        fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
        x_scale = normalize_mxfp_scale_2d(x_scale)

        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        qw_fp4, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp4_dt, round_mode="round")
        qw_u8 = qw_fp4.view(torch.uint8).contiguous()
        qw_nz, act_fmt = cast_fp4_packed_nz(qw_u8, strict=True)
        qw_nz_t = qw_nz.transpose(-1, -2)
        ws_t = reshape_mxfp_weight_scale_2d(w_scale)
        return (
            lambda: torch_npu.npu_quant_matmul(
                qx, qw_nz_t, ws_t,
                scale_dtype=scale_dt,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=scale_dt,
                output_dtype=torch.bfloat16,
                x2_dtype=fp4_dt,
                group_sizes=[0, 0, 32],
            )
        ), exp_fmt, act_fmt, "QuantBatchMatmul|MatMul"

    # MXFP4 (W4A4_MXFP4): STRICTLY ND (keep packed MXFP4 weights in ND per w4a4_mxfp4.py:L212!)
    if dtype == "MXFP4":
        fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")
        x_scale = normalize_mxfp_scale_2d(x_scale)

        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        qw, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp4_dt, round_mode="round")
        qw_t = qw.transpose(0, 1)  # MUST stay ND!
        ws_t = reshape_mxfp_weight_scale_2d(w_scale)
        act_fmt = get_actual_fmt_label(qw_t)
        return (
            lambda: torch_npu.npu_quant_matmul(
                qx, qw_t, ws_t,
                scale_dtype=scale_dt,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=scale_dt,
                output_dtype=torch.bfloat16,
                x1_dtype=fp4_dt,
                x2_dtype=fp4_dt,
                group_sizes=[1, 1, 32],
            )
        ), exp_fmt, act_fmt, "QuantBatchMatmul|MatMul"

    # W4A4 (INT4): STRICTLY ND (per w4a4_flatquant.py:L202)
    if dtype == "W4A4":
        quint4 = getattr(torch, "quint4x2", None) or _require_attr(torch_npu, "quint4x2")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_quant(x, dst_type=quint4)
        w_i32 = torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
        w_pack = torch_npu.npu_convert_weight_to_int4pack(w_i32)  # MUST stay ND!
        w_scale = torch.randn((N,), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
        act_fmt = get_actual_fmt_label(w_pack)
        return (
            lambda: torch_npu.npu_quant_matmul(
                qx, w_pack, w_scale,
                pertoken_scale=x_scale,
                output_dtype=torch.bfloat16,
            )
        ), exp_fmt, act_fmt, "QuantBatchMatmul|MatMul"

    raise ValueError(f"Unsupported Linear dtype: {dtype}")


# ==============================================================================
# 2. MoE GroupedMatmul (with strict A5 ND vs FRACTAL_NZ weight layout)
# ==============================================================================

def _make_balanced_group_list(M: int, E: int, device, cumsum: bool = False):
    base = M // E
    rem = M % E
    counts = [base + (1 if i < rem else 0) for i in range(E)]
    t = torch.tensor(counts, dtype=torch.int64, device=device)
    return torch.cumsum(t, dim=0) if cumsum else t


def _build_moe_gmm(M: int, N: int, K: int, E: int, dtype: str, device, fused_swiglu: bool = False) -> BuilderResult:
    exp_fmt = expected_weight_layout("moe", dtype)
    if dtype == "W4A4":
        raise NotImplementedError("W4A4(INT4) MoE GroupedMatmul is unsupported on A5 (vllm-ascend only registers linear)")

    group_list = _make_balanced_group_list(M, E, device, cumsum=False)

    # BF16 / FP16: FRACTAL_NZ(29)
    if dtype in ("BF16", "FP16"):
        dt = _float_dtype(dtype)
        x = torch.randn((M, K), dtype=dt, device=device)
        w = torch.randn((E, K, N), dtype=dt, device=device)
        w_nz, act_fmt = cast_to_nz(w, strict=True)
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[x], weight=[w_nz],
                split_item=2, group_list_type=1, group_type=0, group_list=group_list,
            )
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # W8A8 (INT8): FRACTAL_NZ(29)
    if dtype == "W8A8":
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_quant(x)
        w = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=device)
        w_nz, act_fmt = cast_to_nz(w, strict=True)
        w_scale = torch.randn((E, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
        if fused_swiglu and hasattr(torch_npu, "npu_grouped_matmul_swiglu_quant_v2"):
            gl_cum = _make_balanced_group_list(M, E, device, cumsum=True)
            return (
                lambda: torch_npu.npu_grouped_matmul_swiglu_quant_v2(
                    x=qx, weight=[w_nz], group_list=gl_cum,
                    weight_scale=[w_scale], x_scale=x_scale,
                )
            ), exp_fmt, act_fmt, "GroupedMatmulSwigluQuant"
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nz], scale=[w_scale], per_token_scale=[x_scale],
                split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                output_dtype=torch.bfloat16,
            )
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # MXFP8: FRACTAL_NZ(FP8 C0)
    if dtype == "MXFP8":
        fp8_dt = _require_attr(torch, "float8_e4m3fn")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
        x_scale = normalize_mxfp_scale_2d(x_scale)

        qw_list, ws_list = [], []
        for _ in range(E):
            w_e = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw_e, ws_e = torch_npu.npu_dynamic_mx_quant(w_e, dst_type=fp8_dt)
            qw_list.append(qw_e)
            ws_list.append(normalize_mxfp_scale_2d(ws_e))
        w_batched = torch.stack(qw_list, dim=0).transpose(1, 2).contiguous()
        ws_batched = torch.stack(ws_list, dim=0).transpose(1, 2).contiguous()
        w_nz, act_fmt = cast_mxfp8_nz(w_batched, strict=True)
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nz], scale=[ws_batched], bias=None,
                per_token_scale=[x_scale],
                split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                output_dtype=torch.bfloat16,
                scale_dtype=scale_dt, per_token_scale_dtype=scale_dt,
            )[0]
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # W4A8-INT4: int4pack + FRACTAL_NZ(29)
    if dtype == "W4A8-INT4":
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_quant(x)
        w_list = [
            torch_npu.npu_convert_weight_to_int4pack(
                torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
            )
            for _ in range(E)
        ]
        w_packed = torch.stack(w_list, dim=0).contiguous()
        w_nz, act_fmt = cast_to_nz(w_packed, strict=True)
        k_groups = max(1, K // 256)
        ws_f32 = torch.randn((E, k_groups, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
        w_scale = torch_npu.npu_trans_quant_param(ws_f32.reshape(-1)).reshape(E, k_groups, N)
        w_bias = torch.zeros((E, N), dtype=torch.float32, device=device)
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nz], bias=[w_bias], scale=[w_scale], per_token_scale=[x_scale],
                split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                output_dtype=torch.bfloat16,
            )
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # W4A8-MXFP (MXFP4 weight x MXFP8 activation):
    # Strictly matches vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py:L387-395, L466-481
    # weight: (E, N, K//2) uint8 -> fp4_packed_nz().cast() -> .transpose(1, 2)
    if dtype == "W4A8-MXFP":
        fp8_dt = _require_attr(torch, "float8_e4m3fn")
        fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
        x_scale = normalize_mxfp_scale_2d(x_scale)

        qw_list, ws_list = [], []
        for _ in range(E):
            w_e = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw_e, ws_e = torch_npu.npu_dynamic_mx_quant(w_e, dst_type=fp4_dt, round_mode="round")
            qw_list.append(qw_e.view(torch.uint8))
            ws_list.append(ws_e)
        w_u8 = torch.stack(qw_list, dim=0).contiguous()
        w_nz, act_fmt = cast_fp4_packed_nz(w_u8, strict=True)
        w_nz_t = w_nz.transpose(1, 2)
        ws_t = reshape_mxfp_weight_scale_3d(torch.stack(ws_list, dim=0))
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nz_t], scale=None, antiquant_scale=[ws_t],
                scale_dtype=None, per_token_scale=[x_scale], per_token_scale_dtype=scale_dt,
                split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                x_dtype=fp8_dt, weight_dtype=fp4_dt, output_dtype=torch.bfloat16,
            )[0]
        ), exp_fmt, act_fmt, "GroupedMatmul"

    # MXFP4 (W4A4_MXFP4): STRICTLY ND (per w4a4_mxfp4.py:L387-405!)
    if dtype == "MXFP4":
        fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
        scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")
        x_scale = normalize_mxfp_scale_2d(x_scale)

        qw_list, ws_list = [], []
        for _ in range(E):
            w_e = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw_e, ws_e = torch_npu.npu_dynamic_mx_quant(w_e, dst_type=fp4_dt, round_mode="round")
            qw_list.append(qw_e)
            ws_list.append(normalize_mxfp_scale_2d(ws_e))
        w_nd = torch.stack(qw_list, dim=0).transpose(1, 2)  # MUST stay ND!
        ws_nd = torch.stack(ws_list, dim=0).transpose(1, 2)
        act_fmt = get_actual_fmt_label(w_nd)
        if fused_swiglu and hasattr(torch_npu, "npu_grouped_matmul_swiglu_quant_v2"):
            gl_cum = _make_balanced_group_list(M, E, device, cumsum=True)
            return (
                lambda: torch_npu.npu_grouped_matmul_swiglu_quant_v2(
                    x=qx, weight=[w_nd], group_list=gl_cum,
                    weight_scale=[ws_nd], x_scale=x_scale,
                    dequant_mode=2, quant_mode=2, dequant_dtype=torch.float32,
                    quant_dtype=fp4_dt, x_dtype=fp4_dt, weight_dtype=fp4_dt,
                    weight_scale_dtype=scale_dt, x_scale_dtype=scale_dt,
                )
            ), exp_fmt, act_fmt, "GroupedMatmulSwigluQuant"
        return (
            lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w_nd], scale=[ws_nd], bias=None,
                per_token_scale=[x_scale],
                split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                output_dtype=torch.bfloat16,
                scale_dtype=scale_dt, per_token_scale_dtype=scale_dt,
                x_dtype=fp4_dt, weight_dtype=fp4_dt,
            )[0]
        ), exp_fmt, act_fmt, "GroupedMatmul"

    raise ValueError(f"Unsupported MoE dtype: {dtype}")


# ==============================================================================
# 3. Attention Builders (GQA / MHA / MLA / Indexer / DSA / CSA / KDA / GDN / SWA)
# ==============================================================================

def _build_attention(case: CaseSpec, device) -> BuilderResult:
    op = case.op
    dtype = case.dtype
    p = case.parsed.params
    B = int(p.get("B", 1))
    Sq = int(p.get("Sq", p.get("S", 1024)))
    Skv = int(p.get("Skv", p.get("S", Sq)))
    Hq = int(p.get("hq", 32))
    Hkv = int(p.get("hkv", max(1, Hq // 4)))
    Dqk = int(p.get("dqk", p.get("d", 128)))
    Dv = int(p.get("dv", p.get("d", 128)))
    is_decode = bool(p.get("is_decode", False)) or (Sq <= 16 and Skv >= 1024)

    # Attention Sink (standalone FIA V2 learnable_sink)
    if op == "Attention Sink":
        M = int(p.get("M", 128))
        H = int(p.get("H", 32))
        dt = _float_dtype(dtype)
        q = torch.randn((1, M, H, 128), dtype=dt, device=device)
        k = torch.randn((1, M, 8, 128), dtype=dt, device=device)
        v = torch.randn((1, M, 8, 128), dtype=dt, device=device)
        sink = torch.randn((H,), dtype=dt, device=device)
        fn = _require_attr(torch_npu, "npu_fused_infer_attention_score_v2")
        return (
            lambda: fn(
                q, k, v, num_query_heads=H, num_key_value_heads=8,
                input_layout="BSND", softmax_scale=1.0 / math.sqrt(128), learnable_sink=sink,
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    # FlashAttention (GQA)
    if op == "FlashAttention (GQA)":
        if dtype == "MXFP8":
            mod = _import_optional("cann_ops_transformer.ops")
            fn = _require_attr(mod, "quant_flash_attn")
            fp8_dt = _require_attr(torch, "float8_e4m3fn")
            q_bf16 = torch.randn((B, Sq, Hq, Dqk), dtype=torch.bfloat16, device=device)
            k_bf16 = torch.randn((B, Skv, Hkv, Dqk), dtype=torch.bfloat16, device=device)
            v_bf16 = torch.randn((B, Skv, Hkv, Dv), dtype=torch.bfloat16, device=device)
            q, q_s = torch_npu.npu_dynamic_mx_quant(q_bf16, dst_type=fp8_dt)
            k, k_s = torch_npu.npu_dynamic_mx_quant(k_bf16, dst_type=fp8_dt)
            v, v_s = torch_npu.npu_dynamic_mx_quant(v_bf16, dst_type=fp8_dt)
            return (
                lambda: fn(q, k, v, q_s, k_s, v_s, num_heads=Hq, num_key_value_heads=Hkv, scale=1.0 / math.sqrt(Dqk))
            ), "N/A", "N/A", "QuantFlashAttn|Attention"

        if dtype == "W8A8":
            q = torch.randn((B, Sq, Hq, Dqk), dtype=torch.bfloat16, device=device)
            k = torch.randint(-127, 127, (B, Skv, Hkv, Dqk), dtype=torch.int8, device=device)
            v = torch.randint(-127, 127, (B, Skv, Hkv, Dv), dtype=torch.int8, device=device)
            k_scale = torch.ones((Hkv, Dqk), dtype=torch.bfloat16, device=device) * 0.01
            v_scale = torch.ones((Hkv, Dv), dtype=torch.bfloat16, device=device) * 0.01
            return (
                lambda: torch_npu.npu_fused_infer_attention_score(
                    q, k, v, num_heads=Hq, num_key_value_heads=Hkv,
                    input_layout="BSND", scale=1.0 / math.sqrt(Dqk),
                    antiquant_scale=k_scale, antiquant_offset=None,
                )
            ), "N/A", "N/A", "FusedInferAttentionScore"

        dt = _float_dtype(dtype)
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, Hkv, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Skv, Hkv, Dv), dtype=dt, device=device)
        return (
            lambda: torch_npu.npu_fused_infer_attention_score(
                q, k, v, num_heads=Hq, num_key_value_heads=Hkv,
                input_layout="BSND", scale=1.0 / math.sqrt(Dqk),
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    # Multi-Head Attention / Cross Attention / ViT / Audio / MoonViT
    if op in ("Multi-Head Attention", "Cross Attention", "ViT 自注意力", "音频编码器自注意力", "MoonViT 视觉自注意力"):
        dt = _float_dtype(dtype)
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, Hq, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Skv, Hq, Dv), dtype=dt, device=device)
        if op in ("音频编码器自注意力", "ViT 自注意力", "MoonViT 视觉自注意力"):
            return (
                lambda: torch_npu.npu_fusion_attention(q, k, v, Hq, "BSND", scale=1.0 / math.sqrt(Dqk))
            ), "N/A", "N/A", "FlashAttention"
        return (
            lambda: torch_npu.npu_fused_infer_attention_score(
                q, k, v, num_heads=Hq, num_key_value_heads=Hq,
                input_layout="BSND", scale=1.0 / math.sqrt(Dqk),
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    # Sliding Window Attention
    if op == "Sliding Window Attention":
        dt = _float_dtype(dtype)
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, Hkv, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Skv, Hkv, Dv), dtype=dt, device=device)
        mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
        return (
            lambda: torch_npu.npu_fused_infer_attention_score(
                q, k, v, num_heads=Hq, num_key_value_heads=Hkv,
                input_layout="BSND", scale=1.0 / math.sqrt(Dqk),
                sparse_mode=4, pre_tokens=4096, next_tokens=0, atten_mask=mask,
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    # MLA / Kimi Gated MLA
    if op in ("MLA 注意力", "Kimi Gated MLA"):
        dt = _float_dtype(dtype) if dtype in ("BF16", "FP16") else torch.bfloat16
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, 1, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Skv, 1, Dv), dtype=dt, device=device)
        gate = torch.randn((B, Sq, Hq, Dv), dtype=dt, device=device) if op == "Kimi Gated MLA" else None
        if is_decode and hasattr(torch_npu, "npu_fused_infer_attention_score_v2"):
            fn = torch_npu.npu_fused_infer_attention_score_v2
            if gate is not None:
                return (
                    lambda: fn(q, k, v, num_query_heads=Hq, num_key_value_heads=1, input_layout="BSND", softmax_scale=1.0 / math.sqrt(Dqk))[0] * torch.sigmoid(gate)
                ), "N/A", "N/A", "FusedInferAttentionScore"
            return (
                lambda: fn(q, k, v, num_query_heads=Hq, num_key_value_heads=1, input_layout="BSND", softmax_scale=1.0 / math.sqrt(Dqk))
            ), "N/A", "N/A", "FusedInferAttentionScore"
        if gate is not None:
            return (
                lambda: torch_npu.npu_fused_infer_attention_score(q, k, v, num_heads=Hq, num_key_value_heads=1, input_layout="BSND", scale=1.0 / math.sqrt(Dqk))[0] * torch.sigmoid(gate)
            ), "N/A", "N/A", "FusedInferAttentionScore"
        return (
            lambda: torch_npu.npu_fused_infer_attention_score(
                q, k, v, num_heads=Hq, num_key_value_heads=1,
                input_layout="BSND", scale=1.0 / math.sqrt(Dqk),
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    # Lightning Indexer
    if op == "Lightning Indexer":
        topk = min(2048, Skv)
        if dtype in ("W8A8", "MXFP4"):
            mod = _import_optional("cann_ops_transformer.ops")
            fn = _require_attr(mod, "quant_lightning_indexer")
            dt_q = getattr(torch, "float8_e4m3fn", torch.int8) if dtype == "W8A8" else _require_attr(torch_npu, "float4_e2m1fn_x2")
            q_bf = torch.randn((B, Sq, Hq, Dqk), dtype=torch.bfloat16, device=device)
            k_bf = torch.randn((B, Skv, 1, Dqk), dtype=torch.bfloat16, device=device)
            w = torch.randn((B, Sq, Hq), dtype=torch.bfloat16, device=device)
            q, qs = torch_npu.npu_dynamic_mx_quant(q_bf, dst_type=dt_q)
            k, ks = torch_npu.npu_dynamic_mx_quant(k_bf, dst_type=dt_q)
            return (lambda: fn(q, k, w, qs, ks, sparse_count=topk)), "N/A", "N/A", "LightningIndexer"
        dt = _float_dtype(dtype)
        fn = _require_attr(torch_npu, "npu_lightning_indexer")
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, 1, Dqk), dtype=dt, device=device)
        w = torch.randn((B, Sq, Hq), dtype=dt, device=device)
        return (
            lambda: fn(q, k, w, layout_query="BSND", layout_key="BSND", sparse_count=topk)
        ), "N/A", "N/A", "LightningIndexer"

    # DSA / CSA / Kimi Gated DSA
    if op in ("DSA 稀疏注意力", "CSA 压缩稀疏注意力", "Kimi Gated DSA"):
        topk = min(2048, Skv)
        eff_hq = 128 if 64 < Hq < 128 else Hq
        dt = _float_dtype(dtype) if dtype in ("BF16", "FP16") else torch.bfloat16
        fn = getattr(torch_npu, "npu_sparse_flash_attention", None)
        if fn is None:
            c_ascend = getattr(torch.ops, "_C_ascend", None)
            fn = _require_attr(c_ascend, "npu_sparse_flash_attention")
        q = torch.randn((B, Sq, eff_hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Skv, 1, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Skv, 1, Dqk), dtype=dt, device=device)
        q_rope = torch.randn((B, Sq, eff_hq, 64), dtype=dt, device=device)
        k_rope = torch.randn((B, Skv, 1, 64), dtype=dt, device=device)
        indices = torch.randint(0, max(1, Skv), (B, Sq, 1, topk), dtype=torch.int32, device=device)
        gate = torch.randn((B, Sq, eff_hq, Dqk), dtype=dt, device=device) if op == "Kimi Gated DSA" else None
        if gate is not None:
            return (
                lambda: fn(
                    q, k, v, indices, scale_value=1.0 / math.sqrt(Dqk + 64),
                    query_rope=q_rope, key_rope=k_rope, sparse_block_size=1,
                    layout_query="BSND", layout_kv="BSND", sparse_mode=3, attention_mode=2,
                )[0] * torch.sigmoid(gate)
            ), "N/A", "N/A", "SparseFlashAttention"
        return (
            lambda: fn(
                q, k, v, indices, scale_value=1.0 / math.sqrt(Dqk + 64),
                query_rope=q_rope, key_rope=k_rope, sparse_block_size=1,
                layout_query="BSND", layout_kv="BSND", sparse_mode=3, attention_mode=2,
            )
        ), "N/A", "N/A", "SparseFlashAttention"

    # KDA 线性注意力 (Prefill: chunk_kda_fwd / Decode: recurrent_kda)
    if op == "KDA 线性注意力":
        dt = _float_dtype(dtype)
        mod = _import_optional("fla_npu.ops.ascendc")
        if is_decode and hasattr(mod, "recurrent_kda"):
            fn = getattr(mod, "recurrent_kda")
            q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
            k = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
            v = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
            g = torch.randn((B, Sq, Hq, Dqk), dtype=torch.float32, device=device)
            beta = torch.sigmoid(torch.randn((B, Sq, Hq), dtype=dt, device=device))
            state = torch.randn((B, Hq, Dqk, Dqk), dtype=torch.float32, device=device)
            return (lambda: fn(q, k, v, g, beta, scale=1.0 / math.sqrt(Dqk), initial_state=state)), "N/A", "N/A", "Kda"
        fn = _require_attr(mod, "chunk_kda_fwd")
        q = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Sq, Hq, Dqk), dtype=dt, device=device)
        g = torch.randn((B, Sq, Hq, Dqk), dtype=torch.float32, device=device)
        beta = torch.sigmoid(torch.randn((B, Sq, Hq), dtype=dt, device=device))
        return (lambda: fn(q, k, v, g, beta, 1.0 / math.sqrt(Dqk))), "N/A", "N/A", "Kda"

    # Qwen GatedDeltaNet (Prefill: chunk_gated_delta_rule_fwd / Decode: fused_recurrent_gated_delta_rule_fwd)
    if op == "Qwen GatedDeltaNet":
        dt = _float_dtype(dtype)
        mod = _import_optional("fla_npu.ops.ascendc")
        hv = int(p.get("hv", Hq))
        hk = int(p.get("hk", Hkv))
        if is_decode and hasattr(mod, "fused_recurrent_gated_delta_rule_fwd"):
            fn = getattr(mod, "fused_recurrent_gated_delta_rule_fwd")
            q = torch.randn((B, Sq, hk, Dqk), dtype=dt, device=device)
            k = torch.randn((B, Sq, hk, Dqk), dtype=dt, device=device)
            v = torch.randn((B, Sq, hv, Dqk), dtype=dt, device=device)
            g = torch.full((B, Sq, hv), -0.1, dtype=torch.float32, device=device)
            beta = torch.sigmoid(torch.randn((B, Sq, hv), dtype=dt, device=device))
            return (lambda: fn(q, k, v, g, beta, scale=1.0 / math.sqrt(Dqk))), "N/A", "N/A", "GatedDelta"
        fn = _require_attr(mod, "chunk_gated_delta_rule_fwd")
        q = torch.randn((B, Sq, hv, Dqk), dtype=dt, device=device)
        k = torch.randn((B, Sq, hv, Dqk), dtype=dt, device=device)
        v = torch.randn((B, Sq, hv, Dqk), dtype=dt, device=device)
        g = torch.full((B, Sq, hv), -0.1, dtype=torch.float32, device=device)
        beta = torch.sigmoid(torch.randn((B, Sq, hv), dtype=dt, device=device))
        return (lambda: fn(q, k, v, g, beta, scale=1.0 / math.sqrt(Dqk), layout="BSND")), "N/A", "N/A", "GatedDelta"

    # Mamba / SSM
    if op == "Mamba / SSM 状态扫描":
        raise ImportError("Mamba / SSM uses upstream Triton kernels (mamba_chunk_scan_combined_varlen / selective_state_update)")

    raise ValueError(f"Unhandled Attention op: {op}")


# ==============================================================================
# 4. Vector / Quant / Memory / Comm
# ==============================================================================

def _build_vector(case: CaseSpec, device) -> BuilderResult:
    op = case.op
    dtype = case.dtype
    p = case.parsed.params
    dt = _float_dtype(dtype) if dtype in ("BF16", "FP16") else torch.bfloat16

    if op == "ALiBi 位置偏置":
        raise NotImplementedError("ALiBi slopes are not passed to any NPU attention kernel in vllm-ascend")

    M = int(p.get("M", p.get("S", 128)))
    H = int(p.get("H", p.get("d2", 5120)))
    if case.parsed.kind == "vec_3d":
        d1, d2 = int(p["d1"]), int(p["d2"])
        H = d1 * d2

    if op == "AddRMSNorm":
        x = torch.randn((M, H), dtype=dt, device=device)
        res = torch.randn((M, H), dtype=dt, device=device)
        gamma = torch.ones((H,), dtype=dt, device=device)
        return (lambda: torch_npu.npu_add_rms_norm(x, res, gamma, 1e-6)), "N/A", "N/A", "AddRmsNorm"

    if op == "Residual Add":
        a = torch.randn((M, H), dtype=dt, device=device)
        b = torch.randn((M, H), dtype=dt, device=device)
        return (lambda: torch.add(a, b)), "N/A", "N/A", "Add"

    if op == "RMSNorm（非融合）":
        x = torch.randn((M, H), dtype=dt, device=device)
        gamma = torch.ones((H,), dtype=dt, device=device)
        return (lambda: torch_npu.npu_rms_norm(x, gamma, 1e-6)), "N/A", "N/A", "RmsNorm"

    if op == "Q/K per-head Norm":
        if case.parsed.kind == "vec_3d":
            x = torch.randn((M, int(p["d1"]), int(p["d2"])), dtype=dt, device=device)
            gamma = torch.ones((int(p["d2"]),), dtype=dt, device=device)
        else:
            x = torch.randn((M, H), dtype=dt, device=device)
            gamma = torch.ones((H,), dtype=dt, device=device)
        return (lambda: torch_npu.npu_rms_norm(x, gamma, 1e-6)), "N/A", "N/A", "RmsNorm"

    if op == "LayerNorm":
        if case.parsed.kind == "vec_3d":
            d1, d2 = int(p["d1"]), int(p["d2"])
            x = torch.randn((M, d1, d2), dtype=dt, device=device)
            w = torch.ones((d2,), dtype=dt, device=device)
            b = torch.zeros((d2,), dtype=dt, device=device)
            return (lambda: F.layer_norm(x, (d2,), w, b, 1e-5)), "N/A", "N/A", "LayerNorm"
        x = torch.randn((M, H), dtype=dt, device=device)
        w = torch.ones((H,), dtype=dt, device=device)
        b = torch.zeros((H,), dtype=dt, device=device)
        return (lambda: F.layer_norm(x, (H,), w, b, 1e-5)), "N/A", "N/A", "LayerNorm"

    if op == "SwiGLU 激活":
        x = torch.randn((M, H * 2), dtype=dt, device=device)
        return (lambda: torch_npu.npu_swiglu(x, dim=-1)), "N/A", "N/A", "SwiGlu"

    if op == "GeGLU 激活":
        x = torch.randn((M, H * 2), dtype=dt, device=device)
        return (lambda: F.gelu(x[..., :H], approximate="tanh") * x[..., H:]), "N/A", "N/A", "Gelu"

    if op == "GELU 激活":
        x = torch.randn((M, H), dtype=dt, device=device)
        return (lambda: F.gelu(x)), "N/A", "N/A", "Gelu"

    if op in ("RoPE 旋转位置编码", "mRoPE 多模态位置编码", "YaRN RoPE"):
        head_dim = 128
        n_q = max(1, H // head_dim)
        q = torch.randn((M, n_q * head_dim), dtype=dt, device=device)
        k = torch.randn((M, max(1, n_q // 4) * head_dim), dtype=dt, device=device)
        cos_sin = torch.randn((M, head_dim), dtype=dt, device=device)
        pos = torch.arange(M, dtype=torch.int64, device=device).unsqueeze(0).expand(3, M).contiguous()
        return (lambda: torch_npu.npu_mrope(pos, q, k, cos_sin, head_dim, mrope_section=[16, 24, 24])), "N/A", "N/A", "Rotary|Mrope"

    if op == "Partial RoPE":
        x = torch.randn((1, M, 1, H), dtype=dt, device=device)
        cos = torch.randn((1, M, 1, H), dtype=dt, device=device)
        sin = torch.randn((1, M, 1, H), dtype=dt, device=device)
        return (lambda: torch_npu.npu_rotary_mul(x, cos, sin)), "N/A", "N/A", "RotaryMul"

    if op == "Softmax":
        x = torch.randn((M, H), dtype=dt, device=device)
        return (lambda: F.softmax(x, dim=-1)), "N/A", "N/A", "Softmax"

    if op == "Logit Softcap":
        x = torch.randn((M, H), dtype=dt, device=device)
        return (lambda: torch.mul(torch.tanh(torch.div(x, 30.0)), 30.0)), "N/A", "N/A", "Tanh|Mul"

    if op == "Embedding Pooling":
        x = torch.randn((M, H), dtype=dt, device=device)
        return (lambda: torch.div(x.sum(dim=0), float(M))), "N/A", "N/A", "ReduceSum"

    if op == "音频 Mel 前端":
        T_frames = int(p.get("T_frames", 3000))
        wav = torch.randn((1, T_frames * 160), dtype=torch.float32, device=device)
        win = torch.hann_window(400, dtype=torch.float32, device=device)
        fb = torch.randn((201, 80), dtype=torch.float32, device=device)
        def run():
            frames = wav.unfold(-1, 400, 160) * win
            spec = torch.fft.rfft(frames, n=400, dim=-1)
            mag = spec.real.pow(2.0) + spec.imag.pow(2.0)
            mel = torch.matmul(mag, fb).clamp(min=1e-10).log10()
            return torch.maximum(mel, mel.max() - 8.0)
        return run, "N/A", "N/A", "MatMul|FFT"

    if op == "短卷积 Conv1d":
        B = int(p.get("B", 1))
        S = int(p.get("S", p.get("Sq", 1024)))
        D = int(p.get("d", 2048))
        x = torch.randn((B, D, S), dtype=dt, device=device)
        w = torch.randn((D, 1, 4), dtype=dt, device=device)
        return (lambda: F.silu(F.conv1d(x, w, groups=D, padding=3)[..., :S])), "ND", get_actual_fmt_label(w), "Conv|Silu"

    if op == "MoE Top-K 路由":
        x = torch.randn((M, H), dtype=torch.float32, device=device)
        return (lambda: torch_npu.npu_moe_gating_top_k(x, k=min(8, H))), "N/A", "N/A", "MoeGatingTopK"

    if op == "可学习位置编码":
        vocab = max(4096, M)
        w = torch.randn((vocab, H), dtype=dt, device=device)
        idx = torch.randint(0, vocab, (M,), dtype=torch.int64, device=device)
        return (lambda: F.embedding(idx, w)), "ND", get_actual_fmt_label(w), "Gather"

    raise ValueError(f"Unhandled Vector op: {op}")


def _build_quant(case: CaseSpec, device) -> BuilderResult:
    op = case.op
    dtype = case.dtype
    p = case.parsed.params
    M = int(p.get("M", 128))
    H = int(p.get("H", 5120))

    if op == "激活量化":
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        if dtype in ("W8A8", "W4A8-INT4"):
            return (lambda: torch_npu.npu_dynamic_quant(x)), "N/A", "N/A", "DynamicQuant"
        if dtype in ("MXFP8", "W4A8-MXFP"):
            fp8_dt = _require_attr(torch, "float8_e4m3fn")
            return (lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)), "N/A", "N/A", "DynamicMxQuant"
        if dtype == "MXFP4":
            fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
            return (lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")), "N/A", "N/A", "DynamicMxQuant"
        if dtype == "W4A4":
            quint4 = getattr(torch, "quint4x2", None) or _require_attr(torch_npu, "quint4x2")
            return (lambda: torch_npu.npu_dynamic_quant(x, dst_type=quint4)), "N/A", "N/A", "DynamicQuant"

    if op == "权重量化/反量化":
        # Load-time preprocessing or forward dequant proxy
        if dtype in ("W4A8-INT4", "W4A4"):
            w = torch.randint(-8, 7, (H, H), dtype=torch.int32, device=device)
            return (lambda: torch_npu.npu_convert_weight_to_int4pack(w)), "ND", get_actual_fmt_label(w), "Int4Pack|Quant"
        if dtype == "MXFP8":
            fp8_dt = _require_attr(torch, "float8_e4m3fn")
            w = torch.randn((H, H), dtype=torch.bfloat16, device=device)
            return (lambda: torch_npu.npu_dynamic_mx_quant(w, dst_type=fp8_dt)), "ND", get_actual_fmt_label(w), "DynamicMxQuant"
        w = torch.randn((H, H), dtype=torch.bfloat16, device=device)
        return (lambda: torch_npu.npu_format_cast(w, 29)), "FRACTAL_NZ", get_actual_fmt_label(w), "TransData"

    if op == "KV Cache 量化":
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        if dtype == "MXFP8":
            fp8_dt = _require_attr(torch, "float8_e4m3fn")
            return (lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)), "N/A", "N/A", "DynamicMxQuant"
        if dtype == "MXFP4":
            fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
            return (lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")), "N/A", "N/A", "DynamicMxQuant"
        scale = torch.ones((H,), dtype=torch.bfloat16, device=device)
        offset = torch.zeros((H,), dtype=torch.bfloat16, device=device)
        return (lambda: torch_npu.npu_quantize(x, scale, offset, torch.qint8, -1, False)), "N/A", "N/A", "Quant"

    if op == "KV Cache 反量化":
        # On A5, KV dequant is fused inside decode attention (proxy: FIA / anti_quant)
        B = int(p.get("B", 1))
        Skv = int(p.get("Skv", 4096))
        D = int(p.get("D", 576))
        x = torch.randint(-127, 127, (B, min(Skv, 16384), D), dtype=torch.int8, device=device)
        scale = torch.ones((D,), dtype=torch.bfloat16, device=device) * 0.01
        return (lambda: torch_npu.npu_anti_quant(x, scale, dst_dtype=torch.bfloat16)), "N/A", "N/A", "AntiQuant"

    raise ValueError(f"Unhandled Quant op: {op}")


def _build_memory(case: CaseSpec, device) -> BuilderResult:
    op = case.op
    dtype = case.dtype
    p = case.parsed.params
    dt = _float_dtype(dtype) if dtype in ("BF16", "FP16") else torch.bfloat16
    M = int(p.get("M", p.get("S", 128)))
    H = int(p.get("H", 5120))

    if op == "Token Embedding":
        vocab = 129280
        w = torch.randn((vocab, H), dtype=dt, device=device)
        idx = torch.randint(0, vocab, (M,), dtype=torch.int64, device=device)
        return (lambda: F.embedding(idx, w)), "ND", get_actual_fmt_label(w), "Gather"

    if op == "纯拷贝":
        src = torch.randn((M, H), dtype=dt, device=device)
        if dtype not in ("BF16", "FP16"):
            src = src.to(torch.int8)
        dst = torch.empty_like(src)
        return (lambda: dst.copy_(src)), "N/A", "N/A", "Copy|MemCpy"

    if op == "KV Cache 写入":
        head_dim = 128 if H % 128 == 0 else H
        n_heads = max(1, H // head_dim)
        cache_dt = dt if dtype in ("BF16", "FP16") else torch.int8
        k = torch.randn((M, n_heads, head_dim), dtype=dt, device=device).to(cache_dt)
        v = torch.randn((M, n_heads, head_dim), dtype=dt, device=device).to(cache_dt)
        num_blocks = max(64, _cdiv(M, 128))
        kc = torch.empty((num_blocks, 128, n_heads, head_dim), dtype=cache_dt, device=device)
        vc = torch.empty((num_blocks, 128, n_heads, head_dim), dtype=cache_dt, device=device)
        slot = torch.arange(M, dtype=torch.int32, device=device)
        return (lambda: torch_npu.npu_scatter_pa_kv_cache(k, v, kc, vc, slot, cache_mode="Norm")), "N/A", "N/A", "ScatterPaKvCache"

    if op in ("KV Cache 读取（decode）", "Paged KV Gather"):
        B = int(p.get("B", 1))
        Skv = int(p.get("Skv", 4096))
        D = int(p.get("D", 576))
        head_dim = 128 if D % 128 == 0 else D
        n_kv = max(1, D // head_dim)
        num_blocks = max(64, _cdiv(Skv, 128))
        cache_dt = dt if dtype in ("BF16", "FP16") else torch.int8
        kc = torch.empty((num_blocks, 128, n_kv, head_dim), dtype=cache_dt, device=device)
        vc = torch.empty((num_blocks, 128, n_kv, head_dim), dtype=cache_dt, device=device)
        bt = torch.arange(min(num_blocks, _cdiv(Skv, 128)), dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
        if op == "Paged KV Gather":
            fn = _require_attr(torch_npu, "npu_gather_pa_kv_cache")
            seq_lens = torch.full((B,), Skv, dtype=torch.int32, device=device)
            k_out = torch.empty((B * Skv, n_kv, head_dim), dtype=cache_dt, device=device)
            v_out = torch.empty((B * Skv, n_kv, head_dim), dtype=cache_dt, device=device)
            return (lambda: fn(kc, vc, bt, seq_lens, k_out, v_out)), "N/A", "N/A", "GatherPaKvCache"
        # Decode KV read via FIA (single-token query)
        q = torch.randn((B, 1, max(8, n_kv * 4), head_dim), dtype=dt, device=device)
        k_dense = torch.randn((B, min(Skv, 16384), n_kv, head_dim), dtype=dt, device=device)
        v_dense = torch.randn((B, min(Skv, 16384), n_kv, head_dim), dtype=dt, device=device)
        return (
            lambda: torch_npu.npu_fused_infer_attention_score(
                q, k_dense, v_dense, num_heads=q.shape[2], num_key_value_heads=n_kv,
                input_layout="BSND", scale=1.0 / math.sqrt(head_dim),
            )
        ), "N/A", "N/A", "FusedInferAttentionScore"

    if op == "Pixel Shuffle / 视觉下采样":
        S = int(p.get("S", 1024))
        D = int(p.get("D", 1024))
        h, w = _factor_even_hw(S)
        x = torch.randn((1, h, w, D), dtype=dt, device=device)
        return (lambda: x.view(1, h // 2, 2, w // 2, 2, D).permute(0, 1, 3, 2, 4, 5).contiguous()), "N/A", "N/A", "Transpose|Copy"

    if op == "MoE Token Permute":
        tokens = torch.randn((M, H), dtype=dt, device=device)
        indices = torch.randint(0, 256, (M, 8), dtype=torch.int32, device=device)
        return (lambda: torch_npu.npu_moe_token_permute(tokens, indices)), "N/A", "N/A", "MoeTokenPermute"

    if op == "MoE Token Unpermute":
        permuted = torch.randn((M * 8, H), dtype=dt, device=device)
        sorted_idx = torch.randperm(M * 8, dtype=torch.int32, device=device)
        probs = torch.softmax(torch.randn((M, 8), dtype=torch.float32, device=device), dim=-1).to(dt)
        return (lambda: torch_npu.npu_moe_token_unpermute(permuted, sorted_idx, probs)), "N/A", "N/A", "MoeTokenUnpermute"

    if op == "N-Gram 查表":
        if case.parsed.kind == "vec_3d":
            n_heads, d_head = int(p["d1"]), int(p["d2"])
            table = torch.randn((65536, d_head), dtype=dt, device=device)
            idx = torch.randint(0, 65536, (M, n_heads), dtype=torch.int64, device=device)
            return (lambda: F.embedding(idx, table)), "ND", get_actual_fmt_label(table), "Gather"
        table = torch.randn((65536, H), dtype=dt, device=device)
        idx = torch.randint(0, 65536, (M,), dtype=torch.int64, device=device)
        return (lambda: F.embedding(idx, table)), "ND", get_actual_fmt_label(table), "Gather"

    raise ValueError(f"Unhandled Memory op: {op}")


def _build_comm(case: CaseSpec, device) -> BuilderResult:
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() < 2:
        raise RuntimeError("SKIP_DIST: multi-card Comm requires torchrun --nproc_per_node>=2")
    world = dist.get_world_size()
    op = case.op
    dtype = case.dtype
    p = case.parsed.params
    M = int(p.get("M", 128))
    H = int(p.get("H", 5120))
    topk = int(p.get("topk", 8))
    dt = _float_dtype(dtype) if dtype in ("BF16", "FP16") else torch.int8

    if op == "AllReduce（TP）":
        x = torch.ones((M, H), dtype=dt, device=device)
        return (lambda: dist.all_reduce(x)), "N/A", "N/A", "AllReduce"
    if op == "AllGather（TP/CP）":
        x = torch.ones((M, H), dtype=dt, device=device)
        out = torch.empty((M * world, H), dtype=dt, device=device)
        return (lambda: dist.all_gather_into_tensor(out, x)), "N/A", "N/A", "AllGather"
    if op == "ReduceScatter（TP）":
        x = torch.ones((M * world, H), dtype=dt, device=device)
        out = torch.empty((M, H), dtype=dt, device=device)
        return (lambda: dist.reduce_scatter_tensor(out, x)), "N/A", "N/A", "ReduceScatter"
    if op in ("All2All Dispatch（EP）", "All2All Combine（EP）"):
        x = torch.ones((M * topk, H), dtype=dt, device=device)
        out = torch.empty_like(x)
        return (lambda: dist.all_to_all_single(out, x)), "N/A", "N/A", "AlltoAll"
    if op == "P2P Send/Recv（PP）":
        x = torch.ones((M, H), dtype=dt, device=device)
        rank = dist.get_rank()
        if rank == 0:
            return (lambda: dist.send(x, dst=1)), "N/A", "N/A", "Send"
        if rank == 1:
            return (lambda: dist.recv(x, src=0)), "N/A", "N/A", "Recv"
        return (lambda: None), "N/A", "N/A", ""
    if op == "KV Cache Pool 传输":
        x = torch.ones((M, H), dtype=dt, device=device)
        return (lambda: dist.broadcast(x, src=0)), "N/A", "N/A", "Broadcast"
    raise ValueError(f"Unhandled Comm op: {op}")


# ==============================================================================
# 5. DeepInfer V4.1 & 依赖库 (DeepGEMM / FlashMLA / DeepSelect / DeepEP / MegaMoE)
# ==============================================================================

def _make_deepgemm_operand(shape: Tuple[int, ...], gran: Tuple[int, ...], dtype_str: str, device):
    sf_shape = tuple(_aligned(s, g) // g for s, g in zip(shape, gran))
    if dtype_str in ("MXFP8", "FP8"):
        fp8_dt = _require_attr(torch, "float8_e4m3fn")
        sf_table = torch.tensor((2.0 ** -9, 2.0 ** -8, 2.0 ** -7), dtype=torch.float32, device=device)
        sf = sf_table[torch.randint(0, 3, sf_shape, device=device)].contiguous()
        raw = torch.randint(0, 254, shape, dtype=torch.uint8, device=device)
        raw = raw + (raw >= 0x7F).to(torch.uint8)
        return raw.view(fp8_dt).contiguous(), sf
    if dtype_str in ("MXFP4", "FP4"):
        sf_table = torch.tensor((0.25, 0.5, 1.0), dtype=torch.float32, device=device)
        sf = sf_table[torch.randint(0, 3, sf_shape, device=device)].contiguous()
        packed = (*shape[:-1], shape[-1] // 2)
        data = torch.randint(-128, 128, packed, dtype=torch.int8, device=device).contiguous()
        return data, sf
    raise ValueError(f"Unsupported DeepGEMM operand dtype: {dtype_str}")


def _build_deepinfer_and_libs(case: CaseSpec, device) -> BuilderResult:
    op = case.op
    dtype = case.dtype
    p = case.parsed.params

    # FlashMLA Dense Prefill (CUDA-only in repo)
    if op in ("FlashMLA 稠密 Prefill", "FlashMLA 稠密 Prefill（128 头）"):
        raise NotImplementedError("FlashMLA dense_prefill_fwd is CUDA SM100/103 only in FlashMLA repo (Ascend not implemented)")

    # FlashMLA Sparse Prefill / V4.1 MLA / V4.1 DSA
    if op in ("FlashMLA 稀疏 Prefill（KV 8K）", "FlashMLA 稀疏 Prefill（KV 32K）", "V4.1 MLA", "V4.1 DSA 稀疏注意力"):
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_mla_sparse_fwd")
        Sq = int(p.get("Sq", p.get("S", 4096)))
        Skv = int(p.get("Skv", Sq))
        Hq = int(p.get("hq", 64))
        D = int(p.get("d", 512))
        topk = min(512, Skv)
        q = torch.randn((Sq, Hq, D), dtype=torch.bfloat16, device=device)
        kv = torch.randn((Skv, 1, D), dtype=torch.bfloat16, device=device)
        idx = torch.randint(0, max(1, Skv), (Sq, 1, topk), dtype=torch.int32, device=device)
        return (lambda: fn(q, kv, idx, sm_scale=D ** -0.5)), "N/A", "N/A", "FlashMLA|Sparse"

    # FlashMLA Sparse Decode
    if op == "FlashMLA 稀疏 Decode":
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_mla_with_kvcache")
        get_meta = _require_attr(fm, "get_mla_metadata")
        B = int(p.get("B", 1))
        Sq = int(p.get("Sq", 1))
        Skv = int(p.get("Skv", 256))
        Hq = int(p.get("hq", 64))
        D = int(p.get("d", 512))
        topk = min(512, Skv)
        q = torch.randn((B, Sq, Hq, D), dtype=torch.bfloat16, device=device)
        num_blocks = max(1, _cdiv(Skv, 64))
        k_cache = torch.randint(0, 255, (num_blocks, 64, 1, 528), dtype=torch.uint8, device=device)
        bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
        seqlens = torch.full((B,), Skv, dtype=torch.int32, device=device)
        idx = torch.randint(0, max(1, Skv), (B, Sq, topk), dtype=torch.int32, device=device)
        meta, _ = get_meta()
        return (
            lambda: fn(q, k_cache, bt, seqlens, D, meta, softmax_scale=D ** -0.5, causal=False, is_fp8_kvcache=True, indices=idx)
        ), "N/A", "N/A", "FlashMLA"

    # DeepGEMM Dense & V4.1 Dense GEMM
    if op in (
        "DeepGEMM BF16 大 GEMM", "DeepGEMM FP8 大 GEMM", "DeepGEMM FP4 大 GEMM",
        "DeepGEMM FP8 推理 2112", "DeepGEMM FP8 推理 24576", "DeepGEMM FP8 推理 32768",
        "DeepGEMM FP8 推理 7168×16384", "DeepGEMM FP8 Prefill 2112", "DeepGEMM FP8 Prefill 24576",
        "V4.1 Q 上投影", "V4.1 KV 下投影", "V4.1 Attention 输出投影",
    ):
        dg = _import_optional("deep_gemm")
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        exp_fmt = expected_weight_layout("deepgemm", dtype)
        if dtype == "BF16":
            fn = _require_attr(dg, "bf16_gemm_nt")
            a = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            b = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            d = torch.empty((M, N), dtype=torch.bfloat16, device=device)
            return (lambda: fn(a, b, d)), exp_fmt, get_actual_fmt_label(b), "gemm|MatMul"
        fn = _require_attr(dg, "fp8_fp4_gemm_nt")
        a = _make_deepgemm_operand((M, K), (1, 32), dtype, device)
        b = _make_deepgemm_operand((N, K), (1, 32), dtype, device)
        d = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        return (lambda: fn(a, b, d, recipe_a=(1, 32), recipe_b=(1, 32))), exp_fmt, get_actual_fmt_label(b[0]), "gemm|MatMul"

    # DeepGEMM M-Grouped
    if op in ("DeepGEMM M-Grouped 6144", "DeepGEMM M-Grouped 4096×2048"):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "m_grouped_fp8_fp4_gemm_nt_contiguous")
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        num_groups = 1
        align = int(dg.get_mk_alignment_for_contiguous_layout()) if hasattr(dg, "get_mk_alignment_for_contiguous_layout") else 128
        total_m = _aligned(M, align)
        g_layout = torch.tensor([M], dtype=torch.int32, device=device)
        a = _make_deepgemm_operand((total_m, K), (1, 32), "MXFP8", device)
        b = _make_deepgemm_operand((num_groups, N, K), (1, 1, 32), "MXFP8", device)
        d = torch.empty((total_m, N), dtype=torch.bfloat16, device=device)
        return (lambda: fn(a, b, d, g_layout, recipe_a=(1, 32), recipe_b=(1, 32))), "ND(DG_K_MAJOR)", get_actual_fmt_label(b[0]), "grouped"

    # V4.1 MoE Router (bf16_mega_gate)
    if op == "V4.1 MoE 路由打分":
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "bf16_mega_gate")
        M, E, H = int(p["M"]), int(p["N"]), int(p["K"])
        to_phys = torch.full((E, 33), -1, dtype=torch.int32, device=device)
        to_phys[:, 0] = torch.arange(E, dtype=torch.int32, device=device)
        lcnt = torch.ones((E,), dtype=torch.int32, device=device)
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        w = torch.randn((E, H), dtype=torch.bfloat16, device=device).mul_(H ** -0.5)
        bias = torch.randn((E,), dtype=torch.float32, device=device)
        out_i = torch.empty((M, 6), dtype=torch.int64, device=device)
        out_w = torch.empty((M, 6), dtype=torch.float32, device=device)
        return (
            lambda: fn(
                x=x, weight=w, bias=bias, to_physical_map=to_phys, logical_count=lcnt,
                num_topk=6, use_shared_as_routed=False, num_shared_experts=0,
                routed_scaling_factor=1.5, ep_rank=0, out=(out_i, out_w),
            )
        ), "ND(DG_NATIVE)", get_actual_fmt_label(w), "mega_gate"

    # V4.1 Lightning Indexer (fp8_fp4_mqa_logits)
    if op == "V4.1 Lightning Indexer":
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "fp8_fp4_mqa_logits")
        S = int(p.get("Sq", p.get("S", 4096)))
        Hq = int(p.get("hq", 64))
        D = int(p.get("d", 128))
        q = _make_deepgemm_operand((S, Hq, D), (1, 1, 32), "MXFP8", device)
        kv = _make_deepgemm_operand((S, D), (1, 32), "MXFP8", device)
        w = torch.randn((S, Hq), dtype=torch.bfloat16, device=device)
        ks = torch.zeros((S,), dtype=torch.int32, device=device)
        ke = torch.arange(1, S + 1, dtype=torch.int32, device=device)
        return (lambda: fn(q, kv, w, ks, ke, S)), "ND(DG_NATIVE)", "ND(2)", "mqa_logits"

    # V4.1 mHC prenorm (tf32_hc_prenorm_gemm)
    if op == "V4.1 mHC prenorm":
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "tf32_hc_prenorm_gemm")
        M = int(p["M"])
        n = int(p.get("d1", 24))
        k = int(p.get("d2", 20480))
        a = torch.randn((M, k), dtype=torch.bfloat16, device=device)
        b = torch.randn((n, k), dtype=torch.float32, device=device)
        d = torch.empty((M, n), dtype=torch.float32, device=device)
        sqr_sum = torch.empty((M,), dtype=torch.float32, device=device)
        return (lambda: fn(a, b, d, sqr_sum)), "ND(DG_NATIVE)", get_actual_fmt_label(b), "prenorm"

    # V4.1 mHC pre/post / C2 / Engram (TileLang / DeepInfer external kernels)
    if op in ("V4.1 mHC pre 混合", "V4.1 mHC post 回写", "V4.1 KV 压缩器（C2）", "V4.1 Engram 查表"):
        raise ImportError(f"'{op}' requires DeepInfer / tile_kernels internal package (not in public vllm-ascend)")

    # DeepSelect TopK
    if op in ("DeepSelect TopK（Indexer）", "DeepSelect TopK（B=1）", "DeepSelect TopK（Sampler）"):
        ds = _import_optional("deep_select")
        fn = _require_attr(ds, "topk")
        M, V = int(p["M"]), int(p["V"])
        topk = min(2048, V) if "Indexer" in op else min(50, V)
        x = torch.randn((M, V), dtype=torch.float32, device=device)
        return (lambda: fn(x, topk)), "N/A", "N/A", "topk|DeepSelect"

    # DeepEP / MegaMoE (EP multi-card)
    if op in ("DeepEP Dispatch（EP8）", "DeepEP Combine（EP8）", "MegaMoE Dispatch（EP8）", "MegaMoE Combine（EP8）"):
        raise RuntimeError("SKIP_DIST: DeepEP EP8 requires multi-rank EP8 launch with deep_ep.EPBuffer")
    if op in ("MegaMoE W4A8（Prefill）", "MegaMoE W4A8（Decode）", "MegaMoE W4A8（Decode·96专家）", "MegaMoE（分组 GEMM 代理）"):
        if "代理" in op:
            dg = _import_optional("deep_gemm")
            fn = _require_attr(dg, "m_grouped_fp8_fp4_gemm_nt_contiguous")
            M, H, I = int(p["M"]), int(p["H"]), int(p["I"])
            align = 128
            total_m = _aligned(M, align)
            g_layout = torch.tensor([M], dtype=torch.int32, device=device)
            a = _make_deepgemm_operand((total_m, H), (1, 32), "MXFP8", device)
            b = _make_deepgemm_operand((1, 2 * I, H), (1, 1, 32), "MXFP4", device)
            d = torch.empty((total_m, 2 * I), dtype=torch.bfloat16, device=device)
            return (lambda: fn(a, b, d, g_layout, recipe_a=(1, 32), recipe_b=(1, 32))), "ND(DG_K_MAJOR)", get_actual_fmt_label(b[0]), "grouped"
        raise RuntimeError("SKIP_DIST: deep_gemm.fp8_fp4_mega_moe requires multi-rank EP8 buffer setup")

    raise ValueError(f"Unhandled DeepInfer/Lib op: {op}")


# ==============================================================================
# Top-level Dispatcher (118 / 118 operators)
# ==============================================================================

def build_case_callable(case: CaseSpec, device, moe_fused_swiglu: bool = False) -> BuilderResult:
    """Dispatch any CaseSpec from 《昇腾A5算子_按模型与Shape展开采集表.xlsx》 to its exact A5 builder."""
    op = case.op
    cat = case.cat
    dtype = case.dtype
    p = case.parsed.params

    # Unimplemented ops explicitly documented in table
    if op == "Medusa 头":
        raise NotImplementedError("Medusa is removed/unimplemented in vllm & vllm-ascend")

    # Special GEMM ops
    if op == "Patch Merge":
        dt = _float_dtype(dtype)
        S, D = int(p.get("S", 1024)), int(p.get("D", 1024))
        x = torch.randn((1, S, D), dtype=dt, device=device)
        w1 = torch.randn((D * 4, D), dtype=dt, device=device)
        w2 = torch.randn((D, D * 4), dtype=dt, device=device)
        w1_nz, act_fmt = cast_to_nz(w1, strict=True)
        w2_nz, _ = cast_to_nz(w2, strict=True)
        return (lambda: F.linear(F.gelu(F.linear(F.layer_norm(x, (D,)), w1_nz)), w2_nz)), "FRACTAL_NZ", act_fmt, "MatMul"

    if op == "ViT Patch Embedding":
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        return _build_linear(M, N, K, dtype, device, op=op)

    # Standard Linear GEMM (R2-5, R8-17, R76-79)
    if cat == "GEMM" or op in ("MoE 共享专家", "MoE 路由打分", "LatentMoE 下投影", "LatentMoE 上投影"):
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        return _build_linear(M, N, K, dtype, device, op=op)

    # MoE Experts GroupedMatmul (R6, R7)
    if op in ("MoE 专家 gate/up", "MoE 专家 down"):
        E, M, N, K = int(p["E"]), int(p["M"]), int(p["N"]), int(p["K"])
        return _build_moe_gmm(M, N, K, E, dtype, device, fused_swiglu=(moe_fused_swiglu and op == "MoE 专家 gate/up"))

    if cat == "Attention":
        return _build_attention(case, device)
    if cat == "Vector":
        return _build_vector(case, device)
    if cat == "Quant":
        return _build_quant(case, device)
    if cat == "Memory":
        return _build_memory(case, device)
    if cat == "Comm":
        return _build_comm(case, device)
    if cat in ("DeepInfer", "依赖库"):
        return _build_deepinfer_and_libs(case, device)

    raise ValueError(f"Unsupported category/op: [{cat}] {op}")
