#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ascend 950 (A5) Weight Layout Manager (ND vs FRACTAL_NZ)
========================================================
Strictly aligned with vllm-ascend A5 source code:
  - BF16 / FP16 Linear & MoE: FRACTAL_NZ(29) (N==1 or K==1 keeps ND)
      [vllm_ascend/ops/linear.py:L146, routed_experts.py:L140]
  - W8A8 (INT8) Linear & MoE: FRACTAL_NZ(29)
      [vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:L161-164, L304-305]
  - MXFP8 Linear & MoE: FRACTAL_NZ(FP8 C0) via customize_dtype=torch.float8_e4m3fn
      [vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:L317, L622-627; nz.py:L84]
  - W4A8-INT4 Linear (single-group GMM) & MoE: int4pack -> FRACTAL_NZ(29)
      [vllm_ascend/quantization/methods/w4a8/w4a8.py:L322, L736]
  - W4A8-MXFP (MXFP4 x MXFP8) Linear & MoE:
      fp4_packed_nz (customize_dtype=float8_e4m3fn, input_dtype=float4_e2m1fn_x2) -> transpose(-1,-2) / (1,2)
      [vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py:L143-147, L387-395; nz.py:L62]
  - MXFP4 (W4A4_MXFP4) Linear & MoE: STRICTLY ND(2) (NO format_cast!)
      [vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py:L212-214, L387-405]
  - W4A4 (INT4) Linear: STRICTLY ND(2) (w4a4 cannot use NZ); MoE W4A4: UNSUPPORTED
      [vllm_ascend/quantization/methods/w4a4/w4a4_flatquant.py:L202]
  - DeepGEMM / DeepInfer: Native K-major ND contiguous + scale factor
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

try:
    import torch
except Exception:
    torch = None

try:
    import torch_npu
except Exception:
    torch_npu = None

ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

FMT_NAMES: Dict[int, str] = {
    2: "ND(2)",
    29: "FRACTAL_NZ(29)",
    50: "FRACTAL_NZ_C0_16(50)",
    51: "FRACTAL_NZ_C0_32(51)",
    52: "FRACTAL_NZ_C0_64(52)",
}

# Authoritative A5 weight layout expectation table: (kind, dtype) -> expected layout label
A5_EXPECTED_WEIGHT_LAYOUT: Dict[Tuple[str, str], str] = {
    # Linear / GEMM
    ("linear", "BF16"): "FRACTAL_NZ",
    ("linear", "FP16"): "FRACTAL_NZ",
    ("linear", "W8A8"): "FRACTAL_NZ",
    ("linear", "MXFP8"): "FRACTAL_NZ_FP8",
    ("linear", "W4A8-INT4"): "FRACTAL_NZ",
    ("linear", "W4A8-MXFP"): "FRACTAL_NZ_FP4",
    ("linear", "MXFP4"): "ND",
    ("linear", "W4A4"): "ND",
    # MoE GroupedMatmul
    ("moe", "BF16"): "FRACTAL_NZ",
    ("moe", "FP16"): "FRACTAL_NZ",
    ("moe", "W8A8"): "FRACTAL_NZ",
    ("moe", "MXFP8"): "FRACTAL_NZ_FP8",
    ("moe", "W4A8-INT4"): "FRACTAL_NZ",
    ("moe", "W4A8-MXFP"): "FRACTAL_NZ_FP4",
    ("moe", "MXFP4"): "ND",
    ("moe", "W4A4"): "UNSUPPORTED",
    # DeepGEMM / DeepInfer
    ("deepgemm", "BF16"): "ND(DG_NATIVE)",
    ("deepgemm", "MXFP8"): "ND(DG_K_MAJOR)",
    ("deepgemm", "MXFP4"): "ND(DG_K_MAJOR)",
    ("deepgemm", "W4A8-MXFP"): "ND(DG_K_MAJOR)",
}


def expected_weight_layout(kind: str, dtype: str, N: int = 0, K: int = 0) -> str:
    """Return expected A5 weight format label (handles scalar N=1 / K=1 ND exceptions)."""
    if kind == "linear" and dtype in ("BF16", "FP16") and (N == 1 or K == 1):
        return "ND(N=1/K=1)"
    return A5_EXPECTED_WEIGHT_LAYOUT.get((kind, dtype), "N/A")


def get_actual_fmt_label(tensor: Any) -> str:
    """Query actual NPU storage format via torch_npu.get_npu_format."""
    if tensor is None:
        return "N/A"
    if torch_npu is None:
        return "CPU"
    try:
        fmt = int(torch_npu.get_npu_format(tensor))
        return FMT_NAMES.get(fmt, f"FMT({fmt})")
    except Exception:
        return "UNKNOWN"


def cast_to_nz(
    tensor: Any,
    customize_dtype: Any = None,
    input_dtype: Any = None,
    strict: bool = True,
) -> Tuple[Any, str]:
    """
    Perform FRACTAL_NZ cast matching vllm_ascend/quantization/nz.py:NzCastSpec.cast().
    Returns (casted_tensor, actual_fmt_label).
    """
    if torch_npu is None or tensor.device.type != "npu":
        return tensor, get_actual_fmt_label(tensor)
    t = tensor.contiguous()
    kwargs: Dict[str, Any] = {}
    if customize_dtype is not None:
        kwargs["customize_dtype"] = customize_dtype
    if input_dtype is not None:
        kwargs["input_dtype"] = input_dtype
    try:
        out = torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ, **kwargs)
        return out, get_actual_fmt_label(out)
    except TypeError:
        # Fallback for older torch_npu builds without input_dtype / customize_dtype
        kwargs.pop("input_dtype", None)
        try:
            out = torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ, **kwargs)
            return out, get_actual_fmt_label(out)
        except TypeError:
            out = torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ)
            return out, get_actual_fmt_label(out)
    except Exception:
        if strict:
            raise
        return t, get_actual_fmt_label(t) + "_FALLBACK"


def cast_fp4_packed_nz(tensor_u8: Any, strict: bool = True) -> Tuple[Any, str]:
    """
    Match vllm_ascend/quantization/nz.py:fp4_packed_nz():
      NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2)
    Used by W4A8-MXFP Linear & MoE weights BEFORE .transpose(-1, -2) / .transpose(1, 2).
    """
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    fp4_dt = getattr(torch_npu, "float4_e2m1fn_x2", None) if torch_npu is not None else None
    return cast_to_nz(tensor_u8, customize_dtype=fp8_dt, input_dtype=fp4_dt, strict=strict)


def cast_mxfp8_nz(tensor_fp8: Any, strict: bool = True) -> Tuple[Any, str]:
    """Match vllm_ascend/quantization/nz.py:mxfp8_nz()."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    return cast_to_nz(tensor_fp8, customize_dtype=fp8_dt, strict=strict)


def normalize_mxfp_scale_2d(scale: Any) -> Any:
    """Match vllm_ascend/ops/fused_moe/moe_utils.py:maybe_normalize_mxfp_scale_layout."""
    if scale.ndim == 2:
        if scale.shape[-1] % 2 != 0:
            scale = torch.nn.functional.pad(scale, (0, 1), mode="constant", value=0)
        return scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)
    return scale


def reshape_mxfp_weight_scale_2d(scale: Any) -> Any:
    """
    Match w4a8_mxfp4.py:L146 & w4a4_mxfp4.py:L205:
      (N, K_groups) -> pad even -> (N, K_groups//2, 2) -> transpose(0, 1) -> (K_groups//2, N, 2)
    """
    if scale.ndim == 3:
        return scale.transpose(0, 1)
    n_dim, k_dim = scale.shape
    if k_dim % 2 != 0:
        scale = torch.nn.functional.pad(scale, (0, 1), mode="constant", value=0)
        k_dim += 1
    return scale.reshape(n_dim, k_dim // 2, 2).transpose(0, 1)


def reshape_mxfp_weight_scale_3d(scale: Any) -> Any:
    """
    Match w4a8_mxfp4.py:L330-343 & L393-394:
      (E, N, K_groups) -> pad even -> (E, N, K_groups//2, 2) -> transpose(-3, -2) -> (E, K_groups//2, N, 2)
    """
    if scale.ndim == 4:
        return scale.transpose(-3, -2)
    g, n, k = scale.shape
    if k % 2 != 0:
        scale = torch.nn.functional.pad(scale, (0, 1), mode="constant", value=0)
        k += 1
    return scale.reshape(g, n, k // 2, 2).transpose(-3, -2)
