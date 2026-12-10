#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
昇腾 950DT 单卡全量重测（Weight FRACTAL_NZ）+ 补测脚本
========================================================================
一次性覆盖两大部分：
  A. 之前未转 FRACTAL_NZ 的权重算子重测（严格对齐 vllm-ascend A5 NZ 策略）：
     1. [gemm_nz] 12 个多精度 Linear (BF16/FP16/W8A8/MXFP8/W4A8) + 5 个浮点 Linear (BF16/FP16)
        - BF16/FP16: w (N, K) -> npu_format_cast(29) -> F.linear
        - W8A8:      w (K, N) int8 -> npu_format_cast(29) -> npu_quant_matmul
        - MXFP8:     w (K, N) fp8 -> npu_format_cast(29, customize_dtype=float8_e4m3fn) -> npu_quant_matmul
        - W4A8:      w (1, K, N//8) int4pack -> npu_format_cast(29) -> npu_grouped_matmul
        - 注：MXFP4 Linear / Rerank Head(N=1) 按 vllm-ascend 规范保持 ND，无需重测。
     2. [moe_nz] MoE 专家 gate/up & down（E=4, M=128..8192）全精度：
        - 重测（转 FRACTAL_NZ）：BF16 / FP16 / W8A8 / W4A8
        - 补测（之前缺曲线）：MXFP8（FRACTAL_NZ + fp8 customize_dtype）/ MXFP4（A5 ND 打包）/ W4A4（int4pack）

  B. 无多 Shape 曲线 / 缺精度单卡算子补测：
     3. [deepgemm] DeepGEMM-Ascend 低比特扫 M（7 组，覆盖 10 个无图条目）：
        - DeepGEMM FP8: 7168x16384 / 2112x7168 / 24576x1536 / 32768x512 (M=128..8192)
        - DeepGEMM FP4: 7168x16384 (M=128..8192)
        - DeepGEMM M-Grouped FP8: 4096x2048 / 6144x7168 (M=512..8192, E=1)
     4. [v41] DeepInfer V4.1 单卡新算子 & 缺失精度补测：
        - V4.1 Q 上投影 / KV 下投影 / Attention 输出投影 (MXFP8 / MXFP4)
        - V4.1 MoE 路由打分 (BF16, deep_gemm.bf16_mega_gate)
        - V4.1 MLA / V4.1 DSA 稀疏注意力 (BF16, flash_mla.flash_mla_sparse_fwd)
        - V4.1 Lightning Indexer (BF16, deep_gemm.fp8_fp4_mqa_logits)
        - V4.1 mHC prenorm (BF16, deep_gemm.tf32_hc_prenorm_gemm)
        - V4.1 mHC 融合 (BF16, deep_gemm.mega_mhc) + 可选独立 TileLang 内核 (mhc_pre_mix / mhc_post / C2)

输出 CSV 完整兼容 results_v2.csv（新增末尾 weight_fmt 列实时打印 get_npu_format 实际格式：29=FRACTAL_NZ, 50=FRACTAL_NZ_C0_16, 2=ND）。

常用命令示例：
  # 1. 查看全部用例清单与分组统计
  python bench_single_card_supplement.py --list

  # 2. 推荐：隔离模式 + 断点续跑全量执行（约 660+ 条单卡用例）
  python bench_single_card_supplement.py --isolate --resume --out results_single_nz_supp.csv

  # 3. 分组执行（gemm_nz / moe_nz / deepgemm / v41）
  python bench_single_card_supplement.py --group gemm_nz  --isolate --resume --out results_gemm_nz.csv
  python bench_single_card_supplement.py --group moe_nz   --isolate --resume --out results_moe_nz.csv
  python bench_single_card_supplement.py --group deepgemm --isolate --resume --out results_deepgemm.csv
  python bench_single_card_supplement.py --group v41      --isolate --resume --out results_v41.csv

  # 4. 快速冒烟验证单算子 NZ 格式是否生效
  python bench_single_card_supplement.py --op "QKV 投影,MoE 专家 gate/up" --dtype BF16,W8A8,MXFP8,W4A8 --warmup 3 --iters 10 --out smoke_nz.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None  # 允许无 torch 环境使用 --list 检查用例清单
    F = None

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch is not None and hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    torch_npu = None
    HAS_NPU = False

ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

FMT_NAMES = {
    2: "ND(2)",
    29: "FRACTAL_NZ(29)",
    50: "FRACTAL_NZ_C0_16(50)",
}


# ==============================================================================
# 数据结构与通用工具
# ==============================================================================

@dataclass
class BenchCase:
    group: str  # gemm_nz | moe_nz | deepgemm | v41
    cat: str
    op: str
    dtype: str
    api: str
    shape_desc: str
    builder: Callable[[Any], Tuple[Callable[[], object], str]]


@dataclass
class BenchResult:
    cat: str
    op: str
    dtype: str
    api: str
    shape_desc: str
    status: str  # OK | UNSUPPORTED | MISSING_DEP | SKIP | CRASH
    timer: str = "profiler"
    median_us: Optional[float] = None
    mean_us: Optional[float] = None
    p90_us: Optional[float] = None
    kernels: str = ""
    aclnn_apis: str = ""
    prof_dir: str = ""
    error: str = ""
    weight_fmt: str = ""


CSV_FIELDS = [
    "cat", "op", "dtype", "api", "shape_desc", "status", "timer",
    "median_us", "mean_us", "p90_us", "kernels", "aclnn_apis", "prof_dir", "error", "weight_fmt",
]


def _float_dtype(dtype_str: str):
    return torch.bfloat16 if dtype_str == "BF16" else torch.float16


def _aligned(size: int, alignment: int) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _require_attr(mod, name: str):
    if mod is None or not hasattr(mod, name):
        raise ImportError(f"Missing required attribute: {name}")
    return getattr(mod, name)


def _import_optional(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception as e:
        raise ImportError(f"Optional dependency '{mod_name}' not installed: {e}") from e


def _sync(device):
    if device.type == "npu":
        torch.npu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _fmt_label(tensor) -> str:
    if torch_npu is None or tensor is None:
        return "CPU"
    try:
        fmt = int(torch_npu.get_npu_format(tensor))
        return FMT_NAMES.get(fmt, f"FMT({fmt})")
    except Exception:
        return "UNKNOWN"


def _cast_to_nz(tensor, customize_dtype=None, strict: bool = True):
    """
    严格对齐 vllm-ascend 的 FRACTAL_NZ 转换：
    - 传入 customize_dtype 时优先透传（MXFP8 需 customize_dtype=torch.float8_e4m3fn）；
    - strict=False 时（如 W4A4 实验路径），若 CANN 不支持则安全回退 ND。
    """
    if torch_npu is None or tensor.device.type != "npu":
        return tensor, _fmt_label(tensor)
    t = tensor.contiguous()
    kwargs = {}
    if customize_dtype is not None:
        kwargs["customize_dtype"] = customize_dtype
    try:
        out = torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ, **kwargs)
        return out, _fmt_label(out)
    except TypeError:
        # 兼容旧版 torch_npu 无 customize_dtype 参数
        out = torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ)
        return out, _fmt_label(out)
    except Exception:
        if strict:
            raise
        return t, _fmt_label(t) + "_FALLBACK"


def _normalize_mxfp_scale_2d(scale):
    """对齐 vllm_ascend/ops/fused_moe/moe_utils.py: maybe_normalize_mxfp_scale_layout"""
    if scale.ndim == 2:
        assert scale.shape[-1] % 2 == 0, f"Invalid MXFP scale shape: {tuple(scale.shape)}"
        return scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)
    return scale


def make_l2_flush_buf(l2_flush_mb: int, device):
    if l2_flush_mb <= 0:
        return None
    numel = (l2_flush_mb * 1024 * 1024) // 4
    return torch.empty((numel,), dtype=torch.int32, device=device)


# ==============================================================================
# 计时工具（torch_npu.profiler 纯设备端 Duration + 自动剔除 L2 刷空 kernel）
# ==============================================================================

def benchmark_event(
    fn: Callable[[], object],
    device,
    warmup: int = 10,
    iters: int = 30,
    l2_flush_buf=None,
) -> Tuple[float, float, float]:
    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    _sync(device)

    times_us: List[float] = []
    if device.type == "npu":
        start_ev = torch.npu.Event(enable_timing=True)
        end_ev = torch.npu.Event(enable_timing=True)
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            start_ev.record()
            fn()
            end_ev.record()
            end_ev.synchronize()
            times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)
    else:
        import time
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            t0 = time.perf_counter()
            fn()
            times_us.append((time.perf_counter() - t0) * 1e6)

    times_us.sort()
    med = statistics.median(times_us)
    mean = statistics.mean(times_us)
    p90 = times_us[min(len(times_us) - 1, int(len(times_us) * 0.9))]
    return round(med, 2), round(mean, 2), round(p90, 2)


def _parse_kernel_details_csv(csv_path: str, l2_numel: int, iters: int) -> Tuple[float, float, float, str]:
    l2_shape_token = str(l2_numel) if l2_numel > 0 else ""
    per_step_us: Dict[str, float] = {}
    kernel_counts: Dict[str, int] = {}
    all_target_durations: List[float] = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kname = (row.get("Name") or row.get("Op Name") or "").strip()
            ktype = (row.get("Type") or "").strip()
            in_shapes = (row.get("Input Shapes") or row.get("Input Shape") or "").strip()
            dur_str = (row.get("Duration(us)") or row.get("Task Duration(us)") or "").strip()
            if not dur_str:
                continue
            try:
                dur_us = float(dur_str)
            except ValueError:
                continue

            if l2_shape_token and l2_shape_token in in_shapes:
                continue
            if l2_numel > 0 and ktype.lower() in ("zeroslike", "fillv2", "inplacezero", "memset") and not in_shapes:
                continue

            label = kname or ktype or "unknown_kernel"
            kernel_counts[label] = kernel_counts.get(label, 0) + 1
            all_target_durations.append(dur_us)

            step_id = (row.get("Step Id") or row.get("Step") or "").strip()
            if step_id and step_id != "-1":
                per_step_us[step_id] = per_step_us.get(step_id, 0.0) + dur_us

    if not all_target_durations:
        raise RuntimeError("kernel_details.csv 中未解析到有效的设备端 kernel 记录")

    if len(per_step_us) >= 1:
        step_times = sorted(per_step_us.values())
    else:
        k_per_iter = max(1, round(len(all_target_durations) / max(1, iters)))
        step_times = [
            sum(all_target_durations[i : i + k_per_iter])
            for i in range(0, len(all_target_durations), k_per_iter)
        ]
        step_times.sort()

    med = statistics.median(step_times)
    mean = statistics.mean(step_times)
    p90 = step_times[min(len(step_times) - 1, int(len(step_times) * 0.9))]
    n_steps = max(1, len(step_times))
    k_summary = "; ".join(f"{k} x{max(1, round(v / n_steps))}" for k, v in kernel_counts.items())
    return round(med, 2), round(mean, 2), round(p90, 2), k_summary


def benchmark_with_profiler(
    fn: Callable[[], object],
    device,
    warmup: int = 5,
    iters: int = 20,
    l2_flush_buf=None,
    save_dir: Optional[str] = None,
) -> Tuple[float, float, float, str, str]:
    if device.type != "npu" or torch_npu is None:
        med, mean, p90 = benchmark_event(fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf)
        return med, mean, p90, "", ""

    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    _sync(device)

    tmp_ctx = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_dir = save_dir
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ascend_nz_prof_")
        out_dir = tmp_ctx.name

    try:
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        sched = torch_npu.profiler.schedule(wait=0, warmup=0, active=iters, repeat=1)
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            schedule=sched,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
            record_shapes=True,
            with_stack=False,
            experimental_config=exp_cfg,
        ) as prof:
            for _ in range(iters):
                if l2_flush_buf is not None:
                    l2_flush_buf.zero_()
                with torch.profiler.record_function("BENCH_TARGET_OP"):
                    fn()
                _sync(device)
                prof.step()

        csv_files = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
        if not csv_files:
            raise RuntimeError(f"未在 {out_dir} 下找到 kernel_details.csv")
        l2_numel = l2_flush_buf.numel() if l2_flush_buf is not None else 0
        med, mean, p90, kernels = _parse_kernel_details_csv(csv_files[0], l2_numel, iters)
        return med, mean, p90, kernels, (out_dir if save_dir else "")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ==============================================================================
# 1. [gemm_nz] Linear / GEMM 权重 FRACTAL_NZ 重测（严格对齐 vllm-ascend）
# ==============================================================================

def make_linear_nz_builder(M: int, N: int, K: int, dtype_str: str):
    def build(device):
        # 1a. BF16 / FP16: vllm_ascend/ops/linear.py:146 -> maybe_trans_nz(w) -> F.linear(x, w)
        if dtype_str in ("BF16", "FP16"):
            dt = _float_dtype(dtype_str)
            x = torch.randn((M, K), dtype=dt, device=device)
            w = torch.randn((N, K), dtype=dt, device=device)
            # N=1 或 K=1 保持 ND（与 vllm_ascend/ops/linear.py:88 一致）
            strict_nz = (N >= 16 and K >= 16)
            w_nz, wfmt = _cast_to_nz(w, strict=strict_nz) if (N > 1 and K > 1) else (w, _fmt_label(w))
            return (lambda: F.linear(x, w_nz)), wfmt

        # 1b. W8A8: vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:161-164
        if dtype_str == "W8A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w = torch.randint(-127, 127, (N, K), dtype=torch.int8, device=device).transpose(0, 1).contiguous()
            w_nz, wfmt = _cast_to_nz(w, strict=True)
            w_scale = torch.randn((N,), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
            return (
                lambda: torch_npu.npu_quant_matmul(
                    qx, w_nz, w_scale,
                    pertoken_scale=x_scale,
                    output_dtype=torch.bfloat16,
                )
            ), wfmt

        # 1c. MXFP8: vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:303-318
        if dtype_str == "MXFP8":
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            if fp8_dt is None:
                raise RuntimeError("torch.float8_e4m3fn unavailable")
            scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
            x_scale = _normalize_mxfp_scale_2d(x_scale)

            w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp8_dt)
            qw_t = qw.transpose(0, 1).contiguous()
            ws_t = _normalize_mxfp_scale_2d(w_scale).transpose(0, 1).contiguous()
            qw_nz, wfmt = _cast_to_nz(qw_t, customize_dtype=fp8_dt, strict=True)

            return (
                lambda: torch_npu.npu_quant_matmul(
                    qx, qw_nz, ws_t,
                    scale_dtype=scale_dt,
                    pertoken_scale=x_scale,
                    pertoken_scale_dtype=scale_dt,
                    output_dtype=torch.bfloat16,
                    group_sizes=[1, 1, 32],
                )
            ), wfmt

        # 1d. W4A8: vllm_ascend/quantization/methods/w4a8/w4a8.py:322,736 (int4pack + FRACTAL_NZ)
        if dtype_str == "W4A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w_i32 = torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
            w_int4 = torch_npu.npu_convert_weight_to_int4pack(w_i32).unsqueeze(0).contiguous()
            w_nz, wfmt = _cast_to_nz(w_int4, strict=True)
            ws_f32 = torch.randn((K // 256, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
            w_scale = torch_npu.npu_trans_quant_param(ws_f32.reshape(-1)).reshape(1, K // 256, N)
            w_bias = torch.zeros((1, N), dtype=torch.float32, device=device)
            group_list = torch.tensor([M], dtype=torch.int64, device=device)

            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx],
                    weight=[w_nz],
                    bias=[w_bias],
                    scale=[w_scale],
                    per_token_scale=[x_scale],
                    split_item=2,
                    group_list_type=1,
                    group_type=0,
                    group_list=group_list,
                    output_dtype=torch.bfloat16,
                )
            ), wfmt

        raise ValueError(f"Unsupported Linear NZ dtype: {dtype_str}")

    return build


# ==============================================================================
# 2. [moe_nz] MoE GroupedMatmul 全精度（FRACTAL_NZ 重测 + MXFP8/MXFP4/W4A4 补测）
# ==============================================================================

def make_moe_gmm_nz_builder(M: int, N: int, K: int, E: int, dtype_str: str):
    def build(device):
        if torch_npu is None:
            raise ImportError("torch_npu not available")
        group_list = torch.tensor([M // E] * E, dtype=torch.int64, device=device)

        # 2a. BF16 / FP16: routed_experts.py:140-141 -> npu_format_cast(w, FRACTAL_NZ)
        if dtype_str in ("BF16", "FP16"):
            dt = _float_dtype(dtype_str)
            x = torch.randn((M, K), dtype=dt, device=device)
            w = torch.randn((E, K, N), dtype=dt, device=device)
            w_nz, wfmt = _cast_to_nz(w, strict=True)
            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[x], weight=[w_nz],
                    split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                )
            ), wfmt

        # 2b. W8A8: w8a8_dynamic.py:304-305 -> npu_format_cast(w, FRACTAL_NZ)
        if dtype_str == "W8A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=device)
            w_nz, wfmt = _cast_to_nz(w, strict=True)
            w_scale = torch.randn((E, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx], weight=[w_nz], scale=[w_scale], per_token_scale=[x_scale],
                    split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                    output_dtype=torch.bfloat16,
                )
            ), wfmt

        # 2c. W4A8: w4a8.py:322-323 -> int4pack + FRACTAL_NZ
        if dtype_str == "W4A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w_list = [
                torch_npu.npu_convert_weight_to_int4pack(
                    torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
                )
                for _ in range(E)
            ]
            w_packed = torch.stack(w_list, dim=0).contiguous()
            w_nz, wfmt = _cast_to_nz(w_packed, strict=True)
            ws_f32 = torch.randn((E, K // 256, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
            w_scale = torch_npu.npu_trans_quant_param(ws_f32.reshape(-1)).reshape(E, K // 256, N)
            w_bias = torch.zeros((E, N), dtype=torch.float32, device=device)
            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx], weight=[w_nz], bias=[w_bias], scale=[w_scale], per_token_scale=[x_scale],
                    split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                    output_dtype=torch.bfloat16,
                )
            ), wfmt

        # 2d. MXFP8: w8a8_mxfp8.py:622-627 -> maybe_trans_nz_with_scale(..., customize_dtype=float8_e4m3fn)
        if dtype_str == "MXFP8":
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            if fp8_dt is None:
                raise RuntimeError("torch.float8_e4m3fn unavailable")
            scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")

            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
            x_scale = _normalize_mxfp_scale_2d(x_scale)

            qw_list, ws_list = [], []
            for _ in range(E):
                w_e = torch.randn((N, K), dtype=torch.bfloat16, device=device)
                qw_e, ws_e = torch_npu.npu_dynamic_mx_quant(w_e, dst_type=fp8_dt)
                qw_list.append(qw_e)
                ws_list.append(_normalize_mxfp_scale_2d(ws_e))
            w_batched = torch.stack(qw_list, dim=0).transpose(1, 2).contiguous()
            ws_batched = torch.stack(ws_list, dim=0).transpose(1, 2).contiguous()
            w_nz, wfmt = _cast_to_nz(w_batched, customize_dtype=fp8_dt, strict=True)

            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx], weight=[w_nz], scale=[ws_batched], bias=None,
                    per_token_scale=[x_scale],
                    split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                    output_dtype=torch.bfloat16,
                    scale_dtype=scale_dt, per_token_scale_dtype=scale_dt,
                )[0]
            ), wfmt

        # 2e. MXFP4: w4a4_mxfp4.py:402-405 -> 非 MegaMoe GMM 路径保持 transpose(1,2) ND（stride 表达逻辑 K）
        if dtype_str == "MXFP4":
            fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
            scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")

            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")
            x_scale = _normalize_mxfp_scale_2d(x_scale)

            qw_list, ws_list = [], []
            for _ in range(E):
                w_e = torch.randn((N, K), dtype=torch.bfloat16, device=device)
                qw_e, ws_e = torch_npu.npu_dynamic_mx_quant(w_e, dst_type=fp4_dt, round_mode="round")
                qw_list.append(qw_e)
                ws_list.append(_normalize_mxfp_scale_2d(ws_e))
            w_batched = torch.stack(qw_list, dim=0).transpose(1, 2)
            ws_batched = torch.stack(ws_list, dim=0).transpose(1, 2)

            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx], weight=[w_batched], scale=[ws_batched], bias=None,
                    per_token_scale=[x_scale],
                    split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                    output_dtype=torch.bfloat16,
                    scale_dtype=scale_dt, per_token_scale_dtype=scale_dt,
                    x_dtype=fp4_dt, weight_dtype=fp4_dt,
                )[0]
            ), _fmt_label(w_batched)

        # 2f. W4A4: quint4x2 + int4pack（尝试 NZ，不支持时自动回退 ND）
        if dtype_str == "W4A4":
            quint4 = getattr(torch, "quint4x2", None) or _require_attr(torch_npu, "quint4x2")
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x, dst_type=quint4)
            w_list = [
                torch_npu.npu_convert_weight_to_int4pack(
                    torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
                )
                for _ in range(E)
            ]
            w_packed = torch.stack(w_list, dim=0).contiguous()
            w_nz, wfmt = _cast_to_nz(w_packed, strict=False)
            w_scale = torch.randn((E, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4

            return (
                lambda: torch_npu.npu_grouped_matmul(
                    x=[qx], weight=[w_nz], scale=[w_scale], bias=None,
                    per_token_scale=[x_scale],
                    split_item=2, group_type=0, group_list=group_list, group_list_type=1,
                    output_dtype=torch.bfloat16,
                )[0]
            ), wfmt

        raise ValueError(f"Unsupported MoE dtype: {dtype_str}")

    return build


# ==============================================================================
# 3. [deepgemm] DeepGEMM-Ascend 低比特扫 M（对齐 DeepGEMM-Ascend/tests/generators.py）
# ==============================================================================

def _make_deepgemm_operand(shape: Tuple[int, ...], gran: Tuple[int, ...], dtype_str: str, device):
    sf_shape = tuple(_aligned(s, g) // g for s, g in zip(shape, gran))
    if dtype_str == "MXFP8":
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is None:
            raise RuntimeError("torch.float8_e4m3fn unavailable")
        sf_table = torch.tensor((2.0 ** -9, 2.0 ** -8, 2.0 ** -7), dtype=torch.float32, device=device)
        sf = sf_table[torch.randint(0, 3, sf_shape, device=device)].contiguous()
        raw = torch.randint(0, 254, shape, dtype=torch.uint8, device=device)
        raw = raw + (raw >= 0x7F).to(torch.uint8)
        data = raw.view(fp8_dt).contiguous()
        return data, sf

    if dtype_str == "MXFP4":
        assert shape[-1] % 2 == 0, f"FP4 K dim must be even, got {shape}"
        sf_table = torch.tensor((0.25, 0.5, 1.0), dtype=torch.float32, device=device)
        sf = sf_table[torch.randint(0, 3, sf_shape, device=device)].contiguous()
        packed_shape = (*shape[:-1], shape[-1] // 2)
        data = torch.randint(-128, 128, packed_shape, dtype=torch.int8, device=device).contiguous()
        return data, sf

    raise ValueError(f"Unsupported DeepGEMM quant dtype: {dtype_str}")


def make_deepgemm_fp8_fp4_builder(M: int, N: int, K: int, dtype_str: str):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "fp8_fp4_gemm_nt")
        a = _make_deepgemm_operand((M, K), (1, 32), dtype_str, device)
        b = _make_deepgemm_operand((N, K), (1, 32), dtype_str, device)
        d = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        return (lambda: fn(a, b, d, recipe_a=(1, 32), recipe_b=(1, 32))), "DG_K_MAJOR"
    return build


def make_deepgemm_mgrouped_builder(M: int, N: int, K: int, num_groups: int, dtype_str: str):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "m_grouped_fp8_fp4_gemm_nt_contiguous")
        get_align = getattr(dg, "get_mk_alignment_for_contiguous_layout", None)
        alignment = int(get_align()) if callable(get_align) else 128

        per_group = max(1, M // num_groups)
        psum = 0
        layout_cpu: List[int] = []
        for _ in range(num_groups):
            layout_cpu.append(psum + per_group)
            psum = _aligned(psum + per_group, alignment)
        total_m = psum
        g_layout = torch.tensor(layout_cpu, dtype=torch.int32, device=device)

        a = _make_deepgemm_operand((total_m, K), (1, 32), dtype_str, device)
        b = _make_deepgemm_operand((num_groups, N, K), (1, 1, 32), dtype_str, device)
        d = torch.empty((total_m, N), dtype=torch.bfloat16, device=device)
        return (lambda: fn(a, b, d, g_layout, recipe_a=(1, 32), recipe_b=(1, 32))), "DG_K_MAJOR"
    return build


# ==============================================================================
# 4. [v41] DeepInfer V4.1 单卡新算子 & 缺失精度补测
# ==============================================================================

def make_v41_mega_gate_builder(M: int, hidden: int = 5120, num_experts: int = 384, num_topk: int = 6):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "bf16_mega_gate")

        to_physical_map = torch.full((num_experts, 33), -1, dtype=torch.int32, device=device)
        logical_count = torch.ones((num_experts,), dtype=torch.int32, device=device)
        to_physical_map[:, 0] = torch.arange(num_experts, dtype=torch.int32, device=device)
        dup = min(num_experts, 32)
        to_physical_map[:dup, 1] = num_experts + torch.arange(dup, dtype=torch.int32, device=device)
        logical_count[:dup] = 2

        x = torch.randn((M, hidden), dtype=torch.bfloat16, device=device)
        weight = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device).mul_(hidden ** -0.5)
        bias = torch.randn((num_experts,), dtype=torch.float32, device=device)
        topk_idx = torch.empty((M, num_topk), dtype=torch.int64, device=device)
        topk_weights = torch.empty((M, num_topk), dtype=torch.float32, device=device)

        return (
            lambda: fn(
                x=x, weight=weight, bias=bias,
                to_physical_map=to_physical_map, logical_count=logical_count,
                num_topk=num_topk, use_shared_as_routed=False, num_shared_experts=0,
                routed_scaling_factor=1.5, ep_rank=0, out=(topk_idx, topk_weights),
            )
        ), "DG_NATIVE"
    return build


def _quantize_mqa_fp8(x):
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        raise RuntimeError("torch.float8_e4m3fn unavailable")
    sf_shape = (*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = x.float().reshape(sf_shape).abs().amax(dim=-1).clamp(1e-4) / 448.0
    bits = amax.view(torch.int32)
    exp = (((bits // (2 ** 23)) % 256) + (bits % (2 ** 23)).bool().int()).clamp(1, 254)
    sf_f32 = (exp << 23).view(torch.float32)
    sf_byte = exp.to(torch.uint8)
    x_quant = (x.float().reshape(sf_shape) / sf_f32[..., None]).reshape_as(x).to(fp8_dt).contiguous()
    sf_packed = (sf_byte[..., ::2].to(torch.int16) | (sf_byte[..., 1::2].to(torch.int16) << 8)).contiguous()
    return x_quant, sf_packed


def make_v41_mqa_logits_builder(S: int, num_heads: int = 64, head_dim: int = 128):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "fp8_fp4_mqa_logits")

        q_bf16 = torch.randn((S, num_heads, head_dim), dtype=torch.bfloat16, device=device)
        kv_bf16 = torch.randn((S, head_dim), dtype=torch.bfloat16, device=device)
        weights = torch.randn((S, num_heads), dtype=torch.bfloat16, device=device)
        q, q_sf = _quantize_mqa_fp8(q_bf16)
        kv, kv_sf = _quantize_mqa_fp8(kv_bf16)
        ks = torch.zeros((S,), dtype=torch.int32, device=device)
        ke = torch.arange(1, S + 1, dtype=torch.int32, device=device)
        return (lambda: fn((q, q_sf), (kv, kv_sf), weights, ks, ke, S)), "DG_NATIVE"
    return build


def make_flashmla_sparse_builder(Sq: int, Skv: int, Hq: int = 64, D: int = 512, topk: int = 512):
    def build(device):
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_mla_sparse_fwd")
        q = torch.randn((Sq, Hq, D), dtype=torch.bfloat16, device=device)
        kv = torch.randn((Skv, 1, D), dtype=torch.bfloat16, device=device)
        idx = torch.randint(0, Skv, (Sq, 1, min(topk, Skv)), dtype=torch.int32, device=device)
        return (lambda: fn(q, kv, idx, sm_scale=D ** -0.5)), "N/A"
    return build


def make_v41_mhc_prenorm_bf16_builder(M: int, hc_mult: int = 4, hidden: int = 5120):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "tf32_hc_prenorm_gemm")
        n = hc_mult * (hc_mult + 2)
        k = hc_mult * hidden
        a = torch.randn((M, k), dtype=torch.bfloat16, device=device)
        b = torch.randn((n, k), dtype=torch.float32, device=device)
        d = torch.empty((M, n), dtype=torch.float32, device=device)
        sqr_sum = torch.empty((M,), dtype=torch.float32, device=device)
        return (lambda: fn(a, b, d, sqr_sum)), "DG_NATIVE"
    return build


def make_v41_mega_mhc_builder(M: int, hc_mult: int = 4, hidden: int = 5120):
    def build(device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "mega_mhc")
        num_hc_outputs = hc_mult * (hc_mult + 2)

        x = torch.randn((M, hidden), dtype=torch.bfloat16, device=device)
        residual = torch.randn((M, hc_mult, hidden), dtype=torch.bfloat16, device=device)
        post_mix = torch.randn((M, hc_mult, 1), dtype=torch.float32, device=device).sigmoid()
        comb_res_mix = torch.rand((M, hc_mult, hc_mult), dtype=torch.float32, device=device)
        comb_res_mix = comb_res_mix / comb_res_mix.sum(-1, keepdim=True)
        shifted_prev_mix = torch.randn((M, hc_mult, 1), dtype=torch.float32, device=device).sigmoid()
        fn_w = torch.randn((num_hc_outputs, hc_mult * hidden), dtype=torch.float32, device=device).mul_(1e-2)
        mix_scales = torch.randn((3,), dtype=torch.float32, device=device).mul_(0.1)
        mix_bases = torch.randn((num_hc_outputs,), dtype=torch.float32, device=device).mul_(0.1)
        rmsnorm_weight = torch.randn((hidden,), dtype=torch.float32, device=device).mul_(0.1).add_(1.0).bfloat16()

        new_residual = torch.empty_like(residual)
        new_prev_mix = torch.empty_like(shifted_prev_mix)
        new_post_mix = torch.empty_like(post_mix)
        new_comb_res_mix = torch.empty_like(comb_res_mix)
        y_bf16 = torch.empty_like(x)

        return (
            lambda: fn(
                x=x, residual=residual, post_mix=post_mix, comb_res_mix=comb_res_mix,
                shifted_prev_mix=shifted_prev_mix, fn=fn_w, mix_scales=mix_scales,
                mix_bases=mix_bases, rmsnorm_weight=rmsnorm_weight,
                hc_mult=hc_mult, hc_norm_eps=2e-5, hc_pre_eps=3e-4, hc_post_scale=1.25,
                sinkhorn_eps=2e-6, num_sinkhorn_iters=20, rmsnorm_eps=7e-6, rmsnorm_scale=1.25,
                new_residual=new_residual, new_prev_mix=new_prev_mix,
                new_post_mix=new_post_mix, new_comb_res_mix=new_comb_res_mix,
                y_bf16=y_bf16, y_fp8=None,
            )
        ), "DG_NATIVE"
    return build


def _find_optional_fn(fn_name: str, candidate_modules: Tuple[str, ...]):
    for mname in candidate_modules:
        try:
            mod = importlib.import_module(mname)
            if hasattr(mod, fn_name):
                return getattr(mod, fn_name)
        except Exception:
            continue
    raise ImportError(
        f"未找到独立 TileLang 内核 '{fn_name}'（已检查: {', '.join(candidate_modules)}）；"
        f"融合版请参考 'V4.1 mHC 融合 (mega_mhc)'"
    )


def make_v41_tilekernel_builder(kind: str, M: int):
    mods = ("tilekernels", "tilekernels.ops", "deepinfer", "deepinfer.ops", "deep_infer", "deep_gemm.tilelang_ops")

    def build(device):
        if kind == "mhc_pre_mix":
            fn = _find_optional_fn("mhc_pre_mix_fwd", mods)
            res = torch.randn((M, 4, 5120), dtype=torch.bfloat16, device=device)
            h_pre = torch.randn((M, 4), dtype=torch.float32, device=device).softmax(-1)
            return (lambda: fn(res, h_pre)), "N/A"
        if kind == "mhc_post":
            fn = _find_optional_fn("mhc_post_fwd", mods)
            x = torch.randn((M, 5120), dtype=torch.bfloat16, device=device)
            res = torch.randn((M, 4, 5120), dtype=torch.bfloat16, device=device)
            h_post = torch.randn((M, 4), dtype=torch.float32, device=device).sigmoid()
            h_res = torch.randn((M, 4, 4), dtype=torch.float32, device=device).softmax(-1)
            return (lambda: fn(x, res, h_post, h_res)), "N/A"
        if kind == "c2_compress":
            fn = _find_optional_fn("compress_state_prefill", mods)
            score = torch.randn((M, 512), dtype=torch.float32, device=device)
            latent = torch.randn((M, 512), dtype=torch.float32, device=device)
            return (lambda: fn(score, latent)), "N/A"
        raise ValueError(kind)

    return build


# ==============================================================================
# 注册全部单卡用例（NZ 重测 + 缺口补测）
# ==============================================================================

M_STD_SWEEP = (128, 256, 512, 1024, 2048, 4096, 8192)
S_VIT_SWEEP = (256, 576, 1024, 2048, 4096)
S_AUDIO_SWEEP = (500, 1000, 1500, 3000)
M_DEEPGEMM_SWEEP = (128, 512, 1024, 2048, 4096, 8192)
M_MGROUPED_SWEEP = (512, 1024, 2048, 4096, 8192)
M_GATE_SWEEP = (1, 16, 64, 128, 512, 2048, 4096)
S_V41_SWEEP = (512, 1024, 2048, 4096, 8192)


def build_case_registry() -> List[BenchCase]:
    cases: List[BenchCase] = []

    # ------------------------------------------------------------------
    # Group 1 [gemm_nz]: 之前未转 FRACTAL_NZ 的全部 Linear 重测
    # ------------------------------------------------------------------
    multi_linear = [
        ("GEMM", "QKV 投影", 5120, 5120),
        ("GEMM", "Attention 输出投影", 5120, 5120),
        ("GEMM", "稠密 MLP gate/up", 27648, 5120),
        ("GEMM", "稠密 MLP down", 5120, 13824),
        ("MoE", "MoE 共享专家", 4096, 5120),
        ("GEMM", "LM Head", 129280, 5120),
        ("GEMM", "EAGLE3 草稿", 5120, 10240),
        ("GEMM", "Medusa 头", 129280, 5120),
        ("新模型", "MTP 草稿头", 160000, 7168),
        ("新模型", "DSpark 草稿投影", 7168, 7168),
        ("新模型", "LatentMoE 下投影", 1536, 7168),
        ("新模型", "LatentMoE 上投影", 7168, 1536),
    ]
    # 按 vllm-ascend 规范：BF16 / FP16 / W8A8 / MXFP8 / W4A8 均需转 FRACTAL_NZ（MXFP4/W4A4 Linear 保持 ND）
    for cat, op, N, K in multi_linear:
        for dt in ("BF16", "FP16", "W8A8", "MXFP8", "W4A8"):
            api = (
                "torch.nn.functional.linear" if dt in ("BF16", "FP16")
                else "torch_npu.npu_grouped_matmul" if dt == "W4A8"
                else "torch_npu.npu_quant_matmul"
            )
            for M in M_STD_SWEEP:
                cases.append(BenchCase(
                    group="gemm_nz", cat=cat, op=op, dtype=dt, api=api,
                    shape_desc=f"{M}x{N}x{K}",
                    builder=make_linear_nz_builder(M, N, K, dt),
                ))

    # 浮点单测 GEMM（注：Rerank Head N=1 按 vllm-ascend 保持 ND，此处不重测）
    float_gemms_nz = [
        ("GEMM", "ViT MLP", S_VIT_SWEEP, 4096, 1024),
        ("GEMM", "Vision-Language Projector", S_VIT_SWEEP, 5120, 1024),
        ("GEMM", "Audio-Language Projector", S_AUDIO_SWEEP, 5120, 1024),
        ("GEMM", "分类 / 奖励头", (16, 64, 128, 512, 2048), 2, 5120),
        ("MoE", "MoE 路由打分", M_STD_SWEEP, 256, 5120),
    ]
    for cat, op, m_sweep, N, K in float_gemms_nz:
        for dt in ("BF16", "FP16"):
            for M in m_sweep:
                cases.append(BenchCase(
                    group="gemm_nz", cat=cat, op=op, dtype=dt,
                    api="torch.nn.functional.linear",
                    shape_desc=f"{M}x{N}x{K}",
                    builder=make_linear_nz_builder(M, N, K, dt),
                ))

    # ------------------------------------------------------------------
    # Group 2 [moe_nz]: MoE GroupedMatmul 全精度（NZ 重测 + 缺失低比特补测）
    # ------------------------------------------------------------------
    for op, N, K in [("MoE 专家 gate/up", 4608, 5120), ("MoE 专家 down", 5120, 4608)]:
        for dt in ("BF16", "FP16", "W8A8", "W4A8", "MXFP8", "MXFP4", "W4A4"):
            for M in M_STD_SWEEP:
                cases.append(BenchCase(
                    group="moe_nz", cat="MoE", op=op, dtype=dt,
                    api="torch_npu.npu_grouped_matmul",
                    shape_desc=f"{M}x{N}x{K} (E=4)",
                    builder=make_moe_gmm_nz_builder(M, N, K, E=4, dtype_str=dt),
                ))

    # ------------------------------------------------------------------
    # Group 3 [deepgemm]: DeepGEMM-Ascend 低比特扫 M（7 组覆盖 10 个无图条目）
    # ------------------------------------------------------------------
    dg_dense_specs = [
        ("DeepGEMM FP8 大 GEMM", "MXFP8", 7168, 16384),
        ("DeepGEMM FP4 大 GEMM", "MXFP4", 7168, 16384),
        ("DeepGEMM FP8 Prefill 2112", "MXFP8", 2112, 7168),
        ("DeepGEMM FP8 Prefill 24576", "MXFP8", 24576, 1536),
        ("DeepGEMM FP8 推理 32768", "MXFP8", 32768, 512),
    ]
    for op, dt, N, K in dg_dense_specs:
        for M in M_DEEPGEMM_SWEEP:
            cases.append(BenchCase(
                group="deepgemm", cat="依赖库", op=op, dtype=dt,
                api="deep_gemm.fp8_fp4_gemm_nt",
                shape_desc=f"{M}x{N}x{K}",
                builder=make_deepgemm_fp8_fp4_builder(M, N, K, dt),
            ))

    dg_mgrouped_specs = [
        ("DeepGEMM M-Grouped 4096×2048", "MXFP8", 4096, 2048, 1),
        ("DeepGEMM M-Grouped 6144", "MXFP8", 6144, 7168, 1),
    ]
    for op, dt, N, K, E in dg_mgrouped_specs:
        for M in M_MGROUPED_SWEEP:
            cases.append(BenchCase(
                group="deepgemm", cat="依赖库", op=op, dtype=dt,
                api="deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous",
                shape_desc=f"{M}x{N}x{K} (E={E})",
                builder=make_deepgemm_mgrouped_builder(M, N, K, E, dt),
            ))

    # ------------------------------------------------------------------
    # Group 4 [v41]: DeepInfer V4.1 单卡新算子 & 缺失精度补测
    # ------------------------------------------------------------------
    v41_gemm_missing = [
        ("V4.1 Q 上投影", ("MXFP8", "MXFP4"), 32768, 1280),
        ("V4.1 KV 下投影", ("MXFP8", "MXFP4"), 576, 5120),
        ("V4.1 Attention 输出投影", ("MXFP8", "MXFP4"), 5120, 1024),
    ]
    for op, dts, N, K in v41_gemm_missing:
        for dt in dts:
            for M in M_DEEPGEMM_SWEEP:
                cases.append(BenchCase(
                    group="v41", cat="DeepInfer", op=op, dtype=dt,
                    api="deep_gemm.fp8_fp4_gemm_nt",
                    shape_desc=f"{M}x{N}x{K}",
                    builder=make_deepgemm_fp8_fp4_builder(M, N, K, dt),
                ))

    for M in M_GATE_SWEEP:
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 MoE 路由打分", dtype="BF16",
            api="deep_gemm.bf16_mega_gate",
            shape_desc=f"{M}x384x5120",
            builder=make_v41_mega_gate_builder(M, hidden=5120, num_experts=384, num_topk=6),
        ))

    for S in S_V41_SWEEP:
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 MLA", dtype="BF16",
            api="flash_mla.flash_mla_sparse_fwd",
            shape_desc=f"Sq{S}xSkv{S}xH64xD512 (top-512)",
            builder=make_flashmla_sparse_builder(S, S, Hq=64, D=512, topk=512),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 DSA 稀疏注意力", dtype="BF16",
            api="flash_mla.flash_mla_sparse_fwd",
            shape_desc=f"Sq{S}xSkv{S}xH64xD512 (top-512)",
            builder=make_flashmla_sparse_builder(S, S, Hq=64, D=512, topk=512),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 Lightning Indexer", dtype="BF16",
            api="deep_gemm.fp8_fp4_mqa_logits",
            shape_desc=f"Sq{S}xSkv{S}xH64xD128",
            builder=make_v41_mqa_logits_builder(S, num_heads=64, head_dim=128),
        ))

    for M in (128, 512, 1024, 2048, 4096, 8192):
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 mHC prenorm", dtype="BF16",
            api="deep_gemm.tf32_hc_prenorm_gemm",
            shape_desc=f"{M}x24x20480",
            builder=make_v41_mhc_prenorm_bf16_builder(M, hc_mult=4, hidden=5120),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 mHC 融合 (mega_mhc)", dtype="BF16",
            api="deep_gemm.mega_mhc",
            shape_desc=f"{M}x(4x5120)",
            builder=make_v41_mega_mhc_builder(M, hc_mult=4, hidden=5120),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 mHC pre 混合", dtype="BF16",
            api="mhc_pre_mix_fwd",
            shape_desc=f"{M}x(4x5120)",
            builder=make_v41_tilekernel_builder("mhc_pre_mix", M),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 mHC post 回写", dtype="BF16",
            api="mhc_post_fwd",
            shape_desc=f"{M}x(4x5120)",
            builder=make_v41_tilekernel_builder("mhc_post", M),
        ))
        cases.append(BenchCase(
            group="v41", cat="DeepInfer", op="V4.1 KV 压缩器（C2）", dtype="BF16",
            api="compress_state_prefill",
            shape_desc=f"{M}x512",
            builder=make_v41_tilekernel_builder("c2_compress", M),
        ))

    return cases


# ==============================================================================
# 执行引擎（支持 profiler / event / isolate 子进程 / resume 断点续跑）
# ==============================================================================

def run_single_case(
    case: BenchCase,
    device,
    timer: str,
    warmup: int,
    iters: int,
    l2_flush_buf,
    save_prof_dir: Optional[str],
    idx: int,
) -> BenchResult:
    try:
        fn, wfmt = case.builder(device)
        if timer == "profiler":
            sub_dir = None
            if save_prof_dir:
                safe_name = f"{idx:03d}_{case.op}_{case.dtype}_{case.shape_desc}".replace("/", "_").replace(" ", "_")
                sub_dir = os.path.join(save_prof_dir, safe_name[:96])
            med, mean, p90, kernels, pdir = benchmark_with_profiler(
                fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf, save_dir=sub_dir
            )
            return BenchResult(
                cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
                status="OK", timer="profiler", median_us=med, mean_us=mean, p90_us=p90,
                kernels=kernels, prof_dir=pdir, weight_fmt=wfmt,
            )
        else:
            med, mean, p90 = benchmark_event(fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf)
            return BenchResult(
                cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
                status="OK", timer="event", median_us=med, mean_us=mean, p90_us=p90, weight_fmt=wfmt,
            )
    except ImportError as e:
        return BenchResult(
            cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
            status="MISSING_DEP", timer=timer, error=str(e)[:280],
        )
    except Exception as e:
        err = f"{type(e).__name__}: {e}".replace("\n", " ")[:280]
        return BenchResult(
            cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
            status="UNSUPPORTED", timer=timer, error=err,
        )


def run_case_isolated(idx: int, args) -> BenchResult:
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--_worker-idx", str(idx),
        "--device", args.device,
        "--timer", args.timer,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--l2-flush-mb", str(args.l2_flush_mb),
    ]
    if args.save_prof_dir:
        cmd += ["--save-prof-dir", args.save_prof_dir]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        c = build_case_registry()[idx]
        return BenchResult(c.cat, c.op, c.dtype, c.api, c.shape_desc, status="CRASH", timer=args.timer, error=f"TIMEOUT>{args.timeout}s")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__BENCH_JSON__"):
            data = json.loads(line[len("__BENCH_JSON__"):])
            return BenchResult(**data)

    c = build_case_registry()[idx]
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    err = f"EXIT({proc.returncode}): " + " | ".join(tail)
    return BenchResult(c.cat, c.op, c.dtype, c.api, c.shape_desc, status="CRASH", timer=args.timer, error=err[:280])


def load_done_keys(csv_path: str) -> set:
    done = set()
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "OK":
                done.add((r.get("op", ""), r.get("dtype", ""), r.get("shape_desc", "")))
    return done


def append_csv_row(csv_path: str, res: BenchResult, write_header: bool):
    mode = "w" if write_header else "a"
    encoding = "utf-8-sig" if write_header else "utf-8"
    with open(csv_path, mode, newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(asdict(res))


def main():
    parser = argparse.ArgumentParser(description="昇腾 950DT 单卡全量重测(Weight NZ) + 补测脚本")
    parser.add_argument("--list", action="store_true", help="列出全部用例并退出")
    parser.add_argument("--group", default="all", help="分组过滤（逗号分隔）：gemm_nz,moe_nz,deepgemm,v41 或 all")
    parser.add_argument("--op", default="", help="算子名过滤（精确匹配，逗号分隔）")
    parser.add_argument("--dtype", default="", help="数据类型过滤（逗号分隔，如 BF16,FP16,W8A8,MXFP8,W4A8,MXFP4,W4A4）")
    parser.add_argument("--device", default="npu:0" if HAS_NPU else "cpu", help="设备，默认 npu:0")
    parser.add_argument("--timer", default="profiler", choices=["profiler", "event"], help="计时模式，默认 profiler")
    parser.add_argument("--warmup", type=int, default=5, help="warmup 次数，默认 5")
    parser.add_argument("--iters", type=int, default=20, help="正式采集迭代次数，默认 20")
    parser.add_argument("--l2-flush-mb", type=int, default=256, help="每次迭代前刷空 L2 Cache 大小(MB)，0 关闭")
    parser.add_argument("--isolate", action="store_true", help="每条用例独立子进程执行（推荐，防 SIGSEGV 崩盘）")
    parser.add_argument("--timeout", type=int, default=300, help="单用例超时秒数（isolate 模式），默认 300")
    parser.add_argument("--save-prof-dir", default="", help="可选：保存原始 profiler 导出目录")
    parser.add_argument("--resume", action="store_true", help="跳过 --out CSV 中已 status=OK 的用例，续写结果")
    parser.add_argument("--out", default="results_single_nz_supp.csv", help="输出 CSV 路径")
    parser.add_argument("--_worker-idx", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    all_cases = build_case_registry()

    # Worker 模式（isolate 子进程）
    if args._worker_idx >= 0:
        if torch is None:
            raise RuntimeError("PyTorch 未安装")
        c = all_cases[args._worker_idx]
        dev = torch.device(args.device)
        if dev.type == "npu":
            torch.npu.set_device(dev)
        l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)
        res = run_single_case(
            c, dev, args.timer, args.warmup, args.iters, l2_buf,
            args.save_prof_dir or None, args._worker_idx,
        )
        print("__BENCH_JSON__" + json.dumps(asdict(res), ensure_ascii=False), flush=True)
        return

    sel_groups = None if args.group.strip().lower() == "all" else {g.strip().lower() for g in args.group.split(",") if g.strip()}
    sel_ops = {o.strip() for o in args.op.split(",") if o.strip()} if args.op else None
    sel_dtypes = {d.strip().upper() for d in args.dtype.split(",") if d.strip()} if args.dtype else None

    indexed_cases = [
        (i, c) for i, c in enumerate(all_cases)
        if (sel_groups is None or c.group in sel_groups)
        and (sel_ops is None or c.op in sel_ops)
        and (sel_dtypes is None or c.dtype.upper() in sel_dtypes)
    ]

    if args.list:
        by_group: Dict[str, int] = {}
        by_op: Dict[Tuple[str, str], List[str]] = {}
        for i, c in indexed_cases:
            by_group[c.group] = by_group.get(c.group, 0) + 1
            by_op.setdefault((c.group, c.op), []).append(c.dtype)
        for (grp, op), dts in by_op.items():
            uniq_dts = list(dict.fromkeys(dts))
            print(f"  [{grp:<8}] {op:<28} | {len(dts):2d} 条 | dtypes: {', '.join(uniq_dts)}")
        print(f"\n共 {len(indexed_cases)} 条用例，分组统计: {by_group}")
        return

    if torch is None:
        raise RuntimeError("当前环境未安装 torch / torch_npu，请在昇腾 950DT 机器上运行（或使用 --list 预览用例）")

    done_keys = load_done_keys(args.out) if args.resume else set()
    need_header = not (args.resume and os.path.exists(args.out) and os.path.getsize(args.out) > 0)

    dev = torch.device(args.device)
    l2_buf = None
    if not args.isolate:
        if dev.type == "npu":
            torch.npu.set_device(dev)
        l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)

    total = len(indexed_cases)
    counts = {"OK": 0, "UNSUPPORTED": 0, "MISSING_DEP": 0, "CRASH": 0, "RESUMED_SKIP": 0}
    print(f"启动单卡 NZ 重测+补测: 共 {total} 条 | device={args.device} | timer={args.timer} | isolate={args.isolate} | out={args.out}", flush=True)

    for step, (orig_idx, c) in enumerate(indexed_cases, 1):
        key = (c.op, c.dtype, c.shape_desc)
        if key in done_keys:
            counts["RESUMED_SKIP"] += 1
            print(f"[{step:03d}/{total:03d}] {c.op:<26} | {c.dtype:<6} | {c.shape_desc:<26} | RESUME_SKIP", flush=True)
            continue

        if args.isolate:
            res = run_case_isolated(orig_idx, args)
        else:
            res = run_single_case(
                c, dev, args.timer, args.warmup, args.iters, l2_buf,
                args.save_prof_dir or None, orig_idx,
            )

        append_csv_row(args.out, res, write_header=need_header)
        need_header = False
        counts[res.status] = counts.get(res.status, 0) + 1

        if res.status == "OK":
            k_short = res.kernels.split(";")[0][:40] if res.kernels else ""
            print(
                f"[{step:03d}/{total:03d}] {c.op:<26} | {c.dtype:<6} | {c.shape_desc:<24} | OK {res.median_us:8.2f} us | {res.weight_fmt:<16} {k_short}",
                flush=True,
            )
        else:
            print(
                f"[{step:03d}/{total:03d}] {c.op:<26} | {c.dtype:<6} | {c.shape_desc:<24} | {res.status:<11} {res.error[:85]}",
                flush=True,
            )

    print(f"\n完成！统计: {counts} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
