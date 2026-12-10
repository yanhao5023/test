#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
昇腾算子全集 × 精度 · 前端接口完整基准测试脚本
================================================
严格对齐《昇腾算子全集_重构版.xlsx》中的代表 Shape 与 vllm-ascend 核查后的前端调用 API。

特性：
  1. 覆盖全部 10 大类别（GEMM / MoE / Attention / Vector / Quant / Memory / Comm / 新模型 / DeepInfer / 依赖库）
     与 7 种精度（BF16 / FP16 / W8A8 / MXFP8 / W4A8 / MXFP4 / W4A4）。
  2. 默认使用 torch_npu.profiler（--timer profiler）采集 kernel_details.csv 中的纯设备端 Duration(us)，
     同时自动捕获实际落地的底层 Kernel 名，并自动剔除 L2 Cache 刷空 kernel（默认 --l2-flush-mb 256）。
  3. 可通过 --save-prof-dir 保留原始 kernel_details.csv / trace_view.json（供 MindStudio Insight / Chrome Tracing 查看）。
  4. 支持 --isolate：每条用例独立子进程执行，防止个别 C++ SIGSEGV（如 exit 139）中断整套测试。
  5. 集合通信（Comm）支持 torchrun --nproc_per_node=N 多卡拉起，单卡运行时自动标记 SKIP。
  6. 输出标准化 CSV / JSON，可直接回填 Excel 或可视化看板。

常用命令示例：
  # 列出所有用例
  python bench_ascend_ops.py --list

  # 默认模式：torch_npu.profiler 纯设备耗时 + 256MB 刷 L2 Cache
  python bench_ascend_ops.py --cat GEMM,Attention,Vector --dtype BF16,FP16,W8A8,MXFP8 --out results_core.csv

  # 保留 profiler 原始导出文件（含 trace_view.json 和 kernel_details.csv）
  python bench_ascend_ops.py --op "QKV 投影,LM Head,AddRMSNorm" --save-prof-dir ./prof_out --out results_prof.csv

  # 隔离模式跑全量（防 SIGSEGV 崩掉后续用例）
  python bench_ascend_ops.py --isolate --out results_all.csv

  # 如需快速切换回 Event 计时或关闭 L2 刷空
  python bench_ascend_ops.py --timer event --l2-flush-mb 0 --out results_event.csv

  # 8 卡测试集合通信
  torchrun --nproc_per_node=8 bench_ascend_ops.py --cat Comm --dtype BF16,FP16,W8A8 --out results_comm.csv

  # 查看每个前端 API 实际调用的 aclnn 接口名（配合 CANN 日志）
  ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=1 python bench_ascend_ops.py --op "QKV 投影" --warmup 1 --iters 1 2>&1 | grep -i aclnn
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass, asdict
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    torch_npu = None
    HAS_NPU = False


# ==============================================================================
# 数据结构与计时工具
# ==============================================================================

@dataclass
class BenchCase:
    cat: str
    op: str
    dtype: str
    api: str
    shape_desc: str
    builder: Callable[[torch.device], Callable[[], object]]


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


def _float_dtype(dtype_str: str) -> torch.dtype:
    return torch.bfloat16 if dtype_str == "BF16" else torch.float16


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _require_attr(mod, name: str):
    if mod is None or not hasattr(mod, name):
        raise ImportError(f"Missing required attribute: {name}")
    return getattr(mod, name)


def _import_optional(mod_name: str):
    try:
        return __import__(mod_name, fromlist=["*"])
    except Exception as e:
        raise ImportError(f"Optional dependency '{mod_name}' not installed: {e}") from e


def _sync(device: torch.device):
    if device.type == "npu":
        torch.npu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_fn(
    fn: Callable[[], object],
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
    l2_flush_buf: Optional[torch.Tensor] = None,
) -> Tuple[float, float, float]:
    """返回 (median_us, mean_us, p90_us)；每次正式计时前可刷空 L2 Cache（不计入算子耗时）"""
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
            times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)  # ms -> us
    else:
        import time
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            times_us.append((t1 - t0) * 1e6)

    times_us.sort()
    med = statistics.median(times_us)
    mean = statistics.mean(times_us)
    p90 = times_us[min(len(times_us) - 1, int(len(times_us) * 0.9))]
    return round(med, 2), round(mean, 2), round(p90, 2)


def make_l2_flush_buf(l2_flush_mb: int, device: torch.device) -> Optional[torch.Tensor]:
    if l2_flush_mb <= 0:
        return None
    numel = (l2_flush_mb * 1024 * 1024) // 4
    return torch.empty((numel,), dtype=torch.int32, device=device)


def _parse_kernel_details_csv(csv_path: str, l2_numel: int, iters: int) -> Tuple[float, float, float, str]:
    """
    解析 torch_npu.profiler 生成的 kernel_details.csv：
    - 自动排除 L2 Cache 刷空产生的 kernel（通过 Input Shapes 命中 l2_numel 或 MemSet/Zero 特征）
    - 按 Step Id 汇总每次迭代的纯设备端 Duration(us)，返回 (median_us, mean_us, p90_us, kernels_summary)
    """
    l2_shape_token = str(l2_numel) if l2_numel > 0 else ""
    per_step_us: dict[str, float] = {}
    kernel_counts: dict[str, int] = {}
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

            # 过滤掉 L2 Cache 刷空 kernel（l2_buf.zero_()）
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
        # 兜底：若当前 CANN 版本未填 Step Id，按总 kernel 数 / iters 均分每次迭代
        k_per_iter = max(1, round(len(all_target_durations) / max(1, iters)))
        step_times = [
            sum(all_target_durations[i : i + k_per_iter])
            for i in range(0, len(all_target_durations), k_per_iter)
        ]
        step_times.sort()

    med = statistics.median(step_times)
    mean = statistics.mean(step_times)
    p90 = step_times[min(len(step_times) - 1, int(len(step_times) * 0.9))]

    # 每个 kernel 按单次迭代出现次数汇总
    n_steps = max(1, len(step_times))
    k_summary = "; ".join(
        f"{k} x{max(1, round(v / n_steps))}" for k, v in kernel_counts.items()
    )
    return round(med, 2), round(mean, 2), round(p90, 2), k_summary


def benchmark_with_profiler(
    fn: Callable[[], object],
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
    l2_flush_buf: Optional[torch.Tensor] = None,
    save_dir: Optional[str] = None,
) -> Tuple[float, float, float, str, str]:
    """
    使用 torch_npu.profiler 采集纯设备端 Task Duration(us) 与 Kernel 名。
    返回 (median_us, mean_us, p90_us, kernels, prof_dir)
    """
    if device.type != "npu" or torch_npu is None:
        med, mean, p90 = benchmark_fn(fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf)
        return med, mean, p90, "", ""

    # 先在 profiler 外完成 warmup，避免 warmup 污染采集结果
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
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ascend_prof_")
        out_dir = tmp_ctx.name

    try:
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        # 使用 schedule 明确标记每个 Step Id，便于按步汇总多 kernel 算子耗时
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
# 1. GEMM / Linear（含 BF16 / FP16 / W8A8 / MXFP8 / W4A8 / MXFP4 / W4A4）
# ==============================================================================

def make_linear_builder(M: int, N: int, K: int, dtype_str: str):
    def build(device: torch.device):
        if dtype_str in ("BF16", "FP16"):
            dt = _float_dtype(dtype_str)
            x = torch.randn((M, K), dtype=dt, device=device)
            w = torch.randn((N, K), dtype=dt, device=device)
            return lambda: F.linear(x, w)

        if dtype_str == "W8A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device=device)
            w_scale = torch.randn((N,), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4

            return lambda: torch_npu.npu_quant_matmul(
                qx, w, w_scale,
                pertoken_scale=x_scale,
                output_dtype=torch.bfloat16,
            )

        if dtype_str == "MXFP8":
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            if fp8_dt is None:
                raise RuntimeError("torch.float8_e4m3fn unavailable in this PyTorch build")
            scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
            group_size = 32
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8_dt)
            w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp8_dt)
            qw_t, ws_t = qw.transpose(0, 1), w_scale.transpose(0, 1)

            return lambda: torch_npu.npu_quant_matmul(
                qx, qw_t, ws_t,
                scale_dtype=scale_dt,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=scale_dt,
                output_dtype=torch.bfloat16,
                group_sizes=[1, 1, group_size],
            )

        if dtype_str == "W4A8":
            # Ascend 950 (A5) S8S4 npu_grouped_matmul: int4pack + per-group 256 int64 scale + f32 bias
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w_i32 = torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
            w_int4_packed = torch_npu.npu_convert_weight_to_int4pack(w_i32).unsqueeze(0)
            ws_f32 = torch.randn((K // 256, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4
            w_scale = torch_npu.npu_trans_quant_param(ws_f32.reshape(-1)).reshape(1, K // 256, N)
            w_bias = torch.zeros((1, N), dtype=torch.float32, device=device)
            group_list = torch.tensor([M], dtype=torch.int64, device=device)

            return lambda: torch_npu.npu_grouped_matmul(
                x=[qx],
                weight=[w_int4_packed],
                bias=[w_bias],
                scale=[w_scale],
                per_token_scale=[x_scale],
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=group_list,
                output_dtype=torch.bfloat16,
            )

        if dtype_str == "MXFP4":
            fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
            scale_dt = _require_attr(torch_npu, "float8_e8m0fnu")
            group_size = 32
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")
            w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device)
            qw, w_scale = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=fp4_dt, round_mode="round")
            qw_t, ws_t = qw.transpose(0, 1), w_scale.transpose(0, 1)

            return lambda: torch_npu.npu_quant_matmul(
                qx, qw_t, ws_t,
                scale_dtype=scale_dt,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=scale_dt,
                output_dtype=torch.bfloat16,
                x1_dtype=fp4_dt,
                x2_dtype=fp4_dt,
                group_sizes=[1, 1, group_size],
            )

        if dtype_str == "W4A4":
            quint4 = getattr(torch, "quint4x2", None) or _require_attr(torch_npu, "quint4x2")
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x, dst_type=quint4)
            w_i32 = torch.randint(-8, 7, (K, N), dtype=torch.int32, device=device)
            w_pack = torch_npu.npu_convert_weight_to_int4pack(w_i32)
            w_scale = torch.randn((N,), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4

            return lambda: torch_npu.npu_quant_matmul(
                qx, w_pack, w_scale,
                pertoken_scale=x_scale,
                output_dtype=torch.bfloat16,
            )

        raise ValueError(f"Unknown dtype: {dtype_str}")

    return build


def make_moe_gmm_builder(M: int, N: int, K: int, E: int, dtype_str: str):
    def build(device: torch.device):
        group_list = torch.tensor([M // E] * E, dtype=torch.int64, device=device)
        if dtype_str in ("BF16", "FP16"):
            dt = _float_dtype(dtype_str)
            x = torch.randn((M, K), dtype=dt, device=device)
            w = torch.randn((E, K, N), dtype=dt, device=device)
            return lambda: torch_npu.npu_grouped_matmul(
                x=[x], weight=[w], split_item=2, group_list_type=1, group_type=0, group_list=group_list
            )
        if dtype_str == "W8A8":
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            qx, x_scale = torch_npu.npu_dynamic_quant(x)
            w = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=device)
            w_scale = torch.randn((E, N), dtype=torch.float32, device=device).abs() * 0.01 + 1e-4

            return lambda: torch_npu.npu_grouped_matmul(
                x=[qx], weight=[w], scale=[w_scale], per_token_scale=[x_scale],
                split_item=2, group_list_type=1, group_type=0, group_list=group_list,
                output_dtype=torch.bfloat16,
            )
        raise NotImplementedError(f"MoE GroupedMatmul {dtype_str} requires weight NZ/MX packing")
    return build


# ==============================================================================
# 2. Attention（FIA / FA / Lightning Indexer / DSA / KDA / GatedDeltaNet）
# ==============================================================================

def make_fia_builder(S_q: int, S_kv: int, H_q: int, H_kv: int, D_qk: int, D_v: int, dtype_str: str,
                     sliding_window: int = 0, use_sink: bool = False):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        q = torch.randn((1, S_q, H_q, D_qk), dtype=dt, device=device)
        k = torch.randn((1, S_kv, H_kv, D_qk), dtype=dt, device=device)
        v = torch.randn((1, S_kv, H_kv, D_v), dtype=dt, device=device)
        scale = 1.0 / math.sqrt(D_qk)

        if use_sink:
            sink = torch.randn((H_q,), dtype=dt, device=device)
            fn = _require_attr(torch_npu, "npu_fused_infer_attention_score_v2")
            return lambda: fn(
                q, k, v, num_query_heads=H_q, num_key_value_heads=H_kv,
                input_layout="BSND", softmax_scale=scale, learnable_sink=sink,
            )

        kwargs = dict(
            num_heads=H_q, num_key_value_heads=H_kv,
            input_layout="BSND", scale=scale,
        )
        if sliding_window > 0:
            kwargs["sparse_mode"] = 4
            kwargs["pre_tokens"] = sliding_window
            kwargs["next_tokens"] = 0
            kwargs["atten_mask"] = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
        return lambda: torch_npu.npu_fused_infer_attention_score(q, k, v, **kwargs)
    return build


def make_audio_fa_builder(S: int, H: int, D: int, dtype_str: str):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        q = torch.randn((1, S, H, D), dtype=dt, device=device)
        k = torch.randn((1, S, H, D), dtype=dt, device=device)
        v = torch.randn((1, S, H, D), dtype=dt, device=device)
        return lambda: torch_npu.npu_fusion_attention(
            q, k, v, H, "BSND", scale=1.0 / math.sqrt(D)
        )
    return build


def make_lightning_indexer_builder(S: int, H: int, D: int, topk: int, dtype_str: str):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        fn = _require_attr(torch_npu, "npu_lightning_indexer")
        q = torch.randn((1, S, H, D), dtype=dt, device=device)
        k = torch.randn((1, S, 1, D), dtype=dt, device=device)
        w = torch.randn((1, S, H), dtype=dt, device=device)
        return lambda: fn(q, k, w, layout_query="BSND", layout_key="BSND", sparse_count=topk)
    return build


def make_dsa_sparse_builder(S: int, H_q: int, D: int, topk: int, dtype_str: str):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        fn = getattr(torch_npu, "npu_sparse_flash_attention", None)
        if fn is None:
            c_ascend = getattr(torch.ops, "_C_ascend", None)
            fn = _require_attr(c_ascend, "npu_sparse_flash_attention")
        # Align with vllm_ascend/device/device_op.py: SFA accepts query groups 1..64 or 128
        # (e.g. Kimi H_q=96 zero-padded to 128) and absorbed MLA latent dim D=512 + rope=64.
        eff_hq = 128 if 64 < H_q < 128 else H_q
        q = torch.randn((1, S, eff_hq, D), dtype=dt, device=device)
        k = torch.randn((1, S, 1, D), dtype=dt, device=device)
        v = torch.randn((1, S, 1, D), dtype=dt, device=device)
        q_rope = torch.randn((1, S, eff_hq, 64), dtype=dt, device=device)
        k_rope = torch.randn((1, S, 1, 64), dtype=dt, device=device)
        indices = torch.randint(0, S, (1, S, 1, topk), dtype=torch.int32, device=device)
        return lambda: fn(
            q, k, v, indices, scale_value=1.0 / math.sqrt(D + 64),
            query_rope=q_rope, key_rope=k_rope, sparse_block_size=1,
            layout_query="BSND", layout_kv="BSND", sparse_mode=3, attention_mode=2,
        )
    return build


def make_kda_builder(S: int, H: int, D: int, dtype_str: str):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        mod = _import_optional("fla_npu.ops.ascendc")
        fn = _require_attr(mod, "chunk_kda_fwd")
        q = torch.randn((1, S, H, D), dtype=dt, device=device)
        k = torch.randn((1, S, H, D), dtype=dt, device=device)
        v = torch.randn((1, S, H, D), dtype=dt, device=device)
        g = torch.randn((1, S, H, D), dtype=torch.float32, device=device)
        beta = torch.sigmoid(torch.randn((1, S, H), dtype=dt, device=device))
        scale = 1.0 / math.sqrt(D)
        return lambda: fn(q, k, v, g, beta, scale)
    return build


def make_gated_deltanet_builder(S: int, H: int, D: int, dtype_str: str):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        # Align with vllm_ascend/attention/gdn.py A5 fused path: fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd
        mod = _import_optional("fla_npu.ops.ascendc")
        fn = _require_attr(mod, "chunk_gated_delta_rule_fwd")
        q = torch.randn((1, S, H, D), dtype=dt, device=device)
        k = torch.randn((1, S, H, D), dtype=dt, device=device)
        v = torch.randn((1, S, H, D), dtype=dt, device=device)
        g = torch.full((1, S, H), -0.1, dtype=torch.float32, device=device)
        beta = torch.sigmoid(torch.randn((1, S, H), dtype=dt, device=device))
        scale = 1.0 / math.sqrt(D)
        return lambda: fn(q, k, v, g, beta, scale=scale, layout="BSND")
    return build


# ==============================================================================
# 3. Vector / Quant / Memory / Conv / MoE Routing
# ==============================================================================

def _factor_even_hw(n: int) -> Tuple[int, int]:
    """将像素/patch 总数 n 分解为 (h, w)，尽量接近正方形且均为偶数。"""
    h = int(math.isqrt(n))
    while h > 1:
        if n % h == 0 and h % 2 == 0 and (n // h) % 2 == 0:
            return h, n // h
        h -= 1
    return 2, max(2, n // 2)


def make_vector_builder(op_kind: str, dtype_str: str, size: int = 128):
    def build(device: torch.device):
        dt = _float_dtype(dtype_str)
        M = size
        if op_kind == "add_rms_norm":
            x = torch.randn((M, 5120), dtype=dt, device=device)
            res = torch.randn((M, 5120), dtype=dt, device=device)
            gamma = torch.ones((5120,), dtype=dt, device=device)
            return lambda: torch_npu.npu_add_rms_norm(x, res, gamma, 1e-6)
        if op_kind == "residual_add":
            a = torch.randn((M, 5120), dtype=dt, device=device)
            b = torch.randn((M, 5120), dtype=dt, device=device)
            return lambda: torch.add(a, b)
        if op_kind == "rms_norm":
            x = torch.randn((M, 5120), dtype=dt, device=device)
            g = torch.ones((5120,), dtype=dt, device=device)
            return lambda: torch_npu.npu_rms_norm(x, g, 1e-6)
        if op_kind == "qk_norm":
            x = torch.randn((M, 8192), dtype=dt, device=device)
            g = torch.ones((8192,), dtype=dt, device=device)
            return lambda: torch_npu.npu_rms_norm(x, g, 1e-6)
        if op_kind == "layer_norm":
            x = torch.randn((M, 5120), dtype=dt, device=device)
            w = torch.ones((5120,), dtype=dt, device=device)
            b = torch.zeros((5120,), dtype=dt, device=device)
            return lambda: F.layer_norm(x, (5120,), w, b, 1e-5)
        if op_kind == "swiglu":
            x = torch.randn((M, 27648), dtype=dt, device=device)
            return lambda: torch_npu.npu_swiglu(x, dim=-1)
        if op_kind == "geglu":
            x = torch.randn((M, 27648), dtype=dt, device=device)
            return lambda: torch_npu.npu_geglu(x, dim=-1)
        if op_kind == "gelu":
            x = torch.randn((M, 13824), dtype=dt, device=device)
            return lambda: F.gelu(x)
        if op_kind == "rope":
            q = torch.randn((M, 40 * 128), dtype=dt, device=device)
            k = torch.randn((M, 8 * 128), dtype=dt, device=device)
            cos_sin_cache = torch.randn((M, 128), dtype=dt, device=device)
            pos = torch.arange(M, dtype=torch.int64, device=device).unsqueeze(0).expand(3, M).contiguous()
            return lambda: torch_npu.npu_mrope(pos, q, k, cos_sin_cache, 128, mrope_section=[16, 24, 24])
        if op_kind == "partial_rope":
            x = torch.randn((1, M, 1, 64), dtype=dt, device=device)
            cos = torch.randn((1, M, 1, 64), dtype=dt, device=device)
            sin = torch.randn((1, M, 1, 64), dtype=dt, device=device)
            return lambda: torch_npu.npu_rotary_mul(x, cos, sin)
        if op_kind == "softmax":
            S = size
            x = torch.randn((128, 32, S), dtype=dt, device=device)
            return lambda: F.softmax(x, dim=-1)
        if op_kind == "logit_softcap":
            x = torch.randn((M, 129280), dtype=dt, device=device)
            return lambda: torch.mul(torch.tanh(torch.div(x, 30.0)), 30.0)
        if op_kind == "alibi":
            S = size
            mask = torch.ones((1, 32, S), dtype=dt, device=device)
            slopes = torch.randn((1, 32, 1), dtype=dt, device=device)
            return lambda: torch.mul(torch.sub(mask.cumsum(dim=-1), 1.0), slopes)
        if op_kind == "embedding_pooling":
            x = torch.randn((M, 5120), dtype=dt, device=device)
            return lambda: torch.div(x.sum(dim=0), float(M))
        if op_kind == "audio_mel":
            T_frames = size
            wav = torch.randn((1, T_frames * 160), dtype=torch.float32, device=device)
            win = torch.hann_window(400, dtype=torch.float32, device=device)
            fb = torch.randn((201, 80), dtype=torch.float32, device=device)

            def run():
                frames = wav.unfold(-1, 400, 160) * win
                spec = torch.fft.rfft(frames, n=400, dim=-1)
                mag = spec.real.pow(2.0) + spec.imag.pow(2.0)
                mel = torch.matmul(mag, fb).clamp(min=1e-10).log10()
                return torch.maximum(mel, mel.max() - 8.0)
            return run
        raise ValueError(op_kind)
    return build


def make_quant_builder(op_kind: str, dtype_str: str, M: int = 128):
    def build(device: torch.device):
        if op_kind == "act_quant":
            x = torch.randn((M, 5120), dtype=torch.bfloat16, device=device)
            if dtype_str == "W8A8":
                return lambda: torch_npu.npu_dynamic_quant(x)
            if dtype_str == "MXFP8":
                return lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            if dtype_str == "MXFP4":
                fp4_dt = _require_attr(torch_npu, "float4_e2m1fn_x2")
                return lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=fp4_dt, round_mode="round")
            if dtype_str == "W4A4":
                quint4 = getattr(torch, "quint4x2", None) or _require_attr(torch_npu, "quint4x2")
                return lambda: torch_npu.npu_dynamic_quant(x, dst_type=quint4)
            return lambda: torch_npu.npu_dynamic_quant(x)

        if op_kind == "anti_quant":
            x = torch.randint(-127, 127, (M, 5120), dtype=torch.int8, device=device)
            scale = torch.randn((5120,), dtype=torch.bfloat16, device=device)
            return lambda: torch_npu.npu_anti_quant(x, scale, dst_dtype=torch.bfloat16)

        if op_kind == "kv_quant":
            k = torch.randn((M, 1024), dtype=torch.bfloat16, device=device)
            v = torch.randn((M, 1024), dtype=torch.bfloat16, device=device)
            if dtype_str == "MXFP8":
                return lambda: (
                    torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn),
                    torch_npu.npu_dynamic_mx_quant(v, dst_type=torch.float8_e4m3fn),
                )
            scale = torch.ones((1024,), dtype=torch.bfloat16, device=device)
            offset = torch.zeros((1024,), dtype=torch.bfloat16, device=device)
            return lambda: (
                torch_npu.npu_quantize(k, scale, offset, torch.qint8, -1, False),
                torch_npu.npu_quantize(v, scale, offset, torch.qint8, -1, False),
            )
        raise ValueError(op_kind)
    return build


def make_memory_builder(op_kind: str, dtype_str: str, size: int = 128):
    def build(device: torch.device):
        M = size
        if op_kind in ("token_embedding", "learned_pos"):
            vocab = 129280 if op_kind == "token_embedding" else max(4096, M)
            w = torch.randn((vocab, 5120), dtype=_float_dtype(dtype_str), device=device)
            idx = torch.randint(0, vocab, (M,), dtype=torch.int64, device=device)
            return lambda: F.embedding(idx, w)
        if op_kind == "copy":
            src = torch.randn((M, 5120), dtype=_float_dtype(dtype_str) if dtype_str in ("BF16", "FP16") else torch.bfloat16, device=device)
            if dtype_str not in ("BF16", "FP16"):
                src = src.to(torch.int8)
            dst = torch.empty_like(src)
            return lambda: dst.copy_(src)
        if op_kind == "kv_write":
            k = torch.randn((M, 8, 128), dtype=_float_dtype(dtype_str) if dtype_str in ("BF16", "FP16") else torch.bfloat16, device=device)
            v = torch.randn((M, 8, 128), dtype=k.dtype, device=device)
            if dtype_str not in ("BF16", "FP16"):
                k, v = k.to(torch.int8), v.to(torch.int8)
            num_blocks = max(64, _cdiv(M, 128))
            k_cache = torch.empty((num_blocks, 128, 8, 128), dtype=k.dtype, device=device)
            v_cache = torch.empty((num_blocks, 128, 8, 128), dtype=v.dtype, device=device)
            slot = torch.arange(M, dtype=torch.int32, device=device)
            return lambda: torch_npu.npu_scatter_pa_kv_cache(k, v, k_cache, v_cache, slot, cache_mode="Norm")
        if op_kind == "kv_gather":
            S = size
            cache_dt = _float_dtype(dtype_str) if dtype_str in ("BF16", "FP16") else torch.int8
            num_blocks = _cdiv(S, 128)
            k_cache = torch.empty((max(64, num_blocks), 128, 8, 128), dtype=cache_dt, device=device)
            v_cache = torch.empty((max(64, num_blocks), 128, 8, 128), dtype=cache_dt, device=device)
            block_tbl = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
            seq_lens = torch.tensor([S], dtype=torch.int32, device=device)
            k_out = torch.empty((S, 8, 128), dtype=cache_dt, device=device)
            v_out = torch.empty((S, 8, 128), dtype=cache_dt, device=device)
            fn = _require_attr(torch_npu, "npu_gather_pa_kv_cache")
            return lambda: fn(k_cache, v_cache, block_tbl, seq_lens, k_out, v_out)
        if op_kind == "kv_read_paged":
            S = size
            num_blocks = _cdiv(S, 128)
            q = torch.randn((1, 32, 128), dtype=_float_dtype(dtype_str), device=device)
            k_cache = torch.randn((max(64, num_blocks), 128, 8, 128), dtype=q.dtype, device=device)
            v_cache = torch.randn((max(64, num_blocks), 128, 8, 128), dtype=q.dtype, device=device)
            block_tbl = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
            ctx_lens = torch.tensor([S], dtype=torch.int32)  # must be CPU tensor
            out = torch.empty_like(q)
            fn = _require_attr(torch_npu, "_npu_paged_attention")
            return lambda: fn(q, k_cache, v_cache, 8, 32, 1.0 / math.sqrt(128), block_tbl, ctx_lens, out)
        if op_kind == "conv1d":
            S = size
            x = torch.randn((1, 2048, S), dtype=_float_dtype(dtype_str), device=device)
            w = torch.randn((2048, 1, 4), dtype=_float_dtype(dtype_str), device=device)
            return lambda: F.conv1d(x, w, groups=2048, padding=3)
        if op_kind == "conv2d_patch":
            h_p, w_p = _factor_even_hw(size)
            x = torch.randn((1, 3, h_p * 14, w_p * 14), dtype=_float_dtype(dtype_str), device=device)
            w = torch.randn((1024, 3, 14, 14), dtype=_float_dtype(dtype_str), device=device)
            return lambda: F.conv2d(x, w, stride=14)
        if op_kind == "pixel_shuffle":
            h, w = _factor_even_hw(size)
            x = torch.randn((1, h, w, 1024), dtype=_float_dtype(dtype_str), device=device)
            return lambda: x.view(1, h // 2, 2, w // 2, 2, 1024).permute(0, 1, 3, 2, 4, 5).contiguous()
        if op_kind == "patch_merge":
            x = torch.randn((1, size, 1024), dtype=_float_dtype(dtype_str), device=device)
            w1 = torch.randn((4096, 1024), dtype=x.dtype, device=device)
            w2 = torch.randn((1024, 4096), dtype=x.dtype, device=device)
            return lambda: F.linear(F.gelu(F.linear(F.layer_norm(x, (1024,)), w1)), w2)
        if op_kind == "moe_topk":
            x = torch.randn((M, 256), dtype=torch.float32, device=device)
            return lambda: torch_npu.npu_moe_gating_top_k(x, k=8)
        if op_kind == "moe_permute":
            tokens = torch.randn((M, 5120), dtype=_float_dtype(dtype_str), device=device)
            indices = torch.randint(0, 256, (M, 8), dtype=torch.int32, device=device)
            return lambda: torch_npu.npu_moe_token_permute(tokens, indices)
        if op_kind == "moe_unpermute":
            permuted = torch.randn((M * 8, 5120), dtype=_float_dtype(dtype_str), device=device)
            sorted_idx = torch.randperm(M * 8, dtype=torch.int32, device=device)
            probs = torch.softmax(torch.randn((M, 8), dtype=torch.float32, device=device), dim=-1).to(permuted.dtype)
            return lambda: torch_npu.npu_moe_token_unpermute(permuted, sorted_idx, probs)
        raise ValueError(op_kind)
    return build


# ==============================================================================
# 4. Comm（多卡 HCCL，需 torchrun 拉起）
# ==============================================================================

def make_comm_builder(op_kind: str, dtype_str: str, M: int = 128):
    def build(device: torch.device):
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise RuntimeError("SKIP_DIST: requires torchrun with >=2 ranks")
        world = dist.get_world_size()
        dt = _float_dtype(dtype_str) if dtype_str in ("BF16", "FP16") else torch.int8
        if op_kind == "all_reduce":
            x = torch.ones((M, 5120), dtype=dt, device=device)
            return lambda: dist.all_reduce(x)
        if op_kind == "all_gather":
            x = torch.ones((M, 5120), dtype=dt, device=device)
            out = torch.empty((M * world, 5120), dtype=dt, device=device)
            return lambda: dist.all_gather_into_tensor(out, x)
        if op_kind == "reduce_scatter":
            x = torch.ones((M * world, 5120), dtype=dt, device=device)
            out = torch.empty((M, 5120), dtype=dt, device=device)
            return lambda: dist.reduce_scatter_tensor(out, x)
        if op_kind == "all_to_all":
            x = torch.ones((M * 8, 5120), dtype=dt, device=device)
            out = torch.empty_like(x)
            return lambda: dist.all_to_all_single(out, x)
        if op_kind == "p2p":
            x = torch.ones((M, 5120), dtype=dt, device=device)
            rank = dist.get_rank()
            peer = 1 - rank if rank < 2 else rank
            if rank == 0:
                return lambda: dist.send(x, dst=peer)
            if rank == 1:
                return lambda: dist.recv(x, src=peer)
            return lambda: None
        raise ValueError(op_kind)
    return build


# ==============================================================================
# 5. DeepInfer / 第三方依赖库（DeepGEMM / FlashMLA / DeepSelect）
# ==============================================================================

def make_deepgemm_bf16_builder(M: int, N: int, K: int):
    def build(device: torch.device):
        dg = _import_optional("deep_gemm")
        fn = _require_attr(dg, "bf16_gemm_nt")
        a = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        b = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        d = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        return lambda: fn(a, b, d)
    return build


def make_deepselect_builder(M: int, V: int, topk: int):
    def build(device: torch.device):
        ds = _import_optional("deep_select")
        fn = _require_attr(ds, "topk")
        x = torch.randn((M, V), dtype=torch.float32, device=device)
        return lambda: fn(x, topk)
    return build


def make_flashmla_varlen_builder(S: int, H: int, D_qk: int, D_v: int):
    def build(device: torch.device):
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_attn_varlen_func")
        q = torch.randn((S, H, D_qk), dtype=torch.bfloat16, device=device)
        k = torch.randn((S, H, D_qk), dtype=torch.bfloat16, device=device)
        v = torch.randn((S, H, D_v), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, S], dtype=torch.int32, device=device)
        return lambda: fn(q, k, v, cu, cu, S, S, softmax_scale=1.0 / math.sqrt(D_qk), causal=True)
    return build


def make_flashmla_sparse_prefill_builder(Sq: int, Skv: int, Hq: int, D: int, topk: int):
    def build(device: torch.device):
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_mla_sparse_fwd")
        q = torch.randn((Sq, Hq, D), dtype=torch.bfloat16, device=device)
        kv = torch.randn((Skv, 1, D), dtype=torch.bfloat16, device=device)
        idx = torch.randint(0, Skv, (Sq, 1, topk), dtype=torch.int32, device=device)
        return lambda: fn(q, kv, idx, sm_scale=D ** -0.5)
    return build


def make_flashmla_sparse_decode_builder(B: int, Sq: int, Skv: int, Hq: int, D: int, topk: int, block_size: int = 64):
    def build(device: torch.device):
        fm = _import_optional("flash_mla")
        fn = _require_attr(fm, "flash_mla_with_kvcache")
        get_meta = _require_attr(fm, "get_mla_metadata")
        q = torch.randn((B, Sq, Hq, D), dtype=torch.bfloat16, device=device)
        num_blocks = _cdiv(Skv, block_size)
        # V41_FP8Sparse: 448 NoPE + 64 RoPE + 16 ue8m0 scale bytes = 528 bytes/token
        k_cache = torch.randint(0, 255, (num_blocks, block_size, 1, 528), dtype=torch.uint8, device=device)
        bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
        seqlens = torch.full((B,), Skv, dtype=torch.int32, device=device)
        idx = torch.randint(0, Skv, (B, Sq, topk), dtype=torch.int32, device=device)
        meta, _ = get_meta()
        return lambda: fn(
            q, k_cache, bt, seqlens, D, meta,
            softmax_scale=D ** -0.5, causal=False, is_fp8_kvcache=True, indices=idx,
        )
    return build


# ==============================================================================
# 注册全部测试用例（对齐《昇腾算子全集_Shape拓展采集表.xlsx》）
# ==============================================================================

M_STD_SWEEP = (128, 256, 512, 1024, 2048, 4096, 8192)
S_ATTN_SWEEP = (512, 1024, 2048, 4096, 8192, 16384)
S_VIT_SWEEP = (256, 576, 1024, 2048, 4096)
S_AUDIO_SWEEP = (500, 1000, 1500, 3000)


def build_case_registry(single_shape: bool = False) -> List[BenchCase]:
    cases: List[BenchCase] = []

    def _pick(sweep_vals: Tuple[int, ...], single_val: int) -> Tuple[int, ...]:
        return (single_val,) if single_shape else sweep_vals

    # --- 1. GEMM (多数据类型 Linear) ---
    multi_linear = [
        ("GEMM", "QKV 投影", 128, 5120, 5120),
        ("GEMM", "Attention 输出投影", 128, 5120, 5120),
        ("GEMM", "稠密 MLP gate/up", 128, 27648, 5120),
        ("GEMM", "稠密 MLP down", 128, 5120, 13824),
        ("MoE", "MoE 共享专家", 128, 4096, 5120),
        ("GEMM", "LM Head", 128, 129280, 5120),
        ("GEMM", "EAGLE3 草稿", 128, 5120, 10240),
        ("GEMM", "Medusa 头", 128, 129280, 5120),
        ("新模型", "MTP 草稿头", 128, 160000, 7168),
        ("新模型", "DSpark 草稿投影", 128, 7168, 7168),
        ("新模型", "LatentMoE 下投影", 128, 1536, 7168),
        ("新模型", "LatentMoE 上投影", 128, 7168, 1536),
    ]
    for cat, op, m0, N, K in multi_linear:
        for dt in ("BF16", "FP16", "W8A8", "MXFP8", "W4A8", "MXFP4", "W4A4"):
            api = (
                "torch.nn.functional.linear" if dt in ("BF16", "FP16")
                else "torch_npu.npu_grouped_matmul" if dt == "W4A8"
                else "torch_npu.npu_quant_matmul"
            )
            for M in _pick(M_STD_SWEEP, m0):
                cases.append(BenchCase(cat, op, dt, api, f"{M}x{N}x{K}", make_linear_builder(M, N, K, dt)))

    # 浮点单测 GEMM / Conv
    float_gemms = [
        ("GEMM", "ViT MLP", S_VIT_SWEEP, 1024, 4096, 1024),
        ("GEMM", "Vision-Language Projector", S_VIT_SWEEP, 1024, 5120, 1024),
        ("GEMM", "Audio-Language Projector", S_AUDIO_SWEEP, 1500, 5120, 1024),
        ("GEMM", "Rerank Head", (16, 64, 128, 512, 2048), 128, 1, 5120),
        ("GEMM", "分类 / 奖励头", (16, 64, 128, 512, 2048), 128, 2, 5120),
        ("MoE", "MoE 路由打分", M_STD_SWEEP, 128, 256, 5120),
    ]
    for cat, op, m_sweep, m0, N, K in float_gemms:
        for dt in ("BF16", "FP16"):
            for M in _pick(m_sweep, m0):
                cases.append(BenchCase(cat, op, dt, "torch.nn.functional.linear", f"{M}x{N}x{K}", make_linear_builder(M, N, K, dt)))

    for dt in ("BF16", "FP16"):
        for M in _pick(S_VIT_SWEEP, 1024):
            cases.append(BenchCase("GEMM", "ViT Patch Embedding", dt, "torch.nn.functional.conv2d", f"{M}x1024x588 (patch)", make_memory_builder("conv2d_patch", dt, M)))

    # --- 2. MoE GroupedMatmul ---
    for op, m0, N, K in [("MoE 专家 gate/up", 128, 4608, 5120), ("MoE 专家 down", 128, 5120, 4608)]:
        for dt in ("BF16", "FP16", "W8A8"):
            for M in _pick(M_STD_SWEEP, m0):
                cases.append(BenchCase("MoE", op, dt, "torch_npu.npu_grouped_matmul", f"{M}x{N}x{K} (E=4)", make_moe_gmm_builder(M, N, K, 4, dt)))

    # --- 3. Attention ---
    for dt in ("BF16", "FP16"):
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("Attention", "FlashAttention (GQA)", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH32xKV8xD128", make_fia_builder(S, S, 32, 8, 128, 128, dt)))
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("Attention", "Multi-Head Attention", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH16xD64", make_fia_builder(S, S, 16, 16, 64, 64, dt)))
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("Attention", "MLA 注意力", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH32xqk192+v128", make_fia_builder(S, S, 32, 32, 192, 128, dt)))
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("Attention", "Sliding Window Attention", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH32xD128 (W=4096)", make_fia_builder(S, S, 32, 8, 128, 128, dt, sliding_window=4096)))
        for S in _pick(S_AUDIO_SWEEP, 1500):
            cases.append(BenchCase("Attention", "Cross Attention", dt, "torch_npu.npu_fused_infer_attention_score", f"Sq{S}xSkv{S}xH16xD64", make_fia_builder(S, S, 16, 16, 64, 64, dt)))
        for S in _pick(S_VIT_SWEEP, 1024):
            cases.append(BenchCase("Attention", "ViT 自注意力", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH16xD64", make_fia_builder(S, S, 16, 16, 64, 64, dt)))
        for S in _pick(S_VIT_SWEEP, 1024):
            cases.append(BenchCase("新模型", "MoonViT 视觉自注意力", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH16xD64", make_fia_builder(S, S, 16, 16, 64, 64, dt)))
        for S in _pick(S_AUDIO_SWEEP, 1500):
            cases.append(BenchCase("Attention", "音频编码器自注意力", dt, "torch_npu.npu_fusion_attention", f"S{S}xH16xD64", make_audio_fa_builder(S, 16, 64, dt)))
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("Attention", "Lightning Indexer", dt, "torch_npu.npu_lightning_indexer", f"S{S}xH32xD128 (top-512)", make_lightning_indexer_builder(S, 32, 128, 512, dt)))
        for S in _pick(S_ATTN_SWEEP, 4096):
            cases.append(BenchCase("新模型", "Kimi Gated MLA", dt, "torch_npu.npu_fused_infer_attention_score", f"S{S}xH96xqk192+v128", make_fia_builder(S, S, 96, 96, 192, 128, dt)))
        for S in _pick(M_STD_SWEEP, 128):
            cases.append(BenchCase("Vector", "Attention Sink", dt, "torch_npu.npu_fused_infer_attention_score_v2", f"S{S}xH32xD128 (sink)", make_fia_builder(S, S, 32, 8, 128, 128, dt, use_sink=True)))

    for S in _pick(S_ATTN_SWEEP, 4096):
        cases.append(BenchCase("Attention", "DSA 稀疏注意力", "BF16", "torch_npu.npu_sparse_flash_attention", f"S{S}xH32xD512 (top-512)", make_dsa_sparse_builder(S, 32, 512, 512, "BF16")))
    for S in _pick(S_ATTN_SWEEP, 4096):
        cases.append(BenchCase("新模型", "Kimi Gated DSA", "BF16", "torch_npu.npu_sparse_flash_attention", f"S{S}xH96(pad128)xD512 (top-512)", make_dsa_sparse_builder(S, 96, 512, 512, "BF16")))
    for S in _pick(S_ATTN_SWEEP, 4096):
        cases.append(BenchCase("Attention", "KDA 线性注意力", "BF16", "fla_npu.ops.ascendc.chunk_kda_fwd", f"S{S}xH8xD128", make_kda_builder(S, 8, 128, "BF16")))
    for S in _pick(S_ATTN_SWEEP, 4096):
        cases.append(BenchCase("新模型", "Qwen GatedDeltaNet", "BF16", "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd", f"S{S}xH32xD128", make_gated_deltanet_builder(S, 32, 128, "BF16")))

    # --- 4. Vector ---
    vec_ops = [
        ("AddRMSNorm", "torch_npu.npu_add_rms_norm", "{n}x5120", "add_rms_norm", M_STD_SWEEP, 128),
        ("Residual Add", "torch.add", "{n}x5120", "residual_add", M_STD_SWEEP, 128),
        ("RMSNorm（非融合）", "torch_npu.npu_rms_norm", "{n}x5120", "rms_norm", M_STD_SWEEP, 128),
        ("Q/K per-head Norm", "torch_npu.npu_rms_norm", "{n}x8192", "qk_norm", M_STD_SWEEP, 128),
        ("LayerNorm", "torch.nn.functional.layer_norm", "{n}x5120", "layer_norm", M_STD_SWEEP, 128),
        ("SwiGLU 激活", "torch_npu.npu_swiglu", "{n}x13824", "swiglu", M_STD_SWEEP, 128),
        ("GeGLU 激活", "torch_npu.npu_geglu", "{n}x13824", "geglu", M_STD_SWEEP, 128),
        ("GELU 激活", "torch.nn.functional.gelu", "{n}x13824", "gelu", M_STD_SWEEP, 128),
        ("RoPE 旋转位置编码", "torch_npu.npu_mrope", "{n}x5120", "rope", M_STD_SWEEP, 128),
        ("Partial RoPE", "torch_npu.npu_rotary_mul", "{n}x64", "partial_rope", M_STD_SWEEP, 128),
        ("mRoPE 多模态位置编码", "torch_npu.npu_mrope", "{n}x5120", "rope", M_STD_SWEEP, 128),
        ("YaRN RoPE", "torch_npu.npu_mrope", "{n}x5120", "rope", M_STD_SWEEP, 128),
        ("Softmax", "torch.nn.functional.softmax", "128x32x{n}", "softmax", (512, 1024, 2048, 4096, 8192), 4096),
        ("Logit Softcap", "torch.div + torch.tanh + torch.mul", "{n}x129280", "logit_softcap", M_STD_SWEEP, 128),
        ("ALiBi 位置偏置", "cumsum + sub + mul", "1x32x{n}", "alibi", (512, 1024, 2048, 4096, 8192), 4096),
        ("Embedding Pooling", "sum + div", "{n}x5120", "embedding_pooling", M_STD_SWEEP, 128),
        ("音频 Mel 前端", "torch.stft + abs + pow + matmul + log10", "1x80x{n}", "audio_mel", S_AUDIO_SWEEP, 3000),
    ]
    for op, api, shp_tpl, kind, sweep, n0 in vec_ops:
        for dt in ("BF16", "FP16"):
            for n in _pick(sweep, n0):
                cases.append(BenchCase("Vector", op, dt, api, shp_tpl.format(n=n), make_vector_builder(kind, dt, n)))

    # --- 5. Quant ---
    for dt in ("W8A8", "MXFP8", "W4A8", "MXFP4", "W4A4"):
        api = "torch_npu.npu_dynamic_mx_quant" if dt in ("MXFP8", "MXFP4") else "torch_npu.npu_dynamic_quant"
        for M in _pick(M_STD_SWEEP, 128):
            cases.append(BenchCase("Quant", "激活量化", dt, api, f"{M}x5120", make_quant_builder("act_quant", dt, M)))
        for M in _pick(M_STD_SWEEP, 128):
            cases.append(BenchCase("Quant", "权重量化/反量化", dt, "torch_npu.npu_anti_quant", f"{M}x5120", make_quant_builder("anti_quant", dt, M)))

    for dt in ("W8A8", "MXFP8"):
        api = "torch_npu.npu_dynamic_mx_quant" if dt == "MXFP8" else "torch_npu.npu_quantize"
        for M in _pick(M_STD_SWEEP, 128):
            cases.append(BenchCase("Memory", "KV Cache 量化", dt, api, f"{M}x2048 (K+V)", make_quant_builder("kv_quant", dt, M)))

    # --- 6. Memory ---
    mem_ops = [
        ("Token Embedding", "torch.nn.functional.embedding", "{n}x5120", "token_embedding", ("BF16", "FP16"), M_STD_SWEEP, 128),
        ("可学习位置编码", "torch.nn.functional.embedding", "{n}x5120", "learned_pos", ("BF16", "FP16"), M_STD_SWEEP, 128),
        ("纯拷贝", "torch.Tensor.copy_", "{n}x5120", "copy", ("BF16", "FP16", "W8A8"), M_STD_SWEEP, 128),
        ("KV Cache 写入", "torch_npu.npu_scatter_pa_kv_cache", "{n}x8x128 (K/V)", "kv_write", ("BF16", "FP16", "W8A8"), M_STD_SWEEP, 128),
        ("Paged KV Gather", "torch_npu.npu_gather_pa_kv_cache", "S{n}x8x128", "kv_gather", ("BF16", "FP16", "W8A8"), S_ATTN_SWEEP, 4096),
        ("KV Cache 读取（decode）", "torch_npu._npu_paged_attention", "S{n}x2048", "kv_read_paged", ("BF16", "FP16"), S_ATTN_SWEEP, 4096),
        ("短卷积 Conv1d", "torch.nn.functional.conv1d", "1x2048x{n} (k=4)", "conv1d", ("BF16", "FP16"), S_ATTN_SWEEP, 4096),
        ("Pixel Shuffle / 视觉下采样", "view + permute + contiguous", "1x{n}x1024", "pixel_shuffle", ("BF16", "FP16"), S_VIT_SWEEP, 1024),
        ("Patch Merge", "layer_norm + linear + gelu", "1x{n}x1024", "patch_merge", ("BF16", "FP16"), S_VIT_SWEEP, 1024),
        ("MoE Top-K 路由", "torch_npu.npu_moe_gating_top_k", "{n}x256 (top8)", "moe_topk", ("BF16", "FP16"), M_STD_SWEEP, 128),
        ("MoE Token Permute", "torch_npu.npu_moe_token_permute", "{n}x5120", "moe_permute", ("BF16", "FP16"), M_STD_SWEEP, 128),
        ("MoE Token Unpermute", "torch_npu.npu_moe_token_unpermute", "{n}x5120", "moe_unpermute", ("BF16", "FP16"), M_STD_SWEEP, 128),
    ]
    for op, api, shp_tpl, kind, dts, sweep, n0 in mem_ops:
        for dt in dts:
            for n in _pick(sweep, n0):
                cases.append(BenchCase("Memory", op, dt, api, shp_tpl.format(n=n), make_memory_builder(kind, dt, n)))

    # --- 7. Comm ---
    comm_ops = [
        ("AllReduce（TP）", "torch.distributed.all_reduce", "{n}x5120", "all_reduce"),
        ("AllGather（TP/CP）", "torch.distributed.all_gather_into_tensor", "{n}x5120", "all_gather"),
        ("ReduceScatter（TP）", "torch.distributed.reduce_scatter_tensor", "{n}x5120", "reduce_scatter"),
        ("All2All Dispatch（EP）", "torch.distributed.all_to_all_single", "{n}x8x5120", "all_to_all"),
        ("P2P Send/Recv（PP）", "torch.distributed.send / recv", "{n}x5120", "p2p"),
    ]
    for op, api, shp_tpl, kind in comm_ops:
        for dt in ("BF16", "FP16", "W8A8"):
            for M in _pick(M_STD_SWEEP, 128):
                cases.append(BenchCase("Comm", op, dt, api, shp_tpl.format(n=M), make_comm_builder(kind, dt, M)))

    # --- 8. DeepInfer & 依赖库 (可选第三方库) ---
    for M in _pick(M_STD_SWEEP, 128):
        cases.append(BenchCase("DeepInfer", "V4.1 Q 上投影", "BF16", "deep_gemm.bf16_gemm_nt", f"{M}x32768x1280", make_deepgemm_bf16_builder(M, 32768, 1280)))
    for M in _pick(M_STD_SWEEP, 128):
        cases.append(BenchCase("DeepInfer", "V4.1 KV 下投影", "BF16", "deep_gemm.bf16_gemm_nt", f"{M}x576x5120", make_deepgemm_bf16_builder(M, 576, 5120)))
    for M in _pick(M_STD_SWEEP, 128):
        cases.append(BenchCase("DeepInfer", "V4.1 Attention 输出投影", "BF16", "deep_gemm.bf16_gemm_nt", f"{M}x5120x1024", make_deepgemm_bf16_builder(M, 5120, 1024)))
    for M in _pick((512, 1024, 2048, 4096, 8192), 4096):
        cases.append(BenchCase("依赖库", "DeepGEMM BF16 大 GEMM", "BF16", "deep_gemm.bf16_gemm_nt", f"{M}x7168x16384", make_deepgemm_bf16_builder(M, 7168, 16384)))
    for M in _pick((128, 512, 1024, 2048, 4096, 8192), 4096):
        cases.append(BenchCase("依赖库", "DeepSelect TopK（Indexer）", "BF16", "deep_select.topk", f"{M}x8192 (top-512)", make_deepselect_builder(M, 8192, 512)))
    for V in _pick((2048, 4096, 8192, 16384, 32768), 8192):
        cases.append(BenchCase("依赖库", "DeepSelect TopK（B=1）", "BF16", "deep_select.topk", f"1x{V} (top-512)", make_deepselect_builder(1, V, 512)))
    for M in _pick((1, 16, 64, 128, 512, 1024), 128):
        cases.append(BenchCase("依赖库", "DeepSelect TopK（Sampler）", "BF16", "deep_select.topk", f"{M}x129280 (top-512)", make_deepselect_builder(M, 129280, 512)))
    for S in _pick(S_ATTN_SWEEP, 4096):
        cases.append(BenchCase("依赖库", "FlashMLA Dense Varlen", "BF16", "flash_mla.flash_attn_varlen_func", f"S{S}xH32xqk192+v128", make_flashmla_varlen_builder(S, 32, 192, 128)))
    for Sq in _pick((512, 1024, 2048, 4096, 8192), 4096):
        cases.append(BenchCase("依赖库", "FlashMLA 稀疏 Prefill（KV 8K）", "BF16", "flash_mla.flash_mla_sparse_fwd", f"Sq{Sq}xSkv8192xH64xD512 (top-512)", make_flashmla_sparse_prefill_builder(Sq, 8192, 64, 512, 512)))
    for Sq in _pick((512, 1024, 2048, 4096, 8192), 4096):
        cases.append(BenchCase("依赖库", "FlashMLA 稀疏 Prefill（KV 32K）", "BF16", "flash_mla.flash_mla_sparse_fwd", f"Sq{Sq}xSkv32768xH64xD512 (top-512)", make_flashmla_sparse_prefill_builder(Sq, 32768, 64, 512, 512)))
    for Sq in _pick((1, 4, 16, 64, 128), 1):
        cases.append(BenchCase("依赖库", "FlashMLA 稀疏 Decode", "BF16", "flash_mla.flash_mla_with_kvcache", f"B1xSq{Sq}xSkv1024xH64xD512 (top-128)", make_flashmla_sparse_decode_builder(1, Sq, 1024, 64, 512, 128)))

    return cases


# ==============================================================================
# 执行引擎（支持进程内 & 子进程隔离模式）
# ==============================================================================

def _safe_dirname(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s)[:60]


def run_single_case(
    case: BenchCase,
    device: torch.device,
    warmup: int,
    iters: int,
    timer: str,
    l2_flush_buf: Optional[torch.Tensor] = None,
    save_prof_dir: str = "",
) -> BenchResult:
    try:
        fn = case.builder(device)
        if timer == "profiler":
            case_prof_dir = (
                os.path.join(save_prof_dir, f"{_safe_dirname(case.cat)}_{_safe_dirname(case.op)}_{case.dtype}")
                if save_prof_dir else None
            )
            med, mean, p90, kernels, pdir = benchmark_with_profiler(
                fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf, save_dir=case_prof_dir
            )
            return BenchResult(
                cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
                status="OK", timer="profiler", median_us=med, mean_us=mean, p90_us=p90,
                kernels=kernels, prof_dir=pdir,
            )
        else:
            med, mean, p90 = benchmark_fn(fn, device, warmup=warmup, iters=iters, l2_flush_buf=l2_flush_buf)
            return BenchResult(
                cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
                status="OK", timer="event", median_us=med, mean_us=mean, p90_us=p90,
            )
    except ImportError as e:
        return BenchResult(
            cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
            status="MISSING_DEP", timer=timer, error=str(e),
        )
    except Exception as e:
        msg = str(e).splitlines()[0] if str(e) else repr(e)
        status = "SKIP" if "SKIP_DIST" in msg else "UNSUPPORTED"
        return BenchResult(
            cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
            status=status, timer=timer, error=msg[:240],
        )


def run_case_isolated(idx: int, args: argparse.Namespace) -> BenchResult:
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--single-index", str(idx),
        "--device", args.device,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--timer", args.timer,
        "--l2-flush-mb", str(args.l2_flush_mb),
    ]
    if args.single_shape:
        cmd.append("--single-shape")
    if args.save_prof_dir:
        cmd.extend(["--save-prof-dir", args.save_prof_dir])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("SINGLE_RESULT_JSON:"):
            return BenchResult(**json.loads(line[len("SINGLE_RESULT_JSON:"):]))
    case = build_case_registry(single_shape=args.single_shape)[idx]
    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
    return BenchResult(
        cat=case.cat, op=case.op, dtype=case.dtype, api=case.api, shape_desc=case.shape_desc,
        status=f"CRASH({proc.returncode})", error=err_tail[0][:240],
    )


def maybe_init_dist(device_str: str) -> Tuple[int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        import torch.distributed as dist
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if HAS_NPU:
            torch.npu.set_device(local_rank)
            dist.init_process_group(backend="hccl")
            return dist.get_rank(), torch.device(f"npu:{local_rank}")
        dist.init_process_group(backend="gloo")
        return dist.get_rank(), torch.device("cpu")
    if device_str == "auto":
        return 0, torch.device("npu:0" if HAS_NPU else "cpu")
    return 0, torch.device(device_str)


def main():
    parser = argparse.ArgumentParser(description="昇腾算子全集前端接口 & 多 Shape 扫描基准测试脚本")
    parser.add_argument("--cat", type=str, default="", help="按类别过滤，逗号分隔，如 GEMM,Attention")
    parser.add_argument("--op", type=str, default="", help="按算子名关键字过滤，逗号分隔，如 QKV,LM Head")
    parser.add_argument("--dtype", type=str, default="", help="按数据类型过滤，逗号分隔，如 BF16,FP16,W8A8,MXFP8")
    parser.add_argument("--shape", type=str, default="", help="按 Shape 关键字过滤，逗号分隔，如 128x,4096x,S4096")
    parser.add_argument("--single-shape", action="store_true", help="仅跑每个算子的代表单 Shape（默认跑全量 Shape 扫描）")
    parser.add_argument("--resume", action="store_true", help="断点续测：跳过 --out CSV 中已存在的 (cat, op, dtype, shape_desc)")
    parser.add_argument("--device", type=str, default="auto", help="设备，默认 auto（自动选 npu:0）")
    parser.add_argument("--warmup", type=int, default=5, help="预热次数（默认 5）")
    parser.add_argument("--iters", type=int, default=20, help="正式采样次数（默认 20）")
    parser.add_argument("--timer", choices=["profiler", "event"], default="profiler", help="计时方式：默认 profiler（torch_npu.profiler 纯设备端 Duration），可选 event")
    parser.add_argument("--l2-flush-mb", type=int, default=256, help="每次采样前刷 L2 Cache 的缓冲区大小(MB)，默认 256，设 0 关闭")
    parser.add_argument("--save-prof-dir", type=str, default="", help="保留每条用例的 profiler 原始导出目录（含 kernel_details.csv / trace_view.json），留空则自动清理临时目录")
    parser.add_argument("--isolate", action="store_true", help="每条用例独立子进程执行，防止 SIGSEGV 中断")
    parser.add_argument("--timeout", type=int, default=120, help="隔离模式单用例超时时间（秒）")
    parser.add_argument("--out", type=str, default="results_ascend_shape_sweep.csv", help="输出 CSV 路径")
    parser.add_argument("--list", action="store_true", help="仅列出匹配的测试用例")
    parser.add_argument("--indices", type=str, default="", help="仅运行指定下标的用例，逗号分隔，如 3,4,5")
    parser.add_argument("--single-index", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    all_cases = build_case_registry(single_shape=args.single_shape)

    # 子进程单用例模式
    if args.single_index >= 0:
        _, dev = maybe_init_dist(args.device)
        l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)
        res = run_single_case(
            all_cases[args.single_index], dev, args.warmup, args.iters, args.timer, l2_buf, args.save_prof_dir
        )
        print("SINGLE_RESULT_JSON:" + json.dumps(asdict(res), ensure_ascii=False))
        return

    # 过滤用例
    cats = {s.strip() for s in args.cat.split(",") if s.strip()}
    ops = [s.strip().lower() for s in args.op.split(",") if s.strip()]
    dtypes = {s.strip().upper() for s in args.dtype.split(",") if s.strip()}
    shapes = [s.strip().lower() for s in args.shape.split(",") if s.strip()]
    idx_filter = {int(s.strip()) for s in args.indices.split(",") if s.strip()}

    selected: List[Tuple[int, BenchCase]] = []
    for idx, c in enumerate(all_cases):
        if idx_filter and idx not in idx_filter:
            continue
        if cats and c.cat not in cats:
            continue
        if ops and not any(k in c.op.lower() for k in ops):
            continue
        if dtypes and c.dtype.upper() not in dtypes:
            continue
        if shapes and not any(k in c.shape_desc.lower() for k in shapes):
            continue
        selected.append((idx, c))

    if args.list:
        print(f"共匹配 {len(selected)} / {len(all_cases)} 条用例（{'单Shape' if args.single_shape else '全量Shape扫描'}）：")
        for idx, c in selected:
            print(f"[{idx:04d}] {c.cat:10s} | {c.op:26s} | {c.dtype:6s} | {c.shape_desc:32s} | {c.api}")
        return

    rank, device = maybe_init_dist(args.device)
    l2_buf = None if args.isolate else make_l2_flush_buf(args.l2_flush_mb, device)

    # 断点续测：读取已有 CSV
    done_keys = set()
    existing_results: List[dict] = []
    fieldnames = list(BenchResult.__dataclass_fields__.keys())
    if rank == 0 and args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                done_keys.add((row.get("cat", ""), row.get("op", ""), row.get("dtype", ""), row.get("shape_desc", "")))
                existing_results.append(row)
        print(f"断点续测：已加载 {len(done_keys)} 条已完成记录，将自动跳过。")

    if rank == 0:
        print(f"Device: {device} | Cases: {len(selected)} | Mode: {'single-shape' if args.single_shape else 'shape-sweep'} | Timer: {args.timer} | Warmup: {args.warmup} | Iters: {args.iters} | L2Flush: {args.l2_flush_mb}MB | Isolate: {args.isolate}")

    # 实时增量写入 CSV，防止中途中断丢数据
    csv_file = None
    csv_writer = None
    if rank == 0:
        write_header = not (args.resume and os.path.exists(args.out) and os.path.getsize(args.out) > 0)
        csv_file = open(args.out, "a" if not write_header else "w", newline="", encoding="utf-8-sig")
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            csv_writer.writeheader()
            csv_file.flush()

    results: List[dict] = list(existing_results)
    try:
        for pos, (idx, case) in enumerate(selected, 1):
            key = (case.cat, case.op, case.dtype, case.shape_desc)
            if key in done_keys:
                continue
            if args.isolate and case.cat != "Comm":
                res = run_case_isolated(idx, args)
            else:
                res = run_single_case(case, device, args.warmup, args.iters, args.timer, l2_buf, args.save_prof_dir)
            row_dict = asdict(res)
            results.append(row_dict)
            if rank == 0 and csv_writer is not None:
                csv_writer.writerow(row_dict)
                csv_file.flush()
                t_str = f"{res.median_us:9.2f} us (p90={res.p90_us:.2f}) [{res.aclnn_apis[:40]}]" if res.median_us is not None else f"{res.status:12s} {res.error[:60]}"
                print(f"[{pos:04d}/{len(selected):04d}] {res.cat:9s} | {res.op:22s} | {res.dtype:5s} | {res.shape_desc:24s} | {t_str}")
    finally:
        if csv_file is not None:
            csv_file.close()

    if rank == 0:
        json_out = os.path.splitext(args.out)[0] + ".json"
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        ok_cnt = sum(1 for r in results if r.get("status") == "OK")
        print(f"\n完成！OK={ok_cnt}/{len(results)} -> CSV: {args.out} | JSON: {json_out}")


if __name__ == "__main__":
    main()
