#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
昇腾 950 (A5) 算子全集 · 按模型与 Shape 展开自动化上板测试脚本
========================================================================
严格数据驱动读取 《昇腾A5算子_按模型与Shape展开采集表.xlsx》 (Sheet2: A5展开明细（未合并）)：
  - 覆盖 118 个算子、9 大类别、8 种精度（W4A8 已拆分为 W4A8-INT4 与 W4A8-MXFP）
  - Weight 严格区分 ND vs FRACTAL_NZ（100% 对齐 vllm-ascend A5 源码策略）：
      BF16/FP16 / W8A8 / MXFP8 / W4A8-INT4 / W4A8-MXFP -> FRACTAL_NZ (含 FP8/FP4 专属 C0 recipe)
      MXFP4 (W4A4_MXFP4) / W4A4 (INT4)                 -> 保持 ND(2)
      DeepGEMM / DeepInfer                             -> 库原生 K-major ND
    每条用例实时打印并记录 weight_fmt_expected 与 torch_npu.get_npu_format 实际格式 weight_fmt_actual。
  - 默认使用 `msprof op` 计时与硬件 PMU 采集（--timer msprof_op），同时支持 `torch_npu.profiler`
    （--timer profiler，直接产出原生 kernel_details.csv）与 `torch.npu.Event`（--timer event）。
  - 防降频预热与频率监控：
      1. 采集前执行稳态满载预热（--preheat-sec）+ 目标算子预热（--msprof-warmup / --warmup），
         将 AICore 拉至满频后再采样；
      2. 采集前后通过 `npu-smi info` 监测 AICore 频率与温度，自动标注 freq_throttled 并支持
         --retry-on-throttle 自动冷静重试。
  - 统一输出两份 CSV（位于 --out-dir 下）：
      1. kernel_details.csv        : 汇总每条用例的全部设备端 kernel 原始记录（含 aic_mac_ratio、
                                     aic_mte2_ratio、aiv_vec_ratio、aic_fixpipe_ratio 等全量 PMU 列）
      2. results_a5_benchmark.csv  : 按用例聚合的延时（median/mean/p90 us）、核心利用率、频率/温度、
                                     权重实际格式与状态。

常用命令示例：
  # 1. 预览全部去重用例与 ND/NZ 策略（无需 NPU 环境）
  python bench_a5_expanded.py --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx --list

  # 2. 本地无 NPU 校验全部 18,039 行解析与调度分发（零失败检查）
  python bench_a5_expanded.py --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx --dry-run

  # 3. 推荐：msprof op 模式跑 9 模型实表 GEMM + MoE（自动防降频预热 + 汇总 kernel_details.csv）
  python bench_a5_expanded.py --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
      --timer msprof_op --source 9模型实表 --cat GEMM,MoE \
      --msprof-warmup 20 --preheat-sec 1.5 --retry-on-throttle 2 \
      --resume --out-dir ./out_a5_msprof

  # 4. torch_npu.profiler 模式（同进程预热 + L2 256MB 刷空 + 原生 kernel_details.csv 含 aic_mac_ratio）
  python bench_a5_expanded.py --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
      --timer profiler --isolate --resume --l2-flush-mb 256 --preheat-sec 1.5 \
      --cat GEMM,MoE,Attention,Vector --out-dir ./out_a5_prof

  # 5. 8 卡并行分片跑全量（每张卡跑 1/8 分片）
  for i in 0 1 2 3 4 5 6 7; do
    ASCEND_RT_VISIBLE_DEVICES=$i python bench_a5_expanded.py \
      --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx --device npu:0 \
      --timer msprof_op --shard $i/8 --resume --out-dir ./out_shard_$i &
  done
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

# Ensure local modules resolve even when invoked from another CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import torch
except Exception:
    torch = None

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch is not None and hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    torch_npu = None
    HAS_NPU = False

from op_builders import build_case_callable
from profiler_runner import (
    NpuHealthSample,
    PMU_METRIC_COLS,
    ProfileStats,
    append_unified_kernel_details,
    benchmark_with_event,
    benchmark_with_msprof_op,
    benchmark_with_torch_profiler,
    detect_throttling,
    make_l2_flush_buf,
    preheat_npu,
    query_npu_health,
)
from weight_layout import expected_weight_layout
from xlsx_loader import CaseSpec, load_expanded_excel

DEFAULT_EXCEL = os.path.join(SCRIPT_DIR, "昇腾A5算子_按模型与Shape展开采集表.xlsx")


@dataclass
class BenchSummaryRow:
    case_id: int
    cat: str
    op: str
    dtype: str
    api: str
    model: str
    models_matched: str
    source: str
    stage: str
    shape: str
    status: str  # OK | UNSUPPORTED | MISSING_DEP | SKIP | CRASH
    timer: str
    weight_fmt_expected: str = ""
    weight_fmt_actual: str = ""
    median_us: Optional[float] = None
    mean_us: Optional[float] = None
    p90_us: Optional[float] = None
    aic_mac_ratio: Optional[float] = None
    aic_vec_ratio: Optional[float] = None
    aic_scalar_ratio: Optional[float] = None
    aic_mte1_ratio: Optional[float] = None
    aic_mte2_ratio: Optional[float] = None
    aic_mte3_ratio: Optional[float] = None
    aic_fixpipe_ratio: Optional[float] = None
    aiv_vec_ratio: Optional[float] = None
    aiv_mte2_ratio: Optional[float] = None
    aiv_mte3_ratio: Optional[float] = None
    aic_total_cycles: Optional[float] = None
    freq_before_mhz: Optional[float] = None
    freq_after_mhz: Optional[float] = None
    rated_freq_mhz: Optional[float] = None
    temp_c: Optional[float] = None
    freq_throttled: bool = False
    kernels: str = ""
    prof_dir: str = ""
    error: str = ""


SUMMARY_FIELDS = list(BenchSummaryRow.__dataclass_fields__.keys())


def _safe_dirname(case: CaseSpec) -> str:
    raw = f"{case.row_id:05d}_{case.cat}_{case.op}_{case.dtype}_{case.shape}"
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in raw)
    return cleaned[:100]


def _case_key(case: CaseSpec) -> Tuple[str, str, str, str]:
    return (case.cat, case.op, case.dtype, case.shape)


def _infer_expected_fmt_no_torch(case: CaseSpec) -> str:
    if case.op == "Medusa 头":
        return "UNSUPPORTED"
    if case.cat == "GEMM" or case.op in ("MoE 共享专家", "MoE 路由打分", "LatentMoE 下投影", "LatentMoE 上投影"):
        if case.op == "Patch Merge":
            return "FRACTAL_NZ"
        N = int(case.parsed.params.get("N", 0))
        K = int(case.parsed.params.get("K", 0))
        return expected_weight_layout("linear", case.dtype, N=N, K=K)
    if case.op in ("MoE 专家 gate/up", "MoE 专家 down"):
        return expected_weight_layout("moe", case.dtype)
    if case.cat in ("DeepInfer", "依赖库") and ("GEMM" in case.op or "投影" in case.op or "路由" in case.op or "prenorm" in case.op or "MegaMoE" in case.op):
        return expected_weight_layout("deepgemm", case.dtype)
    if case.op in ("短卷积 Conv1d", "Token Embedding", "可学习位置编码", "N-Gram 查表"):
        return "ND"
    return "N/A"


def filter_cases(cases: List[CaseSpec], args) -> List[CaseSpec]:
    sel_cats = {x.strip() for x in args.cat.split(",") if x.strip()} if args.cat else None
    sel_ops = {x.strip() for x in args.op.split(",") if x.strip()} if args.op else None
    sel_dtypes = {x.strip().upper() for x in args.dtype.split(",") if x.strip()} if args.dtype else None
    sel_models = [x.strip().lower() for x in args.model.split(",") if x.strip()] if args.model else None
    sel_source = args.source.strip() if args.source else ""
    sel_stage = args.stage.strip().lower() if args.stage else ""

    out: List[CaseSpec] = []
    for c in cases:
        if sel_cats and c.cat not in sel_cats:
            continue
        if sel_ops and c.op not in sel_ops:
            continue
        if sel_dtypes and c.dtype.upper() not in sel_dtypes:
            continue
        if sel_source and c.source != sel_source:
            continue
        if sel_stage and sel_stage not in c.stage.lower():
            continue
        if sel_models:
            hay = f"{c.model} {c.models_matched}".lower()
            if not any(m in hay for m in sel_models):
                continue
        out.append(c)

    if args.shard:
        parts = args.shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --shard '{args.shard}', expected i/N (e.g. 0/8)")
        idx, total = int(parts[0]), int(parts[1])
        out = [c for i, c in enumerate(out) if i % total == idx]

    if args.limit > 0:
        out = out[: args.limit]
    return out


def load_done_keys(summary_csv: str) -> set:
    done = set()
    if not os.path.exists(summary_csv):
        return done
    with open(summary_csv, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "OK":
                done.add((r.get("cat", ""), r.get("op", ""), r.get("dtype", ""), r.get("shape", "")))
    return done


def append_summary_row(csv_path: str, row: BenchSummaryRow, write_header: bool) -> None:
    mode = "w" if write_header else "a"
    encoding = "utf-8-sig" if write_header else "utf-8"
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, mode, newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(asdict(row))


def _make_summary(
    case: CaseSpec,
    timer: str,
    status: str,
    wfmt_exp: str = "",
    wfmt_act: str = "",
    stats: Optional[ProfileStats] = None,
    h_before: Optional[NpuHealthSample] = None,
    h_after: Optional[NpuHealthSample] = None,
    throttled: bool = False,
    error: str = "",
) -> BenchSummaryRow:
    pmu = stats.pmu_summary if stats else {}
    return BenchSummaryRow(
        case_id=case.row_id,
        cat=case.cat,
        op=case.op,
        dtype=case.dtype,
        api=case.api.replace("\n", " | "),
        model=case.model,
        models_matched=case.models_matched,
        source=case.source,
        stage=case.stage,
        shape=case.shape,
        status=status,
        timer=timer,
        weight_fmt_expected=wfmt_exp,
        weight_fmt_actual=wfmt_act,
        median_us=stats.median_us if stats else None,
        mean_us=stats.mean_us if stats else None,
        p90_us=stats.p90_us if stats else None,
        aic_mac_ratio=pmu.get("aic_mac_ratio"),
        aic_vec_ratio=pmu.get("aic_vec_ratio"),
        aic_scalar_ratio=pmu.get("aic_scalar_ratio"),
        aic_mte1_ratio=pmu.get("aic_mte1_ratio"),
        aic_mte2_ratio=pmu.get("aic_mte2_ratio"),
        aic_mte3_ratio=pmu.get("aic_mte3_ratio"),
        aic_fixpipe_ratio=pmu.get("aic_fixpipe_ratio"),
        aiv_vec_ratio=pmu.get("aiv_vec_ratio"),
        aiv_mte2_ratio=pmu.get("aiv_mte2_ratio"),
        aiv_mte3_ratio=pmu.get("aiv_mte3_ratio"),
        aic_total_cycles=pmu.get("aic_total_cycles"),
        freq_before_mhz=h_before.cur_freq_mhz if h_before else None,
        freq_after_mhz=h_after.cur_freq_mhz if h_after else None,
        rated_freq_mhz=(h_after.rated_freq_mhz if h_after else None) or (h_before.rated_freq_mhz if h_before else None),
        temp_c=(h_after.temp_c if h_after else None) or (h_before.temp_c if h_before else None),
        freq_throttled=throttled,
        kernels=stats.kernels_summary if stats else "",
        prof_dir=stats.prof_dir if stats else "",
        error=error[:300],
    )


# ==============================================================================
# Execution Engines (In-process | Isolated Subprocess | `msprof op` Wrapper)
# ==============================================================================

def run_case_in_process(
    case: CaseSpec,
    device,
    args,
    l2_buf,
    save_case_dir: Optional[str],
) -> Tuple[BenchSummaryRow, Optional[ProfileStats]]:
    wfmt_exp = _infer_expected_fmt_no_torch(case)
    wfmt_act = ""
    try:
        fn, wfmt_exp, wfmt_act, hint = build_case_callable(case, device, moe_fused_swiglu=args.moe_fused_swiglu)
        h_before = query_npu_health(args.device)
        if args.timer == "profiler":
            stats = benchmark_with_torch_profiler(
                fn, device,
                warmup=args.warmup, iters=args.iters, preheat_sec=args.preheat_sec,
                l2_flush_buf=l2_buf, save_dir=save_case_dir, target_hint=hint,
            )
        else:
            stats = benchmark_with_event(
                fn, device,
                warmup=args.warmup, iters=args.iters, preheat_sec=args.preheat_sec,
                l2_flush_buf=l2_buf,
            )
        h_after = query_npu_health(args.device)
        throttled = detect_throttling(h_before, h_after, min_freq_mhz=args.min_freq_mhz)
        row = _make_summary(case, args.timer, "OK", wfmt_exp, wfmt_act, stats, h_before, h_after, throttled)
        return row, stats
    except ImportError as e:
        return _make_summary(case, args.timer, "MISSING_DEP", wfmt_exp, wfmt_act, error=str(e)), None
    except NotImplementedError as e:
        return _make_summary(case, args.timer, "UNSUPPORTED", wfmt_exp, wfmt_act, error=str(e)), None
    except RuntimeError as e:
        if "SKIP_DIST:" in str(e):
            return _make_summary(case, args.timer, "SKIP", wfmt_exp, wfmt_act, error=str(e)), None
        return _make_summary(case, args.timer, "UNSUPPORTED", wfmt_exp, wfmt_act, error=f"RuntimeError: {e}"), None
    except Exception as e:
        return _make_summary(case, args.timer, "UNSUPPORTED", wfmt_exp, wfmt_act, error=f"{type(e).__name__}: {e}"), None


def run_case_msprof_op(
    case: CaseSpec,
    case_index: int,
    args,
    save_case_dir: Optional[str],
) -> Tuple[BenchSummaryRow, Optional[ProfileStats]]:
    """
    Execute a single case under `msprof op`:
      1. Optional steady-state anti-throttling preheat on the host process (before invoking msprof op)
         OR let msprof op `--warm-up` heat up the AICore right before each kernel replay.
      2. Launch `msprof op --output=<dir> --aic-metrics=PipeUtilization --warm-up=<N> --replay-mode=<mode>
         python bench_a5_expanded.py --_msprof-worker-idx <case_index> ...`.
      3. Read worker metadata JSON (actual weight format & target kernel hint), parse msprof op CSV,
         and record before/after `npu-smi` clock & temperature!
    """
    wfmt_exp = _infer_expected_fmt_no_torch(case)
    tmp_ctx = None
    if save_case_dir:
        out_dir = save_case_dir
        os.makedirs(out_dir, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="a5_msprof_")
        out_dir = tmp_ctx.name

    worker_cmd = [
        sys.executable, os.path.abspath(__file__),
        "--excel", os.path.abspath(args.excel),
        "--_msprof-worker-idx", str(case_index),
        "--device", args.device,
        "--iters", str(args.msprof_iters),
        "--l2-flush-mb", str(args.l2_flush_mb),
    ]
    if not args.dedup:
        worker_cmd.append("--no-dedup")
    if args.moe_fused_swiglu:
        worker_cmd.append("--moe-fused-swiglu")

    try:
        # Optional preheat right before launching msprof op (prevents cold-start P-state)
        if args.preheat_sec > 0 and HAS_NPU:
            dev = torch.device(args.device)
            torch.npu.set_device(dev)
            preheat_npu(dev, duration_sec=args.preheat_sec)

        h_before = query_npu_health(args.device)
        extra = shlex.split(args.msprof_extra_args) if args.msprof_extra_args else None
        l2_numel = (args.l2_flush_mb * 1024 * 1024) // 4 if args.l2_flush_mb > 0 else 0

        # Pre-check via worker stdout metadata embedded in msprof op run
        stats, stdout = benchmark_with_msprof_op(
            worker_cmd=worker_cmd,
            out_dir=out_dir,
            aic_metrics=args.aic_metrics,
            msprof_warmup=args.msprof_warmup,
            replay_mode=args.replay_mode,
            launch_count=args.msprof_launch_count,
            launch_skip=args.msprof_launch_skip,
            extra_args=extra,
            timeout=args.timeout,
            target_hint="",
            iters=args.msprof_iters,
            l2_numel=l2_numel,
        )
        h_after = query_npu_health(args.device)
        throttled = detect_throttling(h_before, h_after, min_freq_mhz=args.min_freq_mhz)

        wfmt_act = ""
        worker_status = "OK"
        worker_err = ""
        target_hint = ""
        for line in reversed(stdout.splitlines()):
            if line.startswith("__MSPROF_META__"):
                meta = json.loads(line[len("__MSPROF_META__"):])
                wfmt_exp = meta.get("weight_fmt_expected", wfmt_exp)
                wfmt_act = meta.get("weight_fmt_actual", "")
                worker_status = meta.get("status", "OK")
                worker_err = meta.get("error", "")
                target_hint = meta.get("target_hint", "")
                break

        if worker_status != "OK":
            return _make_summary(case, "msprof_op", worker_status, wfmt_exp, wfmt_act, error=worker_err), None

        # Re-filter with target_hint if available so setup kernels are cleanly excluded
        if target_hint and stats.raw_csv_path and os.path.exists(stats.raw_csv_path):
            from profiler_runner import parse_kernel_details_csv
            stats = parse_kernel_details_csv(
                stats.raw_csv_path, l2_numel=l2_numel, iters=args.msprof_iters,
                target_hint=target_hint, from_msprof_op=True,
            )
            stats.prof_dir = out_dir if save_case_dir else ""

        row = _make_summary(case, "msprof_op", "OK", wfmt_exp, wfmt_act, stats, h_before, h_after, throttled)
        return row, stats
    except ImportError as e:
        return _make_summary(case, "msprof_op", "MISSING_DEP", wfmt_exp, error=str(e)), None
    except subprocess.TimeoutExpired:
        return _make_summary(case, "msprof_op", "CRASH", wfmt_exp, error=f"TIMEOUT>{args.timeout}s"), None
    except Exception as e:
        return _make_summary(case, "msprof_op", "UNSUPPORTED", wfmt_exp, error=f"{type(e).__name__}: {e}"), None
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_case_isolated_profiler(
    case: CaseSpec,
    case_index: int,
    args,
    save_case_dir: Optional[str],
) -> Tuple[BenchSummaryRow, Optional[ProfileStats]]:
    """Run a single case in an isolated child process (prevents C++ SIGSEGV from killing batch)."""
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--excel", os.path.abspath(args.excel),
        "--_prof-worker-idx", str(case_index),
        "--device", args.device,
        "--timer", args.timer,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--preheat-sec", str(args.preheat_sec),
        "--l2-flush-mb", str(args.l2_flush_mb),
        "--min-freq-mhz", str(args.min_freq_mhz),
    ]
    if not args.dedup:
        cmd.append("--no-dedup")
    if args.moe_fused_swiglu:
        cmd.append("--moe-fused-swiglu")
    if save_case_dir:
        cmd += ["--_save-case-dir", save_case_dir]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return _make_summary(case, args.timer, "CRASH", _infer_expected_fmt_no_torch(case), error=f"TIMEOUT>{args.timeout}s"), None

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__BENCH_PAYLOAD__"):
            payload = json.loads(line[len("__BENCH_PAYLOAD__"):])
            row = BenchSummaryRow(**payload["row"])
            st = ProfileStats(**payload["stats"]) if payload.get("stats") else None
            return row, st

    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    return _make_summary(
        case, args.timer, "CRASH", _infer_expected_fmt_no_torch(case),
        error=f"EXIT({proc.returncode}): {' | '.join(tail)}",
    ), None


# ==============================================================================
# Main CLI
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="昇腾 950 (A5) 算子展开表全自动上板测试脚本 (msprof op / profiler)")
    parser.add_argument("--excel", default=DEFAULT_EXCEL, help="展开采集表路径 (.xlsx)")
    parser.add_argument("--no-dedup", dest="dedup", action="store_false", default=True, help="关闭按 (cat,op,dtype,shape) 去重")
    parser.add_argument("--list", action="store_true", help="列出筛选后的用例与 ND/NZ 策略并退出")
    parser.add_argument("--dry-run", action="store_true", help="离线校验全部行 Shape 解析与 ND/NZ 规则（不执行 NPU）")

    # Filters
    parser.add_argument("--cat", default="", help="类别过滤（逗号分隔），如 GEMM,MoE,Attention")
    parser.add_argument("--op", default="", help="算子名过滤（精确匹配，逗号分隔）")
    parser.add_argument("--dtype", default="", help="精度过滤（逗号分隔），如 BF16,MXFP8,W4A8-INT4,W4A8-MXFP,MXFP4")
    parser.add_argument("--model", default="", help="模型子串过滤（逗号分隔），如 DSV4.1-Flash,Qwen3.5-397B")
    parser.add_argument("--source", default="", choices=["", "9模型实表", "原表基准"], help="数据来源过滤")
    parser.add_argument("--stage", default="", help="阶段子串过滤，如 Prefill,Decode")
    parser.add_argument("--shard", default="", help="多卡分片，如 0/8")
    parser.add_argument("--limit", type=int, default=0, help="最多执行前 N 条用例（冒烟测试用）")

    # Device & timing
    parser.add_argument("--device", default="npu:0" if HAS_NPU else "cpu", help="设备，默认 npu:0")
    parser.add_argument("--timer", default="msprof_op", choices=["msprof_op", "profiler", "event"],
                        help="计时与 PMU 采集工具：msprof_op (默认) | profiler (torch_npu.profiler) | event")
    parser.add_argument("--aic-metrics", default="PipeUtilization",
                        help="msprof op --aic-metrics 指标组，默认 PipeUtilization（含 aic_mac_ratio 等）")
    parser.add_argument("--msprof-warmup", type=int, default=20, help="msprof op --warm-up 次数（拉满 AICore 防降频），默认 20")
    parser.add_argument("--replay-mode", default="kernel", choices=["kernel", "application", "range"], help="msprof op --replay-mode")
    parser.add_argument("--msprof-iters", type=int, default=1, help="msprof op 模式下 worker 内调用目标算子的次数，默认 1")
    parser.add_argument("--msprof-launch-count", type=int, default=0, help="msprof op --launch-count（0 不限）")
    parser.add_argument("--msprof-launch-skip", type=int, default=0, help="msprof op --launch-skip-before-match（0 不跳过）")
    parser.add_argument("--msprof-extra-args", default="", help="透传给 msprof op 的额外参数字符串")

    # Anti-throttling & warmup
    parser.add_argument("--preheat-sec", type=float, default=1.5, help="每条用例前稳态满载预热秒数（防空闲降频），默认 1.5s")
    parser.add_argument("--warmup", type=int, default=10, help="profiler/event 模式目标算子预热次数，默认 10")
    parser.add_argument("--iters", type=int, default=20, help="profiler/event 模式正式采集次数，默认 20")
    parser.add_argument("--l2-flush-mb", type=int, default=256, help="每次迭代前刷空 L2 Cache 大小(MB)，0 关闭")
    parser.add_argument("--min-freq-mhz", type=float, default=0.0, help="强制最低 AICore 频率阈值(MHz)，低于则判定降频")
    parser.add_argument("--retry-on-throttle", type=int, default=1, help="检测到降频后自动重试次数，默认 1")
    parser.add_argument("--cooldown-sec", type=float, default=0.0, help="两条用例之间可选冷却秒数，默认 0")

    # Execution & output
    parser.add_argument("--moe-fused-swiglu", action="store_true", help="MoE gate/up 优先使用融合 npu_grouped_matmul_swiglu_quant_v2")
    parser.add_argument("--isolate", action="store_true", help="profiler/event 模式启用单用例独立子进程隔离（msprof_op 天然子进程隔离）")
    parser.add_argument("--timeout", type=int, default=300, help="单用例超时秒数，默认 300")
    parser.add_argument("--keep-raw-prof", action="store_true", help="保留每条用例原始 msprof / profiler 子目录")
    parser.add_argument("--resume", action="store_true", help="跳过 results_a5_benchmark.csv 中已 OK 的用例断点续跑")
    parser.add_argument("--out-dir", default="./a5_bench_output", help="输出目录（写入 results_a5_benchmark.csv 与 kernel_details.csv）")

    # Internal worker flags
    parser.add_argument("--_msprof-worker-idx", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--_prof-worker-idx", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--_save-case-dir", default="", help=argparse.SUPPRESS)

    args = parser.parse_args()
    all_cases = load_expanded_excel(args.excel, sheet_idx=1, dedup=args.dedup)

    # --- Internal Worker 1: invoked inside `msprof op` ---
    if args._msprof_worker_idx >= 0:
        case = all_cases[args._msprof_worker_idx]
        dev = torch.device(args.device)
        if dev.type == "npu":
            torch.npu.set_device(dev)
        wfmt_exp = _infer_expected_fmt_no_torch(case)
        try:
            fn, wfmt_exp, wfmt_act, hint = build_case_callable(case, dev, moe_fused_swiglu=args.moe_fused_swiglu)
            l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)
            if dev.type == "npu":
                torch.npu.synchronize(dev)
            for _ in range(max(1, args.iters)):
                if l2_buf is not None:
                    l2_buf.zero_()
                fn()
            if dev.type == "npu":
                torch.npu.synchronize(dev)
            print("__MSPROF_META__" + json.dumps({
                "status": "OK",
                "weight_fmt_expected": wfmt_exp,
                "weight_fmt_actual": wfmt_act,
                "target_hint": hint,
            }, ensure_ascii=False), flush=True)
        except ImportError as e:
            print("__MSPROF_META__" + json.dumps({"status": "MISSING_DEP", "weight_fmt_expected": wfmt_exp, "error": str(e)}, ensure_ascii=False), flush=True)
        except NotImplementedError as e:
            print("__MSPROF_META__" + json.dumps({"status": "UNSUPPORTED", "weight_fmt_expected": wfmt_exp, "error": str(e)}, ensure_ascii=False), flush=True)
        except RuntimeError as e:
            st = "SKIP" if "SKIP_DIST:" in str(e) else "UNSUPPORTED"
            print("__MSPROF_META__" + json.dumps({"status": st, "weight_fmt_expected": wfmt_exp, "error": str(e)}, ensure_ascii=False), flush=True)
        except Exception as e:
            print("__MSPROF_META__" + json.dumps({"status": "UNSUPPORTED", "weight_fmt_expected": wfmt_exp, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False), flush=True)
        return

    # --- Internal Worker 2: invoked inside `--isolate` for profiler/event ---
    if args._prof_worker_idx >= 0:
        case = all_cases[args._prof_worker_idx]
        dev = torch.device(args.device)
        if dev.type == "npu":
            torch.npu.set_device(dev)
        l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)
        row, stats = run_case_in_process(case, dev, args, l2_buf, args._save_case_dir or None)
        print("__BENCH_PAYLOAD__" + json.dumps({
            "row": asdict(row),
            "stats": asdict(stats) if stats else None,
        }, ensure_ascii=False), flush=True)
        return

    # Build global index map before filtering (so worker indices stay valid)
    idx_map = {id(c): i for i, c in enumerate(all_cases)}
    selected = filter_cases(all_cases, args)

    # --- List / Dry-Run modes (no NPU required) ---
    if args.list or args.dry_run:
        raw_unparsed = [c for c in selected if c.parsed.kind == "raw"]
        by_cat: Dict[str, int] = {}
        by_dtype: Dict[str, int] = {}
        by_fmt: Dict[str, int] = {}
        by_op: Dict[Tuple[str, str], List[CaseSpec]] = {}
        for c in selected:
            by_cat[c.cat] = by_cat.get(c.cat, 0) + 1
            by_dtype[c.dtype] = by_dtype.get(c.dtype, 0) + 1
            fmt = _infer_expected_fmt_no_torch(c)
            by_fmt[fmt] = by_fmt.get(fmt, 0) + 1
            by_op.setdefault((c.cat, c.op), []).append(c)

        print(f"Excel: {args.excel}")
        print(f"Loaded cases (dedup={args.dedup}): {len(all_cases)} | Selected: {len(selected)} | Unique ops: {len(by_op)}")
        print(f"By category: {json.dumps(by_cat, ensure_ascii=False)}")
        print(f"By dtype:    {json.dumps(by_dtype, ensure_ascii=False)}")
        print(f"By expected weight layout: {json.dumps(by_fmt, ensure_ascii=False)}")
        print(f"Unparsed raw shapes: {len(raw_unparsed)}")
        if raw_unparsed:
            for c in raw_unparsed[:15]:
                print(f"  [RAW] R{c.row_id} [{c.cat}] {c.op} | {c.dtype} | {c.shape}")
        if args.list:
            print("\n--- Operator Summary ---")
            for (cat, op), lst in by_op.items():
                dts = list(dict.fromkeys(x.dtype for x in lst))
                fmts = list(dict.fromkeys(_infer_expected_fmt_no_torch(x) for x in lst))
                print(f"  [{cat:<9}] {op:<28} | {len(lst):4d} cases | dtypes={','.join(dts)} | weight={','.join(fmts)}")
        return

    # --- Real NPU Execution ---
    if torch is None:
        raise RuntimeError("PyTorch not installed; run on Ascend 950 host (or pass --list / --dry-run)")

    os.makedirs(args.out_dir, exist_ok=True)
    summary_csv = os.path.join(args.out_dir, "results_a5_benchmark.csv")
    unified_kd_csv = os.path.join(args.out_dir, "kernel_details.csv")
    raw_prof_root = os.path.join(args.out_dir, "raw_prof") if args.keep_raw_prof else None

    done_keys = load_done_keys(summary_csv) if args.resume else set()
    need_summary_hdr = not (args.resume and os.path.exists(summary_csv) and os.path.getsize(summary_csv) > 0)
    need_kd_hdr = not (args.resume and os.path.exists(unified_kd_csv) and os.path.getsize(unified_kd_csv) > 0)

    dev = torch.device(args.device)
    l2_buf = None
    if args.timer != "msprof_op" and not args.isolate:
        if dev.type == "npu":
            torch.npu.set_device(dev)
        l2_buf = make_l2_flush_buf(args.l2_flush_mb, dev)

    total = len(selected)
    counts: Dict[str, int] = {"OK": 0, "UNSUPPORTED": 0, "MISSING_DEP": 0, "SKIP": 0, "CRASH": 0, "THROTTLED": 0, "RESUME_SKIP": 0}
    print(
        f"Start A5 Benchmark: {total} cases | device={args.device} | timer={args.timer} | "
        f"aic_metrics={args.aic_metrics} | preheat={args.preheat_sec}s | out_dir={args.out_dir}",
        flush=True,
    )

    for step, case in enumerate(selected, 1):
        if _case_key(case) in done_keys:
            counts["RESUME_SKIP"] += 1
            continue

        orig_idx = idx_map[id(case)]
        save_case_dir = os.path.join(raw_prof_root, _safe_dirname(case)) if raw_prof_root else None

        row: Optional[BenchSummaryRow] = None
        stats: Optional[ProfileStats] = None
        max_attempts = 1 + max(0, args.retry_on_throttle)

        for attempt in range(1, max_attempts + 1):
            if args.timer == "msprof_op":
                row, stats = run_case_msprof_op(case, orig_idx, args, save_case_dir)
            elif args.isolate:
                row, stats = run_case_isolated_profiler(case, orig_idx, args, save_case_dir)
            else:
                row, stats = run_case_in_process(case, dev, args, l2_buf, save_case_dir)

            if row.status == "OK" and row.freq_throttled and attempt < max_attempts:
                print(
                    f"  [WARN] Throttle detected on {case.op} ({row.freq_before_mhz}->{row.freq_after_mhz} MHz, "
                    f"rated={row.rated_freq_mhz} MHz, temp={row.temp_c}C), retrying ({attempt}/{max_attempts})...",
                    flush=True,
                )
                time.sleep(max(2.0, args.cooldown_sec))
                continue
            break

        assert row is not None
        append_summary_row(summary_csv, row, write_header=need_summary_hdr)
        need_summary_hdr = False

        if row.status == "OK" and stats and stats.kernel_rows:
            case_meta = {
                "case_id": case.row_id,
                "cat": case.cat,
                "op": case.op,
                "dtype": case.dtype,
                "model": case.model,
                "source": case.source,
                "stage": case.stage,
                "shape": case.shape,
                "weight_fmt_expected": row.weight_fmt_expected,
                "weight_fmt_actual": row.weight_fmt_actual,
                "freq_before_mhz": row.freq_before_mhz,
                "freq_after_mhz": row.freq_after_mhz,
                "rated_freq_mhz": row.rated_freq_mhz,
                "temp_c": row.temp_c,
                "freq_throttled": row.freq_throttled,
            }
            append_unified_kernel_details(unified_kd_csv, case_meta, stats, write_header=need_kd_hdr)
            need_kd_hdr = False

        counts[row.status] = counts.get(row.status, 0) + 1
        if row.freq_throttled:
            counts["THROTTLED"] += 1

        if row.status == "OK":
            mac = f"{row.aic_mac_ratio:.3f}" if row.aic_mac_ratio is not None else "-"
            mte2 = f"{row.aic_mte2_ratio:.3f}" if row.aic_mte2_ratio is not None else "-"
            thr = " [THROTTLED!]" if row.freq_throttled else ""
            print(
                f"[{step:04d}/{total:04d}] {case.op:<24} | {case.dtype:<9} | {case.shape:<28} | "
                f"OK {row.median_us:9.2f} us | mac={mac} mte2={mte2} | {row.weight_fmt_actual:<14}{thr}",
                flush=True,
            )
        else:
            print(
                f"[{step:04d}/{total:04d}] {case.op:<24} | {case.dtype:<9} | {case.shape:<28} | "
                f"{row.status:<11} {row.error[:80]}",
                flush=True,
            )

        if args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)

    print(f"\nDone! Summary: {counts}", flush=True)
    print(f"  Case summary CSV:   {summary_csv}", flush=True)
    print(f"  Kernel details CSV: {unified_kd_csv}", flush=True)


if __name__ == "__main__":
    main()
