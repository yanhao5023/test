#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ascend 950 (A5) Profiler & Anti-Throttling Runner
=================================================
Supports:
  1. `msprof op` timing + hardware PipeUtilization PMU counters (`--timer msprof_op`, DEFAULT):
       msprof op --output=<dir> --aic-metrics=PipeUtilization --warm-up=<N> --replay-mode=kernel ...
  2. `torch_npu.profiler` (`--timer profiler`, Level1 + AiCMetrics.PipeUtilization + ExportType.Text):
       directly emits native `kernel_details.csv` with `aic_mac_ratio`, `aiv_vec_ratio`, `aic_mte2_ratio`, etc.
  3. `torch.npu.Event` fast timing fallback (`--timer event`).
  4. Anti-throttling steady-state preheat + `npu-smi` clock/temperature monitoring before & after
     every case, flagging any frequency drop (`freq_throttled`) and supporting automatic retry.
  5. Unified `kernel_details.csv` parser & aggregator:
     - Parses `kernel_details.csv`, `PipeUtilization*.csv`, `op_summary_*.csv`, `OpBasicInfo*.csv`
     - Extracts `Duration(us)`, `aic_mac_ratio`, `aic_mac_time(us)`, `aic_vec_ratio`,
       `aic_scalar_ratio`, `aic_mte1_ratio`, `aic_mte2_ratio`, `aic_mte3_ratio`,
       `aic_fixpipe_ratio`, `aiv_time(us)`, `aiv_vec_ratio`, `aiv_scalar_ratio`,
       `aiv_mte2_ratio`, `aiv_mte3_ratio`, `aic_total_cycles`, `Block Dim`, `Task Type`, etc.
     - Appends every target kernel row into a single unified `kernel_details.csv` for downstream analysis!
"""

from __future__ import annotations

import csv
import glob
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import torch
except Exception:
    torch = None

try:
    import torch_npu
except Exception:
    torch_npu = None


# Canonical PipeUtilization / kernel_details.csv PMU columns to preserve & aggregate
PMU_METRIC_COLS = [
    "aicore_time(us)",
    "aic_total_cycles",
    "aic_mac_time(us)",
    "aic_mac_ratio",
    "aic_vec_time(us)",
    "aic_vec_ratio",
    "aic_scalar_time(us)",
    "aic_scalar_ratio",
    "aic_mte1_time(us)",
    "aic_mte1_ratio",
    "aic_mte2_time(us)",
    "aic_mte2_ratio",
    "aic_mte3_time(us)",
    "aic_mte3_ratio",
    "aic_fixpipe_time(us)",
    "aic_fixpipe_ratio",
    "aiv_time(us)",
    "aiv_total_cycles",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
]

# Unified kernel_details.csv output header (case metadata + full hardware PMU columns)
UNIFIED_KERNEL_DETAILS_FIELDS = [
    "case_id", "cat", "op", "dtype", "model", "source", "stage", "shape",
    "weight_fmt_expected", "weight_fmt_actual",
    "Step Id", "Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)",
    "Wait Time(us)", "Block Dim", "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes",
    *PMU_METRIC_COLS,
    "freq_before_mhz", "freq_after_mhz", "rated_freq_mhz", "temp_c", "freq_throttled",
]

# Alias mapping across torch_npu.profiler kernel_details.csv & msprof op CSVs
_COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Name": ("Name", "Op Name", "Kernel Name", "op_name", "kernel_name"),
    "Type": ("Type", "OP Type", "Op Type", "op_type"),
    "Accelerator Core": ("Accelerator Core", "Task Type", "task_type", "Core Type"),
    "Step Id": ("Step Id", "Step", "step_id"),
    "Start Time(us)": ("Start Time(us)", "Task Start Time(us)", "Task Start Time"),
    "Duration(us)": ("Duration(us)", "Task Duration(us)", "Duration", "Task Duration", "aicore_time(us)", "Total Time(us)"),
    "Wait Time(us)": ("Wait Time(us)", "Task Wait Time(us)"),
    "Block Dim": ("Block Dim", "block_dim", "BlockDim"),
    "Input Shapes": ("Input Shapes", "Input Shape", "input_shapes"),
    "Input Data Types": ("Input Data Types", "Input Data Type", "input_data_types"),
    "Input Formats": ("Input Formats", "Input Format", "input_formats"),
    "Output Shapes": ("Output Shapes", "Output Shape", "output_shapes"),
    "aicore_time(us)": ("aicore_time(us)", "aic_time(us)", "Duration(us)"),
    "aic_total_cycles": ("aic_total_cycles", "total_cycles", "aic_total_time"),
    "aic_mac_time(us)": ("aic_mac_time(us)", "mac_time(us)", "cube_time(us)"),
    "aic_mac_ratio": ("aic_mac_ratio", "mac_ratio", "cube_ratio", "aic_mac_ratio(%)"),
    "aic_vec_time(us)": ("aic_vec_time(us)", "vec_time(us)"),
    "aic_vec_ratio": ("aic_vec_ratio", "vec_ratio", "aic_vec_ratio(%)"),
    "aic_scalar_time(us)": ("aic_scalar_time(us)", "scalar_time(us)"),
    "aic_scalar_ratio": ("aic_scalar_ratio", "scalar_ratio"),
    "aic_mte1_time(us)": ("aic_mte1_time(us)", "mte1_time(us)"),
    "aic_mte1_ratio": ("aic_mte1_ratio", "mte1_ratio"),
    "aic_mte2_time(us)": ("aic_mte2_time(us)", "mte2_time(us)"),
    "aic_mte2_ratio": ("aic_mte2_ratio", "mte2_ratio"),
    "aic_mte3_time(us)": ("aic_mte3_time(us)", "mte3_time(us)"),
    "aic_mte3_ratio": ("aic_mte3_ratio", "mte3_ratio"),
    "aic_fixpipe_time(us)": ("aic_fixpipe_time(us)", "fixpipe_time(us)"),
    "aic_fixpipe_ratio": ("aic_fixpipe_ratio", "fixpipe_ratio"),
    "aiv_time(us)": ("aiv_time(us)",),
    "aiv_total_cycles": ("aiv_total_cycles",),
    "aiv_vec_time(us)": ("aiv_vec_time(us)",),
    "aiv_vec_ratio": ("aiv_vec_ratio",),
    "aiv_scalar_time(us)": ("aiv_scalar_time(us)",),
    "aiv_scalar_ratio": ("aiv_scalar_ratio",),
    "aiv_mte2_time(us)": ("aiv_mte2_time(us)",),
    "aiv_mte2_ratio": ("aiv_mte2_ratio",),
    "aiv_mte3_time(us)": ("aiv_mte3_time(us)",),
    "aiv_mte3_ratio": ("aiv_mte3_ratio",),
}

# Setup / helper kernels to ignore when filtering raw msprof op process traces
_SETUP_KERNEL_RE = re.compile(
    r"(zeroslike|fillv2|inplacezero|memset|statelessrandom|randomnormal|uniform|"
    r"transdata|formatcast|cast\b|arange|copy|contiguous|transpose)",
    re.IGNORECASE,
)


@dataclass
class NpuHealthSample:
    cur_freq_mhz: Optional[float] = None
    rated_freq_mhz: Optional[float] = None
    temp_c: Optional[float] = None
    power_w: Optional[float] = None


@dataclass
class ProfileStats:
    median_us: float
    mean_us: float
    p90_us: float
    kernels_summary: str
    pmu_summary: Dict[str, Optional[float]] = field(default_factory=dict)
    kernel_rows: List[Dict[str, str]] = field(default_factory=list)
    prof_dir: str = ""
    raw_csv_path: str = ""


def _parse_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().rstrip("%")
    if not s or s.upper() in ("N/A", "NA", "NONE", "-"):
        return None
    try:
        x = float(s)
        return x if x == x else None
    except ValueError:
        return None


def _get_col(row: Dict[str, str], canon: str) -> str:
    for alias in _COL_ALIASES.get(canon, (canon,)):
        if alias in row and str(row[alias]).strip() != "":
            return str(row[alias]).strip()
    # Case-insensitive fallback
    low = {k.strip().lower(): v for k, v in row.items()}
    for alias in _COL_ALIASES.get(canon, (canon,)):
        v = low.get(alias.lower(), "")
        if str(v).strip() != "":
            return str(v).strip()
    return ""


# ==============================================================================
# 1. NPU Clock / Temperature Watchdog & Steady-State Anti-Throttling Preheat
# ==============================================================================

def _parse_device_id(device_str: str) -> int:
    m = re.search(r"(\d+)$", str(device_str))
    return int(m.group(1)) if m else 0


def query_npu_health(device_str: str = "npu:0") -> NpuHealthSample:
    """
    Query current AICore frequency (MHz), rated max frequency (MHz), temperature (C),
    and power (W) via `npu-smi info`. Safe no-op if `npu-smi` is unavailable.
    """
    sample = NpuHealthSample()
    if shutil.which("npu-smi") is None:
        return sample

    dev_id = _parse_device_id(device_str)
    cmds = [
        ["npu-smi", "info", "-t", "common", "-i", str(dev_id)],
        ["npu-smi", "info", "-t", "usages", "-i", str(dev_id)],
        ["npu-smi", "info", "-t", "temp", "-i", str(dev_id)],
    ]
    blob = ""
    for cmd in cmds:
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
            blob += "\n" + out
        except Exception:
            continue

    if not blob:
        return sample

    m_cur = re.search(r"Aicore\s+Current\s+Freq\s*\(?MHz\)?\s*:\s*(\d+(?:\.\d+)?)", blob, re.I)
    if m_cur:
        sample.cur_freq_mhz = float(m_cur.group(1))
    m_max = re.search(r"Aicore\s+(?:Max|Rated)\s+Freq\s*\(?MHz\)?\s*:\s*(\d+(?:\.\d+)?)", blob, re.I)
    if m_max:
        sample.rated_freq_mhz = float(m_max.group(1))
    m_temp = re.search(r"(?:Temperature|Temp)\s*\(?C\)?\s*:\s*(\d+(?:\.\d+)?)", blob, re.I)
    if m_temp:
        sample.temp_c = float(m_temp.group(1))
    m_pwr = re.search(r"(?:Power|Real-time\s+Power)\s*\(?W\)?\s*:\s*(\d+(?:\.\d+)?)", blob, re.I)
    if m_pwr:
        sample.power_w = float(m_pwr.group(1))
    return sample


def detect_throttling(
    before: NpuHealthSample,
    after: NpuHealthSample,
    min_freq_mhz: float = 0.0,
    ratio_thresh: float = 0.95,
) -> bool:
    """Return True if AICore frequency dropped below threshold or rated frequency."""
    freqs = [f for f in (before.cur_freq_mhz, after.cur_freq_mhz) if f is not None and f > 0]
    if not freqs:
        return False
    low_f = min(freqs)
    if min_freq_mhz > 0 and low_f < min_freq_mhz:
        return True
    rated = after.rated_freq_mhz or before.rated_freq_mhz
    if rated and rated > 0 and low_f < rated * ratio_thresh:
        return True
    if before.cur_freq_mhz and after.cur_freq_mhz and after.cur_freq_mhz < before.cur_freq_mhz * ratio_thresh:
        return True
    return False


def preheat_npu(device, duration_sec: float = 1.5, mat_dim: int = 4096) -> None:
    """
    Sustained BF16 GEMM preheat to bring AICore out of idle/low P-state up to
    nominal/boost clock before profiling so the first measured kernel never throttles.
    """
    if torch is None or duration_sec <= 0 or device.type != "npu":
        return
    a = torch.randn((mat_dim, mat_dim), dtype=torch.bfloat16, device=device)
    b = torch.randn((mat_dim, mat_dim), dtype=torch.bfloat16, device=device)
    t_end = time.perf_counter() + duration_sec
    while time.perf_counter() < t_end:
        _ = torch.matmul(a, b)
    torch.npu.synchronize(device)
    del a, b


def make_l2_flush_buf(l2_flush_mb: int, device):
    if torch is None or l2_flush_mb <= 0:
        return None
    numel = (l2_flush_mb * 1024 * 1024) // 4
    return torch.empty((numel,), dtype=torch.int32, device=device)


# ==============================================================================
# 2. Unified CSV Discovery & Parser (msprof op + torch_npu.profiler)
# ==============================================================================

def find_profiler_csv(root_dir: str) -> Optional[str]:
    """
    Locate kernel_details.csv or msprof op PipeUtilization/op_summary CSV under root_dir.
    Preference order:
      1. kernel_details.csv
      2. PipeUtilization*.csv
      3. op_summary_*.csv
      4. OpBasicInfo*.csv
    """
    patterns = (
        "**/kernel_details.csv",
        "**/PipeUtilization*.csv",
        "**/pipe_utilization*.csv",
        "**/op_summary_*.csv",
        "**/OpBasicInfo*.csv",
        "**/*.csv",
    )
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(root_dir, pat), recursive=True))
        if hits:
            return hits[-1]
    return None


def parse_kernel_details_csv(
    csv_path: str,
    l2_numel: int = 0,
    iters: int = 1,
    target_hint: str = "",
    from_msprof_op: bool = False,
) -> ProfileStats:
    """
    Parse kernel_details.csv (from torch_npu.profiler) or PipeUtilization/op_summary CSV (from msprof op).
    - Automatically excludes L2 flush kernels (`l2_numel` or MemSet/FillV2/ZerosLike).
    - When `from_msprof_op=True`, filters out tensor-setup kernels using `target_hint` (if matched)
      or excludes known setup kernels (`_SETUP_KERNEL_RE`) and takes the trailing target launches.
    - Extracts Duration(us) AND full PipeUtilization PMU counters (`aic_mac_ratio`, `aic_mte2_ratio`,
      `aiv_vec_ratio`, `aiv_mte2_ratio`, `aic_fixpipe_ratio`, etc.).
    """
    l2_token = str(l2_numel) if l2_numel > 0 else ""
    raw_rows: List[Dict[str, str]] = []

    with open(csv_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kname = _get_col(row, "Name")
            ktype = _get_col(row, "Type")
            in_shapes = _get_col(row, "Input Shapes")
            dur = _parse_float(_get_col(row, "Duration(us)"))
            if dur is None:
                continue

            # Filter L2 flush kernel
            if l2_token and l2_token in in_shapes:
                continue
            if l2_numel > 0 and ktype.lower() in ("zeroslike", "fillv2", "inplacezero", "memset") and not in_shapes:
                continue

            norm: Dict[str, str] = {
                "Step Id": _get_col(row, "Step Id"),
                "Name": kname,
                "Type": ktype,
                "Accelerator Core": _get_col(row, "Accelerator Core"),
                "Start Time(us)": _get_col(row, "Start Time(us)"),
                "Duration(us)": f"{dur:.3f}",
                "Wait Time(us)": _get_col(row, "Wait Time(us)"),
                "Block Dim": _get_col(row, "Block Dim"),
                "Input Shapes": in_shapes,
                "Input Data Types": _get_col(row, "Input Data Types"),
                "Input Formats": _get_col(row, "Input Formats"),
                "Output Shapes": _get_col(row, "Output Shapes"),
            }
            for col in PMU_METRIC_COLS:
                norm[col] = _get_col(row, col)
            raw_rows.append(norm)

    if not raw_rows:
        raise RuntimeError(f"No valid device kernel records found in {csv_path}")

    # In msprof op process-level profiling, narrow to target op kernels cleanly
    target_rows = raw_rows
    if from_msprof_op and len(raw_rows) > 1:
        if target_hint:
            hint_re = re.compile(target_hint, re.IGNORECASE)
            matched = [r for r in raw_rows if hint_re.search(r["Name"]) or hint_re.search(r["Type"])]
            if matched:
                target_rows = matched
        if target_rows is raw_rows:
            non_setup = [r for r in raw_rows if not (_SETUP_KERNEL_RE.search(r["Name"]) or _SETUP_KERNEL_RE.search(r["Type"]))]
            if non_setup:
                target_rows = non_setup

    # Compute per-step durations
    per_step_us: Dict[str, float] = {}
    kernel_counts: Dict[str, int] = {}
    all_durs: List[float] = []

    for r in target_rows:
        dur = float(r["Duration(us)"])
        all_durs.append(dur)
        label = r["Name"] or r["Type"] or "unknown_kernel"
        kernel_counts[label] = kernel_counts.get(label, 0) + 1
        sid = r["Step Id"]
        if sid and sid != "-1":
            per_step_us[sid] = per_step_us.get(sid, 0.0) + dur

    if len(per_step_us) >= 1:
        step_times = sorted(per_step_us.values())
    else:
        k_per_iter = max(1, round(len(all_durs) / max(1, iters)))
        step_times = sorted(
            sum(all_durs[i : i + k_per_iter])
            for i in range(0, len(all_durs), k_per_iter)
        )

    med = round(statistics.median(step_times), 3)
    mean = round(statistics.mean(step_times), 3)
    p90 = round(step_times[min(len(step_times) - 1, int(len(step_times) * 0.9))], 3)
    n_steps = max(1, len(step_times))
    k_summary = "; ".join(f"{k} x{max(1, round(v / n_steps))}" for k, v in kernel_counts.items())

    # Aggregate median PMU ratios/times across target kernels (weighted or median)
    pmu_summary: Dict[str, Optional[float]] = {}
    for col in PMU_METRIC_COLS:
        vals = [_parse_float(r.get(col)) for r in target_rows]
        vals = [v for v in vals if v is not None]
        pmu_summary[col] = round(statistics.median(vals), 4) if vals else None

    return ProfileStats(
        median_us=med,
        mean_us=mean,
        p90_us=p90,
        kernels_summary=k_summary,
        pmu_summary=pmu_summary,
        kernel_rows=target_rows,
        raw_csv_path=csv_path,
    )


def append_unified_kernel_details(
    out_csv_path: str,
    case_meta: Dict[str, Any],
    stats: ProfileStats,
    write_header: bool,
) -> None:
    """Append all parsed kernel rows for a benchmark case into the unified kernel_details.csv."""
    mode = "w" if write_header else "a"
    encoding = "utf-8-sig" if write_header else "utf-8"
    os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
    with open(out_csv_path, mode, newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=UNIFIED_KERNEL_DETAILS_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for kr in stats.kernel_rows:
            merged = dict(case_meta)
            merged.update(kr)
            w.writerow(merged)


# ==============================================================================
# 3. Measurement Backends: `msprof op` | `torch_npu.profiler` | `event`
# ==============================================================================

def benchmark_with_torch_profiler(
    fn: Callable[[], Any],
    device,
    warmup: int = 10,
    iters: int = 20,
    preheat_sec: float = 1.5,
    l2_flush_buf=None,
    save_dir: Optional[str] = None,
    target_hint: str = "",
) -> ProfileStats:
    """
    Collect native `kernel_details.csv` with `AiCMetrics.PipeUtilization` via `torch_npu.profiler`.
    Guarantees steady-state preheat + target warmup BEFORE recording starts so no throttling occurs.
    """
    preheat_npu(device, duration_sec=preheat_sec)
    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    torch.npu.synchronize(device)

    tmp_ctx = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_dir = save_dir
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="a5_prof_")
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
                torch.npu.synchronize(device)
                prof.step()

        csv_path = find_profiler_csv(out_dir)
        if not csv_path:
            raise RuntimeError(f"kernel_details.csv not found under {out_dir}")
        l2_numel = l2_flush_buf.numel() if l2_flush_buf is not None else 0
        stats = parse_kernel_details_csv(csv_path, l2_numel=l2_numel, iters=iters, target_hint=target_hint, from_msprof_op=False)
        stats.prof_dir = out_dir if save_dir else ""
        return stats
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def benchmark_with_msprof_op(
    worker_cmd: List[str],
    out_dir: str,
    aic_metrics: str = "PipeUtilization",
    msprof_warmup: int = 20,
    replay_mode: str = "kernel",
    launch_count: int = 0,
    launch_skip: int = 0,
    extra_args: Optional[List[str]] = None,
    timeout: int = 300,
    target_hint: str = "",
    iters: int = 1,
    l2_numel: int = 0,
) -> Tuple[ProfileStats, str]:
    """
    Invoke CANN `msprof op` around a single-case worker subprocess:
      msprof op --output=<out_dir> --aic-metrics=PipeUtilization
                --warm-up=<msprof_warmup> --replay-mode=<replay_mode>
                [--launch-skip-before-match=K] [--launch-count=C]
                <worker_cmd...>
    Returns (ProfileStats, worker_stdout).
    """
    if shutil.which("msprof") is None:
        raise ImportError("`msprof` binary not found in PATH (source CANN set_env.sh or use --timer profiler)")

    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        "msprof", "op",
        f"--output={out_dir}",
        f"--aic-metrics={aic_metrics}",
        f"--warm-up={msprof_warmup}",
        f"--replay-mode={replay_mode}",
    ]
    if launch_skip > 0:
        cmd.append(f"--launch-skip-before-match={launch_skip}")
    if launch_count > 0:
        cmd.append(f"--launch-count={launch_count}")
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(worker_cmd)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        raise RuntimeError(f"msprof op exited {proc.returncode}: {' | '.join(tail)}")

    csv_path = find_profiler_csv(out_dir)
    if not csv_path:
        raise RuntimeError(f"msprof op finished but no CSV (kernel_details.csv / PipeUtilization*.csv / op_summary_*.csv) found in {out_dir}")

    stats = parse_kernel_details_csv(
        csv_path,
        l2_numel=l2_numel,
        iters=iters,
        target_hint=target_hint,
        from_msprof_op=True,
    )
    stats.prof_dir = out_dir
    return stats, proc.stdout


def benchmark_with_event(
    fn: Callable[[], Any],
    device,
    warmup: int = 10,
    iters: int = 30,
    preheat_sec: float = 1.5,
    l2_flush_buf=None,
) -> ProfileStats:
    """Fast torch.npu.Event fallback (no PMU ratios, pure latency)."""
    preheat_npu(device, duration_sec=preheat_sec)
    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    if device.type == "npu":
        torch.npu.synchronize(device)

    times_us: List[float] = []
    if device.type == "npu":
        s_ev = torch.npu.Event(enable_timing=True)
        e_ev = torch.npu.Event(enable_timing=True)
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            s_ev.record()
            fn()
            e_ev.record()
            e_ev.synchronize()
            times_us.append(s_ev.elapsed_time(e_ev) * 1000.0)
    else:
        for _ in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            t0 = time.perf_counter()
            fn()
            times_us.append((time.perf_counter() - t0) * 1e6)

    times_us.sort()
    return ProfileStats(
        median_us=round(statistics.median(times_us), 3),
        mean_us=round(statistics.mean(times_us), 3),
        p90_us=round(times_us[min(len(times_us) - 1, int(len(times_us) * 0.9))], 3),
        kernels_summary="",
    )
