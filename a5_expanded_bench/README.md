# 昇腾 950 (A5) 算子展开采集表 · 自动化上板测试套件

数据驱动读取 `昇腾A5算子_按模型与Shape展开采集表.xlsx`（`Sheet2: A5展开明细（未合并）`），严格按 A5 真实模型权重布局（ND / FRACTAL_NZ）执行，默认通过 **`msprof op`** 采集设备端耗时与 `PipeUtilization` 硬件 PMU 指标（`aic_mac_ratio`、`aic_mte2_ratio`、`aiv_vec_ratio`、`aic_fixpipe_ratio` 等），并统一汇总输出 **`kernel_details.csv`** 与 **`results_a5_benchmark.csv`**。

## 目录结构
- `xlsx_loader.py`：零依赖解析 Excel `Sheet2`，100% 结构化解析全部 18,039 行 Shape，支持按 `(cat, op, dtype, shape)` 自动去重。
- `weight_layout.py`：严格对齐 `vllm-ascend` A5 源码的 ND / FRACTAL_NZ 权重布局与校验模块。
- `op_builders.py`：覆盖全部 118 个算子、9 大类别、8 种精度（`W4A8` 已拆为 `W4A8-INT4` 与 `W4A8-MXFP`）。
- `profiler_runner.py`：稳态满载预热 + `npu-smi` 频率/温度防降频监测 + `msprof op` / `torch_npu.profiler` / `Event` 采集 + 统一 `kernel_details.csv` 解析与汇总导出。
- `bench_a5_expanded.py`：主入口 CLI（支持筛选、分片、断点续跑、隔离防崩、离线 `--dry-run`）。

## A5 权重 ND vs FRACTAL_NZ 策略（对齐 `vllm-ascend` 源码）

| 精度 (`dtype`) | Linear / GEMM | MoE GroupedMatmul | 源码依据 |
| :--- | :--- | :--- | :--- |
| `BF16` / `FP16` | `FRACTAL_NZ(29)`（`N=1` 或 `K=1` 保 `ND`） | `FRACTAL_NZ(29)` | `linear.py:L146`, `routed_experts.py:L140` |
| `W8A8` (INT8) | `FRACTAL_NZ(29)` | `FRACTAL_NZ(29)` | `w8a8_dynamic.py:L161,L304` |
| `MXFP8` | `FRACTAL_NZ` (`customize_dtype=float8_e4m3fn`) | `FRACTAL_NZ` (`customize_dtype=float8_e4m3fn`) | `w8a8_mxfp8.py:L317,L622`, `nz.py:L84` |
| `W4A8-INT4` | `int4pack → FRACTAL_NZ(29)`（单组 GMM） | `int4pack → FRACTAL_NZ(29)` | `w4a8.py:L322,L736` |
| `W4A8-MXFP` | `fp4_packed_nz → transpose(-1,-2)` | `fp4_packed_nz → transpose(1,2)` | `w4a8_mxfp4.py:L143,L387`, `nz.py:L62` |
| `MXFP4` (W4A4_MXFP4) | **保持 `ND(2)`** | **保持 `ND(2)`** | `w4a4_mxfp4.py:L212,L387` |
| `W4A4` (INT4) | **保持 `ND(2)`** | 不支持（自动标 `UNSUPPORTED`） | `w4a4_flatquant.py:L202` |
| `DeepGEMM` / `DeepInfer` | 库原生 `ND (K-major)` | 库原生 `ND (M-Grouped)` | `DeepGEMM-Ascend` |

## 常用运行命令（昇腾 950 机器）

```bash
# 0. 先 source CANN 环境（确保 msprof 与 npu-smi 在 PATH 中）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 1. 离线检查 Excel 解析、去重数量与每个算子的预期 ND/NZ 布局
python3 bench_a5_expanded.py --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx --list

# 2. 冒烟验证（msprof op + 满载预热 + aic_mac_ratio + 校验 weight_fmt_actual）
python3 bench_a5_expanded.py \
  --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
  --timer msprof_op --aic-metrics PipeUtilization \
  --msprof-warmup 20 --preheat-sec 1.5 --retry-on-throttle 2 \
  --op "QKV 投影,MoE 专家 gate/up" --dtype BF16,W8A8,MXFP8,W4A8-INT4,W4A8-MXFP,MXFP4 \
  --limit 12 --keep-raw-prof --out-dir ./smoke_a5_msprof

# 3. 跑 9 模型实表核心算子（推荐按类别分批 + --resume 断点续跑）
python3 bench_a5_expanded.py \
  --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
  --timer msprof_op --source 9模型实表 --cat GEMM,MoE \
  --msprof-warmup 20 --preheat-sec 1.5 --min-freq-mhz 0 --retry-on-throttle 2 \
  --resume --out-dir ./out_a5_9m_gemm_moe

# 4. 使用 torch_npu.profiler 模式（原生产出 kernel_details.csv，适合高频大批量采集）
python3 bench_a5_expanded.py \
  --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
  --timer profiler --isolate --resume \
  --preheat-sec 1.5 --warmup 10 --iters 20 --l2-flush-mb 256 \
  --source 9模型实表 --out-dir ./out_a5_9m_profiler

# 5. 8 卡并行分片跑全量
for i in 0 1 2 3 4 5 6 7; do
  ASCEND_RT_VISIBLE_DEVICES=$i python3 bench_a5_expanded.py \
    --excel 昇腾A5算子_按模型与Shape展开采集表.xlsx \
    --device npu:0 --timer msprof_op --msprof-warmup 20 --preheat-sec 1.5 \
    --shard $i/8 --resume --out-dir ./out_a5_shard_$i &
done
wait
```

## 输出产物
1. **`<out-dir>/kernel_details.csv`**：统一汇总的上板 kernel 级数据表，包含每条用例元信息（`case_id, cat, op, dtype, model, shape, weight_fmt_actual, freq_after_mhz, temp_c, freq_throttled`）及完整 PMU 列（`Duration(us)`, `aic_mac_ratio`, `aic_mac_time(us)`, `aic_vec_ratio`, `aic_scalar_ratio`, `aic_mte1_ratio`, `aic_mte2_ratio`, `aic_mte3_ratio`, `aic_fixpipe_ratio`, `aiv_vec_ratio`, `aiv_mte2_ratio`, `aiv_mte3_ratio`, `Block Dim`, `Input Shapes`, `Input Formats` 等）。
2. **`<out-dir>/results_a5_benchmark.csv`**：按用例聚合的汇总结果表（`median_us / mean_us / p90_us` + 核心 PMU 中位数 + 降频检测结果 + 实际权重格式）。
