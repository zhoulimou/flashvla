# 路线三补训练：(chunk num, chunk size) 矩阵（2026-11-25）

## 为什么重训
路线三的 N=3/5、等视界切分结论都来自 prod50k（N=4/C=10 训练）的**纯推理改动**，属分布外。
要判断 (N,C) 本身的影响，必须让每个格子在**同一初值、同一数据、同一预算**下训练，只变 N/C。

## 初值与预算
- 初值：`pi05_libero_finetuned_v044`（π0.5→LIBERO 官方 vanilla，chunk=50，n=50）。
  它对 FlashVLA 的 (N,C) 中性；所有格子共用，避免 prod50k 的 (4,10) 专用先验。
- 数据：`HuggingfaceVLA/libero`（1693 eps）。
- 预算：先 pilot A0′ 10k 步；若 10k 与 prod50k 的 98.25%（400 eps, n=10）配对差异 >1.5pp
  或 5k→10k 仍明显上升，则统一加长（20k/50k）。
- LR：5e-5 warmup 200 → cosine 2.5e-6；7 卡 × batch 8 × accum 4（全局 224；7 号卡留给同事，不占用）。

## 格子
| 编号 | N | C | 视界 | 后缀 token N²C | 训练 n | 评测 n |
|---|---|---|---|---|---|---|
| A0′ | 4 | 10 | 40 | 160 | 10 | 10 |
| A1 | 3 | 10 | 30 | 90 | 10 | 10 |
| A2 | 5 | 10 | 50 | 250 | 10 | 10 |
| A3 | 2 | 20 | 40 | 80 | 10 | 10 |
| A4 | 5 | 8 | 40 | 200 | 5 | 5 |
| A5 | 8 | 5 | 40 | 320 | 5 | 5 |

## 文件
- 配置：`/home/z00633863/flashvla/train/configs/pi05/libero/cfg_matrix/cfg_<label>_ft10k.yaml`
- 训练：`/home/data/flashvla/start_cfg_run.sh <config> 7`，日志 `logs/train_<tag>.log`
- 评测：`/home/data/flashvla/eval_cfg_cell.sh <policy_dir> <cell> <n>`（400 eps, 21-way）
- 统计：`/home/data/flashvla/analyze_cfg_eval.py <shards_a> <shards_b>`（McNemar + task-cluster bootstrap）
- 路线三基线：`rsi-remote/l2/l1conf_d0_n10_400`（prod50k, 400 eps, 98.25%, 174.2 步）

## Pilot 门控
1. A0′ 10k 与基线 98.25% 配对：Δ≤1.5pp 且 McNemar p>0.05 → 预算 10k；
2. 若 5k→10k 的 Δ≥1pp 或 10k 显著差于基线 → A0′ 重训 20k/50k，所有格子用同一 S*。

## 评测口径
- 成功率 + 平均步数（配对 episode），McNemar exact + 40 task cluster bootstrap 95% CI。
- 入围配置再补单卡单次推理延迟与 Pro2.0 339 集。

## 运行记录
- 2026-11-25 15:50 首次 7 卡启动；15:58 切 8 卡；16:02 因 7 号卡让给同事停 8 卡；16:06 恢复 7 卡（0–6），16:14:06 正式步进。
- 训练/评测脚本已加 7 号卡硬保护。
- 同日修复 .8 inotify 上限（8192→524288；instances 128→1024），解决同事 VS Code 打不开目录的问题（非磁盘满）。

## 评测集决定（2026-11-26）
- 筛查：6 格全部 400 集（10/task，约 40min/权重）。
- 复核：前 2 名 + A0′ 对照跑 full2000（50/task，约 4h/权重）。
- 参考基线：prod50k 400 集 98.25%；prod50k full2000 97.85%（groundtruth-v2/prod50k）。
- 2000 评测脚本：/home/data/flashvla/eval_cfg_full.sh，输出到 rsi-remote/eval_cfg_full/<cell>_full。

## full2000 复核扩围（2026-11-27）
- 由"前 2 名 + A0′"扩大为**全部 6 格**：A0/A1/A2/A3/A4/A5 各跑 2000 集。
- 调度：两两并发（每权重 24-way，合计 6 runner/卡，HBM ~58GB/卡），3 对串行，总工作量约 10–12h。
- 队列：/home/data/flashvla/run_full2000_all.sh，等 STAGE2_DONE 后自动开始；输出 rsi-remote/eval_cfg_full/<cell>_full。
- 参考：prod50k full2000 97.85%（现成 groundtruth-v2）。
