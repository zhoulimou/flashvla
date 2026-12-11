# LIBERO-Pro2.0 × π0.5 × FlashVLA 设计与实验方案

日期：2026-11-05
状态：讨论稿（待确认）

## 1. 意图与为什么

原项目在原始 LIBERO（`HuggingFaceVLA/libero`）上完成了 π0.5 的训练、FlashVLA 复现与
推理加速，d=0 精度 97.90%，与论文一致。下一步要回答的是**泛化**问题：

> π0.5 在更复杂、带扰动的 LIBERO-Pro2.0 上表现如何？在 Pro2.0 上微调能提升多少？
> FlashVLA 的流式解码范式在扰动场景下是否仍然保持/提升精度？

三条结论都必须在**同一套冻结评测协议**下比较，否则数字不可比。

## 2. 目标与非目标

### 目标
1. 在 LIBERO-Pro2.0 的 held-out test split 上评测 `pi05_base` 零样本精度（阶段 A）。
2. 补一个"在原始 LIBERO 上训过的 π0.5"作为论文口径的泛化基线（阶段 B）。
3. 用 `pi05_base` 在 Pro2.0 训练集上微调 50k，评测并作为新基线（阶段 C）。
4. FlashVLA 从 `pi05_base` 起、同样 50k / 同样数据，评测 d=0/1/2（阶段 D）。
5. 全流程用同事的 RSI harness 记录、远程执行、冻结测量协议。

### 非目标
- 本轮不做延迟优化；RSI 的候选代码迭代留到基线数字出来之后。
- 不做 42 种扰动的逐项深度分析，先按 BASE / static / dynamic / suite 聚合。
- 不做 LoRA/参数高效微调，先全参微调。
- 不改 Pro2.0 的任务、成功判据或扰动定义。

### 反目标（即使跑通也算失败）
- 用不同 seed/不同 episode 数比较阶段之间的精度。
- 训练集与 test split 有任务泄漏（Pro2.0 已按 base task 划分，转换时必须保留）。
- 用 CUDA 参考实现的行为假设替代 NPU 实测，导致评测侧动作语义不一致。
- 为了赶进度跳过 adapter 的动作/图像预处理校验，拿到系统性偏低的分数。

## 3. 已确认的决策

| 决策 | 结论 |
|---|---|
| libero_pro 版本 | **LIBERO-Pro2.0**（有训练集；初代 LIBERO-PRO 只有评测） |
| π0.5 base 指代 | `pi05_base` 原始预训练权重（未在 LIBERO 训过），零样本 |
| 阶段 B 基线 | 额外评测一个 LIBERO 训过的 π0.5（优先 `pi05_libero_finetuned_v044`，备选 `pi05_libero_base`） |
| 阶段 D 初始化 | FlashVLA 也从 `pi05_base` 起、同样 50k，保证与阶段 C 可比 |
| RSI 定位 | 数据接入/转换/训练在 RSI 之外；RSI 承载冻结评测协议、远程执行、run 记录与产物 |

## 4. 实验矩阵与协议

### 模型

| ID | 权重 | 初始化 | 训练 | 说明 |
|---|---|---|---|---|
| A | `pi05_base` | — | 无 | 零样本，预期很低 |
| B | `pi05_libero_finetuned_v044` | LIBERO | 无 | 真正的泛化基线 |
| C | `pi05_libero_pro_50k` | `pi05_base` | Pro2.0 train，50k | 主结果 |
| D | `flashvla_pi05_libero_pro_50k` | `pi05_base` | Pro2.0 train，50k（FlashVLA 配方） | 范式对比 |

C/D 使用同一份转换后的数据集、同一 seed、同一 batch/step 预算；唯一变量是
`pi05` vs `pi05-flashvla` policy 与解码方式。

### 评测协议

> **A（`pi05_base` 零样本）的重要限制**：原始 π0.5 预训练 checkpoint 不是 LIBERO 原生格式——
> 输入是 3 路相机（`base_0_rgb` + 左右腕）、state/action 都是 32 维、且没有 LIBERO 的
> 归一化统计。adapter 的做法是：agentview→`base_0_rgb`、腕部→`left_wrist_0_rgb`、
> `right_wrist_0_rgb` 用全零空图像，输出动作取前 7 维。因此 A 的数字是**在这套适配下的
> 零样本迁移**，不是原生 LIBERO 基线；解释 A 的低分时必须带上这个前提。
> B/C/D 使用 LIBERO 原生 checkpoint，不受影响。

- 数据：`--split test`，339 个 held-out instance（8 BASE + 331 扰动），四个 suite。
- **seed / init state 语义**：官方 client 默认把 seeds 与 init states **成对**使用
  （`--seed 42 43 44 --init-state-ids 0 1 2` → 42↔0、43↔1、44↔2）；单值会广播。
  官方重复评测示例是 `--seed 142 --num-seeds 30 --init-state-ids 0`。
- **P0（迭代协议）**：取官方 30-seed 协议的第一个 seed：
  `--seed 142 --num-seeds 1 --init-state-ids 0` = 339 × 1 = **339 episodes**。
  2026-11-05 冒烟实测 ~0.65s/步、300 步/集（MuJoCo 0.42s + 模型 0.23s），
  339 eps / 8 卡约 **2.3h/模型**；3-seed 全量会是 ~6.9h/模型，超出 Stage 1 预算，
  用户选择先跑 1-seed。P0 是 P1 的严格子集，数字可直接外推。
- **P1（最终协议）**：与官方示例完全一致：
  `--seed 142 --num-seeds 30 --init-state-ids 0` = **10,170 episodes**。
  只在 C/D 的 P0 结果确认后执行，用于报告。
- **seed 有效性门禁**：P0 开跑前，对同一个 instance 用 seed 142/143/144 各跑 1 集，
  比较服务端返回的 initial-state / first-observation / perturbation-plan 指纹。
  若三者完全相同，说明 seed 不引入环境差异，P0/P1 改为变化 init state。
- 每套件环境步数上限**不显式传**，默认取 `/v1/tasks` 的官方值
  （Spatial 220 / Object 280 / Goal 300 / LIBERO-10 520）；覆盖时必须记录在 `plan.json`。
- 控制模式 `relative`，动作 7D，axis-angle + world frame（服务端契约）。
- 指标：success rate，按 BASE / static / dynamic / suite / 整体分组；同时记录
  episode 数、失败类型、resume 次数。

## 5. 架构与资源隔离

**主机分配（与另一条 RSI 优化任务并行）**：

| 主机 | 用途 | 说明 |
|---|---|---|
| **`.10`** | **LIBERO-Pro 全部工作**：eval service、8 个 runner、训练、数据 | 8×910B3、1.3T 空闲磁盘、Mesa EGL 就绪；NPU 基本空闲 |
| `.9` | 另一条 RSI 任务（flashvla-03）专用 | 只作为权重源读 `pi05_base` / `v044`，不跑本任务 |
| `.8` | 备用 | 当前 5 张卡被占，不在本计划使用 |

隔离规则：独立目录 `/home/data/libero-pro/`、独立 conda env、独立 RSI run id
（`libero-pro-*`）、独立 eval service 与 SQLite；不写 `.9:/home/data/flashvla/rsi-remote/`，
不改另一任务的 `~/rsi/runs/flashvla-03/`、`~/rsi/remote/*`、`~/rsi/bin/remote_*`。
`source_repo` 的提交只增不改，另一任务的候选 clone 按 commit 固定，不受影响。

```
Mac (宿主)                          .10 (执行机, 8×910B3)
─────────────────                   ──────────────────────────────
RSI harness 状态机                   LIBERO-Pro eval service
  runs/ trials/ 记录                  MuJoCo 3.2.3 + robosuite 1.4.0
  frozen 评测脚本  ── tar over ssh ──>  CPU 模拟器 + Mesa EGL 软件渲染
                                      SQLite scheduler (run/episode/attempt)
                                        ▲
  8 × policy runner (client)  ─────────┘  HTTP
    每卡一个进程, ASCEND_RT_VISIBLE_DEVICES=i
    flashvla-npu conda env (py3.12 + torch_npu)
    TASK_QUEUE_ENABLE=2（复用另一任务的已验证优化）
    adapter: pi05 / pi05-flashvla
```

- 评测 server 与 policy runner 在 `.10` 本地通过 localhost HTTP 通信。
- server 只负责模拟器、BDDL、初始状态、成功判据；模型、预处理、动作反归一化都在
  client adapter 里。这与现有 `sim_eval/libero` 的职责划分一致。
- 8 个 runner 共享一个 run_id，各自 unique `--runner-id`，从 scheduler 领取 episode。
- 权重来源：`.10` 已有 `pi05_libero_base` / `prod50k`；`pi05_base` 与 `v044` 从 `.9`
  经 Mac 中继复制（约 21GB）。

## 6. 数据管线

**版本 pin**：训练集 `zhouxueyang/LIBERO-Pro2.0-Train`，`release.json` version **1.0.2**，
payload 234,281,567,307 bytes；评测包 `zhouxueyang/LIBERO-Pro2.0-Eval`，以 `release.json`
与 `manifests/evaluation_manifest.json` 为准。`evaluation.zip` 自带官方 eval service
（代码 + BDDL + 40 个 initial-state 文件），不是只含数据；P0.2 部署官方服务，不自己重写。
`assets.zip` 473MB，只含物体/场景/纹理/扰动资产。

**`.10` 实测补充（2026-11-05）**：
- `.10` 直连 **hf-mirror.com**（200）；Mac→`.10` 链路约 33KB/s，451MB 的 assets.zip
  不能经 Mac 中继，必须用镜像在 `.10` 上直接下载。
- `.9`→`.10` 内网 RTT 0.2ms；`.9` 现有 `/root/.ssh/id_ed25519_to8` 可登录 `.10`，
  21GB 权重直传几分钟完成，sha256 两端一致。
- aarch64 上官方 lock 有三处 x86-only pin：`torch==1.11.0+cpu`→`1.11.0`、
  `torchvision==0.12.0+cpu`→`0.12.0`、`opencv-python`→`opencv-python-headless`
  （同版本 4.6.0.66）。只换 wheel，不改 MuJoCo/robosuite；补丁写在 bundle 的 `PATCHES.md`。
- conda-forge 官方源 ~146KB/s，清华镜像 ~2MB/s；`environment.yml` 的 channel 换镜像。
- **渲染**：系统 Mesa 21.3.1 的 llvmpipe 在 `libero_10 task_5`（STUDY_SCENE1 书/收纳架）
  段错误，所有 worker 秒退；OSMesa 同样走 llvmpipe，不能绕。conda-forge
  `mesalib=26.2.6` 装到 `/home/data/libero-pro/mesa`，`server.env` 前置其 lib 后修复。
- **服务并发**：`server.env` 设 `LIBERO_REMOTE_MAX_SESSIONS=8` /
  `..._PER_OWNER=8`；8 runner 实测约 **1,500 步/分钟**，1-seed P0 约 1.5–2h。
- **其他启动项**：`NUMBA_DISABLE_JIT=1`（llvmlite 0.41 aarch64 JIT 断言）、
  `HF_HUB_OFFLINE=1`（否则 tokenizer 联网卡死）、`OMP/MKL_NUM_THREADS=8`、
  `flashvla.startup.no_random_init()`（8 并发加载从 >4min 降到 ~90s）。

1. 下载（Mac 代理，`.10` 直连 HF 不通）：
   - Eval：`evaluation.zip` + `assets.zip` ≈ 480MB。
   - Train：234GB，10,792 个 payload 文件，sha256 清单可用。
2. 传输：tar over ssh 到 `/home/data/flashvla/libero-pro/`；传完按清单校验。
3. 转换：HDF5 → LeRobot v3（video/pyav），按 suite 逐个转换，避免峰值磁盘。
   - 每个 `data/<suite>/task_<id>/<case>/episodes.hdf5` 含 demo_0..demo_29。
   - 字段：7D relative action、scene/wrist RGB 128×128、eef_pos/quat/gripper_qpos、
     语言指令（demo attrs）。
   - 保留 `suite/task/case` 元数据，确保 32 个训练 base task 与 8 个 held-out 不混。
   - 转换后重算 ACTION/STATE 的 MEAN_STD 统计，写入 dataset stats。
4. 磁盘：原始 234GB + 转换产物（估 30–60GB）+ 检查点（2 次训练 × ~30GB）
   在 512GB 可用空间内可行；转换完可删原始 HDF5（保留 sha256 清单与转换脚本）。
5. 校验：episode 数 = 40,470、总帧数 ≈ 8.26M、动作范围、两路图像非空、
   语言指令与 metadata 一致；抽 3 条轨迹与 review 视频对齐。

## 7. 训练

沿用现有 50k 生产配方（`pi05_flashvla_npu_50k_prod.yaml`）：

- 8 卡，per-device batch 8 × grad_accum 4 = global 256
- 50,000 steps，lr 1e-4 cosine → 2.5e-6，warmup 1000
- chunk_size 10，n_action_steps 10，bfloat16，tokenizer_max_length 32
- 8.26M 帧 / (256×50k=12.8M samples) ≈ 1.55 epoch，预计 ≈ 40h/次

C 用 `pi05` policy（无 buffer slots），D 用 `pi05-flashvla`（`num_buffer_slots=4`）。
两次训练都从 `pi05_base` 起，配置除 policy 类型外逐项对齐。

**报告口径固定为最后一个 checkpoint（50k）**，不允许在多 checkpoint 里挑最好——
B 是单 checkpoint，挑最好会引入 cherry-pick 偏差。中间 checkpoint（10k/25k/40k）
只用于诊断曲线，不进主表。若最后一轮明显崩坏，另开一次带明确规则的实验，不回头改口径。

## 8. 评测适配器

- 以 Pro2.0 官方 `libero_remote/runner/pi0.py` 为模板，替换为 flashvla 的 π0.5 实现：
  - `PI05Policy` / `PI05FlashVLAConfig` 加载，`device="npu"`。
  - 复用 `make_pre_post_processors` 与 `LiberoProcessorStep`，确保图像翻转/裁剪/resize、
    state 拼接、动作反归一化与现有 LIBERO 评测一致。
  - `act()` 内维护 action chunk 与 FlashVLA 的 overlap 队列（d=0/1/2）。
  - `reset()` 清空 chunk、buffer、RNG，按 episode seed 固定。
- 契约校验：`describe()` 声明 7D relative、axis-angle/world、两路相机；
  首 episode 打印真实 action 与 schema 对照。
- **prompt 一致性**：官方 adapter 把服务端 `observation["instruction"]` 直接塞进
  LeRobot 的 `task` 字段，再由 checkpoint 自带的 `policy_preprocessor` 套模板。
  C/D 训练时使用的 task 字符串必须来自 HDF5 demo attrs 的原始指令，且与该
  preprocessor 的模板一致；adapter 里的构造必须与训练侧共用同一段代码/同一份模板，
  不允许另写一套前缀或格式。BASL/paraphrase 类扰动以服务端 instruction 为准。
- **dynamic 扰动是 sim-step 驱动**：官方 runtime 在 `before_simulation_step` 里检查
  `_dynamic_triggered`，与 wall-clock/推理延迟无关，因此 d=0/1/2 的对比不会把延迟
  混进精度。
- NPU 侧每次推理都要检查 `flashvla.__file__` 指向候选/当前 workspace，避免 editable
  install 指回旧仓库。

## 9. RSI 的使用方式

- `source_repo` = `/Users/limou/projects/PI_0p5_FlashVLA/flashvla`，保持 clean。
- 冻结文件（`frozen/`）：Libero-Pro 评测启动脚本、run/submit/export 脚本、协议参数。
- 每次评测 = 一次 RSI evaluate 调用；产物（per-episode JSONL、分组 summary）进 run artifact。
- 训练作为独立 batch job 运行（setsid nohup，本地轮询），产物登记进同一 run 的
  metadata；不强行塞进 trial 状态机。
- 新增文件（adapter、转换脚本、训练配置）必须先提交进 source_repo，再加入
  `allowed_files`——RSI 0.3.0 不允许候选新增文件。
- 等 C/D 基线出来后，才用 RSI 做它擅长的候选代码优化（objective 从 latency 切到
  success_rate，另开 run）。
- **并行隔离**：本任务用独立 run id `libero-pro-*`，配置、frozen 脚本、远程 wrapper
  都放在 `~/rsi/{configs,remote,bin}/libero-pro-*` 命名空间；不改另一任务的
  `flashvla-03` 运行目录与 `.9` 远端目录。
- **复用另一任务的优化（只复用已验证的）**：
  - `TASK_QUEUE_ENABLE=2`：已在 910B3 上验证 -28.2% 延迟、精度逐 episode 一致；
    本任务所有 eval runner 默认 `export TASK_QUEUE_ENABLE=2`，缩短 P0/P1 墙钟。
    A/B 首次冒烟时用同一 episode 跑一次开/关对比，确认动作序列逐位一致。
  - `compile_model` + `dynamic=False`：另一任务 r5 仍在审核，未采纳前不使用；
    采纳后再评估是否用于 D 的评测（不用于 A/B）。
  - mask 跨步缓存：已验证中性，不采纳。

## 10. 阶段与里程碑

| 阶段 | 内容 | 占卡 | 预估 |
|---|---|---|---|
| P0.1 | 下载/校验/传输 eval 包 | 否 | 0.5 天 |
| P0.2 | `.10` 安装 eval service，Mesa EGL 跑通 healthcheck + zero-action smoke | 否 | 0.5–1 天 |
| P0.3 | 写 π0.5 adapter，单 episode 冒烟 + seed 门禁 | 1 卡 | 0.5 天 |
| P1 | A/B 模型 P0 评测（1 seed） | 8 卡 × 2 × 2.3h | 0.5 天 |
| P0.4 | **拆到 Plan B**：234GB 训练集下载 + HDF5→LeRobot 转换 + 校验 | 否（CPU） | 1–3 天 |
| P2 | C 训练 50k + P0 评测 | 8 卡 × 43h | 2 天 |
| P3 | D 训练 50k + P0/1 评测 | 8 卡 × 43h | 2 天 |
| P4 | （可选）C/D 的 P1 全量评测 | 8 卡 × 60h | 3 天 |

关键门禁：P0.2 冒烟不通过就不下载 234GB 训练集；P1 数字出来后再决定是否投入 P2/P3。
P0.4 与评测链路是两套独立子系统，单独写成 Plan B，在 P1 数字出来后执行。

## 11. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| `.10` 无 NVIDIA EGL，eval service 起不来 | 阻断 | 先做 P0.2 冒烟；用 mesa llvmpipe + `MUJOCO_GL=egl`，必要时改 install/启动脚本 |
| 234GB 训练集 + 转换产物超磁盘 | 阻断 | 按 suite 转换、转换后删原始；先测一个 suite 的实际压缩比 |
| HDF5→LeRobot 语义映射错误（动作/时间对齐） | 精度系统性偏低 | 抽 3 条轨迹对齐 review 视频；对比 BASE 子集与原始 LIBERO 的分数 |
| pi0.5 adapter 预处理与训练不一致 | 精度偏低 | 复用现有 LIBERO eval 的 processor 链路；单 episode 打印动作范围 |
| 8 个 runner 并发时 server/MuJoCo 不稳定 | 评测中断 | 先 1→2→4→8 逐级压测；scheduler 支持 resume |
| 与 `.9` 上的 RSI 优化任务互相干扰 | 两条实验都不可比 | 本任务整体搬 `.10`；独立目录/env/run id/eval service；`.9` 只读权重 |
| `.10` 缺 `pi05_base`/`v044` | 基线跑不了 | 从 `.9` 经 Mac 中继复制 21GB，sha256 校验后再开跑 |
| TQ2 在 `pi05`（非 FlashVLA）上未单独验证 | 精度结论受质疑 | 同一 episode 开/关各跑一次，动作序列逐位对比；不一致则 A/B 关闭 TQ2 |
| 3 seeds 方差大 | 结论不可靠 | P0 先看每 suite 方差；必要时升 10 seeds 或直接 P1 |
| 零样本 A 接近 0，信息量低 | 故事弱 | 已加 B 作为真正的泛化基线 |

## 12. 留给 builder 的决定（我的默认）

- 阶段 B 用 `pi05_libero_finetuned_v044`（自己复现、有 LIBERO 数字）；若加载有问题退回
  `pi05_libero_base`。
- LeRobot 数据集版本用 v3 + pyav video；按 suite 转换。
- 评测并发从 4 runner 起，压测后升 8。
- 训练 checkpoint 保留 last 2 + 每 5k 一个；**主表只报 50k**。
- P0 先跑 A/B/C/D 各一次；P1 只对 C/D（D 覆盖哪些 d 由预算决定，见第 13 节）。
- seed 有效性先用指纹对比验证；不成立就改变化 init state。

## 13. 卡时审批（已确认：分段批准）

用户选择**分段批准**：

- **Stage 1（已批准）**：评测链路（下载 eval 包/安装服务/adapter/冒烟/seed 门禁）+ A/B 基线
  P0，约 **7h 8 卡**，不训练。
- **Plan B（Stage 2 前置，待批）**：234GB 训练集下载 + HDF5→LeRobot 转换 + 统计重算。
- **Stage 2（待批）**：C 训练 50k（≈40h）+ P0（≈3.5h）。
- **Stage 3（待批）**：D 训练 50k（≈40h）+ P0 的 d=0/1/2（≈10.5h）。
- **Stage 4（待批）**：P1 覆盖范围按 Stage 3 的结果再定（省 56h / 中 112h）。

每阶段结束后用 P0 数字决定是否进入下一阶段。P1 若做，推荐"省"方案：
C + D(d=0)，约 56h；只有 P0 显示 d=2 有明显差异时才补 D(d=2) 的 P1。
