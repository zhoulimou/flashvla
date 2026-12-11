# LIBERO-Pro2.0 Stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `.10` 上跑通 LIBERO-Pro2.0 评测链路，并用 `pi05_base`（A）与 `pi05_libero_finetuned_v044`（B）产出 P0 基线数字。

**Architecture:** 官方 `evaluation.zip` 提供 MuJoCo 评测服务（server），我们只写 client adapter（复用 flashvla 的 PI05Policy + LeRobot 处理器），8 个 runner 各占一张 NPU 从 scheduler 领 episode。RSI 承载冻结评测脚本、远程执行与 run 记录；训练数据接入不在本计划内。

**Tech Stack:** Python 3.8.10（评测服务，aarch64 conda）、MuJoCo 3.2.3、robosuite 1.4.0、Python 3.12（flashvla-npu）、torch_npu、LeRobot、RSI Harness 0.3.0。

**Spec:** `docs/superpowers/specs/2026-11-05-libero-pro-pi05-pipeline-design.md`

## Global Constraints

- **目标机是 `.10`**（8×910B3，1.3T 空闲盘，NPU 基本空闲）。`.9` 是另一条 RSI 优化任务的专用机，本计划只从 `.9` 读权重，不写任何文件、不占卡。`.8` 当前有 5 张卡被占，不使用。
- 隔离：本任务所有文件在 `.10:/home/data/libero-pro/`，RSI run id 用 `libero-pro-*`；不改 `~/rsi/runs/flashvla-03/`、`~/rsi/remote/*`、`~/rsi/bin/remote_infer.sh` 等另一任务的资产。
- 评测协议 P0：`--split test --seed 142 --num-seeds 1 --init-state-ids 0 --control-mode relative`，339 instances × 1 = 339 episodes（2026-11-05 修改：实测 0.65s/步，3-seed 会超预算；用户批准 1-seed）。
- 不显式传 `--max-steps`；每套件默认 220/280/300/520。
- 数据集 pin：`zhouxueyang/LIBERO-Pro2.0-Eval`，`release.json` + `manifests/evaluation_manifest.json`。
- `.10` 上所有 Python 命令先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`，再激活 `flashvla-npu`；`PYTHONPATH` 必须写成 `$WS:$PYTHONPATH`，不能覆盖 CANN 路径。
- 所有 eval runner 默认 `export TASK_QUEUE_ENABLE=2`（复用另一任务已验证的 -28% 延迟、精度一致）；A/B 首次冒烟时做开/关逐位对比。
- Mac → `.10` 同步必须 `COPYFILE_DISABLE=1` 且 `--exclude='._*'`。
- Mac 访问 HuggingFace 走 `http://127.0.0.1:50667` 代理；`.10` 直连 HF 不通。
- 动作契约：7D、relative、axis-angle/world；adapter 输出必须 finite 且 clip 到 [-1, 1]。
- 主表只报最后 checkpoint；本轮只评 A/B 两个现成权重。
- RSI 候选不能新增文件：本计划新增的文件必须先提交进 `source_repo`。

## Review Focus

- 服务端观测字段缺失或 shape 不对时，adapter 必须显式报错，不能静默 reshape 成看似合法的张量。
- 动作后处理器可能返回 torch tensor（CPU/NPU），`validate_action` 必须能处理，不能假设 numpy。
- checkpoint 加载失败时 LeRobot 可能回退到随机初始化；必须用权重数值校验拦住。
- 同一 adapter 连续跑两个 episode 时，action chunk / 异步队列 / instruction 必须清空，不能跨 episode 泄漏。
- 评测汇总必须用 `completed` episode 作分母，基础设施失败要单列，不能混进成功率。

---

### Task 1: 远程开发/测试回路

**Files:**
- Create: `sim_eval/libero_pro/sync_and_test.sh`

**Interfaces:**
- Produces: `bash sim_eval/libero_pro/sync_and_test.sh [pytest 参数...]`，把当前仓库同步到 `.10:/home/data/libero-pro/dev-workspace` 并在 `flashvla-npu` 环境里跑 pytest，返回 pytest 的 exit code。

- [ ] **Step 1: 写脚本**

脚本内容固定为：

```bash
#!/bin/bash
set -uo pipefail
KEY=/Users/limou/projects/PI_0p5_FlashVLA/.ssh/id_ed25519_45
HOST=root@<libero-pro-host>
WS=/home/data/libero-pro/dev-workspace
SSHOPTS=(-i "$KEY" -o UserKnownHostsFile=/tmp/kh_cluster -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ssh "${SSHOPTS[@]}" "$HOST" "rm -rf '$WS' && mkdir -p '$WS'" || exit 9
COPYFILE_DISABLE=1 tar -C "$REPO" -czf - --exclude=.git --exclude=__pycache__ \
  --exclude='*.pyc' --exclude='._*' . \
  | ssh "${SSHOPTS[@]}" "$HOST" "tar -C '$WS' --warning=no-timestamp -xzf -" || exit 9
ssh "${SSHOPTS[@]}" "$HOST" "source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate flashvla-npu && \
  cd '$WS' && PYTHONPATH='$WS':\$PYTHONPATH python -m pytest $*"
```

- [ ] **Step 2: 用现有测试验证回路**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/test_policy_loading.py -q`
Expected: 同步成功，pytest 退出码 0。

- [ ] **Step 3: 提交**

```bash
git add sim_eval/libero_pro/sync_and_test.sh
git commit -m "chore(libero-pro): add remote sync/test loop for stage 1"
```

---

### Task 2: 冻结评测协议常量与命令构造

**Files:**
- Create: `sim_eval/libero_pro/__init__.py`
- Create: `sim_eval/libero_pro/protocol.py`
- Test: `tests/sim_eval/test_libero_pro_protocol.py`

**Interfaces:**
- Produces:
  - `P0: dict` = `{"split": "test", "seed": 142, "num_seeds": 1, "init_state_ids": (0,)}`
  - `P1: dict` = 同上但 `num_seeds: 30`
  - `SUITE_MAX_STEPS: dict[str, int]`
  - `plan_argv(base_url: str, output_dir: str, protocol: dict, suite: str | None = None, group: str = "all") -> list[str]`
  - `submit_argv(base_url: str, output_dir: str, protocol: dict, suite: str | None = None, group: str = "all") -> list[str]`
  - `export_argv(base_url: str, run_id: str, output_dir: str) -> list[str]`
  - 所有 argv 都以 `["python", "service-source/scripts/run_grouped_eval.py"]` 开头。

- [ ] **Step 1: 写失败测试**

```python
from sim_eval.libero_pro.protocol import P0, P1, plan_argv, submit_argv, export_argv

def test_p0_is_official_30_seed_prefix():
    assert P0 == {"split": "test", "seed": 142, "num_seeds": 1, "init_state_ids": (0,)}
    assert P1["num_seeds"] == 30 and P1["seed"] == P0["seed"]

def test_plan_argv_exact():
    argv = plan_argv("http://127.0.0.1:8000", "/tmp/plan", P0, suite="libero_goal")
    assert argv == [
        "python", "service-source/scripts/run_grouped_eval.py",
        "--base-url", "http://127.0.0.1:8000",
        "plan", "--split", "test", "--group", "all",
        "--suite", "libero_goal", "--seed", "142", "--num-seeds", "1",
        "--init-state-ids", "0", "--control-mode", "relative",
        "--output-dir", "/tmp/plan",
    ]

def test_export_argv_exact():
    assert export_argv("http://127.0.0.1:8000", "run-1", "/tmp/out") == [
        "python", "service-source/scripts/run_grouped_eval.py",
        "--base-url", "http://127.0.0.1:8000",
        "export", "--run-id", "run-1", "--output-dir", "/tmp/out",
    ]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_protocol.py -q`
Expected: FAIL，`ModuleNotFoundError: sim_eval.libero_pro`。

- [ ] **Step 3: 实现 `protocol.py`**

按上面的 Interfaces 实现；`plan_argv`/`submit_argv` 共用内部 `_grouped_argv(action, ...)`，suite 为 `None` 时不输出 `--suite`。`SUITE_MAX_STEPS` 只作为文档常量，不传给命令。

- [ ] **Step 4: 跑测试确认通过**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_protocol.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add sim_eval/libero_pro/__init__.py sim_eval/libero_pro/protocol.py tests/sim_eval/test_libero_pro_protocol.py
git commit -m "feat(libero-pro): freeze P0/P1 eval protocol"
```

---

### Task 3: 观测映射与动作校验（纯函数）

**Files:**
- Create: `sim_eval/libero_pro/adapter.py`
- Test: `tests/sim_eval/test_libero_pro_adapter.py`

**Interfaces:**
- Produces:
  - `CANONICAL_CAMERAS = ("agentview", "robot0_eye_in_hand")`
  - `CANONICAL_FIELDS = ("robot0_eef_pos", "robot0_eef_quat_xyzw", "robot0_gripper_qpos")`
  - `to_lerobot_observation(observation: dict) -> dict`：返回 `{"pixels": {"image": (1,H,W,3) uint8, "image2": ...}, "robot_state": {"eef": {"pos": (1,3) float32, "quat": (1,4) float32}, "gripper": {"qpos": (1,2) float32}}}`
  - `validate_action(action: Any, low: float = -1.0, high: float = 1.0) -> np.ndarray`：接受 numpy/torch，去掉长度 1 的 batch 维，校验 `(7,)`、finite，返回 `np.clip` 后的 `np.float32` C-contiguous 数组。
- Consumes: 无。

- [ ] **Step 1: 写失败测试**

```python
import numpy as np
import pytest
from sim_eval.libero_pro.adapter import to_lerobot_observation, validate_action

def _obs():
    return {
        "agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.ones((256, 256, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float64),
        "robot0_eef_quat_xyzw": np.array([0, 0, 0, 1], dtype=np.float64),
        "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float64),
        "instruction": "pick up the bowl",
    }

def test_observation_mapping_shapes_and_dtype():
    out = to_lerobot_observation(_obs())
    assert out["pixels"]["image"].shape == (1, 256, 256, 3)
    assert out["pixels"]["image"].dtype == np.uint8
    assert out["pixels"]["image2"].shape == (1, 256, 256, 3)
    assert out["robot_state"]["eef"]["pos"].shape == (1, 3)
    assert out["robot_state"]["eef"]["pos"].dtype == np.float32
    assert out["robot_state"]["gripper"]["qpos"].shape == (1, 2)

def test_missing_observation_field_raises():
    obs = _obs(); del obs["robot0_eef_pos"]
    with pytest.raises(KeyError, match="robot0_eef_pos"):
        to_lerobot_observation(obs)

@pytest.mark.parametrize("action", [
    np.zeros(7), np.zeros((1, 7)), np.zeros((1, 1, 7)),
])
def test_validate_action_accepts_common_batch_shapes(action):
    out = validate_action(action)
    assert out.shape == (7,) and out.dtype == np.float32

def test_validate_action_rejects_wrong_dim():
    with pytest.raises(ValueError, match="7"):
        validate_action(np.zeros(6))

def test_validate_action_rejects_nonfinite():
    bad = np.zeros(7); bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_action(bad)

def test_validate_action_clips():
    out = validate_action(np.full(7, 2.0), low=-1.0, high=1.0)
    assert np.all(out == 1.0)

def test_validate_action_accepts_torch_tensor():
    torch = pytest.importorskip("torch")
    out = validate_action(torch.zeros(1, 7))
    assert isinstance(out, np.ndarray) and out.shape == (7,)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_adapter.py -q`
Expected: FAIL，`ImportError`。

- [ ] **Step 3: 实现两个纯函数**

`to_lerobot_observation` 对每个字段 `np.ascontiguousarray(value, dtype=...)` 后 `value[np.newaxis, ...]`；图像保持 uint8、不加 180° 翻转（翻转由 `LiberoProcessorStep` 做）。缺失字段抛 `KeyError(f"missing canonical observation field: {key}")`。`validate_action` 先 `detach().cpu().numpy()`（若可用），再 `np.asarray`。

- [ ] **Step 4: 跑测试确认通过**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_adapter.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add sim_eval/libero_pro/adapter.py tests/sim_eval/test_libero_pro_adapter.py
git commit -m "feat(libero-pro): map canonical observations and validate actions"
```

---

### Task 4: checkpoint 数值校验

**Files:**
- Create: `sim_eval/libero_pro/checkpoint.py`
- Test: `tests/sim_eval/test_libero_pro_checkpoint.py`

**Interfaces:**
- Produces: `verify_checkpoint_loaded(policy: torch.nn.Module, weights_path: Path, key: str = "action_out_proj.bias") -> None`；缺失或不相等时抛 `RuntimeError`。

- [ ] **Step 1: 写失败测试**

```python
import pytest
import torch
from safetensors.torch import save_file
from sim_eval.libero_pro.checkpoint import verify_checkpoint_loaded

class _Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_out_proj = torch.nn.Linear(1, 1, bias=True)
        with torch.no_grad():
            self.action_out_proj.bias.fill_(1.5)

def test_accepts_matching_weights(tmp_path):
    p = tmp_path / "model.safetensors"
    v = torch.tensor([1.5])
    save_file({"action_out_proj.bias": v}, str(p))
    verify_checkpoint_loaded(_Fake(), p)

def test_rejects_mismatched_weights(tmp_path):
    p = tmp_path / "model.safetensors"
    save_file({"action_out_proj.bias": torch.tensor([2.5])}, str(p))
    with pytest.raises(RuntimeError, match="do not match"):
        verify_checkpoint_loaded(_Fake(), p)

def test_rejects_missing_key(tmp_path):
    p = tmp_path / "model.safetensors"
    save_file({"other": torch.tensor([1.0])}, str(p))
    with pytest.raises(RuntimeError, match="missing"):
        verify_checkpoint_loaded(_Fake(), p)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_checkpoint.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现 `checkpoint.py`**

用 `safetensors.safe_open(..., framework="pt", device="cpu")` 读期望值，`policy.state_dict()[key].detach().cpu()` 读实际值；比较 `shape` + `torch.equal`。

- [ ] **Step 4: 跑测试确认通过**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_checkpoint.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add sim_eval/libero_pro/checkpoint.py tests/sim_eval/test_libero_pro_checkpoint.py
git commit -m "feat(libero-pro): verify checkpoint weights actually loaded"
```

---

### Task 5: Adapter 生命周期与工厂

**Files:**
- Modify: `sim_eval/libero_pro/adapter.py`
- Test: `tests/sim_eval/test_libero_pro_adapter_class.py`

**Interfaces:**
- Consumes: Task 3 的 `to_lerobot_observation` / `validate_action`；Task 4 的 `verify_checkpoint_loaded`。
- Produces:
  - `@dataclass(frozen=True) class AdapterConfig: model_path: str; device: str = "npu"; tokenizer_path: str = ""; overlap_steps: int = 0; skip_stale_actions: bool = False`
  - `class Pi05LiberoProAdapter(policy, env_preprocessor, policy_preprocessor, policy_postprocessor, action_manager=None)`，方法 `describe() -> AgentCapabilities`、`reset(context) -> None`、`act(observation) -> np.ndarray`、`close() -> None`
  - `Pi05LiberoProAdapter.load(cfg: AdapterConfig) -> Pi05LiberoProAdapter`
  - `create_adapter(**kwargs) -> Pi05LiberoProAdapter`，要求 `model_path`。
  - `AGENT_NAME = "flashvla-pi05"`，`AGENT_VERSION = "0.1.0"`。

- [ ] **Step 1: 写失败测试**

```python
import numpy as np
import pytest

class _Recorder:
    def __init__(self): self.calls = []
    def __call__(self, obs):
        self.calls.append(("processor", obs.get("task")))
        return obs

class _Policy:
    def __init__(self): self.calls = 0
    def select_action(self, obs):
        self.calls += 1
        return np.zeros((1, 7), dtype=np.float32)

class _Manager:
    def __init__(self): self.reset_calls = 0; self.acts = 0
    def reset(self): self.reset_calls += 1
    def act(self, obs): self.acts += 1; return np.zeros((1, 7), dtype=np.float32)

@pytest.fixture
def adapter():
    from sim_eval.libero_pro.adapter import Pi05LiberoProAdapter
    return Pi05LiberoProAdapter(
        policy=_Policy(), env_preprocessor=_Recorder(),
        policy_preprocessor=_Recorder(), policy_postprocessor=_Recorder(),
        action_manager=_Manager(),
    )

def _obs():
    return {"agentview_image": np.zeros((4, 4, 3), np.uint8),
            "robot0_eye_in_hand_image": np.zeros((4, 4, 3), np.uint8),
            "robot0_eef_pos": np.zeros(3), "robot0_eef_quat_xyzw": np.array([0, 0, 0, 1.]),
            "robot0_gripper_qpos": np.zeros(2), "instruction": "open the drawer"}

def test_describe_declares_contract(adapter):
    cap = adapter.describe()
    assert cap.agent_name == "flashvla-pi05"
    assert cap.control_mode == "relative"
    assert cap.required_cameras == ("agentview", "robot0_eye_in_hand")

def test_act_sets_task_and_uses_manager(adapter):
    out = adapter.act(_obs())
    assert out.shape == (7,)
    assert adapter._action_manager.acts == 1
    assert adapter._policy.calls == 0

def test_reset_clears_manager(adapter):
    adapter.reset(object())
    assert adapter._action_manager.reset_calls == 1

def test_create_adapter_requires_model_path():
    from sim_eval.libero_pro.adapter import create_adapter
    with pytest.raises(TypeError):
        create_adapter()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_adapter_class.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

`act()` 顺序：`to_lerobot_observation` → `preprocess_observation`（从 `lerobot.envs.utils` 导入）→ 写 `obs["task"] = str(observation["instruction"])` → `env_preprocessor` → `policy_preprocessor` → `action_manager.act` → `policy_postprocessor` → `validate_action`。`reset()` 清空 `_instruction` 并调用 `action_manager.reset()`（若存在）。`close()` 调 `policy.close()`（若存在）。

`load()`：`PreTrainedConfig.from_pretrained(model_path)` → 断言 `config.type in {"pi05", "pi05-flashvla"}` → `config.device = device` → `get_policy_class(config.type).from_pretrained(model_path, config=config)` → `verify_checkpoint_loaded` → `make_pre_post_processors(policy_cfg=config, pretrained_path=model_path, preprocessor_overrides={"device_processor": {"device": device}})` → `env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])`；若 `overlap_steps > 0` 或 policy 是 `pi05-flashvla`，构造 `AsyncStreamingActionManager(policy, overlap_steps, skip_stale_actions)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `bash sim_eval/libero_pro/sync_and_test.sh tests/sim_eval/test_libero_pro_adapter_class.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add sim_eval/libero_pro/adapter.py tests/sim_eval/test_libero_pro_adapter_class.py
git commit -m "feat(libero-pro): add pi05 adapter lifecycle and factory"
```

---

### Task 6: 在 `.10` 安装官方评测服务并准备权重

**Files:**
- Create: `sim_eval/libero_pro/install_eval_service.sh`（Mac 侧下载 + 传输 + 远端安装）
- Create: `sim_eval/libero_pro/env.sh`（固定 `.10` 上的路径与环境变量）

**Interfaces:**
- Produces: `.10:/home/data/libero-pro/LIBERO-Pro-evaluation`，可执行 `bash healthcheck.sh` 且 `smoke_test.py` 退出码 0；`client.env` 可 source；`.10:/home/data/libero-pro/weights/{pi05_base,pi05_libero_finetuned_v044}` 存在且 sha256 与 `.9` 一致。
- Consumes: 无。

- [ ] **Step 1: 下载 eval 包并传到 `.10`**

Mac 侧用 `curl -x http://127.0.0.1:50667 -L` 下载 `evaluation.zip`、`assets.zip`、两个 `.sha256` 与 `manifests/**`；`shasum -a 256 -c` 校验；`tar over ssh` 传到 `.10:/home/data/libero-pro/download/`。远端解压后执行 `scripts/prepare_evaluation.py`。

- [ ] **Step 2: 复制权重（`.9` → Mac 中继 → `.10`）**

`.9` 到 `.10` 没有直连 SSH，用 Mac 中继流式传输，不落盘：

```bash
KEY=/Users/limou/projects/PI_0p5_FlashVLA/.ssh/id_ed25519_45
SSHOPTS=(-i "$KEY" -o UserKnownHostsFile=/tmp/kh_cluster -o StrictHostKeyChecking=accept-new)
ssh "${SSHOPTS[@]}" root@<libero-pro-host> 'mkdir -p /home/data/libero-pro/weights'
ssh "${SSHOPTS[@]}" root@<ascend-host> 'tar -C /home/data/flashvla/weights -cf - pi05_base pi05_libero_finetuned_v044' \
  | ssh "${SSHOPTS[@]}" root@<libero-pro-host> 'tar -C /home/data/libero-pro/weights -xf -'
```

传完在两端各算一次 `sha256sum model.safetensors`，必须一致。

- [ ] **Step 3: 安装评测服务**

```bash
ssh .10 'conda create -y -p /home/data/libero-pro/env python=3.8.10 && \
  cd /home/data/libero-pro/LIBERO-Pro-evaluation && \
  bash install.sh /home/data/libero-pro/env && \
  bash configure.sh /home/data/libero-pro/env && \
  bash start.sh && bash healthcheck.sh'
```

`.10` 没有 NVIDIA，`configure.sh` 写出的 `MUJOCO_GL=egl` 保留；用系统 `mesa-libEGL` + `mesa-dri-drivers`（已装）做软件渲染。如果 `install.sh` 因 x86-only 依赖失败，只放宽冲突项，不改 MuJoCo/robosuite 版本，并把改动记进 `PATCHES.md`。

- [ ] **Step 4: 验证 healthcheck + zero-action smoke**

Run: `ssh .10 'cd /home/data/libero-pro/LIBERO-Pro-evaluation && bash healthcheck.sh && set -a && source client.env && set +a && /home/data/libero-pro/env/bin/python smoke_test.py'`
Expected: healthcheck 200；smoke 退出码 0，打印 reset + zero action 成功。

- [ ] **Step 5: 记录渲染路径并提交**

在 `env.sh` 里固定 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`LIBERO_PRO_ROOT`、`LIBERO_CONFIG_PATH`、`LIBERO_REMOTE_TASK_MANIFEST`、`LIBERO_REMOTE_BDDL_ROOT`，并注明用的是 Mesa llvmpipe。

```bash
git add sim_eval/libero_pro/install_eval_service.sh sim_eval/libero_pro/env.sh
git commit -m "feat(libero-pro): install official eval service on .10"
```

---

### Task 7: 单 episode 冒烟（pi05_base）

**Files:**
- Create: `sim_eval/libero_pro/run_smoke.sh`

**Interfaces:**
- Consumes: Task 5 的 `sim_eval.libero_pro.adapter:create_adapter`；Task 6 的服务。
- Produces: 一条 episode 的 `results/smoke/` 产物，success 字段可读。

- [ ] **Step 1: 写冒烟脚本**

脚本在 `.10` 上执行：
1. `source env.sh` + `source client.env` + `export TASK_QUEUE_ENABLE=2`
2. `run_grouped_eval.py plan --split test --group all --suite libero_goal --num-seeds 1 --init-state-ids 0 --control-mode relative --output-dir results/smoke/plan`
3. `submit` 同参数
4. `run_policy.py --adapter-factory sim_eval.libero_pro.adapter:create_adapter --adapter-kwargs policy.json`，`policy.json` 为 `{"model_path": "/home/data/libero-pro/weights/pi05_base", "device": "npu"}`
5. `export`

- [ ] **Step 2: 跑 1 个 episode**

Run: `bash sim_eval/libero_pro/run_smoke.sh`
Expected: 1 episode，`status=completed`，动作不出 NaN，adapter 日志里 `action_out_proj.bias` 校验通过。

- [ ] **Step 2b: TQ2 开/关一致性**

同一 episode 跑两遍：一遍 `TASK_QUEUE_ENABLE=2`，一遍不设。比较导出的动作序列（或 success + 每步 action 的 sha256）。
Expected: 逐位一致。若不一致，A/B 全部关闭 TQ2，并把结论记进设计文档。

- [ ] **Step 3: seed 有效性门禁**

P0 改为 1 seed 后，3-seed 指纹对比推迟到 P1（30 seeds）或单独的 zero-action 检查；
P0 按官方 seed/init-state 成对语义执行，export 里每个 episode 都带五个指纹，P1 时可直接
比较同一 instance 在 seed 142/143/144 下的 `initial_state` / `first_observation` /
`perturbation_plan` 指纹。

- [ ] **Step 4: 检查动作统计**

从 export 的 JSONL 读 `action` 或首帧观测，确认 7D、范围在 [-1,1]、非全零；把首帧图像与 review 视频对比方向（应无上下/左右颠倒）。

- [ ] **Step 5: 提交**

```bash
git add sim_eval/libero_pro/run_smoke.sh
git commit -m "test(libero-pro): single-episode adapter smoke and seed gate"
```

---

### Task 8: RSI 冻结评测封装

**Files:**
- Create: `~/rsi/remote/run_libero_pro_eval.sh`
- Create: `~/rsi/bin/remote_libero_pro_eval.sh`
- Create: `~/rsi/configs/libero_pro_stage1.json`

**Interfaces:**
- Consumes: Task 6 的 server；Task 7 的 adapter 入口。
- Produces: `remote_libero_pro_eval.sh` 接受 `--workspace WS --artifact ART --policy PATH --protocol p0|p1`，写 `$ART/exit_code` 与 `$ART/libero_pro_summary.json`；RSI run 可直接调用。

- [ ] **Step 1: 写 frozen 脚本**

逻辑：
1. `source env.sh` + `client.env` + `export TASK_QUEUE_ENABLE=2`
2. `healthcheck.sh || start.sh`
3. `plan` + `submit`，拿到 `run_id`。评测脚本用**绝对路径**
   `/home/data/libero-pro/LIBERO-Pro-evaluation/service-source/scripts/run_grouped_eval.py`，
   cwd 设为 `$WS`，这样 `sim_eval.libero_pro.adapter` 能从候选仓库导入。
4. 为 chip 0..7 各启动一个 `run_policy.py`（同样用绝对路径），
   `ASCEND_RT_VISIBLE_DEVICES=$chip`、`PYTHONPATH=$WS:$PYTHONPATH`、`--runner-id chip$chip`；
   `TASK_QUEUE_ENABLE=2` 只设环境变量，不碰图捕获 / compile 开关。
5. 等待所有 runner 退出；`export`
6. 用 Python 读 export 的 per-episode JSONL，按 `status=="completed"` 算成功率，写 summary
7. 写 `exit_code`（任一 runner 非 0 → 1）

- [ ] **Step 2: 写 Mac 侧 wrapper**

复用 `remote_exec.sh` 的同步/轮询逻辑，固定传 `--workspace/--artifact`，超时 14400s。

- [ ] **Step 3: 写 RSI config**

```json
{
  "source_repo": "/Users/limou/projects/PI_0p5_FlashVLA/flashvla",
  "objective": {"metric": "success_rate", "mode": "max", "min_relative_improvement": 0.005},
  "constraints": {},
  "commands": {
    "evaluate": {"argv": ["/bin/bash", "/Users/limou/rsi/bin/remote_libero_pro_eval.sh"], "timeout_seconds": 14400}
  },
  "review": "manual"
}
```

`allowed_files` 先留空；本轮不做代码候选。

- [ ] **Step 4: 验证 wrapper**

Run: `POLICY=/home/data/libero-pro/weights/pi05_base bash ~/rsi/bin/remote_libero_pro_eval.sh`（用 smoke 规模）
Expected: 写出 `libero_pro_summary.json`，`exit_code=0`。

---

### Task 9: A/B 基线 P0 评测

**Files:**
- Create: `~/rsi/runs/libero_pro_stage1/{A,B}/`（运行记录）
- Create: `results/libero_pro_p0/`（导出的 per-episode + summary）

**Interfaces:**
- Consumes: Task 8 的 wrapper。
- Produces: 两张表：A=`pi05_base`、B=`pi05_libero_finetuned_v044`，各 339 episodes，按 suite / BASE / static / dynamic 分组的 success rate。

- [ ] **Step 1: 跑 A**

Run: `POLICY=/home/data/libero-pro/weights/pi05_base bash ~/rsi/bin/remote_libero_pro_eval.sh --protocol p0`
Expected: 339 episodes，`failed=0`（或失败数单列），summary 写入 run 记录。

- [ ] **Step 2: 跑 B**

Run: `POLICY=/home/data/libero-pro/weights/pi05_libero_finetuned_v044 bash ~/rsi/bin/remote_libero_pro_eval.sh --protocol p0`
Expected: 同上。

- [ ] **Step 3: 核对分母**

检查两份 export：`total == 1017`；`status=="completed"` 数一致；基础设施失败单独列出。若任何一份 `< 1017`，先修 runner 再报数。

- [ ] **Step 4: 记录到 RSI**

把两份 summary 作为 `libero-pro-A` / `libero-pro-B` 两个 run 的 baseline 记录，写清协议、权重 sha256、日期、runner 数。

- [ ] **Step 5: 提交结果摘要**

```bash
git add results/libero_pro_p0/summary_A.md results/libero_pro_p0/summary_B.md
git commit -m "results(libero-pro): stage 1 P0 baselines A and B"
```

---

## 不在本计划内（Plan B：训练数据接入）

`LIBERO-Pro2.0-Train` 的 234GB 下载、HDF5→LeRobot 转换、统计重算、训练配置与
C/D 两次 50k 训练，属于独立子系统。等 Task 9 的 A/B 数字出来、用户确认 Stage 2 后，
单独写 Plan B。设计文档的 P0.4 映射到 Plan B 的第一个任务。
