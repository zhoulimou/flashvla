import numpy as np
import pytest


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, value):
        if isinstance(value, dict):
            self.calls.append(("processor", value.get("task")))
        return value


class _Policy:
    def __init__(self):
        self.calls = 0

    def select_action(self, obs):
        self.calls += 1
        return np.zeros((1, 7), dtype=np.float32)


class _Manager:
    def __init__(self):
        self.reset_calls = 0
        self.acts = 0

    def reset(self):
        self.reset_calls += 1

    def act(self, obs):
        self.acts += 1
        return np.zeros((1, 7), dtype=np.float32)


@pytest.fixture
def adapter():
    from sim_eval.libero_pro.adapter import Pi05LiberoProAdapter

    return Pi05LiberoProAdapter(
        policy=_Policy(),
        env_preprocessor=_Recorder(),
        policy_preprocessor=_Recorder(),
        policy_postprocessor=_Recorder(),
        action_manager=_Manager(),
    )


def _obs():
    return {
        "agentview_image": np.zeros((4, 4, 3), np.uint8),
        "robot0_eye_in_hand_image": np.zeros((4, 4, 3), np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat_xyzw": np.array([0, 0, 0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
        "instruction": "open the drawer",
    }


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
