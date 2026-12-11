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


def test_adapter_config_defaults_to_bfloat16():
    from sim_eval.libero_pro.adapter import AdapterConfig

    assert AdapterConfig(model_path="x").dtype == "bfloat16"


def test_registers_legacy_relative_actions_name():
    from lerobot.processor.pipeline import ProcessorStepRegistry

    from sim_eval.libero_pro.adapter import _register_legacy_processor_names

    _register_legacy_processor_names()
    assert "relative_actions_processor" in ProcessorStepRegistry._registry


def test_adapt_image_keys_renames_and_adds_empty(adapter):
    import torch

    adapter._image_map = {
        "observation.images.image": "observation.images.base_0_rgb",
        "observation.images.image2": "observation.images.left_wrist_0_rgb",
    }
    adapter._empty_images = ("observation.images.right_wrist_0_rgb",)
    obs = {
        "observation.images.image": torch.zeros(1, 3, 4, 4),
        "observation.images.image2": torch.ones(1, 3, 4, 4),
    }
    out = adapter._adapt_image_keys(obs)
    assert "observation.images.base_0_rgb" in out
    assert "observation.images.left_wrist_0_rgb" in out
    assert out["observation.images.right_wrist_0_rgb"].shape == (1, 3, 4, 4)
    assert not out["observation.images.right_wrist_0_rgb"].any()


def test_act_slices_padded_action_to_seven(adapter):
    import numpy as np

    adapter._policy_postprocessor = lambda action: np.zeros((1, 32), dtype=np.float32)
    out = adapter.act(_obs())
    assert out.shape == (7,)
