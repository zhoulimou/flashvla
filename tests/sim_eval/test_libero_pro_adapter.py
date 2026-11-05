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
    obs = _obs()
    del obs["robot0_eef_pos"]
    with pytest.raises(KeyError, match="robot0_eef_pos"):
        to_lerobot_observation(obs)


@pytest.mark.parametrize(
    "action",
    [
        np.zeros(7),
        np.zeros((1, 7)),
        np.zeros((1, 1, 7)),
    ],
)
def test_validate_action_accepts_common_batch_shapes(action):
    out = validate_action(action)
    assert out.shape == (7,) and out.dtype == np.float32


def test_validate_action_rejects_wrong_dim():
    with pytest.raises(ValueError, match="7"):
        validate_action(np.zeros(6))


def test_validate_action_rejects_nonfinite():
    bad = np.zeros(7)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_action(bad)


def test_validate_action_clips():
    out = validate_action(np.full(7, 2.0), low=-1.0, high=1.0)
    assert np.all(out == 1.0)


def test_validate_action_accepts_torch_tensor():
    torch = pytest.importorskip("torch")
    out = validate_action(torch.zeros(1, 7))
    assert isinstance(out, np.ndarray) and out.shape == (7,)
