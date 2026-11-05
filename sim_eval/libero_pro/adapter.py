"""Pure mapping between the LIBERO-Pro canonical observation/action seam and
the LeRobot LIBERO convention.

These functions deliberately avoid importing torch or lerobot at module level:
they are the part of the adapter that can be unit-tested without a device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CANONICAL_CAMERAS = ("agentview", "robot0_eye_in_hand")
CANONICAL_FIELDS = ("robot0_eef_pos", "robot0_eef_quat_xyzw", "robot0_gripper_qpos")
ACTION_DIM = 7


def _batched(value: Any, dtype: Any) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    return array[np.newaxis, ...]


def to_lerobot_observation(observation: dict) -> dict:
    """Map the server's flat observation to LeRobot's nested LIBERO layout.

    Image orientation is left untouched: ``LiberoProcessorStep`` applies the
    180-degree LIBERO camera flip.
    """
    required = ("agentview_image", "robot0_eye_in_hand_image", *CANONICAL_FIELDS)
    for key in required:
        if key not in observation:
            raise KeyError(f"missing canonical observation field: {key}")

    return {
        "pixels": {
            "image": _batched(observation["agentview_image"], np.uint8),
            "image2": _batched(observation["robot0_eye_in_hand_image"], np.uint8),
        },
        "robot_state": {
            "eef": {
                "pos": _batched(observation["robot0_eef_pos"], np.float32),
                "quat": _batched(observation["robot0_eef_quat_xyzw"], np.float32),
            },
            "gripper": {
                "qpos": _batched(observation["robot0_gripper_qpos"], np.float32),
            },
        },
    }


def _to_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        value = numpy()
    return np.asarray(value)


def validate_action(action: Any, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    """Normalize a policy action to the server's 7D, clipped float32 contract."""
    array = np.ascontiguousarray(_to_numpy(action), dtype=np.float32)
    while array.ndim > 1 and array.shape[0] == 1:
        array = array[0]
    if array.shape != (ACTION_DIM,):
        raise ValueError(f"action must contain {ACTION_DIM} values, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("action values must be finite")
    return np.ascontiguousarray(np.clip(array, low, high), dtype=np.float32)
