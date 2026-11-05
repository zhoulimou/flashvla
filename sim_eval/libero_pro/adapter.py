"""Pure mapping between the LIBERO-Pro canonical observation/action seam and
the LeRobot LIBERO convention.

These functions deliberately avoid importing torch or lerobot at module level:
they are the part of the adapter that can be unit-tested without a device.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CANONICAL_CAMERAS = ("agentview", "robot0_eye_in_hand")
CANONICAL_FIELDS = ("robot0_eef_pos", "robot0_eef_quat_xyzw", "robot0_gripper_qpos")
ACTION_DIM = 7

try:  # installed by `pip install -e service-source` in the runner env
    from libero_remote.runner.agent import AgentCapabilities
except ImportError:  # structural fallback so the adapter can be unit-tested
    @dataclass(frozen=True)
    class AgentCapabilities:  # type: ignore[no-redef]
        agent_name: str
        agent_version: str
        protocol_version: str = "1.0"
        required_cameras: tuple[str, ...] = CANONICAL_CAMERAS
        required_observation_fields: tuple[str, ...] = CANONICAL_FIELDS
        control_mode: str = "relative"
        maximum_inference_seconds: float = 120.0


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


_LEGACY_PROCESSOR_ALIASES = {
    # pi05_base's processor JSON predates the rename to
    # "delta_actions_processor"; the step itself is unchanged (and disabled).
    "relative_actions_processor": (
        "lerobot.processor.relative_action_processor",
        "RelativeActionsProcessorStep",
    ),
}


def _register_legacy_processor_names() -> None:
    import importlib

    from lerobot.processor.pipeline import ProcessorStepRegistry

    for name, (module_name, class_name) in _LEGACY_PROCESSOR_ALIASES.items():
        if name in ProcessorStepRegistry._registry:
            continue
        step_class = getattr(importlib.import_module(module_name), class_name)
        ProcessorStepRegistry._registry[name] = step_class


@dataclass(frozen=True)
class AdapterConfig:
    model_path: str
    device: str = "npu"
    dtype: str = "bfloat16"
    tokenizer_path: str = ""
    overlap_steps: int = 0
    skip_stale_actions: bool = False


class Pi05LiberoProAdapter:
    """LIBERO-Pro AgentAdapter for the FlashVLA pi05 policy family."""

    AGENT_NAME = "flashvla-pi05"
    AGENT_VERSION = "0.1.0"

    def __init__(
        self,
        policy: Any,
        env_preprocessor: Any,
        policy_preprocessor: Any,
        policy_postprocessor: Any,
        action_manager: Any = None,
        image_map: dict[str, str] | None = None,
        empty_images: tuple[str, ...] = (),
    ) -> None:
        self._policy = policy
        self._env_preprocessor = env_preprocessor
        self._policy_preprocessor = policy_preprocessor
        self._policy_postprocessor = policy_postprocessor
        self._action_manager = action_manager
        self._image_map = dict(image_map or {})
        self._empty_images = tuple(empty_images)
        self._instruction = ""

    @classmethod
    def load(cls, cfg: AdapterConfig) -> "Pi05LiberoProAdapter":
        import flashvla.npu_support  # noqa: F401  (registers the npu device)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.env_processor import LiberoProcessorStep

        from flashvla.policies.factory import get_policy_class, make_pre_post_processors

        from .checkpoint import verify_checkpoint_loaded

        model_path = Path(cfg.model_path)
        config = PreTrainedConfig.from_pretrained(str(model_path))
        if config.type not in ("pi05", "pi05-flashvla"):
            raise TypeError(f"expected a pi05 checkpoint, got {config.type!r}")
        config.device = cfg.device
        # flashvla's PI05Model expects a precision *string* ("bfloat16" /
        # "float32"); a torch.dtype raises "Invalid precision".
        config.dtype = cfg.dtype if isinstance(cfg.dtype, str) else str(cfg.dtype).replace("torch.", "")
        for attr in ("compile_model", "gradient_checkpointing"):
            if hasattr(config, attr):
                setattr(config, attr, False)

        # Skip the random init that from_pretrained discards anyway.  With 8
        # runners this turned a multi-minute CPU slog into a fast load; the
        # repo's eval.py documents the weights as bit-identical.
        from flashvla.startup import no_random_init

        with no_random_init():
            policy = get_policy_class(config.type).from_pretrained(
                str(model_path), config=config
            )
        verify_checkpoint_loaded(policy, model_path / "model.safetensors")
        policy.eval()

        overrides = {"device_processor": {"device": cfg.device}}
        if cfg.tokenizer_path:
            overrides["tokenizer_processor"] = {"tokenizer_name": cfg.tokenizer_path}
        _register_legacy_processor_names()
        policy_preprocessor, policy_postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(model_path),
            preprocessor_overrides=overrides,
        )
        env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])

        action_manager = None
        if config.type == "pi05-flashvla" or cfg.overlap_steps > 0:
            from flashvla.async_manager import AsyncStreamingActionManager

            action_manager = AsyncStreamingActionManager(
                policy,
                overlap_steps=cfg.overlap_steps,
                skip_stale_actions=cfg.skip_stale_actions,
            )

        # Raw pi05_base uses the pretraining camera layout (base + two wrists);
        # LIBERO checkpoints already use image/image2 (+ empty camera).
        input_features = getattr(config, "input_features", None) or {}
        if "observation.images.base_0_rgb" in input_features:
            image_map = {
                "observation.images.image": "observation.images.base_0_rgb",
                "observation.images.image2": "observation.images.left_wrist_0_rgb",
            }
            empty_images = ("observation.images.right_wrist_0_rgb",)
        else:
            image_map, empty_images = {}, ()

        return cls(
            policy=policy,
            env_preprocessor=env_preprocessor,
            policy_preprocessor=policy_preprocessor,
            policy_postprocessor=policy_postprocessor,
            action_manager=action_manager,
            image_map=image_map,
            empty_images=empty_images,
        )

    def describe(self) -> AgentCapabilities:
        return AgentCapabilities(
            agent_name=self.AGENT_NAME,
            agent_version=self.AGENT_VERSION,
            required_cameras=CANONICAL_CAMERAS,
            required_observation_fields=CANONICAL_FIELDS,
            control_mode="relative",
            maximum_inference_seconds=120.0,
        )

    def reset(self, context: Any) -> None:
        del context
        self._instruction = ""
        if self._action_manager is not None:
            self._action_manager.reset()

    def _adapt_image_keys(self, observation: dict) -> dict:
        """Map LIBERO's two cameras onto the checkpoint's expected camera keys.

        The raw pi05_base checkpoint expects base + left/right wrist.  LIBERO
        has base + one wrist, so the missing view is supplied as an empty
        (all-zero) image, matching the official LIBERO empty-camera convention.
        """
        if not self._image_map and not self._empty_images:
            return observation
        for source, target in self._image_map.items():
            if source in observation:
                observation[target] = observation.pop(source)
        if self._empty_images:
            reference = next(
                (
                    value
                    for key, value in observation.items()
                    if key.startswith("observation.images.") and hasattr(value, "shape")
                ),
                None,
            )
            if reference is not None:
                import torch

                for key in self._empty_images:
                    if key not in observation:
                        observation[key] = torch.zeros_like(reference)
        return observation

    def act(self, observation: dict) -> np.ndarray:
        import torch
        from lerobot.envs.utils import preprocess_observation

        model_observation = preprocess_observation(to_lerobot_observation(observation))
        model_observation = self._adapt_image_keys(model_observation)
        instruction = observation.get("instruction", self._instruction)
        self._instruction = "" if instruction is None else str(instruction)
        model_observation["task"] = self._instruction
        model_observation = self._env_preprocessor(model_observation)
        model_observation = self._policy_preprocessor(model_observation)

        with torch.inference_mode():
            if self._action_manager is not None:
                action = self._action_manager.act(model_observation)
            else:
                action = self._policy.select_action(model_observation)
        action = self._policy_postprocessor(action)
        numpy_action = _to_numpy(action)
        # pi05_base pads actions to max_action_dim=32; LIBERO uses the first 7.
        if numpy_action.ndim >= 1 and numpy_action.shape[-1] > ACTION_DIM:
            numpy_action = numpy_action[..., :ACTION_DIM]
        result = validate_action(numpy_action)
        if os.environ.get("LIBERO_PRO_DEBUG_ACTION") == "1" and not getattr(
            self, "_debug_action_logged", False
        ):
            print(
                "[libero-pro adapter] first action "
                f"shape={result.shape} min={float(result.min()):.4f} "
                f"max={float(result.max()):.4f}",
                flush=True,
            )
            self._debug_action_logged = True
        return result

    def close(self) -> None:
        close = getattr(self._policy, "close", None)
        if callable(close):
            close()


def create_adapter(**kwargs: Any) -> Pi05LiberoProAdapter:
    return Pi05LiberoProAdapter.load(AdapterConfig(**kwargs))
