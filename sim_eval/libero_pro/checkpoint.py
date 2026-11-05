"""Reject silent checkpoint-loading fallbacks.

LeRobot can return a freshly-initialised policy when a checkpoint cannot be
loaded.  Comparing one weight tensor against the safetensors file catches that
before an evaluation produces meaningless numbers.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

DEFAULT_KEY = "action_out_proj.bias"


def verify_checkpoint_loaded(
    policy: torch.nn.Module,
    weights_path: str | Path,
    key: str = DEFAULT_KEY,
) -> None:
    weights_path = Path(weights_path)
    state = policy.state_dict()
    if key not in state:
        raise RuntimeError(f"loaded policy is missing verification weight {key!r}")

    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        if key not in checkpoint.keys():
            raise RuntimeError(f"checkpoint is missing verification weight {key!r}")
        expected = checkpoint.get_tensor(key)

    actual = state[key].detach().cpu()
    if actual.shape != expected.shape or not torch.equal(actual, expected):
        raise RuntimeError(
            f"policy weights do not match {weights_path} at {key!r}; "
            "checkpoint loading failed"
        )
