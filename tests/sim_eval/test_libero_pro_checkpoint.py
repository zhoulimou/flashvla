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
    save_file({"action_out_proj.bias": torch.tensor([1.5])}, str(p))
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


class _FakePrefixed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.action_out_proj = torch.nn.Linear(1, 1, bias=True)
        with torch.no_grad():
            self.model.action_out_proj.bias.fill_(1.5)


def test_accepts_model_prefixed_policy_state(tmp_path):
    p = tmp_path / "model.safetensors"
    save_file({"action_out_proj.bias": torch.tensor([1.5])}, str(p))
    verify_checkpoint_loaded(_FakePrefixed(), p)
