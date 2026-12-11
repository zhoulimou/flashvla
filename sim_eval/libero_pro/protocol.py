"""Frozen evaluation protocol for LIBERO-Pro2.0 Stage 1.

P0 is the first seed of the official 30-seed example, so P0 episodes are a
strict subset of P1.  The user chose 1 seed for Stage 1 after the smoke
measured ~0.65 s/step (a full 3-seed P0 would be ~7 h per model).  The
official client pairs seeds with initial states by default; a single
initial state is broadcast.
"""

from __future__ import annotations

P0 = {"split": "test", "seed": 142, "num_seeds": 1, "init_state_ids": (0,)}
P1 = {"split": "test", "seed": 142, "num_seeds": 30, "init_state_ids": (0,)}

CONTROL_MODE = "relative"

# Documented defaults from the official /v1/tasks catalogue.  They are not
# passed on the command line: omitting --max-steps makes the server use them.
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

_EVAL_SCRIPT = "service-source/scripts/run_grouped_eval.py"


def _grouped_argv(
    action: str,
    base_url: str,
    output_dir: str,
    protocol: dict,
    suite: str | None,
    group: str,
) -> list[str]:
    argv = [
        "python", _EVAL_SCRIPT,
        "--base-url", base_url,
        action, "--split", protocol["split"], "--group", group,
    ]
    if suite is not None:
        argv += ["--suite", suite]
    argv += [
        "--seed", str(protocol["seed"]),
        "--num-seeds", str(protocol["num_seeds"]),
        "--init-state-ids", *(str(i) for i in protocol["init_state_ids"]),
        "--control-mode", CONTROL_MODE,
        "--output-dir", output_dir,
    ]
    return argv


def plan_argv(
    base_url: str,
    output_dir: str,
    protocol: dict = P0,
    suite: str | None = None,
    group: str = "all",
) -> list[str]:
    return _grouped_argv("plan", base_url, output_dir, protocol, suite, group)


def submit_argv(
    base_url: str,
    output_dir: str,
    protocol: dict = P0,
    suite: str | None = None,
    group: str = "all",
) -> list[str]:
    return _grouped_argv("submit", base_url, output_dir, protocol, suite, group)


def export_argv(base_url: str, run_id: str, output_dir: str) -> list[str]:
    return [
        "python", _EVAL_SCRIPT,
        "--base-url", base_url,
        "export", "--run-id", run_id, "--output-dir", output_dir,
    ]
