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


def test_submit_argv_exact():
    argv = submit_argv("http://127.0.0.1:8000", "/tmp/run", P0)
    assert argv == [
        "python", "service-source/scripts/run_grouped_eval.py",
        "--base-url", "http://127.0.0.1:8000",
        "submit", "--split", "test", "--group", "all",
        "--seed", "142", "--num-seeds", "1",
        "--init-state-ids", "0", "--control-mode", "relative",
        "--output-dir", "/tmp/run",
    ]


def test_export_argv_exact():
    assert export_argv("http://127.0.0.1:8000", "run-1", "/tmp/out") == [
        "python", "service-source/scripts/run_grouped_eval.py",
        "--base-url", "http://127.0.0.1:8000",
        "export", "--run-id", "run-1", "--output-dir", "/tmp/out",
    ]
