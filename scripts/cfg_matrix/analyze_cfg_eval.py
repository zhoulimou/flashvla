#!/usr/bin/env python3
"""Paired analysis for cfg-matrix LIBERO-400 panels.

Usage:
  analyze_cfg_eval.py <shards_A> <shards_B> [--label-a A] [--label-b B] [--boot 10000]
Both dirs contain <suite>_task<k>/eval_info.json from the same panel recipe.
Pairs episodes by (suite, task, position); prints per-cell accuracy/steps,
paired delta, McNemar exact p, and a task-clustered bootstrap 95% CI.
"""
import argparse, json, math, os, random, re, sys

def load_shards(root):
    cells = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        f = os.path.join(d, "eval_info.json")
        if not os.path.isdir(d) or not os.path.isfile(f):
            continue
        m = re.match(r"(.+)_task(\d+)$", name)
        if not m:
            continue
        data = json.load(open(f))
        for t in data.get("per_task", []):
            key = (t["task_group"], int(t["task_id"]))
            met = t.get("metrics", {})
            succ = met.get("successes")
            if succ is None:
                succ = met.get("max_rewards")
            steps = met.get("episode_steps", [])
            cells[key] = (list(map(int, succ)), list(map(float, steps)))
    return cells

def binom_exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact McNemar
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * p)

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def cluster_ci(pairs, n_boot, rng):
    keys = sorted(pairs)
    if not keys:
        return (float("nan"), float("nan"))
    diffs = [mean([a - b for a, b in zip(pairs[k][0], pairs[k][1])]) for k in keys]
    boots = []
    for _ in range(n_boot):
        s = [diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))]
        boots.append(mean(s))
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    return lo, hi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards_a"); ap.add_argument("shards_b")
    ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    A, B = load_shards(a.shards_a), load_shards(a.shards_b)
    common = sorted(set(A) & set(B))
    pairs = {}
    mismatched = []
    for k in common:
        sa, ta = A[k]; sb, tb = B[k]
        if len(sa) != len(sb):
            mismatched.append((k, len(sa), len(sb)))
            continue
        pairs[k] = (sa, sb)
    if not pairs:
        print("no paired tasks", file=sys.stderr); return 1
    all_a = [x for k in pairs for x in pairs[k][0]]
    all_b = [x for k in pairs for x in pairs[k][1]]
    steps_a = [x for k in pairs for x in A[k][1][:len(pairs[k][0])]]
    steps_b = [x for k in pairs for x in B[k][1][:len(pairs[k][1])]]
    b = sum(1 for k in pairs for x, y in zip(pairs[k][0], pairs[k][1]) if x == 1 and y == 0)
    c = sum(1 for k in pairs for x, y in zip(pairs[k][0], pairs[k][1]) if x == 0 and y == 1)
    rng = random.Random(20261125)
    lo, hi = cluster_ci(pairs, a.boot, rng)
    out = {
        "label_a": a.label_a, "label_b": a.label_b,
        "tasks_paired": len(pairs), "episodes_paired": len(all_a),
        "acc_a": mean(all_a), "acc_b": mean(all_b),
        "delta_a_minus_b": mean(all_a) - mean(all_b),
        "delta_ci95_task_cluster": [lo, hi],
        "mcnemar_a_win_b_fail": b, "mcnemar_a_fail_b_win": c,
        "mcnemar_exact_p": binom_exact_two_sided(b, c),
        "steps_a": mean(steps_a), "steps_b": mean(steps_b),
        "steps_delta_a_minus_b": mean(steps_a) - mean(steps_b),
        "mismatched_tasks": mismatched,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
