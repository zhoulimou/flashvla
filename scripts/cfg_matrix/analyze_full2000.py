import os
import sys
import random

sys.path.insert(0, "/home/data/flashvla")
import analyze_cfg_eval as A

BASE = A.load_shards("/home/data/flashvla/rsi-remote/groundtruth-v2/prod50k/shards")
CELLS = {
    "A1_n3c10": "/home/data/flashvla/rsi-remote/eval_cfg_full/n3c10_full/shards",
    "A0_n4c10": "/home/data/flashvla/rsi-remote/eval_cfg_full/n4c10_full/shards",
    "A2_n5c10": "/home/data/flashvla/rsi-remote/eval_cfg_full/n5c10_full/shards",
    "A3_n2c20": "/home/data/flashvla/rsi-remote/eval_cfg_full/n2c20_full/shards",
    "A4_n5c8": "/home/data/flashvla/rsi-remote/eval_cfg_full/n5c8_full/shards",
    "A5_n8c5": "/home/data/flashvla/rsi-remote/eval_cfg_full/n8c5_full/shards",
}
NS = {"A1_n3c10": 10, "A0_n4c10": 10, "A2_n5c10": 10, "A3_n2c20": 10, "A4_n5c8": 5, "A5_n8c5": 5}


def stats(cell, other, seed):
    inter = sorted(set(cell) & set(other))
    pairs = {k: (cell[k][0], other[k][0]) for k in inter if len(cell[k][0]) == len(other[k][0])}
    spairs = {k: (cell[k][1], other[k][1]) for k in inter if len(cell[k][1]) == len(other[k][1])}
    x = [v for k in pairs for v in pairs[k][0]]
    y = [v for k in pairs for v in pairs[k][1]]
    b = sum(1 for k in pairs for u, v in zip(pairs[k][0], pairs[k][1]) if u == 1 and v == 0)
    c = sum(1 for k in pairs for u, v in zip(pairs[k][0], pairs[k][1]) if u == 0 and v == 1)
    lo, hi = A.cluster_ci(pairs, 10000, random.Random(seed))
    slo, shi = A.cluster_ci(spairs, 10000, random.Random(seed))
    sx = [v for k in spairs for v in spairs[k][0]]
    sy = [v for k in spairs for v in spairs[k][1]]
    n = len(x)
    return dict(
        acc=sum(x) / n,
        base=sum(y) / n,
        dacc=sum(x) / n - sum(y) / n,
        lo=lo,
        hi=hi,
        p=A.binom_exact_two_sided(b, c),
        steps=sum(sx) / len(sx),
        bsteps=sum(sy) / len(sy),
        slo=slo,
        shi=shi,
        n=n,
    )


def fmt(name, r, n_act):
    inf = r["steps"] / n_act
    return (
        f"{name:11s} {r['acc']:.4f} {r['base']:.4f} "
        f"{r['dacc']*100:+.2f}pp [{r['lo']*100:+.2f},{r['hi']*100:+.2f}] "
        f"p={r['p']:.4f} steps={r['steps']:.1f} base={r['bsteps']:.1f} "
        f"dS={r['steps']-r['bsteps']:+.1f} [{r['slo']:+.1f},{r['shi']:+.1f}] "
        f"inf/ep={inf:.1f} n={r['n']}"
    )


print("== vs prod50k full2000 ==")
loaded = {}
for name, path in CELLS.items():
    eval_name = name.split("_", 1)[1]
    done = f"/home/data/flashvla/rsi-remote/eval_cfg_full/{eval_name}_full/DONE"
    if not os.path.isfile(done):
        print(f"{name:11s} pending (no DONE)")
        continue
    try:
        loaded[name] = A.load_shards(path)
    except FileNotFoundError:
        print(f"{name:11s} pending (no shards)")
        continue
    if not loaded[name]:
        print(f"{name:11s} pending (empty)")
        continue
    r = stats(loaded[name], BASE, 20261128)
    print(fmt(name, r, NS[name]))

if "A1_n3c10" in loaded and loaded["A1_n3c10"]:
    print("== A1 vs others ==")
    for name, cell in loaded.items():
        if name == "A1_n3c10" or not cell:
            continue
        r = stats(loaded["A1_n3c10"], cell, 20261128)
        print(fmt("A1_vs_" + name.split("_")[0], r, NS["A1_n3c10"]))
