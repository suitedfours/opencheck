"""opencheck.walk4 (a street at a time, chips charged where they go in) against walk.Walk and against tests/brute.py
on random small 2-, 3- and 4-player spots: rivers, turns and flops, random betting trees with all-ins, uneven stacks
and side pots, dead money, suit-symmetric boards. With --gpu it runs on the GPU (4 players: terminal values from
opencheck.fourk).

python3 tests/test_walk4.py [SPOTS] [SEED] [--gpu] [--players 2,3,4]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute                                    # noqa: E402
from test_brute import random_spot              # noqa: E402
from opencheck import walk4                     # noqa: E402
from opencheck.game import Game                 # noqa: E402


def node_gap(xs, ys):
    """largest difference between two top-10 node gain lists: by node where both list it; a node only one lists
    must be at the other's cut (rounding can reorder nodes with equal gains, such as several at zero)"""
    gx, gy = ({n["node"]: n["gain_chips"] for n in z} for z in (xs, ys))
    gap = max([abs(gx[n] - gy[n]) for n in gx.keys() & gy.keys()] + [0.0])
    for one, other in ((gx, gy), (gy, gx)):
        cut = min(other.values())
        gap = max([gap] + [max(0.0, v - cut) for n, v in one.items() if n not in other])
    return gap


def run(n=24, seed=5, gpu=False, k=4):
    if gpu:
        from opencheck.four import use_gpu
        use_gpu()
    rng = np.random.default_rng(seed)
    worst_walk, worst_brute, done = 0.0, 0.0, 0
    for i in range(n):
        nboard = (5, 4, 3)[i % 3]
        doc, arrays, cols = random_spot(rng, k, nboard, sym=nboard < 5 and i % 2 == 1)
        res = {}
        walk4.END_BYTES = 1 if i % 3 == 2 else 2 ** 30      # every third spot: one terminal per batch
        for on in (False, True):
            walk4.ON = on
            try:
                res[on] = Game(doc, arrays=arrays).check()
            except Exception as e:
                if "no deal" in str(e):
                    res = None
                    break
                raise
        walk4.ON = None
        if res is None:
            continue
        pot = doc["game"]["pot"]
        a, b = res[False], res[True]
        d = max(max(abs(x - y) for x, y in zip(a[key], b[key])) for key in ("ev", "br")) / pot
        dn = node_gap(a["worst_nodes"], b["worst_nodes"]) / pot
        dn = max([dn] + [abs(x.get(st, 0.0) - y.get(st, 0.0)) / pot for x, y in zip(a["by_street"], b["by_street"])
                         for st in x.keys() | y.keys()])
        assert d <= 1e-12 and dn <= 1e-12, (i, nboard, d, dn)
        worst_walk = max(worst_walk, d, dn)
        if nboard >= 4:
            EV, BR = brute.Spot(doc, arrays, cols).solve()
            for p in range(k):
                e = max(abs(float(EV[p]) - b["ev"][p]), abs(float(BR[p]) - b["br"][p])) / pot
                assert e <= 1e-12, (i, nboard, p, e)
                worst_brute = max(worst_brute, e)
        done += 1
    return done, worst_walk, worst_brute


if __name__ == "__main__":
    argv, players = sys.argv[1:], [4]
    if "--players" in argv:
        at = argv.index("--players")
        players = [int(x) for x in argv[at + 1].split(",")]
        del argv[at:at + 2]
    args = [x for x in argv if not x.startswith("--")]
    n = int(args[0]) if args else 24
    seed = int(args[1]) if len(args) > 1 else 5
    for k in players:
        done, ww, wb = run(n, seed, "--gpu" in argv, k)
        print(f"walk4 on {done} random {k}-player spots (rivers, turns, flops): vs walk.Walk worst {ww:.1e} of the "
              f"pot, vs brute force (rivers, turns) worst {wb:.1e}")
