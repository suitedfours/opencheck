"""opencheck.walk4 (4 players, a street at a time, chips charged where they go in) against walk.Walk and against
tests/brute.py on random small 4-player spots: rivers, turns and flops, random betting trees with all-ins, uneven
stacks and side pots, dead money, suit-symmetric boards. With --gpu the terminal values come from opencheck.fourk.

python3 tests/test_walk4.py [SPOTS] [SEED] [--gpu]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute                                    # noqa: E402
from test_brute import random_spot              # noqa: E402
from opencheck import walk4                     # noqa: E402
from opencheck.game import Game                 # noqa: E402


def run(n=24, seed=5, gpu=False):
    if gpu:
        from opencheck.four import use_gpu
        use_gpu()
    rng = np.random.default_rng(seed)
    worst_walk, worst_brute, done = 0.0, 0.0, 0
    for i in range(n):
        nboard = (5, 4, 3)[i % 3]
        doc, arrays, cols = random_spot(rng, 4, nboard, sym=nboard < 5 and i % 2 == 1)
        res = {}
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
        dn = max(abs(x["gain_chips"] - y["gain_chips"]) for x, y in zip(
            sorted(a["worst_nodes"], key=lambda x: x["node"]), sorted(b["worst_nodes"], key=lambda x: x["node"]))) / pot
        assert d <= 1e-12 and dn <= 1e-12, (i, nboard, d, dn)
        worst_walk = max(worst_walk, d, dn)
        if nboard >= 4:
            EV, BR = brute.Spot(doc, arrays, cols).solve()
            for p in range(4):
                e = max(abs(float(EV[p]) - b["ev"][p]), abs(float(BR[p]) - b["br"][p])) / pot
                assert e <= 1e-12, (i, nboard, p, e)
                worst_brute = max(worst_brute, e)
        done += 1
    return done, worst_walk, worst_brute


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    n = int(args[0]) if args else 24
    seed = int(args[1]) if len(args) > 1 else 5
    done, ww, wb = run(n, seed, "--gpu" in sys.argv)
    print(f"walk4 on {done} random 4-player spots (rivers, turns, flops): vs walk.Walk worst {ww:.1e} of the pot, "
          f"vs brute force (rivers, turns) worst {wb:.1e}")
