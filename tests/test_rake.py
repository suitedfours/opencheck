"""Pot rake against tests/brute.py (exact rationals, its own rake): random small spots, 2-4 players, rivers to flops,
side pots, dead money, rate and cap random. No rake must give the same numbers as before.

python3 tests/test_rake.py [SPOTS] [SEED]"""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from test_brute import random_spot
from opencheck.game import Game


def run(n=24, seed=11):
    rng = np.random.default_rng(seed)
    plan = [(2, 5), (3, 5), (2, 4), (3, 4), (4, 5), (2, 3), (3, 3)]
    worst, moved, done = 0.0, 0.0, 0
    for i in range(n):
        k, nboard = plan[i % len(plan)]
        doc, arrays, cols = random_spot(rng, k, nboard)
        plain = Game(copy.deepcopy(doc), arrays=arrays)
        doc["game"]["rake"] = {"percent": float(rng.choice([2.5, 5.0, 10.0])),
                               "cap": float(rng.choice([0.0, 0.5, 1.0, 3.0]))}
        g = Game(doc, arrays=arrays)
        try:
            r = g.check()
            r0 = plain.check()
        except Exception as e:
            if "no deal" in str(e):
                continue
            raise
        EV, BR = brute.Spot(doc, arrays, cols).solve()
        pot = doc["game"]["pot"]
        for p in range(k):
            d = max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p]))
            assert d <= 1e-11 * max(pot, 1), (i, k, nboard, p, float(EV[p]), r["ev"][p], float(BR[p]), r["br"][p])
            worst = max(worst, d / pot)
        moved = max(moved, max(abs(a - b) for a, b in zip(r["ev"], r0["ev"])) / pot)
        done += 1
    assert moved > 1e-6, "rake never changed an answer"
    return done, worst, moved


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    done, worst, moved = run(n, seed)
    print(f"rake: {done} random spots, 2-4 players, flops to rivers, vs the exact-rational brute force with its own "
          f"rake: worst {worst:.1e} of the pot (rake moved EVs by up to {moved:.2f} of the pot)")
