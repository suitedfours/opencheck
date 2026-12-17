"""ICM payoffs against tests/brute.py (exact rationals, every finishing order written out) on random small spots:
2 to 6 players, rivers, turns and flops, uneven stacks and side pots, all-ins that bust a player, dead money, the
others at the table and the payouts random. Then the equity itself against hand-worked cases, and winner-take-all
against the chip game.

python3 tests/test_icm.py [SPOTS] [SEED]"""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from test_brute import random_spot
from opencheck.game import Game
from opencheck import icm
from opencheck.icm import finish_equity


def equity_cases():
    e = finish_equity([5, 3, 2], [0.5, 0.3, 0.2], [5, 3, 2])
    p2 = 0.3 * 5 / 7 + 0.2 * 5 / 8           # player 0 second: after 1 (3 of 10) or 2 (2 of 10) wins
    assert abs(e[0] - (0.25 + 0.3 * p2 + 0.2 * (0.5 - p2))) < 1e-15, e
    assert np.allclose(finish_equity([7, 3], [100, 40], [7, 3]), [82, 58], rtol=0, atol=1e-12)
    e = finish_equity([6, 0, 4, 0], [50, 30, 20], [6, 5, 4, 5])
    assert abs(e[1] - 10) < 1e-12 and abs(e[3] - 10) < 1e-12 and abs(sum(e) - 100) < 1e-12
    e = finish_equity([6, 0, 4, 0], [50, 30, 20], [6, 7, 4, 5])
    assert abs(e[1] - 20) < 1e-12 and abs(e[3]) < 1e-12


def run(n=48, seed=5):
    rng = np.random.default_rng(seed)
    used = {"halves": 0, "side pots": 0, "explicit": 0}
    halves = icm._halves

    def count(ro, Rs, pays, hero, ic, ins, sets):          # 4+ players: which method summed each terminal
        v = halves(ro, Rs, pays, hero, ic, ins, sets)
        used["explicit" if v is None else "halves"] += len(Rs)
        used["side pots"] += len(Rs) * (v is not None and len(sets) > 1)
        return v
    icm._halves = count
    plan = [(2, 5), (3, 5), (2, 4), (3, 4), (4, 5), (2, 3), (3, 3), (4, 4), (5, 5), (4, 3), (6, 5), (5, 4)]
    worst, done = 0.0, 0
    for i in range(n):
        k, nboard = plan[i % len(plan)]
        doc, arrays, cols = random_spot(rng, k, nboard, sym=nboard < 5 and i % 14 >= 7)
        nothers = int(rng.integers(0, 3))
        places = int(rng.integers(1, k + nothers + 1))
        pay = sorted((float(x) for x in rng.integers(1, 100, places)), reverse=True)
        doc["game"]["icm"] = {"payouts": pay, "others": [float(x) for x in rng.choice([2.0, 7.5, 20.0], nothers)]}
        g = Game(doc, arrays=arrays)
        try:
            r = g.check()
        except Exception as e:
            if "no deal" in str(e):
                continue
            raise
        assert r["payoffs"]["kind"] == "icm"
        EV, BR = brute.Spot(doc, arrays, cols).solve()
        pot = doc["game"]["pot"]
        for p in range(k):
            d = max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p]))
            assert d <= 1e-11 * max(pot, 1) and d <= r["error_bound_chips"][p], (i, k, nboard, p, float(EV[p]),
                                                                                r["ev"][p], float(BR[p]), r["br"][p])
            worst = max(worst, d / pot)
        done += 1
    icm._halves = halves
    return done, worst, used


def winner_take_all(seed=9):
    """one prize: ICM payoffs are chips at the table's price, so gains match the chip game's"""
    rng = np.random.default_rng(seed)
    gap = 0.0
    for i in range(6):
        k, nboard = [(2, 5), (3, 5), (2, 4)][i % 3]
        doc, arrays, cols = random_spot(rng, k, nboard)
        chip = Game(copy.deepcopy(doc), arrays=arrays).check()
        doc["game"]["icm"] = {"payouts": [100.0], "others": [5.0]}
        icm = Game(doc, arrays=arrays).check()
        gap = max(gap, max(abs(a - b) for a, b in zip(chip["gain_chips"], icm["gain_chips"])))
    assert gap < 1e-9, gap
    return gap


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    equity_cases()
    gap = winner_take_all()
    done, worst, used = run(n, seed)
    print(f"ICM: equity cases ok; winner-take-all gains = chip gains within {gap:.1e}; against the exact-rational "
          f"brute force: {done} random spots, 2-6 players, flops to rivers; worst {worst:.1e} of the pot; 4+ player "
          f"terminals: {used['halves']} by halves ({used['side pots']} with side pots), {used['explicit']} enumerated")
