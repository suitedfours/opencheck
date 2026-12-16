"""The deal products (deals.py) against the showdown sums (showdown.py) on the same terminals: 3 to 6 players,
folds, side pots, dead money, hands with no reach, one board or every river card at once. Both are float64; they differ only in rounding.

python3 tests/test_deals.py [CASES] [SEED] [--gpu]   (--gpu: the deal products on CuPy)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck import deals
from opencheck.cards import HandList, combo_id
from opencheck.game import side_pots
from opencheck.runouts import Runouts, Symmetry
from opencheck.showdown import Payout, values

from opencheck import four
gpu = "--gpu" in sys.argv
args = [a for a in sys.argv[1:] if a != "--gpu"]
cases = int(args[0]) if args else 24
rng = np.random.default_rng(int(args[1]) if len(args) > 1 else 3)
worst = 0.0
for case in range(cases):
    k = 3 + case % 4
    board = [int(c) for c in rng.choice(52, 5, replace=False)]
    pool = [c for c in range(52) if c not in board]
    if case % 3 == 0 or case % 2:                       # few cards: many shared cards and ties (and quick)
        pool = pool[:14]
    hands = np.array(sorted({combo_id(*rng.choice(pool, 2, replace=False)) for _ in range(14 if case % 2 else 30)}))
    ro = Runouts(board[:4], np.zeros((1, 0), dtype=np.int64), (), HandList(hands), Symmetry.trivial(len(hands)))
    if case % 2:                                        # every river card at once: one column per board and terminal
        ro = ro.next(1).make(slice(None))
    else:
        ro = Runouts(board, np.zeros((1, 0), dtype=np.int64), (), HandList(hands), Symmetry.trivial(len(hands)))
    H = len(hands)
    T = 5
    Rs, pays = [], []
    N = len(ro)
    base = (rng.random((k, H)) < 0.8) * 1.0
    for t in range(T):
        R = rng.random((N, k, H)) * base * (rng.random((N, k, H)) < 0.9) * ro.live[:, None, :]
        active = rng.random(k) < 0.7
        active[(case + t) % k] = True
        contrib = np.where(active, rng.choice([4.0, 6.0, 9.0], k), rng.choice([0.0, 1.0], k))
        ins = [int(q) for q in np.nonzero(active)[0]]
        pay = Payout(active, contrib, side_pots(contrib.tolist(), ins, float(rng.choice([0.0, 0.5]))))
        Rs.append(R)
        pays.append(pay)
    hero = (base > 0)[None] & ro.live[:, None, :]
    if gpu:
        four.use_gpu()
    got = deals.street(ro, Rs, pays, [hero] * T)
    four.xp = np
    for R, pay, g in zip(Rs, pays, got):
        want = values(ro, R, hero, pay)
        # the scale of every sum at the terminal: the chips at stake times the product of the reach totals (the
        # showdown sums cancel terms of that size, so their rounding is relative to it, not to the value)
        stake = sum(a for _, a in pay.pots) + float(pay.contrib.sum())
        scale = stake * np.prod(R.sum(2), axis=1)[:, None, None]
        worst = max(worst, float((np.abs(g - want) / np.maximum(scale, 1e-300)).max()))
print(f"deals{' (gpu)' if gpu else ''}: {cases} cases, worst difference {worst:.2e} of chips at stake x reach totals")
assert worst < 1e-12, worst
