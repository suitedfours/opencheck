"""shared sweep vs per-hero sweeps on random 4-player terminals (numpy): folds, side pots, ties"""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck import four
from opencheck.cards import HandList, combo_id
from opencheck.game import side_pots
from opencheck.runouts import Runouts, Symmetry
from opencheck.showdown import Payout, values
rng = np.random.default_rng(7)
NH = 40
worst, ta, tb = 0.0, 0.0, 0.0
for t in range(12):
    board = [int(c) for c in rng.choice(52, 4, replace=False)]
    if t % 3 == 0:  # paired board: more ties
        board[1] = board[0] ^ 1 if (board[0] ^ 1) not in board else board[1]
    pool = [c for c in range(52) if c not in board]
    hands = np.array(sorted({combo_id(*rng.choice(pool, 2, replace=False)) for _ in range(NH)}))
    make = lambda: Runouts(board, np.zeros((1, 0), dtype=np.int64), (), HandList(hands),
                           Symmetry.trivial(len(hands))).next(1).make(slice(None))
    ro = make()
    R = rng.random((len(ro), 4, len(hands))) * ro.live[:, None, :]
    active = rng.random(4) < 0.85
    active[t % 4] = True
    if active.sum() < 3: active[(t + 1) % 4] = active[(t + 2) % 4] = True
    contrib = np.where(active, rng.choice([4.0, 6.0, 9.0], 4), 1.0)
    ins = [int(q) for q in np.nonzero(active)[0]]
    pay = Payout(active, contrib, side_pots(contrib.tolist(), ins, 0.5))
    hero = R > 0
    four.SHARED = False
    t0 = time.perf_counter(); want = values(make(), R, hero, pay); ta += time.perf_counter() - t0
    four.SHARED = True
    t0 = time.perf_counter(); got = values(make(), R, hero, pay); tb += time.perf_counter() - t0
    worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
print(f"shared vs per-hero: worst relative diff {worst:.2e}; time per-hero {ta:.2f} s, shared {tb:.2f} s ({ta / tb:.2f}x)")
assert worst < 1e-13, worst
four.SHARED = False
