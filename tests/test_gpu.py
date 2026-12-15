"""The GPU showdowns (--gpu, CuPy) against the numpy ones on the same terminals: 3 and 4 players, folds, side pots.
Skipped where CuPy or a GPU isn't available."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    print("gpu: skipped (no CuPy or no GPU)")
    sys.exit(0)
from opencheck import four
from opencheck.cards import COMBOS, HandList, combo_id
from opencheck.game import side_pots
from opencheck.runouts import Runouts, Symmetry
from opencheck.showdown import Payout, values

rng = np.random.default_rng(5)
worst = 0.0
for k in (3, 4):
    for t in range(6):
        board = [int(c) for c in rng.choice(52, 4, replace=False)]
        pool = [c for c in range(52) if c not in board]
        hands = np.array(sorted({combo_id(*rng.choice(pool, 2, replace=False)) for _ in range(120)}))
        make = lambda: Runouts(board, np.zeros((1, 0), dtype=np.int64), (), HandList(hands),
                               Symmetry.trivial(len(hands))).next(1).make(slice(None))
        ro = make()
        R = rng.random((len(ro), k, len(hands))) * ro.live[:, None, :]
        active = rng.random(k) < 0.7
        active[t % k] = True
        contrib = np.where(active, rng.choice([4.0, 6.0], k), 1.0)
        ins = [int(q) for q in np.nonzero(active)[0]]
        pay = Payout(active, contrib, side_pots(contrib.tolist(), ins, 0.5))
        hero = R > 0
        four.xp = np
        want = values(ro, R, hero, pay)
        four.use_gpu()
        got = values(make(), R, hero, pay)          # a fresh board set: its tables are built on the GPU
        four.xp = np
        worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
assert worst < 1e-13, worst
print(f"gpu: 3- and 4-player terminal values match numpy to {worst:.1e} (relative)")
