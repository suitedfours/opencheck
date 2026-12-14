"""Terminal values against brute-force deal enumeration: 2 to 5 players, random boards and small random ranges
that share cards (so card removal matters), showdowns with ties (paired boards), folds, folded players."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.showdown import Board, values, brute_values, weight_total
from opencheck.cards import COMBOS


def spot(rng, k, nsup, paired):
    while True:
        b = rng.choice(52, 5, replace=False)
        if paired:
            r = rng.integers(13)
            b[:2] = [r * 4, r * 4 + 1]
            if len(set(b.tolist())) < 5:
                continue
        break
    board = b.tolist()
    # a small card pool so ranges overlap a lot
    pool = [c for c in rng.permutation(52) if c not in board][:14]
    hands = np.array(sorted({int(np.nonzero((COMBOS[:, 0] == min(x, y)) & (COMBOS[:, 1] == max(x, y)))[0][0])
                             for x in pool for y in pool if x != y}))
    H = len(hands)
    R = np.zeros((k, H))
    for q in range(k):
        idx = rng.choice(H, nsup, replace=False)
        R[q, idx] = rng.random(nsup) + 0.05
    return board, hands, R


def run(seed=0, cases=50):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for t in range(cases):
        k = [2, 3, 4, 5, 6][t % 5]
        nsup = {2: 30, 3: 16, 4: 9, 5: 6, 6: 4}[k]
        board, hands, R = spot(rng, k, nsup, paired=(t % 3 == 0))
        bd = Board(board, hands)
        R = R * bd.live
        active = rng.random(k) < 0.75
        if active.sum() == 0:
            active[rng.integers(k)] = True
        contrib = np.full(k, 7.0)
        contrib[~active] = rng.choice([2.0, 3.0], (~active).sum())
        P = contrib.sum() + 1.5
        hl = np.zeros((k, len(hands)), bool)
        for q in range(k):
            hl[q, rng.choice(len(hands), 6, replace=False)] = True
            hl[q] |= R[q] > 0
        hl &= bd.live
        v = values(bd, R, hl, active, contrib, P)
        b = brute_values(board, hands, R, hl, active, contrib, P)
        err = np.abs(v - b).max() / max(1.0, np.abs(b).max())
        worst = max(worst, err)
        assert err < 1e-12, (t, k, err)
        for q in range(k):
            w = weight_total(bd, R, q, hl[q])
            act = np.zeros(k, bool); act[q] = True
            bw = brute_values(board, hands, R, hl, act, np.zeros(k), 1.0)[q]
            assert np.abs(w - bw).max() <= 1e-12 * max(1, np.abs(bw).max())
    return worst


if __name__ == "__main__":
    print(f"terminal values vs brute force: 50 cases, 2-6 players, worst relative error {run():.2e}")
