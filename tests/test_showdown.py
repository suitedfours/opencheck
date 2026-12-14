"""Terminal values against brute-force deal enumeration: 2 to 6 players, random boards and small random ranges
that share cards (so card removal matters), showdowns with ties (paired boards), folds, folded players, side pots."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import COMBOS, HandList, combo_id
from opencheck.evaluator import strength
from opencheck.game import side_pots
from opencheck.runouts import Runouts, Symmetry
from opencheck.showdown import Payout, values


def settle(contrib, active, s, dead):
    """net chips per player: repeatedly peel the smallest stake still in off everyone and give it to the best hand
    among the players still in at that level"""
    left, net, extra = list(contrib), [-c for c in contrib], dead
    while any(left[q] > 0 for q in active):
        live = [q for q in active if left[q] > 0]
        m = min(left[q] for q in live)
        pot = sum(min(x, m) for x in left) + extra
        left, extra = [x - min(x, m) for x in left], 0.0
        win = [q for q in live if s[q] == max(s[q] for q in live)]
        for q in win:
            net[q] += pot / len(win)
    return net


def brute(board, hands, R, hero, active, contrib, dead):
    """every deal of the other players' hands, listed one by one"""
    k, H = R.shape
    cards = [set(COMBOS[h].tolist()) for h in hands]
    s = [int(strength(list(c) + board)) for c in cards]
    out = np.zeros((k, H))
    for p in range(k):
        others = [q for q in range(k) if q != p]
        for h in np.nonzero(hero[p])[0]:
            for tup in itertools.product(*[np.nonzero(R[q])[0] for q in others]):
                seat = {p: h, **dict(zip(others, tup))}
                used = [c for q in range(k) for c in cards[seat[q]]]
                if len(set(used)) < len(used) or set(used) & set(board):
                    continue
                net = settle(contrib, active, [s[seat[q]] for q in range(k)], dead)[p]
                out[p, h] += np.prod([R[q, seat[q]] for q in others]) * net
    return out


def spot(rng, k, nsup, paired):
    while True:
        b = rng.choice(52, 5, replace=False)
        if paired:
            r = rng.integers(13)
            b[:2] = [r * 4, r * 4 + 1]
        if len(set(b.tolist())) == 5:
            break
    board = b.tolist()
    pool = [int(c) for c in rng.permutation(52) if c not in board][:14]      # a small pool, so ranges overlap a lot
    hands = np.array(sorted({combo_id(x, y) for x, y in itertools.combinations(pool, 2)}))
    R = np.zeros((k, len(hands)))
    for q in range(k):
        idx = rng.choice(len(hands), nsup, replace=False)
        R[q, idx] = rng.random(nsup) + 0.05
    return board, hands, R


def run(seed=0, cases=50):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for t in range(cases):
        k = [2, 3, 4, 5, 6][t % 5]
        nsup = {2: 30, 3: 16, 4: 9, 5: 6, 6: 4}[k]
        board, hands, R = spot(rng, k, nsup, paired=(t % 3 == 0))
        ro = Runouts(board, np.zeros((1, 0), dtype=np.int64), (), HandList(hands), Symmetry.trivial(len(hands)))
        R = R * ro.live[0]
        active = rng.random(k) < 0.75
        if not active.any():
            active[rng.integers(k)] = True
        contrib = np.where(active, 7.0, rng.choice([2.0, 3.0], k))
        if t % 2:                               # all-ins for different amounts: side pots
            contrib = np.where(active, rng.choice([4.0, 5.5, 7.0], k), contrib)
        ins = [int(q) for q in np.nonzero(active)[0]]
        pay = Payout(active, contrib, side_pots(contrib.tolist(), ins, 1.5))
        hero = np.zeros((k, len(hands)), bool)
        for q in range(k):
            hero[q, rng.choice(len(hands), 6, replace=False)] = True
        hero = (hero | (R > 0)) & ro.live[0]
        v = values(ro, R[None], hero[None], pay)[0]
        b = brute(board, hands, R, hero, ins, contrib.tolist(), 1.5)
        err = np.abs(v - b).max() / max(1.0, np.abs(b).max())
        worst = max(worst, err)
        assert err < 1e-12, (t, k, err)
    return worst


if __name__ == "__main__":
    print(f"terminal values vs brute force: 50 cases, 2-6 players, worst relative error {run():.2e}")
