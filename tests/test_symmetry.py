"""Suit symmetry and chunked runouts against the plain walk: strategies made exactly symmetric on monotone boards
(6 suit swaps), the gains with the swaps used, with every runout walked, with runouts walked a few at a time, and
with the first deal's runouts split across processes."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import COMBOS, cards, parse_range
from opencheck.game import Game
from opencheck import runouts
from opencheck.runouts import SUIT_PERMS, Symmetry, hand_map
from opencheck.tree import build


def shapes(t, depth=0):
    if "player" in t:
        yield depth, len(t["actions"])
        for c in t["children"]:
            yield from shapes(c, depth)
    elif "deal" in t:
        yield from shapes(t["deal"], depth + 1)


def check(k, board, ranges, menu, seed):
    rng = np.random.default_rng(seed)
    game = {"players": k, "board": board, "pot": 2.0 * k, "stack": 6.0, "ranges": ranges}
    doc = {"format": "opencheck/1", "game": game, "tree": build(game, menu)}
    b = cards(board)
    held = np.nonzero(sum(parse_range(r) for r in ranges) > 0)[0]
    hands = [h for h in held if not set(COMBOS[h].tolist()) & set(b)]
    doc["hands"] = [int(h) for h in hands]
    perms = [(cm, hand_map(cm, np.array(hands))) for cm in SUIT_PERMS if sorted(cm[b]) == sorted(b)]
    arrays = {}
    for i, (d, A) in enumerate(shapes(doc["tree"])):
        a = rng.random((52,) * d + (A, len(hands)))
        sym = a.copy()
        for cm, hm in perms:
            img = a
            for ax in range(d):
                img = np.take(img, cm, axis=ax)
            sym = np.maximum(sym, img[..., hm])          # a max over the group is exactly invariant
        arrays[i] = sym
    g = Game(doc, arrays=arrays)
    assert len(g.symmetry) == 6, len(g.symmetry)
    fast = g.check()
    g.symmetry = Symmetry.trivial(g.H)
    plain = g.check()
    g.symmetry = Symmetry.find(g)
    par = g.check(jobs=3)                       # the first deal's runouts in 3 processes, with the suit swaps
    assert abs(par["node_sum_gap"]) < 1e-9
    g.symmetry = Symmetry.trivial(g.H)
    budget, runouts.ROW_BUDGET = runouts.ROW_BUDGET, g.H * 8 * runouts.TABLES * 7      # 7 runouts a chunk
    chunked = g.check()                         # also checks that node gains still add up to each player's gain
    runouts.ROW_BUDGET = budget
    return max(abs(x - y) for r in (plain, chunked, par) for x, y in zip(fast["gain_chips"], r["gain_chips"])) / g.pot


worst = max(check(2, "Kh8h4h", ["AA,KK,QQ,AK,AQs,JTs,98s", "TT,99,AJ,KQ,QJs,76s"], [[[0.5], [], 1], [[0.66], [], 1], [[], [], 1]], 1),
            check(3, "Kh8h4h2h", ["AA,KQ,JTs", "QQ,AJ,98s", "TT,KJ,76s"], [[[0.5], [], 1], [[], [], 1]], 2))
assert worst < 1e-12, worst
print(f"suit symmetry: heads-up monotone flop and 3-way monotone turn, gains match the plain and chunked walks to {worst:.1e} of the pot")
