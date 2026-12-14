"""The float64 result against exact rational arithmetic on small random spots: rivers with 2 to 4 players, turns,
side pots from unequal stacks, weighted ranges, dead money. Each gain must sit inside the reported rounding bound
and within 1e-12 of the pot."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import COMBOS, card_str, parse_range
from opencheck.exact import exact
from opencheck.game import Game
from opencheck.tree import build


def shapes(t, depth=0):
    if "player" in t:
        yield depth, len(t["actions"])
        for c in t["children"]:
            yield from shapes(c, depth)
    elif "deal" in t:
        yield from shapes(t["deal"], depth + 1)


def spot(rng, k, nboard, stacks):
    deck = rng.permutation(52)
    board, pool = deck[:nboard].tolist(), deck[nboard:nboard + 9].tolist()
    ranges = []
    for _ in range(k):
        combos = {card_str(int(a)) + card_str(int(b)) for a, b in (rng.choice(pool, 2, replace=False) for _ in range(3))}
        ranges.append({c: float(np.round(rng.random() * 0.9 + 0.1, 3)) for c in sorted(combos)})
    game = {"players": k, "board": " ".join(card_str(c) for c in board), "pot": 3.0 * k + 1.0, "dead": 1.0,
            "contrib": [3.0] * k, "stacks": stacks, "ranges": ranges}
    menu = [[[0.75], [1.0], 1]] * (6 - nboard)
    tree = build(game, menu)
    held = sum(parse_range(r) for r in ranges) > 0
    hands = [i for i in np.nonzero(held)[0] if not set(COMBOS[i].tolist()) & set(board)]
    doc = {"format": "opencheck/1", "game": game, "hands": hands, "tree": tree}
    H = len(hands)
    arrays = {i: rng.random((52,) * d + (A, H)) ** 2 for i, (d, A) in enumerate(shapes(tree))}
    return Game(doc, arrays=arrays)


def run(seed=7):
    rng = np.random.default_rng(seed)
    cases = [(2, 5, [6.0, 6.0]), (3, 5, [6.0, 6.0, 6.0]), (4, 5, [5.0] * 4), (2, 4, [5.0, 5.0]),
             (3, 4, [4.0, 4.0, 4.0]), (2, 5, [2.0, 9.0]), (3, 5, [1.5, 4.0, 9.0]), (3, 4, [2.0, 5.0, 5.0])]
    worst = 0.0
    for k, nboard, stacks in cases:
        g = spot(rng, k, nboard, stacks)
        r = g.check()
        EV, BR = exact(g)
        for p in range(k):
            diff = max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p]))
            assert diff <= r["error_bound_chips"][p] and diff <= 1e-12 * g.pot, (k, nboard, stacks, p, diff)
            worst = max(worst, diff / g.pot)
    return len(cases), worst


if __name__ == "__main__":
    n, worst = run()
    print(f"float64 vs exact rationals: {n} spots, 2-4 players, rivers and turns, side pots; worst {worst:.1e} of the pot")
