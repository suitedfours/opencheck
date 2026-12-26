"""Pot rake against tests/brute.py (exact rationals, its own rake): random small spots, 2-4 players, rivers to flops,
side pots, dead money, rate and cap random. No rake must give the same numbers as before.

And hands counted by hand, in the words of a regulator's rules (opencheck/game.py raked).

python3 tests/test_rake.py [SPOTS] [SEED]"""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from test_brute import brute_id, random_spot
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


# rivers, all of it counted by hand: what each player has in when the river comes, what those who folded before left, the stacks, who does what, the
# rake in percent and the most it may be, then what each has in at the end, what comes back to each, and what the house keeps. Seat 0 has aces, 1 kings, 2 queens
BY_HAND = [
    ("four put in 10, two fold before the river, a bet of 5 isn't called: 5% of 40",
     [10, 10], 20, [50, 50], [(0, "check"), (1, "bet 5"), (0, "fold")], (5, 0), [10, 15], [0, 43], 2.00),
    ("the same with nobody gone before: 5% of 20", [10, 10], 0, [50, 50], [(0, "check"), (1, "bet 5"), (0, "fold")], (5, 0), [10, 15], [0, 24], 1.00),
    ("the bet is called: 5% of 50", [10, 10], 20, [50, 50], [(0, "check"), (1, "bet 5"), (0, "call")], (5, 0), [15, 15], [47.5, 0], 2.50),
    ("called, and the house takes 1.50 at the most", [10, 10], 20, [50, 50], [(0, "check"), (1, "bet 5"), (0, "call")], (5, 1.5), [15, 15], [48.5, 0], 1.50),
    ("called with the last 3: 2 go back, 5% of 46", [10, 10], 20, [3, 50], [(0, "check"), (1, "bet 5"), (0, "call")], (5, 0), [13, 15], [43.7, 2], 2.30),
    ("4 raised to 12, and the 4 folds: 8 go back, 5% of 28", [10, 10], 0, [50, 50], [(0, "bet 4"), (1, "raise 12"), (0, "fold")], (5, 0), [14, 22], [0, 34.6], 1.40),
    ("New Hampshire's own example on top of a pot of 20: 15 bet, 50 raised, a fold, and those are 30 in the pot. 5% of 50",
     [10, 10], 0, [90, 90], [(0, "bet 15"), (1, "raise 50"), (0, "fold")], (5, 0), [25, 60], [0, 82.5], 2.50),
    ("9 bet, one folds, one is all in for 4: 5 go back, 10% of 38, and the side pot is only those 5",
     [10, 10, 10], 0, [4, 50, 50], [(0, "check"), (1, "bet 9"), (2, "fold"), (0, "call")], (10, 0), [14, 19, 10], [34.2, 5, 0], 3.80),
    ("6 raised to 12, one all in for 4, the 6 folds: 6 go back, 10% of 46. 42 in the main pot, 4 and those 6 on the side",
     [10, 10, 10], 0, [4, 50, 50], [(0, "check"), (1, "bet 6"), (2, "raise 12"), (0, "call"), (1, "fold")], (10, 0), [14, 16, 22], [37.8, 0, 9.6], 4.60),
]


def by_hand():
    for words, contrib, dead, stacks, line, (percent, cap), puts, gets, house in BY_HAND:
        k, tree = len(contrib), {"end": True}
        for seat, act in reversed(line):
            tree = {"player": seat, "actions": [act], "children": [tree]}
        hands = ["AhAs", "KdKc", "QdQc"][:k]
        doc = {"format": "opencheck/1", "tree": tree, "hands": [brute_id(h) for h in hands],
               "game": {"players": k, "board": "2c 3d 7h 9s Jc", "pot": sum(contrib) + dead, "dead": dead, "contrib": contrib, "stacks": stacks,
                        "ranges": [{h: 1.0} for h in hands], "rake": {"percent": percent, "cap": cap}}}
        arrays = {i: np.ones((1, k)) for i in range(len(line))}
        assert abs(sum(puts) + dead - sum(gets) - house) < 1e-9, words
        for ev in (Game(copy.deepcopy(doc), arrays=arrays).check()["ev"], brute.Spot(doc, arrays, [brute.combo(h) for h in hands]).solve()[0]):
            for q in range(k):
                assert abs(float(ev[q]) + puts[q] - gets[q]) < 1e-9, (words, q, float(ev[q]) + puts[q], gets[q])
    return len(BY_HAND)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    print(f"rake: {by_hand()} rivers counted by hand, in the checker and in the brute force")
    done, worst, moved = run(n, seed)
    print(f"rake: {done} random spots, 2-4 players, flops to rivers, vs the exact-rational brute force with its own "
          f"rake: worst {worst:.1e} of the pot (rake moved EVs by up to {moved:.2f} of the pot)")
