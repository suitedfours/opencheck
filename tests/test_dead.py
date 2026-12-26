"""Chips of players who folded with more in than somebody who is all in: `dead` as a list. The pots by hand from the
rules, random spots against the exact-rational brute force (brute.py, its own pots), a call that's right only when the
pot is cut that way, and the two wrong cuts, which have to be caught: all of it in the main pot, and the sum taken for
one player's.   python3 tests/test_dead.py [spots] [seed]   or pytest"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from opencheck import game as G
from opencheck.game import FormatError, Game, side_pots
from test_brute import brute_id, random_spot, random_tree, shapes

CUT = G.side_pots
IN_THE_MAIN = lambda total, ins, dead: CUT(total, ins, float(sum(dead)) if isinstance(dead, list) else dead)
AS_ONE_PLAYERS = lambda total, ins, dead: CUT(total, ins, [float(sum(dead))] if isinstance(dead, list) else dead)


def near(got, want):
    return len(got) == len(want) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-9 for a, b in zip(got, want))


def test_by_hand():
    # 7 all in, two players with 10, and 0.5, 9.5 and 9 folded: 7 from each of three, 0.5, 7 and 7. The rest is 3 + 3 + 2.5 + 2
    assert near(side_pots([10, 7, 10], [0, 1, 2], [0.5, 9.5, 9]), [((0, 1, 2), 35.5), ((0, 2), 10.5)])
    # 15 and 0.5 folded, 7 all in, two go on to 40
    assert near(side_pots([40, 7, 40], [0, 1, 2], [15, 0.5]), [((0, 1, 2), 28.5), ((0, 2), 74.0)])
    # two all in for different amounts, and somebody folded between them
    assert near(side_pots([20, 5, 12, 20], [0, 1, 2, 3], [8]), [((0, 1, 2, 3), 25), ((0, 2, 3), 24), ((0, 3), 16)])
    # one number is as it was, and a list nobody all in is short of comes to the same
    assert near(side_pots([10, 7, 10], [0, 1, 2], 6.0), side_pots([10, 7, 10], [0, 1, 2], [2.0, 4.0]))
    assert near(side_pots([5, 5], [0, 1], []), [((0, 1), 10)])


def uneven_spot(rng, k, nboard, rake, prizes):
    """one or two players all in for less from the start, the others level, and one to three who folded with more in"""
    doc, _, cols = random_spot(rng, k, nboard)
    g, level = doc["game"], float(rng.choice([6.0, 10.0]))
    short = rng.permutation(k)[:rng.integers(1, k - 1)]
    c0 = [level] * k
    stacks = [float(x) for x in rng.choice([1.5, 4.0, 9.0, 30.0], k)]
    for q in short:
        c0[q], stacks[q] = float(rng.choice([1.0, 2.5, 4.0])), 0.0
    gone = [float(x) for x in rng.choice([0.5, 1.0, 3.0, 4.5, level], rng.integers(1, 4))]
    gone[0] = float(rng.choice([4.5, level]))                       # over every all-in there is
    g.update(contrib=c0, stacks=stacks, dead=gone, pot=sum(c0) + sum(gone))
    if rake:
        g["rake"] = {"percent": float(rng.choice([2.5, 5.0])), "cap": float(rng.choice([0.0, 1.0]))}
    if prizes:
        g["icm"] = {"others": [12.0], "payouts": [5.0, 3.0, 2.0]}
    doc["tree"] = random_tree(rng, k, nboard, c0, stacks, 1)
    return doc, {i: rng.random((52,) * d + (A, len(cols))) ** 2 for i, (d, A) in enumerate(shapes(doc["tree"]))}, cols


def run(n=48, seed=3, cut=None):
    """-> spots, the worst difference in a value or a best response (share of the pot), spots off by more than a millionth"""
    rng, worst, done, off = np.random.default_rng(seed), 0.0, 0, 0
    G.side_pots = cut or CUT
    try:
        for i in range(n):
            k, nboard = [(3, 5), (4, 5), (3, 4), (3, 5), (5, 5), (3, 5)][i % 6]
            doc, arrays, cols = uneven_spot(rng, k, nboard, i % 4 == 1, i % 8 == 2)
            try:
                r = Game(doc, arrays=arrays).check()
            except Exception as e:
                if "no deal" in str(e):
                    continue
                raise
            EV, BR = brute.Spot(doc, arrays, cols).solve()
            d = max(max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p])) for p in range(k)) / doc["game"]["pot"]
            worst, done, off = max(worst, d), done + 1, off + (d > 1e-6)
    finally:
        G.side_pots = CUT
    return done, worst, off


def test_random_spots_against_the_brute_force():
    done, worst, _ = run()
    assert done > 30 and worst < 1e-11, (done, worst)


def test_the_wrong_cuts_are_caught():
    for cut in (IN_THE_MAIN, AS_ONE_PLAYERS):
        done, worst, off = run(24, cut=cut)
        assert off > done / 3 and worst > 1e-3, (cut, done, off, worst)


def a_call(dead):
    """a river. Player 1 is all in with 7 and has the best hand every time, so for the others, who have 10 in, only what's beside the main pot counts. Player 0 bets 20 and has a worse hand than player 2 five times in
    twelve. Folding is right with 6 beside it, and calling with 10.5: 5/12 x 50.5 - 20 = +1.04"""
    zero = ("8c8d", "8c8h", "8c8s", "8d8h", "8d8s", "AcAd", "AcAh", "AcAs", "AdAh", "AdAs", "AhAs", "QcQd")
    g = {"players": 3, "board": "Kc 9d 5h 4s 2c", "contrib": [10.0, 7.0, 10.0], "dead": dead, "pot": 47.0, "stacks": [20.0, 0.0, 20.0],
         "ranges": [{h: 1.0 for h in zero}, {"KdKh": 1.0}, {"TcTd": 1.0}]}
    tree = {"player": 0, "actions": ["bet 20"], "children": [{"player": 2, "actions": ["fold", "call"], "children": [{"end": True}] * 2}]}
    names = sorted({h for r in g["ranges"] for h in r})
    fold = np.zeros((2, len(names)))
    fold[0] = 1.0
    return {"format": "opencheck/1", "game": g, "hands": [brute_id(h) for h in names], "tree": tree}, {0: np.ones((1, len(names))), 1: fold}


def test_a_call_that_only_the_right_pot_makes_right():
    def gain(dead):
        doc, arrays = a_call(dead)
        r = Game(doc, arrays=arrays).check()
        return r["br"][2] - r["ev"][2]
    gone = [0.5, 9.5, 9.0, 1.0]
    assert abs(gain(gone) - (5 / 12 * 50.5 - 20)) < 1e-9              # he folds every time, and that's graded as the mistake it is
    assert abs(gain(20.0)) < 1e-9                                     # all of it in the main pot: the same fold is perfect
    G.side_pots = IN_THE_MAIN                                         # and that's what the old cut would have said of it
    try:
        assert abs(gain(gone)) < 1e-9
    finally:
        G.side_pots = CUT


def test_refused():
    """more in than anybody still in can have, less than nothing, no numbers, and amounts that don't add up to the pot"""
    for dead in ([0.0, 20.0, 0.0], [31.0], [-1.0, 21.0], ["20"], "20", [7.0, 9.0]):
        doc, arrays = a_call(dead)
        if dead == [31.0]:
            doc["game"]["pot"] = 58.0
        try:
            Game(doc, arrays=arrays)
        except FormatError:
            assert dead != [0.0, 20.0, 0.0]
        else:
            assert dead == [0.0, 20.0, 0.0], dead


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for f in (test_by_hand, test_a_call_that_only_the_right_pot_makes_right, test_refused):
        f()
    done, worst, _ = run(n, seed)
    print(f"dead: {done} random spots with somebody all in for less than a player who folded, 3 to 5 players, vs the brute force: worst {worst:.1e} of the pot")
    for name, cut in (("all of it in the main pot", IN_THE_MAIN), ("the sum as one player's", AS_ONE_PLAYERS)):
        done, worst, off = run(24, seed, cut)
        print(f"  the wrong way, {name}: {off} of {done} caught, up to {100 * worst:.1f}% of the pot off")
