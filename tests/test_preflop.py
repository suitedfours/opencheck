"""A heads-up push/fold spot from preflop against all-in equities counted over every board, hand by hand."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import cards, parse_combo
from opencheck.evaluator import strength
from opencheck.game import Game

E = {"end": True}
doc = {"format": "opencheck/1",
       "game": {"players": 2, "board": "", "pot": 1.5, "contrib": [0.5, 1.0], "stack": 9.5,
                "ranges": [{"AhAs": 1.0}, {"KcKd": 1.0, "7h2c": 0.5}]},
       "tree": {"player": 0, "actions": ["fold", "allin"], "children": [
           E, {"player": 1, "actions": ["fold", "call"], "children": [
               E, {"deal": {"deal": {"deal": {"deal": {"deal": E}}}}}]}]}}
push, call = 0.7, {"KcKd": 1.0, "7h2c": 0.2}
columns = ["7h2c", "KcKd", "AhAs"]
doc["hands"] = [parse_combo(h) for h in columns]
c = np.array([call.get(h, 1.0) for h in columns])
g = Game(doc, arrays={0: np.array([[1 - push] * 3, [push] * 3]), 1: np.stack([1 - c, c])})
r = g.check()


def equity(a, b):
    """P(hand a beats hand b) + half a tie, over every board"""
    a, b = cards(a), cards(b)
    boards = np.array(list(itertools.combinations([c for c in range(52) if c not in a + b], 5)))
    sa = strength(np.concatenate([np.broadcast_to(a, (len(boards), 2)), boards], 1))
    sb = strength(np.concatenate([np.broadcast_to(b, (len(boards), 2)), boards], 1))
    return float(((sa > sb) + 0.5 * (sa == sb)).mean())


ev0 = 0.0
for hand, weight in (("KcKd", 1.0), ("7h2c", 0.5)):
    allin = call[hand] * (20 * equity("AhAs", hand) - 10) + (1 - call[hand]) * 1.0
    ev0 += weight * ((1 - push) * -0.5 + push * allin)
ev0 /= 1.5
assert abs(r["ev"][0] - ev0) < 1e-12, (r["ev"][0], ev0)
assert abs(sum(r["ev"]) - 0.0) < 1e-12
print(f"preflop push/fold: EV {r['ev'][0]:.12f} against {ev0:.12f} from equities over every board")
