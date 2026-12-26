"""Helpers for adapters: build an opencheck/1 document."""
import json

import numpy as np

from .cards import card_str


def doc(name, k, board, pot, stack, ranges, hands, tree, strategy=None, strategy_file=None, contrib=None, dead=0.0,
        bb=1.0, solver=None):
    d = {"format": "opencheck/1", "name": name,
         "game": {"players": k, "board": [card_str(int(c)) for c in board], "pot": float(pot),
                  "stacks" if isinstance(stack, (list, tuple, np.ndarray)) else "stack":
                      [float(x) for x in stack] if isinstance(stack, (list, tuple, np.ndarray)) else float(stack),
                  "bb": float(bb), "ranges": [[float(x) for x in r] for r in ranges]},
         "hands": [int(h) for h in hands], "tree": tree}
    if contrib is not None:
        d["game"]["contrib"] = [float(x) for x in contrib]
    if isinstance(dead, (list, tuple, np.ndarray)):          # what each player who folded put in
        d["game"]["dead"] = [float(x) for x in dead]
    elif dead:
        d["game"]["dead"] = float(dead)
    if solver:
        d["solver"] = solver
    if strategy is not None:
        d["strategy"] = {str(i): np.asarray(s).tolist() for i, s in strategy.items()}
    if strategy_file:
        d["strategy_file"] = strategy_file
    return d


def save(d, path):
    with open(path, "w") as f:
        json.dump(d, f, separators=(",", ":"))
