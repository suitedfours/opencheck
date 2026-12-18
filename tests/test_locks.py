"""Node locks against tests/brute.py (exact rationals, its own lock rule): random small spots, 2-4 players, rivers,
turns and flops, random locks (some hands of one node, every runout or a few). Every player's EV and best response
must match brute force; a locked player's best response keeps its locked hands on the lock. A file that doesn't
play its own locks is refused.

python3 tests/test_locks.py [SPOTS] [SEED]"""
import copy, itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from test_brute import random_spot, shapes
from opencheck.cards import card_str
from opencheck.game import Game, FormatError


def add_locks(rng, doc, arrays, cols):
    """1-3 locks on random nodes; the arrays are set to play them. Returns (locks, brute keys)"""
    nb = len(brute.parse_cards(doc["game"]["board"]))
    board = set(brute.parse_cards(doc["game"]["board"]))
    sh = list(shapes(doc["tree"]))
    H = len(cols)
    locks, keys = [], set()
    for node in rng.choice(len(sh), size=min(len(sh), int(rng.integers(1, 4))), replace=False):
        node = int(node)                                          # distinct nodes: entries never overlap
        d, A = sh[node]
        hands = sorted(int(h) for h in rng.choice(H, size=int(rng.integers(1, H + 1)), replace=False))
        prob = rng.random(A) ** 2
        if rng.random() < 0.3:
            prob = np.eye(A)[int(rng.integers(A))]
        prob = prob / prob.sum()
        free = [c for c in range(52) if c not in board]
        if d == 0:
            runs = [()]
            every = True
        else:
            every = rng.random() < 0.5
            alls = list(itertools.permutations(free, d))
            runs = alls if every else [alls[int(i)] for i in rng.choice(len(alls), size=min(4, len(alls)), replace=False)]
        for r in runs:
            for h in hands:
                arrays[node][tuple(r) + (slice(None), h)] = prob
                keys.add((node, tuple(r), h))
        L = {"node": node, "hands": hands, "strategy": prob.tolist()}
        if not every:
            L["runouts"] = [[card_str(c) for c in r] for r in runs]
        locks.append(L)
    return locks, keys


def run(n=30, seed=5):
    rng = np.random.default_rng(seed)
    plan = [(2, 5), (3, 5), (4, 5), (2, 4), (3, 4), (2, 3)]
    worst, done, refused = 0.0, 0, 0
    for i in range(n):
        k, nboard = plan[i % len(plan)]
        doc, arrays, cols = random_spot(rng, k, nboard)
        locks, keys = add_locks(rng, doc, arrays, cols)
        doc = dict(doc, locks=locks)
        try:
            r = Game(copy.deepcopy(doc), arrays=arrays).check()
        except Exception as e:
            if "no deal" in str(e):
                continue
            raise
        assert "locks" in r and r["locks"]["max_dev"] <= 1e-12
        sp = brute.Spot(doc, arrays, cols)
        sp.locked = frozenset(keys)
        EV, BR = sp.solve()
        pot = doc["game"]["pot"]
        for p in range(k):
            dv = max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p]))
            assert dv <= 1e-12 * pot and dv <= r["error_bound_chips"][p], (i, k, nboard, p, float(BR[p]), r["br"][p])
            worst = max(worst, dv / pot)
        # a file that breaks a lock is refused
        bad = copy.deepcopy(arrays)
        L = locks[0]
        bad[L["node"]][..., L["hands"][0]] = np.roll(bad[L["node"]][..., L["hands"][0]], 1, axis=-1)
        if not np.allclose(np.roll(np.array(L["strategy"]), 1), L["strategy"]):
            try:
                Game(copy.deepcopy(doc), arrays=bad)
            except FormatError as e:
                assert "breaks its locks" in str(e) or "no strategy" in str(e), e
                refused += 1
        done += 1
    assert refused >= done // 2, (refused, done)
    return done, worst


def test_locks():
    done, worst = run(18, 5)
    assert done >= 10, done


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    done, worst = run(n, seed)
    print(f"locks: {done} spots match brute force, worst {worst:.2e} of the pot")
