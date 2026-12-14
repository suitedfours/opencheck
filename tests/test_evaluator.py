"""Evaluator checks: every 5-card hand (category counts and 7,462 distinct values), and random 6/7-card hands
against the best 5-card subset."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.evaluator import strength, category

EXPECT = [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]


def test_all_five():
    hands = np.array(list(itertools.combinations(range(52), 5)), dtype=np.int64)
    v = np.concatenate([strength(hands[i:i + 400000]) for i in range(0, len(hands), 400000)])
    cnt = np.bincount(category(v), minlength=9).tolist()
    assert cnt == EXPECT, cnt
    u = np.unique(v)
    assert len(u) == 7462, len(u)
    # distinct hand classes per category, high card .. straight flush
    assert np.bincount(category(u), minlength=9).tolist() == [1277, 2860, 858, 858, 10, 1277, 156, 156, 10]
    return v


def test_seven(n=30000, seed=1):
    rng = np.random.default_rng(seed)
    for m in (6, 7):
        h = np.array([rng.choice(52, m, replace=False) for _ in range(n)])
        v = strength(h)
        best = np.max(np.stack([strength(h[:, list(s)]) for s in itertools.combinations(range(m), 5)], 1), 1)
        bad = int((v != best).sum())
        assert bad == 0, (m, bad)


if __name__ == "__main__":
    test_all_five(); print("5-card: category counts and 7462 classes ok")
    test_seven(); print("6/7-card: equal to best 5-card subset on 30,000 random hands each")
