"""One pass over the game tree, every runout of a street at once: each player's counterfactual value for every
hand under the file's strategies (ev) and under a best response to the others (br)."""
import numpy as np

from .runouts import Runouts
from .showdown import Payout, values


def strategy_rows(raw, dealt):
    """raw [52]*d + [A, H] for one node, dealt [N, d] -> normalized [N, A, H]. Rows that sum to 0 (hands that never
    get here) play every action equally."""
    a = np.maximum(raw[tuple(dealt.T)] if dealt.shape[1] else raw[None], 0.0)
    tot = a.sum(1, keepdims=True)
    return np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 1.0 / a.shape[1])


class Walk:
    def __init__(self, game):
        self.g = game
        self.root = Runouts(game.board, np.zeros((1, 0), dtype=np.int64), game.hl, game.symmetry)
        self.hero = game.r0 > 0

    def reach(self):
        return (self.g.r0 * self.root.live[0])[None]

    def total_weight(self):
        """Z: the weight of every deal where each player holds a hand from their range"""
        g, R = self.g, self.reach()
        k = g.k
        pay = Payout(np.eye(k, dtype=bool)[0], np.zeros(k), [((0,), 1.0)])
        hero = np.zeros_like(R, dtype=bool)
        hero[:, 0] = R[:, 0] > 0
        W = values(self.root, R, hero, pay)[0, 0]
        return float((R[0, 0] * W).sum())

    def run(self):
        ev, br = self._walk(self.g.root, self.root, self.reach())
        return ev[0], br[0]

    def _hero(self, ro):
        return self.hero[None] & ro.live[:, None, :]

    def _walk(self, n, ro, R):
        k = self.g.k
        if n.kind == "end":
            v = values(ro, R, self._hero(ro), n.pay)
            return v, v
        if n.kind == "deal":
            d = ro.next()
            e, b = self._walk(n.child, d.child, R[d.parent] * d.child.live[:, None, :])
            left = d.unseen - 2 * k
            return d.fold(e) / left, d.fold(b) / left
        p = n.player
        sig = strategy_rows(self.g.strat[n.id], ro.dealt)
        ev = np.zeros_like(R)
        br = np.zeros_like(R)
        brp = None
        for a, child in enumerate(n.kids):
            Ra = R.copy()
            Ra[:, p] *= sig[:, a]
            e, b = self._walk(child, ro, Ra)
            for q in range(k):
                if q == p:
                    ev[:, q] += sig[:, a] * e[:, q]
                else:
                    ev[:, q] += e[:, q]
                    br[:, q] += b[:, q]
            brp = b[:, p] if brp is None else np.maximum(brp, b[:, p])
        br[:, p] = brp
        return ev, br
