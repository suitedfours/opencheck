"""One pass over the game tree, every runout of a street at once: each player's counterfactual value for every
hand under the file's strategies (ev) and under a best response to the others (br).

Along the way it records, at each decision node of player p, how much p's best response gains there over p's
own strategy with the best response played below: sum over hands of p's reach times (max_a b_a - sum_a s_a b_a).
These local losses add up to p's whole gain, so they say where it comes from."""
from math import comb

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
    def __init__(self, game, symmetry, keep_best=False):
        self.g = game
        if game.k == 3:
            game.hl.row_bytes = 9 * len(game.hl.neighbours()["z"])      # the 3-player showdown's slot indices
        self.root = Runouts(game.board, np.zeros((1, 0), dtype=np.int64), (), game.hl, symmetry)
        self.hero = game.r0 > 0
        self.loss = np.zeros(game.ndec)              # chips (times Z) each decision node's player gains there
        self.rows = {}                               # cards dealt -> {deal node: runouts walked under it}
        self.best = {} if keep_best else None        # node id -> [(dealt [N, d], best action [N, H])]

    def reach(self):
        return (self.g.r0 * self.root.live[0])[None]

    def hand_weights(self):
        """W [k, H]: for each player and hand, the weight of the other players' deals that go with it"""
        R, k = self.reach(), self.g.k
        out = np.zeros((k, self.g.H))
        for p in range(k):
            hero = np.zeros_like(R, dtype=bool)
            hero[:, p] = R[:, p] > 0
            out[p] = values(self.root, R, hero, Payout(np.eye(k, dtype=bool)[p], np.zeros(k), [((p,), 1.0)]))[0, p]
        return out

    def run(self):
        ev, br = self._walk(self.g.root, self.root, self.reach(), np.ones(1))
        return ev[0], br[0]

    def _walk(self, n, ro, R, w):
        """w [N]: what each row stands for, in chance probability times the runouts it represents"""
        k = self.g.k
        if n.kind == "end":
            v = values(ro, R, self.hero[None] & ro.live[:, None, :], n.pay)
            return v, v
        if n.kind == "deal":
            d = ro.next(n.m)
            left = comb(d.unseen - 2 * k, n.m)
            per_node = self.rows.setdefault(n.depth + n.m, {})
            per_node[id(n)] = per_node.get(id(n), 0) + len(d)
            ev, br = np.zeros_like(R), np.zeros_like(R)
            for child, sl in d.chunks():
                par = d.parent[sl]
                e, b = self._walk(n.child, child, R[par] * child.live[:, None, :], w[par] * d.orbit[sl] / left)
                d.add(ev, e, sl)
                d.add(br, b, sl)
            return d.symmetrize(ev) / left, d.symmetrize(br) / left
        p = n.player
        sig = strategy_rows(self.g.strat[n.id], ro.dealt)
        ev = np.zeros_like(R)
        br = np.zeros_like(R)
        mine, brp, arg = np.zeros_like(R[:, p]), None, None
        for a, child in enumerate(n.kids):
            Ra = R.copy()
            Ra[:, p] *= sig[:, a]
            e, b = self._walk(child, ro, Ra, w)
            for q in range(k):
                if q == p:
                    ev[:, q] += sig[:, a] * e[:, q]
                else:
                    ev[:, q] += e[:, q]
                    br[:, q] += b[:, q]
            mine += sig[:, a] * b[:, p]
            if self.best is not None:
                arg = np.zeros(b[:, p].shape, dtype=np.int8) if brp is None else np.where(b[:, p] > brp, a, arg).astype(np.int8)
            brp = b[:, p] if brp is None else np.maximum(brp, b[:, p])
        br[:, p] = brp
        self.loss[n.id] += float(w @ (R[:, p] * (brp - mine)).sum(1))
        if self.best is not None:
            self.best.setdefault(n.id, []).append((ro.dealt, arg))
        return ev, br
