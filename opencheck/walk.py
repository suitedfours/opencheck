"""One pass over the game tree, every runout of a street at once: each player's counterfactual value for every
hand under the file's strategies (ev) and under a best response to the others (br).

Along the way it records, at each decision node of player p, how much p's best response gains there over p's
own strategy with the best response played below: sum over hands of p's reach times (max_a b_a - sum_a s_a b_a).
These local losses add up to p's whole gain, so they say where it comes from."""
import sys
import time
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
        self.pre = {}                                # first deal node -> pieces walked in other processes
        self.done = {}                               # terminal -> values worked out with the rest of its street
        self._final = {}
        self._batched = {}                           # id(node) -> Runouts whose street under it is worked out
        self.progress = None                         # a Progress, to report the first deal's runouts as they finish

    def reach(self):
        return (self.g.r0 * self.root.live[0])[None]

    def hand_weights(self):
        """W [k, H]: for each player and hand, the weight of the other players' deals that go with it"""
        R, k = self.reach(), self.g.k
        out = np.zeros((k, self.g.H))
        hero = self.hero[None] & self.root.live[:, None, :]
        if k > 4 and _deals():
            from . import deals
            if deals.fits(self.root, R, hero):
                pays = [Payout(np.eye(k, dtype=bool)[p], np.zeros(k), [((p,), 1.0)]) for p in range(k)]
                vals = deals.street(self.root, [R] * k, pays, [hero] * k)
                return np.stack([vals[p][0, p] for p in range(k)])
        for p in range(k):
            hero = np.zeros_like(R, dtype=bool)
            hero[:, p] = R[:, p] > 0
            out[p] = values(self.root, R, hero, Payout(np.eye(k, dtype=bool)[p], np.zeros(k), [((p,), 1.0)]))[0, p]
        return out

    def run(self, jobs=1):
        if self.progress is not None:
            firsts = self._firsts(self.g.root, self.reach(), [])
            self.progress.total = sum(len(self.root.next(n.m)) for n, _ in firsts)
        self.pre = self._parallel(jobs) if jobs > 1 else {}
        self._street(self.g.root, self.root, self.reach())
        ev, br = self._walk(self.g.root, self.root, self.reach(), np.ones(1))
        return ev[0], br[0]

    # ---- a street's terminals together ----
    def is_final(self, n):
        """no card is dealt anywhere under n"""
        if id(n) not in self._final:
            self._final[id(n)] = n.kind == "end" or (n.kind == "dec" and all(self.is_final(c) for c in n.kids))
        return self._final[id(n)]

    def _street(self, n, ro, R):
        """4 to 6 players: work out the values of every terminal on this street in one batch (the reach at a terminal
        doesn't depend on values) and keep them for the walk. 4 players, and ICM for 4 to 6: only when no card is
        dealt under n.
        5 and 6 players: also the next street's terminals when that street is the last one and its runouts are one
        piece, so every river under a turn is one batch."""
        icm4 = self.g.icm is not None and self.g.k >= 4
        multi = self.g.k > 4 and _deals() and not icm4
        kinds = ("dec", "end") if multi else ("dec",)
        if (self.g.icm is not None and not icm4) or not (self.g.k == 4 or multi or icm4) or n.kind not in kinds or \
                not (multi or self.is_final(n)) or any(x is ro for x in self._batched.get(id(n), ())):
            return
        groups = {}                                  # id(Runouts) -> (Runouts, [(end node, reach)])

        def reach(m, ro, Rm, deeper):
            if m.kind == "end":
                groups.setdefault(id(ro), (ro, []))[1].append((m, Rm))
                return
            if m.kind == "deal":
                if not deeper or not self.is_final(m.child) or self.pre:
                    return
                d = ro.next(m.m)
                if len(d.cuts) != 2:
                    return
                child, sl = next(d.chunks())
                self._batched.setdefault(id(m.child), []).append(child)
                reach(m.child, child, Rm[d.parent[sl]] * child.live[:, None, :], False)
                return
            sig = strategy_rows(self.g.strat[m.id], ro.dealt)
            for a, c in enumerate(m.kids):
                Ra = Rm.copy()
                Ra[:, m.player] *= sig[:, a]
                reach(c, ro, Ra, deeper)
        reach(n, ro, R, multi)
        if icm4:                                     # ICM, 4 to 6 players: the street's terminals share their sorts
            from . import icm
            ends = groups.get(id(ro), (ro, []))[1]
            hero = self.hero[None] & ro.live[:, None, :]
            step = max(1, STREET_BUDGET // max(1, R.nbytes))
            for lo in range(0, len(ends), step):
                part = ends[lo:lo + step]
                vals = icm.street(ro, [x[1] for x in part], [x[0].pay for x in part], [hero] * len(part), self.g.icm)
                for (m, _), v in zip(part, vals):
                    self.done[id(m)] = v
            return
        if self.g.k > 4:
            from . import deals
            for ro2, ends in groups.values():
                hero = self.hero[None] & ro2.live[:, None, :]
                Rs = [x[1] for x in ends]
                if deals.fits(ro2, np.maximum.reduce(Rs), hero):
                    vals = deals.street(ro2, Rs, [x[0].pay for x in ends], [hero] * len(ends))
                    for (m, _), v in zip(ends, vals):
                        self.done[id(m)] = v
            return
        ends = groups.get(id(ro), (ro, []))[1]
        hero = self.hero[None] & ro.live[:, None, :]
        from .four import values4
        step = max(1, STREET_BUDGET // max(1, R.nbytes))
        for lo in range(0, len(ends), step):
            part = ends[lo:lo + step]
            vals = values4(ro.levels, ro.hc, [x[1] for x in part], [x[0].pay for x in part], [hero] * len(part))
            for (m, _), v in zip(part, vals):
                self.done[id(m)] = np.where(hero, v, 0.0)

    # ---- parallel: the runouts of the first deal split across processes ----
    def _firsts(self, n, R, out):
        """the first deal nodes under n, with the reach there; reach doesn't depend on values, so it can be found
        before anything below is walked"""
        if n.kind == "deal":
            out.append((n, R))
        elif n.kind == "dec":
            sig = strategy_rows(self.g.strat[n.id], self.root.dealt)
            for a, child in enumerate(n.kids):
                Ra = R.copy()
                Ra[:, n.player] *= sig[:, a]
                self._firsts(child, Ra, out)
        return out

    def _parallel(self, jobs):
        """walk every first deal's subtrees one group of first cards at a time in a pool of processes: {id(deal
        node): [(row slice, ev, br)]}. Each piece is the walk the serial code would do on those rows; the deal node
        then adds them up in row order."""
        import multiprocessing as mp
        global _WALK
        firsts = self._firsts(self.g.root, self.reach(), [])
        if self.best is not None or not firsts:
            return {}
        _WALK = (self, firsts)
        tasks = []
        for m in sorted({n.m for n, _ in firsts}):
            d = self.root.next(m)
            tasks += [(m, lo, lo + 1) for lo in range(len(d))]
        with mp.get_context("fork").Pool(jobs) as pool:
            done = []
            for (m, lo, hi), piece in zip(tasks, pool.imap(_piece, tasks, chunksize=1)):
                done.append(piece)
                if self.progress is not None:
                    self.progress.add(sum(hi - lo for n, _ in firsts if n.m == m))
        pre = {}
        for (m, lo, hi), (vals, loss, rows, dev) in zip(tasks, done):
            self.loss += loss
            self.g.sum_dev = max(self.g.sum_dev, dev)
            for depth, counts in rows.items():
                per = self.rows.setdefault(depth, {})
                for key, x in counts.items():
                    per[key] = per.get(key, 0) + x
            for key, e, b in vals:
                pre.setdefault(key, []).append((slice(lo, hi), e, b))
        _WALK = None
        return pre

    def _walk(self, n, ro, R, w):
        """w [N]: what each row stands for, in chance probability times the runouts it represents"""
        k = self.g.k
        if n.kind == "end":
            v = self.done.pop(id(n), None)
            if v is None and self.g.icm is not None:
                from . import icm
                v = icm.values(ro, R, self.hero[None] & ro.live[:, None, :], n.pay, self.g.icm)
            elif v is None:
                v = values(ro, R, self.hero[None] & ro.live[:, None, :], n.pay)
            return v, v
        if n.kind == "deal":
            d = ro.next(n.m)
            left = comb(d.unseen - 2 * k, n.m)
            per_node = self.rows.setdefault(n.depth + n.m, {})
            ev, br = np.zeros_like(R), np.zeros_like(R)
            if id(n) in self.pre:
                for sl, e, b in self.pre[id(n)]:
                    d.add(ev, e, sl)
                    d.add(br, b, sl)
                return d.symmetrize(ev) / left, d.symmetrize(br) / left
            per_node[id(n)] = per_node.get(id(n), 0) + len(d)
            for child, sl in d.chunks():
                par = d.parent[sl]
                Rc = R[par] * child.live[:, None, :]
                self._street(n.child, child, Rc)
                e, b = self._walk(n.child, child, Rc, w[par] * d.orbit[sl] / left)
                d.add(ev, e, sl)
                d.add(br, b, sl)
                if self.progress is not None and n.depth == 0:
                    self.progress.add(len(child))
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
        lm = self.g.lock_mask(n.id, ro.dealt) if getattr(self.g, "locks", None) else None
        if lm is not None:                          # a locked hand keeps its lock in its own player's best response
            brp = np.where(lm, mine, brp)
        br[:, p] = brp
        self.loss[n.id] += float(w @ (R[:, p] * (brp - mine)).sum(1))
        if self.best is not None:
            self.best.setdefault(n.id, []).append((ro.dealt, arg))
        return ev, br


class Progress:
    """one stderr line at most every `every` seconds: the first deal's runouts walked so far (under every first
    deal node), elapsed time and a linear ETA"""

    def __init__(self, every=10.0, out=None):
        self.total, self.done, self.every, self.out = 0, 0, every, out or sys.stderr
        self.t0 = self.last = time.perf_counter()

    def add(self, n):
        self.done += n
        now = time.perf_counter()
        if now - self.last < self.every and self.done < self.total:
            return
        self.last = now
        el = now - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else 0.0
        print(f"progress: {self.done}/{self.total} first-deal runouts, {_hms(el)} elapsed, ETA {_hms(eta)}",
              file=self.out, flush=True)


def _deals():
    from . import four
    return DEALS if DEALS is not None else four.xp is not np


def _hms(s):
    s = int(round(s))
    return f"{s // 3600}h{s // 60 % 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


DEALS = None                    # 5 and 6 players, a street's terminals from every deal at once (deals.py): None on
                                # the GPU only (on a CPU the showdown sums are faster), True always, False never
STREET_BUDGET = 2 ** 29         # bytes of terminal reaches a 4-player street keeps at once
_WALK = None                    # (walk, first deals) set before the pool forks, so workers inherit it


def _piece(task):
    """one group of first cards: every first deal node's subtree on those rows"""
    m, lo, hi = task
    w, firsts = _WALK
    k = w.g.k
    w.loss = np.zeros(w.g.ndec)
    w.rows, w.pre, w.g.sum_dev = {}, {}, 0.0
    d = w.root.next(m)
    sl = slice(lo, hi)
    child = d.make(sl)
    left = comb(d.unseen - 2 * k, m)
    par = d.parent[sl]
    vals = []
    for n, R in firsts:
        if n.m != m:
            continue
        per = w.rows.setdefault(n.depth + n.m, {})
        per[id(n)] = per.get(id(n), 0) + hi - lo
        Rc = R[par] * child.live[:, None, :]
        w._street(n.child, child, Rc)
        e, b = w._walk(n.child, child, Rc, d.orbit[sl] / left)
        vals.append((id(n), e, b))
    return vals, w.loss, w.rows, w.g.sum_dev
