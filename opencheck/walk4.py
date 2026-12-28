"""4 players: the tree walked a street at a time, every node of the street and every runout under it at once.

Same values as walk.Walk (each player's counterfactual value for every hand under the file's strategies, and under a
best response to the others), the same node gains, worked out in a different order:

- Chips are charged where they go in. A player's payoff at a terminal is what they win there minus what they put in.
  The second part is charged at the decision where the chips go in: action a of player p at node n puts in d chips,
  so it adds -d * W_p(n) to p's values under a, where W_p(n)[h] is the weight of the other players' deals that go
  with p's hand h at n. Below n, the other players' strategies and the cards to come add up to 1 for every deal, so
  that's the same total (contributions before the root are charged with W_p at the root). Terminals then only need
  what each player still in wins, and a player who has folded needs nothing below the fold. Every node's best
  response gain is unchanged: all of p's actions at n are shifted by the same chips already in.
- Each street's nodes are walked level by level: reaches top down, then values bottom up, for every runout of the
  street at once (all the river subtrees of a turn card, on all 48 river cards, are one walk).
- Turn cards are walked one at a time, so a sharded strategy is read one card file at a time. A turn card that has
  no file of its own is read through a suit swap (opencheck.shards); when the reach entering the turn doesn't change
  under that swap (the ranges and every strategy before the turn, compared entry by entry), its values are the
  swapped values of the card it's read from, and it isn't walked again.

The terminal values come from opencheck.four (closed form, float64), on the GPU when four.use_gpu() was called."""
import os
import sys
import time
from math import comb

import numpy as np

from .four import free
from .showdown import Payout
from .walk import Walk, strategy_rows


ON = None           # None: on the GPU only (four.use_gpu()); True: always; False: never (walk.Walk instead)


def wanted():
    from . import four
    return ON if ON is not None else four.xp is not np


class Street:
    """the nodes of one street below some roots, numbered in breadth-first order: decision nodes with their
    children, and the street's ends (terminals and deals). Each level (decision nodes the same number of steps
    below a root) as arrays: D the nodes, P their players, K [n, A] the children (V, a row of zeros, past the
    last action), d [n, A] the chips each action puts in."""

    def __init__(self, roots):
        self.nodes = list(roots)
        self.roots = list(range(len(roots)))
        frontier, levels, kids = list(self.roots), [], {}
        while frontier:
            nxt, level = [], []
            for i in frontier:
                n = self.nodes[i]
                if n.kind != "dec":
                    continue
                level.append(i)
                ks = []
                for c in n.kids:
                    self.nodes.append(c)
                    ks.append(len(self.nodes) - 1)
                kids[i] = ks
                nxt += ks
            if level:
                levels.append(level)
            frontier = nxt
        self.kids = kids
        V = len(self.nodes)
        self.ends = [i for i, n in enumerate(self.nodes) if n.kind == "end"]
        self.deals = [i for i, n in enumerate(self.nodes) if n.kind == "deal"]
        self.levels = []
        for level in levels:
            A = max(len(kids[i]) for i in level)
            lv = _Level()
            lv.D = np.array(level)
            lv.ids = np.array([self.nodes[i].id for i in level])
            lv.P = np.array([self.nodes[i].player for i in level])
            lv.K = np.full((len(level), A), V)
            lv.d = np.zeros((len(level), A))
            for j, i in enumerate(level):
                lv.K[j, :len(kids[i])] = kids[i]
                lv.d[j, :len(kids[i])] = charges(self.nodes[i])
            lv.nodes = [self.nodes[i] for i in level]
            lv.charged = lv.d.max(1) > 0
            self.levels.append(lv)
        self._dev = {}

    def dev(self, xp):
        """the level arrays on the array module xp"""
        if xp not in self._dev:
            self._dev[xp] = [dict(D=xp.asarray(lv.D), P=xp.asarray(lv.P), K=xp.asarray(lv.K), d=xp.asarray(lv.d),
                                  valid=xp.asarray(lv.K < len(self.nodes)), ar=xp.arange(len(lv.D)))
                             for lv in self.levels]
        return self._dev[xp]


class _Level:
    pass


def charges(n):
    """chips the acting player puts in with each action at decision node n"""
    p = n.player
    return [c.total[p] - n.total[p] for c in n.kids]


class Walk4(Walk):
    """drop-in for walk.Walk with 4 players (no best-response export, no parallel processes)"""

    def __init__(self, game, symmetry):
        super().__init__(game, symmetry, keep_best=False)
        self.turn_maps = _turn_maps(game)
        self.flop_group = _flop_group(game) if len(game.board) == 3 and game.ndeal else []
        self.timing = {}                            # seconds by part (GPU kernels included once they finish)
        self._streets = {}
        self.cache = None                           # a strategy reader for the GPU (shards), else game.strat
        if _xp() is not np and len(game.board) == 3 and game.ndeal and game.k <= 3 and getattr(game.hl, "rivers", None) is None:
            from .runouts import river_strengths              # every river's hand strengths in one pass
            game.hl.rivers = (tuple(game.board), river_strengths(game.board, game.hl, _xp()))
        if _xp() is not np and len(game.board) == 3:      # the shard cache reads one turn card's file at a time
            first = next((n for n in game.decisions() if n.depth >= 1), None)
            from .shards import Lazy
            if first is not None and isinstance(game.strat[first.id], Lazy):
                self.cache = ShardCache(game, game.strat[first.id].s)
            core = getattr(game, "core", None)          # a core-menu document: the core's shards, mapped here
            cfirst = next((n for n in core.decisions() if n.depth >= 1), None) if core is not None else None
            if cfirst is not None and isinstance(core.strat[cfirst.id], Lazy):
                self.cache = ShardCache(core, core.strat[cfirst.id].s)
                self.cnodes = {n.id: n for n in core.decisions()}

    def run(self, jobs=1):
        g = self.g
        W = self.hand_weights()                     # W_p at the root: charges for the chips in before the root
        R = self.reach()
        ev, br = self._street([g.root], self.root, _xp().asarray(R[None]), np.ones(1))
        ev, br = _host(ev[0, 0]), _host(br[0, 0])
        ch = g.contrib0[:, None] * W
        if self.cache is not None:
            self.timing.update(self.cache.timing)
        if os.environ.get("OPENCHECK_TIMING"):
            print("walk4 seconds: " + ", ".join(f"{k} {v:.2f}" for k, v in self.timing.items()), file=sys.stderr)
            if _xp() is not np:
                from . import fourk
                print("fourk kernel seconds by thresholded opponents: " + ", ".join(
                    f"nt={nt} {t:.2f} s ({nb} blocks)" for nt, (t, nb) in sorted(fourk.report().items())), file=sys.stderr)
        return ev - ch, br - ch

    def _turn_rows(self, d, sl, card):
        """the turn card's row, with the suit swaps that fix the board and the card when its strategy file (read
        through ShardCache) is unchanged by them: then its river cards are walked one per suit class"""
        from .runouts import Runouts, Symmetry
        sym = Symmetry.trivial(self.g.H)
        if self.cache is not None and self.flop_group:
            stab = [(cm, hm) for cm, hm in self.flop_group if cm[card] == card]
            if stab and self.cache.invariant(card, stab):
                sym = Symmetry([np.arange(52)] + [cm for cm, _ in stab], [np.arange(self.g.H)] + [hm for _, hm in stab])
        ro = d.ro
        return Runouts(ro.board, d.dealt[sl], d.groups, ro.hl, sym)

    # ---- one street ----
    def _street(self, roots, ro, R, w):
        """roots: first nodes of a street, R [roots, N, k, H] their reaches on the rows of ro, w [N] each row's chance
        weight (for node gains) -> ev, br [roots, N, k, H]. Roots are walked in groups that fit STREET_BYTES."""
        g, k, H, xp = self.g, self.g.k, self.g.H, _xp()
        N = len(ro)
        sizes = [_size(r) for r in roots]
        budget = STREET_BYTES if xp is np else min(STREET_BYTES_GPU, xp.cuda.Device().mem_info[0] // 4)
        out_e, out_b = xp.zeros((len(roots), N, k, H)), xp.zeros((len(roots), N, k, H))
        lo = 0
        while lo < len(roots):
            hi, tot = lo, 0
            while hi < len(roots) and (hi == lo or (tot + sizes[hi]) * N * k * H * 8 * 3 <= budget):
                tot += sizes[hi]
                hi += 1
            e, b = self._group(roots[lo:hi], ro, R[lo:hi], w)
            out_e[lo:hi], out_b[lo:hi] = e, b
            lo = hi
        return out_e, out_b

    def _plan(self, roots):
        key = tuple(id(r) for r in roots)
        st = self._streets.get(key)
        if st is None:
            st = self._streets[key] = Street(roots)
        return st

    def _group(self, roots, ro, R, w):
        g, k, H, xp = self.g, self.g.k, self.g.H, _xp()
        st = self._plan(roots)
        V, N = len(st.nodes), len(ro)
        wd = xp.asarray(w)
        dev = st.dev(xp)
        Rn = xp.zeros((V + 1, N, k, H))                               # row V: zeros, for missing children
        Rn[:len(roots)] = R
        sig = []
        t0 = _clock()
        for lv, dv in zip(st.levels, dev):                            # reaches, top down
            s = self._strategies(lv, ro)                              # [n, N, A, H]
            sig.append(s)
            for a in range(lv.K.shape[1]):
                c = dv["K"][:, a]
                Rn[c] = Rn[dv["D"]]
                Rn[c, :, dv["P"]] *= s[:, :, a]
            Rn[V] = 0.0
        self._tick("reach", t0)
        EV, BR = xp.zeros((V + 1, N, k, H)), xp.zeros((V + 1, N, k, H))
        Wn = xp.zeros((V + 1, N, H))                                   # W_p(n) of the player acting at n
        self._terminals(st, ro, Rn, EV, Wn)
        BR[:V] = EV[:V]
        for m in sorted({st.nodes[i].m for i in st.deals}):           # the next streets
            idx = [i for i in st.deals if st.nodes[i].m == m]
            self._deals(st, idx, ro, Rn, w, EV, BR, m)
        t0 = _clock()
        for lv, dv, s in reversed(list(zip(st.levels, dev, sig))):    # values, bottom up
            for lo in range(0, len(lv.D), LEVEL_NODES):
                sl = slice(lo, lo + LEVEL_NODES)
                D, P, K, ar = dv["D"][sl], dv["P"][sl], dv["K"][sl], dv["ar"][:len(dv["D"][sl])]
                E, B = EV[K], BR[K]                                   # [n, A, N, k, H]
                Ep, Bp = E[ar, :, :, P], B[ar, :, :, P]               # [n, A, N, H]: the acting player's
                if lv.charged[sl].any():
                    ch = dv["d"][sl][:, :, None, None] * Wn[D][:, None]
                    Ep, Bp = Ep - ch, Bp - ch
                st_ = xp.moveaxis(s[sl], 2, 1)                        # [n, A, N, H]
                ev, br = E.sum(1), B.sum(1)
                ev[ar, :, P] = (st_ * Ep).sum(1)
                mine = (st_ * Bp).sum(1)
                brp = xp.where(dv["valid"][sl][:, :, None, None], Bp, -xp.inf).max(1)
                br[ar, :, P] = brp
                EV[D], BR[D] = ev, br
                gain = (Rn[D][ar, :, P] * (brp - mine)).sum(-1) @ wd
                np.add.at(self.loss, lv.ids[sl], _host(gain))
        self._tick("values", t0)
        return EV[:len(roots)], BR[:len(roots)]

    def _strategies(self, lv, ro):
        """[n, N, A, H]: each node's strategy rows on the rows of ro, normalized, zero past a node's last action"""
        xp = _xp()
        if self.cache is not None and getattr(self, "cnodes", None) is not None:
            return self._mapped_rows(lv, ro)
        if self.cache is not None:
            return self.cache.rows(lv, ro)
        A = lv.K.shape[1]
        out = np.zeros((len(lv.nodes), len(ro), A, self.g.H))
        for j, n in enumerate(lv.nodes):
            out[j, :, :len(n.kids)] = strategy_rows(self.g.strat[n.id], ro.dealt)
        return xp.asarray(out)

    def _mapped_rows(self, lv, ro):
        """a core-menu document's rows for level lv: the paired core nodes' rows from the GPU shard cache, laid out on
        the full nodes' actions by coremenu's rule (on the core tree: the core probability, 0 for other actions; off
        it: the mapped rows normalized); nodes with no core node check, else call"""
        import types
        from .coremenu import Mapped
        xp = _xp()
        N, H, Am = len(ro), self.g.H, lv.K.shape[1]
        out = xp.zeros((len(lv.nodes), N, Am, H))
        maps = [(j, self.g.strat[n.id]) for j, n in enumerate(lv.nodes)]
        mp = [(j, m) for j, m in maps if isinstance(m, Mapped)]
        for j, m in maps:
            if not isinstance(m, Mapped):
                out[j, :, m.at] = 1.0
        if not mp:
            return out
        cn = [self.cnodes[m.cid] for _, m in mp]
        Ac = max(len(c.kids) for c in cn)
        core = self.cache.rows(types.SimpleNamespace(nodes=cn, K=np.zeros((len(cn), Ac))), ro)   # [n, N, Ac, H]
        amap = np.full((len(mp), Am), -1)
        for x, (_, m) in enumerate(mp):
            amap[x, :len(m.amap)] = m.amap
        on = xp.asarray(np.array([m.on for _, m in mp]))
        w = core[xp.arange(len(mp))[:, None], :, xp.asarray(np.maximum(amap, 0))]           # [n, Am, N, H]
        w = xp.moveaxis(w, 1, 2) * xp.asarray(amap >= 0)[:, None, :, None]
        s = w.sum(2, keepdims=True)
        nA = xp.asarray(np.array([len(m.amap) for _, m in mp], np.float64))[:, None, None, None]
        valid = xp.asarray(np.arange(Am)[None] < np.array([len(m.amap) for _, m in mp])[:, None])[:, None, :, None]
        off = xp.where(s > 0, w / xp.where(s > 0, s, 1.0), valid / nA)
        out[xp.asarray(np.array([j for j, _ in mp]))] = xp.where(on[:, None, None, None], w, off)
        return out

    def _terminals(self, st, ro, Rn, EV, Wn):
        """EV at the street's terminals (what each player still in wins) and W_p(n) at the decision nodes where the
        acting player can put chips in"""
        g, k, xp = self.g, self.g.k, _xp()
        t0 = _clock()
        ends = [(i, st.nodes[i].pay) for i in st.ends]
        charged = [(i, n.player) for lv in st.levels for i, n, c in zip(lv.D, lv.nodes, lv.charged) if c]
        from . import fourk, threek
        if xp is not np and ((FOURK and k == 4 and fourk.fits(52 - ro.ncards, g.H)) or (THREEK and k == 3)):
            kernel = fourk if k == 4 else threek
            # W_p(n) is the sum p's sweep reaches at a showdown right below n once every hand is in: read it there
            wat, rest = {}, []
            for i, p in charged:
                kid = next((c for c in st.kids[int(i)] if st.nodes[c].kind == "end" and st.nodes[c].pay.active[p]
                            and sum(st.nodes[c].pay.active) >= 2 and (c, p) not in wat), None)
                if kid is None:
                    rest.append((i, p))
                else:
                    wat[kid, p] = int(i)
            kernel.ends(ro, Rn, EV, ends, self.hero, Wn, wat)
            kernel.weights(ro, Rn, Wn, rest, self.hero)
        else:
            hero = self.hero[None] & ro.live[:, None, :]                   # [N, k, H]
            eye = np.eye(k, dtype=bool)
            idx = [i for i, _ in ends] + [i for i, _ in charged]
            pays = [Payout(pay.active, np.zeros(k), pay.pots) for _, pay in ends]
            pays += [Payout(eye[p], np.zeros(k), [((p,), 1.0)]) for _, p in charged]
            act = np.array([np.asarray(pay.active, bool) for pay in pays]).reshape(-1, k) & hero.any((0, 2))
            hd = xp.asarray(hero)
            step = max(1, (END_BYTES if xp is np else min(END_BYTES, free() // 16)) // max(1, Rn[0].nbytes))
            for lo in range(0, len(idx), step):
                hi = min(len(idx), lo + step)
                vals = _end_values(ro, Rn, idx[lo:hi], pays[lo:hi], act[lo:hi], hero)
                vals = xp.where(hd[None] & xp.asarray(act[lo:hi])[:, None, :, None], vals, 0.0)
                e = min(max(lo, len(ends)), hi)
                if e > lo:
                    EV[xp.asarray(np.array(idx[lo:e]))] = vals[:e - lo]
                if hi > e:
                    ps = np.array([p for _, p in charged[e - len(ends):hi - len(ends)]])
                    Wn[xp.asarray(np.array(idx[e:hi]))] = vals[xp.arange(e - lo, hi - lo), :, xp.asarray(ps)]
        self._tick("terminals", t0)

    def _tick(self, key, t0):
        self.timing[key] = self.timing.get(key, 0.0) + _clock() - t0

    def _deals(self, st, idx, ro, Rn, w, EV, BR, m):
        """deal nodes idx of street st (all dealing m cards): their values from the next street, every card set"""
        k, H, xp = self.g.k, self.g.H, _xp()
        d = ro.next(m)
        left = comb(d.unseen - 2 * k, m)
        nodes = [st.nodes[i] for i in idx]
        for n in nodes:
            per = self.rows.setdefault(n.depth + n.m, {})
            per[id(n)] = per.get(id(n), 0) + len(d)
        ev, br = xp.zeros((len(idx), len(ro), k, H)), xp.zeros((len(idx), len(ro), k, H))
        if self.progress is not None and nodes[0].depth == 0 and m == 1:
            self.progress.total = len(d)
        if m == 1 and ro.ncards == 3:                                  # turn cards one at a time
            pieces = self._turns(d, idx, nodes, Rn, w, left)
        else:
            pieces = []
            for child, sl in d.chunks():
                par = d.parent[sl]
                Rc = Rn[idx][:, par] * xp.asarray(child.live)[None, :, None, :]
                e, b = self._street([n.child for n in nodes], child, Rc, w[par] * d.orbit[sl] / left)
                pieces.append((sl, e, b))
        for sl, e, b in pieces:
            _add(d, ev, e, sl)
            _add(d, br, b, sl)
        for j, i in enumerate(idx):
            EV[i] = _symmetrize(d, ev[j]) / left
            BR[i] = _symmetrize(d, br[j]) / left

    def _turns(self, d, idx, nodes, Rn, w, left):
        """turn cards one at a time; a card read through a suit swap of a card already walked reuses its values"""
        xp = _xp()
        done, out = {}, []
        cards = [int(c) for c in d.dealt[:, -1]]
        walked = set(cards)
        mapped = lambda r: cards[r] in self.turn_maps and self.turn_maps[cards[r]][0] in walked
        todo = sorted(range(len(d)), key=mapped)                      # the cards walked first, then their images
        if os.environ.get("OPENCHECK_MAX_TURNS"):                     # profiling only: the answer is then wrong
            todo = todo[:int(os.environ["OPENCHECK_MAX_TURNS"])]
        for at, r in enumerate(todo):
            if self.cache is not None:
                ahead = [cards[x] for x in todo[at + 1:] if not mapped(x)]
                if ahead:
                    self.cache.prefetch(ahead[0])
            sl = slice(r, r + 1)
            card = cards[r]
            src = self.turn_maps.get(card)
            if src is not None and src[0] in done:
                e, b, loss = done[src[0]]
                hm = xp.asarray(src[1])
                out.append((sl, e[..., hm], b[..., hm]))
                self.loss += loss
            else:
                child = self._turn_rows(d, sl, card)
                par = d.parent[sl]
                Rc = Rn[idx][:, par] * xp.asarray(child.live)[None, :, None, :]
                before = self.loss.copy()
                e, b = self._street([n.child for n in nodes], child, Rc, w[par] * d.orbit[sl] / left)
                done[card] = (e, b, self.loss - before)
                out.append((sl, e, b))
            if self.progress is not None:
                self.progress.add(1)
        return out


def _end_values(ro, Rn, idx, pays, act, hero):
    """the values at nodes idx of a street (reaches Rn[idx]) under payouts pays, for the players act [T, k] says are
    wanted (hero [N, k, H]: the hands whose values are wanted): [T, N, k, H] on the array module, anything outside
    those"""
    k, xp = Rn.shape[2], _xp()
    if k == 2:
        from .showdown import pots2, values2_rows
        rows = [(j, p, *pots2(pay, p)) for j, pay in enumerate(pays) for p in (0, 1) if act[j, p]]
        rows = [r for r in rows if r[2] or r[3]]
        out = xp.zeros((len(idx),) + Rn.shape[1:])
        if rows:
            js, ps, a1, a2 = (np.array(x) for x in zip(*rows))
            out[xp.asarray(js), :, xp.asarray(ps)] = values2_rows(ro, Rn, np.array(idx)[js], ps, a1, a2)
        return out
    if k == 3:
        # a player whose payoff doesn't depend on strength (K one number: folds, pots nobody contests, W_p) needs
        # only the other two's disjoint-pair sum: those rows of every node go through _flat3 together; the rest
        # through values3_many, a group of nodes at a time
        from .showdown import _flat3, kernel, values3_many
        out = xp.zeros((len(idx),) + Rn.shape[1:])
        flat, sd = [], []
        for j, pay in enumerate(pays):
            rest = []
            for p in range(3):
                if not act[j, p]:
                    continue
                q = [x for x in range(3) if x != p]
                K = kernel(pay, p, q)
                if (K == K[0, 0]).all():
                    flat.append((j, p, q, float(K[0, 0])))
                else:
                    rest.append(p)
            if rest:
                sd.append((j, rest))
        if sd:
            js = np.array([j for j, _ in sd])
            out[xp.asarray(js)] = values3_many(ro, Rn[xp.asarray(np.array(idx)[js])], [pays[j] for j in js],
                                               [rest for _, rest in sd])
        N = Rn.shape[1]
        step = max(1, FLAT_ROWS // N)
        for lo in range(0, len(flat), step):
            part = flat[lo:lo + step]
            g = xp.concatenate([Rn[idx[j]][:, q[0]] for j, _, q, _ in part])
            h = xp.concatenate([Rn[idx[j]][:, q[1]] for j, _, q, _ in part])
            v = _flat3(g, h, ro.hl, dev=True).reshape(len(part), N, -1)
            js, ps = np.array([j for j, _, _, _ in part]), np.array([p for _, p, _, _ in part])
            Ks = xp.asarray(np.array([K for _, _, _, K in part]))
            out[xp.asarray(js), :, xp.asarray(ps)] = Ks[:, None, None] * v
        return out
    from .four import values4
    heroes = [hero & a[None, :, None] for a in act]
    return xp.stack([xp.asarray(v) for v in values4(ro.levels, ro.hc, [Rn[i] for i in idx], pays, heroes)])


FLAT_ROWS = 2 ** 14         # 3 players: rows (node x runout) of disjoint-pair sums worked out at once
END_BYTES = 2 ** 30         # bytes of terminal reaches whose values are worked out at once, on a GPU at most 1/16 of what's free
STREET_BYTES_GPU = 2 ** 34   # the same on the GPU, at most a quarter of its free memory
LEVEL_NODES = 128           # decision nodes of one level whose values are combined at once
FOURK = True                # on the GPU: terminal values from opencheck.fourk's kernel where it fits (else four.values4)
THREEK = True               # on the GPU, 3 players: from opencheck.threek's kernel (else showdown.values3_many)
STREET_BYTES = 2 ** 31      # reaches and values of one group of a street's roots (three arrays of nodes x rows)


def _size(n):
    """nodes of n's street below n (n included)"""
    if n.kind != "dec":
        return 1
    return 1 + sum(_size(c) for c in n.kids)


def _read(path, raw):
    """the file's bytes into raw, in READERS threads at once (a page cache or an NVMe disk serves them in parallel)"""
    size = len(raw)
    view = memoryview(raw)
    step = max(1 << 24, -(-size // READERS))
    fd = os.open(path, os.O_RDONLY)
    try:
        def part(lo):
            got = lo
            while got < min(size, lo + step):
                n = os.preadv(fd, [view[got:min(size, lo + step)]], got)
                if n <= 0:
                    raise OSError(f"{path}: short read")
                got += n
        if size <= step:
            part(0)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(READERS) as ex:
                list(ex.map(part, range(0, size, step)))
    finally:
        os.close(fd)


READERS = 8                 # threads reading one strategy file


def _clock():
    xp = _xp()
    if xp is not np:
        xp.cuda.Device().synchronize()
    return time.perf_counter()


def _xp():
    from . import four
    return four.xp


def _host(a):
    return a.get() if hasattr(a, "get") else a


def _add(d, acc, v, sl):
    """acc [J, N, k, H] += the child rows sl of v [J, n, k, H], onto their parents, times their orbit sizes"""
    xp = _xp()
    par = d.parent[sl]
    vv = v * xp.asarray(d.orbit[sl])[None, :, None, None] if d.symmetric else v
    for u in np.unique(par):
        acc[:, int(u)] += vv[:, par == u].sum(1)


def _symmetrize(d, a):
    if not d.symmetric:
        return a
    xp = _xp()
    return xp.asarray(d.symmetrize(_host(a)))


def _identity_sym(H):
    from .runouts import Symmetry
    return Symmetry.trivial(H)


def _flop_group(g):
    """[(card map, hand map)]: the suit swaps (identity excluded) that keep the flop, the hand list, the ranges and
    every strategy before the first deal, entry by entry"""
    from .runouts import SUIT_PERMS, hand_map
    if len(g.board) != 3:
        return []
    out = []
    for cm in SUIT_PERMS[1:]:
        if sorted(cm[g.board]) != sorted(g.board):
            continue
        hm = hand_map(cm, g.hands)
        if hm is None or not (g.r0[:, hm] == g.r0).all():
            continue
        if all((np.asarray(g.strat[n.id])[:, hm] == np.asarray(g.strat[n.id])).all()
               for n in g.decisions() if n.depth == 0):
            out.append((cm, hm))
    return out


def _turn_maps(g):
    """{turn card: (card whose values it takes, hand index map)} for flop spots whose turn cards are read from
    strategy shards through suit swaps, when the reach entering the turn is the same under the swap: the ranges and
    every flop strategy, entry by entry. Empty when that doesn't hold (then every turn card is walked)."""
    if len(g.board) != 3 or not g.ndeal:
        return {}
    first = next((n for n in g.decisions() if n.depth == 1), None)
    if first is None:
        return {}
    from .shards import Lazy
    lazy = g.strat[first.id]
    if not isinstance(lazy, Lazy):
        return {}
    sh = lazy.s
    out = {}
    for c in range(52):
        if c in g.board or c in sh.have:
            continue
        src, cm, hm = sh.source(c)
        if not (g.r0[:, hm] == g.r0).all():
            continue
        if all((g.strat[n.id][:, hm] == g.strat[n.id]).all() for n in g.decisions() if n.depth == 0):
            out[c] = (src, hm)
    return out


class ShardCache:
    """Strategy shards on the GPU, one first-card file at a time: the whole file is read once (stored members are
    copied out of the zip as they are; compressed ones go through numpy), checked like shards.Shards.block (shape,
    finite, not negative, row sums toward strategy_sum_dev) and normalized like walk.strategy_rows, in float64.
    Nodes before the first deal come from the game's in-memory strategies."""

    def __init__(self, game, shards):
        self.g, self.sh = game, shards
        self.card, self.groups, self.at = None, {}, {}
        self.timing = {}
        self._next = None
        self.want = {n.id: n for n in game.decisions() if n.depth >= 1}
        self._npy = {}                              # node -> (.npy header length, its bytes, shape)
        self._pinned = None                         # (page-locked host buffer, bytes) the files are read into
        self.depth = {i: n.depth for i, n in self.want.items()}

    def prefetch(self, card):
        """start reading the file card's strategies come from, in a thread (into one host array per action count)"""
        import threading
        src = self.sh.source(card)[0]
        if self._next is not None and self._next[0] == src:
            return
        box = {}

        def work():
            import cupy
            try:
                with cupy.cuda.Stream(non_blocking=True) as stream:     # overlaps the walk's kernels
                    box["out"] = self._device(src, *self._host(src))
                    stream.synchronize()
            except Exception as e:                      # raised again when the card is walked
                box["err"] = e
        th = threading.Thread(target=work)
        th.start()
        self._next = (src, th, box)

    def _host(self, src):
        """file src read and laid out (runs in the prefetch thread): the file's bytes on the GPU, and per action
        count A the members to copy out of it: [(node, rows, byte offset or None, array numpy had to read)]"""
        import io
        import zipfile
        import cupy
        from .cards import card_str
        from .shards import ShardError
        path = self.sh.have[src]
        size = os.path.getsize(path)
        if self._pinned is None or self._pinned[1] < size:      # page-locked: the upload overlaps and frees the GIL
            mem = cupy.cuda.alloc_pinned_memory(size)
            self._pinned = (mem, size)
        raw = np.frombuffer(self._pinned[0], np.uint8, size)
        _read(path, raw)
        want = self.want
        H = self.g.H
        plan, seen = {}, set()
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.filename.startswith("s") or not info.filename.endswith(".npy"):
                    continue
                node = int(info.filename[1:-4])
                if node not in want:
                    continue
                n = want[node]
                expect = (52,) * (n.depth - 1) + (len(n.acts), H)
                where = arr = None
                if info.compress_type == zipfile.ZIP_STORED:
                    o = info.header_offset
                    start = (o + 30 + int.from_bytes(raw[o + 26:o + 28].tobytes(), "little")
                             + int.from_bytes(raw[o + 28:o + 30].tobytes(), "little"))
                    head = raw[start:start + 128].tobytes()
                    known = self._npy.get(node)             # the .npy header seen in an earlier file, if the same
                    if known is not None and head[:known[0]] == known[1]:
                        shape, fortran, dtype, hlen = known[2], False, np.dtype(np.float32), known[0]
                    else:
                        f = io.BytesIO(raw[start:start + min(info.file_size, 4096)].tobytes())
                        version = np.lib.format.read_magic(f)
                        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                        shape, fortran, dtype = read(f)
                        hlen = f.tell()
                        if not fortran and dtype == np.float32 and hlen <= 128:
                            self._npy[node] = (hlen, raw[start:start + hlen].tobytes(), shape)
                    if fortran or dtype not in (np.dtype("<f4"), np.dtype("<f8")):
                        arr = np.load(z.open(info), allow_pickle=False)
                        shape = arr.shape
                    else:
                        where = (start + hlen, dtype.itemsize)
                else:
                    arr = np.load(z.open(info), allow_pickle=False)
                    shape = arr.shape
                if tuple(shape) != expect:
                    raise ShardError(f"{card_str(src)}.npz node {node}: shape {tuple(shape)}, want {expect}")
                rows = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
                plan.setdefault(len(n.acts), []).append((node, rows, where, arr))
                seen.add(node)
        missing = set(want) - seen
        if missing:
            raise ShardError(f"{card_str(src)}.npz: no strategy for node {min(missing)}")
        draw = cupy.empty(size, np.uint8)
        draw.set(raw, stream=cupy.cuda.get_current_stream())
        cupy.cuda.get_current_stream().synchronize()           # before the page-locked buffer is read again
        return draw, plan

    def _load(self, card):
        t0 = _clock()
        self._load1(card)
        self.timing["load"] = self.timing.get("load", 0.0) + _clock() - t0

    def _load1(self, card):
        src, cm, hm = self.sh.source(card)
        self.card, self.cm, self.hm = card, cm, hm
        if self.groups.get("src") == src:
            return
        if self._next is not None and self._next[0] == src:
            self._next[1].join()
            box = self._next[2]
            self._next = None
            if "err" in box:
                raise box["err"]
            groups, at, dev = box["out"]
        else:
            if self._next is not None:
                self._next[1].join()                  # its read is kept; the page-locked buffer is free again
            groups, at, dev = self._device(src, *self._host(src))
        self.g.sum_dev = max(self.g.sum_dev, dev)
        groups["src"] = src
        self.groups, self.at = groups, at

    def _device(self, src, draw, plan):
        """the members copied out of the file's bytes, checked like shards.Shards.block and normalized like
        walk.strategy_rows: {A: [rows, A, H] float64}, {node: (A, first row)}, the largest row-sum deviation"""
        import cupy
        from .cards import card_str
        from .shards import ShardError
        H = self.g.H
        groups, at, dev = {}, {}, 0.0
        for A, ms in plan.items():
            starts = np.cumsum([0] + [r for _, r, _, _ in ms])
            buf = cupy.empty((int(starts[-1]), A, H), np.float32)
            x = cupy.empty((int(starts[-1]), A, H), np.float64)
            for size, dst in ((4, buf), (8, x)):        # stored float32 and float64 members, one kernel each
                seg = np.array([(w[0], row * A * H * size, r * A * H * size) for (node, r, w, arr), row
                                in zip(ms, starts[:-1]) if w is not None and w[1] == size], np.int64).reshape(-1, 3)
                if len(seg):
                    _copy_bytes(draw, dst, seg)
            f32 = np.zeros(int(starts[-1]), bool)
            for (node, r, w, arr), row in zip(ms, starts[:-1]):
                if w is not None and w[1] == 4:
                    f32[row:row + r] = True
            if f32.any():
                sel = cupy.asarray(np.nonzero(f32)[0])
                x[sel] = buf[sel].astype(np.float64)
            del buf
            for (node, r, w, arr), row in zip(ms, starts[:-1]):
                if w is None:
                    x[row:row + r] = cupy.asarray(np.asarray(arr, np.float64).reshape(r, A, H))
                at[node] = (A, int(row))
            out, bad, d = _normalize(x)
            if bad:
                raise ShardError(f"{card_str(src)}.npz: not a finite probability")
            dev = max(dev, d)
            groups[A] = out
        return groups, at, dev

    def invariant(self, card, stab):
        """whether card's strategies (its file, as read) are unchanged entry by entry by each (card map, hand map)
        in stab: every node, every river card"""
        import cupy
        if self.card != card or self.groups.get("src") is None:
            self._load(card)
        if self.cm is not None:
            return False
        for cm, hm in stab:
            dhm = cupy.asarray(hm)
            for A, G in self.groups.items():
                if A == "src":
                    continue
                perm = np.arange(len(G))
                for node, (a, row) in self.at.items():
                    if a == A and self.depth[node] == 2:
                        perm[row:row + 52] = row + cm
                if not bool((G[cupy.asarray(perm)][..., dhm] == G).all()):
                    return False
        return True

    def rows(self, lv, ro):
        """[n, N, A, H] for the decision nodes of level lv on the rows of ro"""
        import cupy
        N, H, Am = len(ro), self.g.H, lv.K.shape[1]
        out = cupy.zeros((len(lv.nodes), N, Am, H))
        if lv.nodes[0].depth == 0:
            for j, n in enumerate(lv.nodes):
                out[j, :, :len(n.kids)] = cupy.asarray(strategy_rows(self.g.strat[n.id], ro.dealt))
            return out
        first = ro.dealt[:, 0]
        assert (first == first[0]).all(), "one first card at a time"
        if self.card != int(first[0]) or self.groups.get("src") is None:
            self._load(int(first[0]))
        later = ro.dealt[:, 1:]
        if self.cm is not None:
            later = self.cm[later]
        by_a = {}
        for j, n in enumerate(lv.nodes):
            A, row = self.at[n.id]
            r = row + (_flat(later[:, :n.depth - 1]) if n.depth > 1 else np.zeros(N, np.int64))
            by_a.setdefault(A, ([], []))
            by_a[A][0].append(j)
            by_a[A][1].append(r)
        for A, (js, rs) in by_a.items():
            g = self.groups[A][cupy.asarray(np.stack(rs))]            # [n_A, N, A, H]
            if self.hm is not None:
                g = g[..., cupy.asarray(self.hm)]
            out[cupy.asarray(js), :, :A] = g
        return out


_COPY = {}


def _copy_bytes(raw, buf, seg):
    """buf gets, for each (byte offset in raw, byte offset in buf, byte count), those bytes out of raw: one thread
    block per segment, copied byte by byte (offsets in a zip needn't be aligned)"""
    import cupy
    if "k" not in _COPY:
        _COPY["k"] = cupy.RawKernel(r'''
extern "C" __global__ void copy_bytes(const unsigned char *raw, unsigned char *buf, const long long *seg) {
  const long long src = seg[3 * blockIdx.x], dst = seg[3 * blockIdx.x + 1], nb = seg[3 * blockIdx.x + 2];
  for (long long b = threadIdx.x; b < nb; b += blockDim.x) buf[dst + b] = raw[src + b];
}''', "copy_bytes")
    _COPY["k"]((len(seg),), (256,), (raw, buf, cupy.asarray(seg.reshape(-1))))


def _normalize(x):
    """x [rows, A, H] float64 on the GPU -> (rows normalized like walk.strategy_rows, whether any entry isn't finite
    or is below -1e-12, the largest |row sum - 1| over rows with a positive sum), in one pass"""
    import cupy
    if "n" not in _COPY:
        _COPY["n"] = cupy.RawKernel(r'''
extern "C" __global__ void normalize(const double *x, double *out, const long long rows, const int A, const int H,
                                     unsigned long long *flag) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * H) return;
  const long long r = i / H, h = i - r * H;
  const double *p = x + r * A * H + h;
  double *o = out + r * A * H + h;
  double t = 0.0;
  bool bad = false;
  for (int a = 0; a < A; a++) {
    double v = p[(long long)a * H];
    if (!isfinite(v) || v < -1e-12) bad = true;
    t += v > 0.0 ? v : 0.0;
  }
  if (bad) atomicOr(flag, 1ull);
  if (t > 0.0) {
    for (int a = 0; a < A; a++) { double v = p[(long long)a * H]; o[(long long)a * H] = (v > 0.0 ? v : 0.0) / t; }
    double d = fabs(t - 1.0);                           // non-negative: its bits order like the number
    atomicMax(flag + 1, (unsigned long long)__double_as_longlong(d));
  } else {
    for (int a = 0; a < A; a++) o[(long long)a * H] = 1.0 / A;
  }
}''', "normalize")
    rows, A, H = x.shape
    out = cupy.empty_like(x)
    flag = cupy.zeros(2, np.uint64)
    n = rows * H
    if n:
        _COPY["n"]((-(-n // 256),), (256,), (x, out, np.int64(rows), np.int32(A), np.int32(H), flag))
    f = flag.get()
    return out, bool(f[0]), float(np.array([f[1]], np.uint64).view(np.float64)[0])


def _flat(cards):
    """row index into a [52] * d block for dealt cards [N, d]"""
    out = np.zeros(len(cards), np.int64)
    for j in range(cards.shape[1]):
        out = out * 52 + cards[:, j]
    return out
