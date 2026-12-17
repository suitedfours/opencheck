"""The boards a spot reaches: one row per sequence of dealt cards.

A suit permutation that maps the board onto itself and leaves the ranges and every strategy unchanged (checked
exactly, entry by entry) maps each runout's values onto another's with the hands relabeled. So only one runout
per class is walked and the rest are read off it: suit isomorphism, as in Waugh, "A Fast and Optimal Hand
Isomorphism Algorithm" (2013), applied to the deal sequence.
"""
import itertools

import numpy as np

from .cards import COMBOS, combo_id
from .evaluator import strength
from .showdown import Classes, Ranked

SUIT_PERMS = [np.array([c // 4 * 4 + perm[c % 4] for c in range(52)]) for perm in itertools.permutations(range(4))]


def river_strengths(board, hl, xp):
    """[52, 52, H]: each hand's strength on the flop board plus cards t and r (t != r, both off the board; anything
    elsewhere), worked out in one pass on the array module xp"""
    free = [c for c in range(52) if c not in board]
    tr = np.array([(t, r) for t in free for r in free if t < r])
    five = np.concatenate([np.broadcast_to(board, (len(tr), 3)), tr], 1)
    out = np.zeros((52, 52, hl.n), np.int64)
    step = max(1, 2 ** 22 // hl.n)
    for lo in range(0, len(tr), step):
        f = five[lo:lo + step]
        seven = np.concatenate([np.broadcast_to(hl.hc, (len(f), hl.n, 2)), np.broadcast_to(f[:, None], (len(f), hl.n, 5))], 2)
        s = strength(xp.asarray(seven), xp)
        s = s.get() if hasattr(s, "get") else s
        t, r = tr[lo:lo + step, 0], tr[lo:lo + step, 1]
        out[t, r] = s
        out[r, t] = s
    return out


def hand_map(cmap, hands):
    """card map -> index map on the hand list (None if it maps some hand outside the list)"""
    pos = {int(h): i for i, h in enumerate(hands)}
    out = [pos.get(combo_id(cmap[a], cmap[b])) for a, b in COMBOS[hands]]
    return None if None in out else np.array(out)


class Symmetry:
    """the suit permutations a spot is invariant under, as card maps and hand index maps"""

    def __init__(self, cmaps, hmaps):
        self.cmaps, self.hmaps = cmaps, hmaps

    @classmethod
    def trivial(cls, H):
        return cls([SUIT_PERMS[0]], [np.arange(H)])

    def __len__(self):
        return len(self.cmaps)

    @classmethod
    def find(cls, game):
        """suit permutations that fix the board and leave the ranges, the hand list and every strategy unchanged"""
        board, H = sorted(game.board), game.H
        cmaps, hmaps = [SUIT_PERMS[0]], [np.arange(H)]
        nodes = list(game.decisions())
        for cm in SUIT_PERMS[1:]:
            if sorted(cm[game.board]) != board:
                continue
            hm = hand_map(cm, game.hands)
            if hm is None or not (game.r0[:, hm] == game.r0).all():
                continue
            if all(_invariant(game.strat[n.id], n.groups, game.board, cm, hm) for n in nodes):
                cmaps.append(cm)
                hmaps.append(hm)
        return cls(cmaps, hmaps)


def sequences(board, groups):
    """every dealt-card sequence after deals of these sizes, each group's cards in increasing order: [n, sum]"""
    seqs = np.zeros((1, 0), dtype=np.int64)
    for m in groups:
        out = []
        for seq in seqs:
            free = np.setdiff1d(np.arange(52), np.concatenate([board, seq]).astype(np.int64))
            sub = np.array(list(itertools.combinations(free, m)), dtype=np.int64)
            out.append(np.concatenate([np.broadcast_to(seq, (len(sub), len(seq))), sub], 1))
        seqs = np.concatenate(out)
    return seqs


def canonical_order(seqs, groups):
    """sort each group's cards, in place"""
    at = 0
    for m in groups:
        seqs[:, at:at + m] = np.sort(seqs[:, at:at + m], 1)
        at += m
    return seqs


def _invariant(a, groups, board, cm, hm):
    """a [52]*depth + [A, H] equals itself with the cards mapped by cm and the hands by hm, on every real runout"""
    if not groups:
        return bool((a[:, hm] == a).all())
    seqs = sequences(board, groups)
    for chunk in np.array_split(seqs, max(1, len(seqs) // 256)):
        mapped = canonical_order(cm[chunk], groups)
        if not (a[tuple(mapped.T)][..., hm] == a[tuple(chunk.T)]).all():
            return False
    return True


GPU_HANDS = 2 ** 14           # hand strengths of at least this many (board, hand) pairs are worked out on the GPU
ROW_BUDGET = 2 ** 28          # bytes of per-row showdown tables per chunk of runouts
TABLES = 12                   # float64 or int64 arrays the heads-up showdown keeps per hand and runout


class Runouts:
    """rows of dealt-card sequences after the same deals; groups: how many cards each deal put out"""

    def __init__(self, board, dealt, groups, hl, sym):
        self.board, self.dealt, self.groups, self.hl, self.sym = list(board), dealt, groups, hl, sym
        self.hc = hl.hc
        self.ncards = len(self.board) + dealt.shape[1]
        on = np.zeros((len(dealt), 52), bool)
        on[:, self.board] = True
        on[np.arange(len(dealt))[:, None], dealt] = True
        self.on = on
        self.live = ~(on[:, self.hc[:, 0]] | on[:, self.hc[:, 1]])           # [N, H]
        self._next, self._s, self._ranked, self._classes, self._levels = {}, None, None, None, None

    def __len__(self):
        return len(self.dealt)

    def strength(self, n=None):
        pre = getattr(self.hl, "rivers", None)              # every river of a flop, worked out at once (walk4)
        if self._s is None and pre is not None and pre[0] == tuple(self.board) and self.dealt.shape[1] == 2:
            self._s = np.where(self.live, pre[1][self.dealt[:, 0], self.dealt[:, 1]], -1)
        if self._s is None:
            N, H = len(self), self.hl.n
            board = np.concatenate([np.broadcast_to(self.board, (N, len(self.board))), self.dealt], 1)
            seven = np.concatenate([np.broadcast_to(self.hc, (N, H, 2)), np.broadcast_to(board[:, None], (N, H, 5))], 2)
            from .four import xp
            if xp is not np and N * H >= GPU_HANDS:          # the same integers, worked out on the GPU
                s = strength(xp.asarray(seven), xp).get()
            else:
                s = strength(seven)
            self._s = np.where(self.live, s, -1)
        return self._s if n is None else self._s[n]

    def ranked(self, xp=np):
        """the heads-up showdown's index arrays, on the array module xp"""
        if self._ranked is None or self._ranked[0] is not xp:
            self._ranked = (xp, Ranked(xp.asarray(self.strength()), self.hc, xp))
        return self._ranked[1]

    def levels(self):
        """the 4-player showdown's strength order, by level"""
        if self._levels is None:
            from .four import Levels
            self._levels = Levels(self.strength())
        return self._levels

    def classes(self):
        """the 3-player showdown's per-board tables, in batches of rows"""
        if self._classes is None:
            self._classes = Classes.batches(self.strength(), self.hl)
        return self._classes

    def stabilizer(self, i):
        """indices of the permutations that map row i's runout onto itself"""
        seq, out = self.dealt[i], []
        for j, cm in enumerate(self.sym.cmaps):
            if (canonical_order(cm[seq][None].copy(), self.groups)[0] == seq).all():
                out.append(j)
        return tuple(out)

    def next(self, m=1):
        """the rows after m more cards come out together, and how to sum their values back onto these rows"""
        if m not in self._next:
            self._next[m] = Deal(self, m)
        return self._next[m]


class Deal:
    """the children of every row of a Runouts: one per class of m-card sets under the permutations that fix the row.
    A class stands for `orbit` sets. Summing the children back, each parent adds its children's values times their
    orbit sizes, then averages that over its own permutations, each read through the hand relabeling."""

    def __init__(self, ro, m):
        sym, N = ro.sym, len(ro)
        self.ro, self.m = ro, m
        self.unseen = 52 - ro.ncards              # cards the next ones come from, before the players' hands
        dealt, parent, orbit, self.stab = [], [], [], []
        for i in range(N):
            fix = ro.stabilizer(i)
            self.stab.append(fix)
            sub = np.array(list(itertools.combinations(np.nonzero(~ro.on[i])[0], m)), dtype=np.int64)
            keep, size = _classes(sub, [sym.cmaps[j] for j in fix])
            dealt.append(np.concatenate([np.broadcast_to(ro.dealt[i], (len(keep), ro.dealt.shape[1])), sub[keep]], 1))
            parent.append(np.full(len(keep), i))
            orbit.append(size)
        self.dealt = np.concatenate(dealt)
        self.parent = np.concatenate(parent)
        self.orbit = np.concatenate(orbit).astype(np.float64)
        self.groups = ro.groups + (m,)
        rows = max(1, ROW_BUDGET // (ro.hl.n * 8 * TABLES + ro.hl.row_bytes))
        self.cuts = list(range(0, len(self.dealt), rows)) + [len(self.dealt)]
        self._child, self._strengths = None, {}
        self.symmetric = not all(len(s) == 1 for s in self.stab)
        if self.symmetric:
            self.inv = np.stack([np.argsort(h) for h in sym.hmaps])

    def __len__(self):
        return len(self.dealt)

    def chunks(self):
        """(child Runouts, row slice) in pieces small enough for the showdown tables; one piece is kept"""
        if len(self.cuts) == 2:
            if self._child is None:
                self._child = self.make(slice(None))
            yield self._child, slice(None)
            return
        for lo, hi in zip(self.cuts[:-1], self.cuts[1:]):
            child = self.make(slice(lo, hi))
            child._s = self._strengths.get(lo)          # hand strengths are kept for every piece: they're small
            yield child, slice(lo, hi)
            if child._s is not None:
                self._strengths[lo] = child._s

    def make(self, sl):
        ro = self.ro
        return Runouts(ro.board, self.dealt[sl], self.groups, ro.hl, ro.sym)

    def add(self, acc, v, sl):
        """acc [N, k, H] += child values v on rows sl, times their orbit sizes"""
        par = self.parent[sl]
        starts = np.flatnonzero(np.diff(par, prepend=-1))
        acc[par[starts]] += np.add.reduceat(v * self.orbit[sl, None, None] if self.symmetric else v, starts, axis=0)

    def symmetrize(self, acc):
        if not self.symmetric:
            return acc
        out = np.empty_like(acc)
        for fix in set(self.stab):
            rows = np.array([i for i, s in enumerate(self.stab) if s == fix])
            out[rows] = sum(acc[rows][:, :, self.inv[j]] for j in fix) / len(fix)
        return out


def _classes(sub, cmaps):
    """sub [C, m] card sets, sorted; cmaps: a group of card maps -> (indices of one set per class, class sizes)"""
    bit = np.int64(1) << np.arange(52, dtype=np.int64)
    keys = []
    for lo in range(0, len(sub), 1 << 18):
        part = sub[lo:lo + (1 << 18)]
        keys.append(np.stack([bit[cm[part]].sum(1) for cm in cmaps]))
    keys = np.concatenate(keys, 1)                                       # [|group|, C]: each image as a bit set
    own = keys[0]
    rep = own == keys.min(0)
    k = np.sort(keys[:, rep], 0)
    size = 1 + (k[1:] != k[:-1]).sum(0)
    return np.nonzero(rep)[0], size
