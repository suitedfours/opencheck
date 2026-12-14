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
from .showdown import Ranked

SUIT_PERMS = [np.array([c // 4 * 4 + perm[c % 4] for c in range(52)]) for perm in itertools.permutations(range(4))]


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
            if all(_invariant(game.strat[n.id], n.depth, game.board, cm, hm) for n in nodes):
                cmaps.append(cm)
                hmaps.append(hm)
        return cls(cmaps, hmaps)


def _invariant(a, depth, board, cm, hm):
    """a [52]*depth + [A, H] equals itself with the cards mapped by cm and the hands by hm, on every real runout"""
    if depth == 0:
        return bool((a[:, hm] == a).all())
    free = np.setdiff1d(np.arange(52), board)
    seqs = np.array(list(itertools.permutations(free, depth)))
    for chunk in np.array_split(seqs, max(1, len(seqs) // 256)):
        if not (a[tuple(cm[chunk].T)][..., hm] == a[tuple(chunk.T)]).all():
            return False
    return True


class Runouts:
    """rows of dealt-card sequences after the same number of deals"""

    def __init__(self, board, dealt, hl, sym):
        self.board, self.dealt, self.hl, self.sym = list(board), dealt, hl, sym
        self.hc = hl.hc
        self.ncards = len(self.board) + dealt.shape[1]
        on = np.zeros((len(dealt), 52), bool)
        on[:, self.board] = True
        on[np.arange(len(dealt))[:, None], dealt] = True
        self.on = on
        self.live = ~(on[:, self.hc[:, 0]] | on[:, self.hc[:, 1]])           # [N, H]
        self._next = self._s = self._ranked = None

    def __len__(self):
        return len(self.dealt)

    def strength(self, n=None):
        if self._s is None:
            N, H = len(self), self.hl.n
            board = np.concatenate([np.broadcast_to(self.board, (N, len(self.board))), self.dealt], 1)
            seven = np.concatenate([np.broadcast_to(self.hc, (N, H, 2)), np.broadcast_to(board[:, None], (N, H, 5))], 2)
            self._s = np.where(self.live, strength(seven), -1)
        return self._s if n is None else self._s[n]

    def ranked(self):
        if self._ranked is None:
            self._ranked = Ranked(self.strength(), self.hc)
        return self._ranked

    def next(self):
        """the rows one card later, and how to sum their values back onto these rows"""
        if self._next is None:
            self._next = Deal(self)
        return self._next


class Deal:
    """children of every row of a Runouts: one per class of next card under the permutations that fix the row"""

    def __init__(self, ro):
        sym, N = ro.sym, len(ro)
        dealt, parent, members = [], [], []          # members: (child row, permutation index), grouped by parent
        for i in range(N):
            prefix = ro.dealt[i]
            fix = [j for j, cm in enumerate(sym.cmaps) if (cm[prefix] == prefix).all()]
            seen = set()
            for c in np.nonzero(~ro.on[i])[0]:
                if c in seen:
                    continue
                row = len(dealt)
                dealt.append(np.append(prefix, c))
                parent.append(i)
                for j in fix:
                    c2 = int(sym.cmaps[j][c])
                    if c2 not in seen:
                        seen.add(c2)
                        members.append((row, j))
        self.child = Runouts(ro.board, np.array(dealt, dtype=np.int64).reshape(len(dealt), -1), ro.hl, sym)
        self.parent = np.array(parent)
        mrow, mperm = np.array(members).T
        self.starts = np.searchsorted(self.parent[mrow], np.arange(N))
        self.mrow = mrow
        self.size = np.bincount(mrow, minlength=len(dealt))   # runouts each child row stands for
        self.trivial = len(sym) == 1
        if not self.trivial:
            inv = np.stack([np.argsort(h) for h in sym.hmaps])
            self.ginv = inv[mperm]                 # values at a member = values at its class row, read through this
        self.unseen = 52 - ro.ncards              # cards the next one comes from, before the players' hands

    def fold(self, v):
        """v [M, k, H] on the child rows -> [N, k, H], summed over every next card"""
        if not self.trivial:
            v = v[self.mrow[:, None, None], np.arange(v.shape[1])[None, :, None], self.ginv[:, None, :]]
        return np.add.reduceat(v, self.starts, axis=0)
