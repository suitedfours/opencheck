"""Strategies stored one file per first dealt card, read as the walk needs them.

A document with "strategy_shards": "DIR" has, in DIR next to it:

  root.npz      s<node> [A, H] for every decision node before the first deal
  <card>.npz    for each first dealt card (e.g. Kh.npz): s<node> for every node after it, its array with the first
                card's axis taken off: [A, H] for a node right after the deal, [52, A, H] one deal later, and so on

float32 or float64. A missing card can borrow a file only through a suit permutation that preserves the
board, the hand list and every player's range weights exactly. The strategy at card c for hand h is the
file's at sigma(c) for sigma(h). Later cards use the same permutation. This describes how the strategy
was stored and makes no assumption about the solver's play.

Every block is checked when it's read (shape, finite, not negative) and its rows' sums count toward the
reported strategy_sum_dev. Spots read this way are walked without suit shortcuts."""
import os

import numpy as np

from .cards import card_str
from .runouts import SUIT_PERMS, hand_map


class ShardError(Exception):
    pass


class Shards:
    def __init__(self, folder, game):
        self.folder, self.g = folder, game
        self.have = {}
        for c in range(52):
            path = os.path.join(folder, card_str(c) + ".npz")
            if os.path.exists(path):
                self.have[c] = path
        if not self.have:
            raise ShardError(f"{folder}: no <card>.npz files")
        self.open, self.maps = {}, {}

    def source(self, c):
        """(file card, card map, hand map) to read card c from"""
        if c not in self.maps:
            if c in self.have:
                self.maps[c] = (c, None, None)
            else:
                board = sorted(self.g.board)
                for cm in SUIT_PERMS[1:]:
                    if sorted(cm[self.g.board]) != board or int(cm[c]) not in self.have:
                        continue
                    hm = hand_map(cm, self.g.hands)
                    # The same hands can have different weights in two off-board suits.
                    if hm is not None and np.array_equal(self.g.r0[:, hm], self.g.r0):
                        self.maps[c] = (int(cm[c]), cm, hm)
                        break
                else:
                    raise ShardError(f"no strategy file for {card_str(c)} and no matching file under a suit swap "
                                     "that preserves the board, hands and range weights")
        return self.maps[c]

    def block(self, node, depth, A, c):
        """node's array after first card c: [52] * (depth - 1) + [A, H], float64, checked"""
        src, cm, hm = self.source(c)
        if src not in self.open:
            self.open[src] = np.load(self.have[src], allow_pickle=False)
        z = self.open[src]
        key = f"s{node}"
        if key not in z.files:
            raise ShardError(f"{card_str(src)}.npz: no strategy for node {node}")
        a = np.asarray(z[key], dtype=np.float64)
        want = (52,) * (depth - 1) + (A, self.g.H)
        if a.shape != want:
            raise ShardError(f"{card_str(src)}.npz node {node}: shape {a.shape}, want {want}")
        if not np.isfinite(a).all() or (a < -1e-12).any():
            raise ShardError(f"{card_str(src)}.npz node {node}: not a finite probability")
        tot = np.maximum(a, 0.0).sum(-2)
        if (tot > 0).any():
            self.g.sum_dev = max(self.g.sum_dev, float(np.abs(tot[tot > 0] - 1.0).max()))
        if cm is not None:
            for ax in range(depth - 1):
                a = np.take(a, cm, axis=ax)
            a = a[..., hm]
        return a


class Lazy:
    """stands in for a node's [52] * depth + [A, H] array: indexing with the dealt cards reads the blocks"""

    def __init__(self, shards, node, depth, A):
        self.s, self.node, self.depth, self.A = shards, node, depth, A
        self.shape = (52,) * depth + (A, shards.g.H)

    def __getitem__(self, idx):
        first = np.asarray(idx[0])
        out = np.empty((len(first), self.A, self.s.g.H))
        for c in np.unique(first):
            rows = first == c
            a = self.s.block(self.node, self.depth, self.A, int(c))
            out[rows] = a[tuple(np.asarray(i)[rows] for i in idx[1:])] if self.depth > 1 else a
        return out


def attach(game, folder):
    """root.npz into game.strat, a Lazy for every node after the first deal"""
    from .game import FormatError
    sh = Shards(folder, game)
    root = os.path.join(folder, "root.npz")
    src = {}
    if os.path.exists(root):
        with np.load(root, allow_pickle=False) as z:
            src = {int(k[1:]): z[k] for k in z.files if k.startswith("s")}
    game.strat, game.sum_dev = {}, 0.0
    for n in game.decisions():
        if n.depth == 0:
            if n.id not in src:
                raise FormatError(f"root.npz: no strategy for node {n.id}")
            game._attach_one(n, src[n.id])
        else:
            game.strat[n.id] = Lazy(sh, n.id, n.depth, len(n.acts))
    return sh
