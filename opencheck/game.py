"""Load a strategy file, rebuild the game from its own rules, and measure each player's exact best-response gain.

The walk is written here from the poker rules: chips per player are recomputed from the action strings (a call
matches the largest street amount, capped by the stack; bets and raises name the street total), every line is
checked against the rules (who may fold, check, call, bet; when a street must end), and terminal payoffs come from
the pot this module builds, not from anything in the file. All arithmetic is float64.
"""
import json
import os

import numpy as np

from .cards import COMBOS, NCOMBO, cards as parse_cards, parse_range
from .showdown import Board, values, weight_total

EPS = 1e-9


class FormatError(Exception):
    pass


class Node:
    __slots__ = ("kind", "player", "acts", "kids", "id", "active", "contrib", "nboard", "child")


def _num(x):
    v = float(x)
    if not np.isfinite(v):
        raise FormatError(f"not a finite number: {x!r}")
    return v


class Game:
    def __init__(self, doc, base_dir=".", arrays=None):
        """arrays: {node id: strategy array}, in place of the document's strategy (for callers holding big
        strategies in memory)"""
        if doc.get("format") != "opencheck/1":
            raise FormatError("format must be 'opencheck/1'")
        g = doc["game"]
        self.k = k = int(g["players"])
        if not 2 <= k <= 6:
            raise FormatError("2 to 6 players")
        self.board = parse_cards(g["board"])
        if len(self.board) not in (3, 4, 5) or len(set(self.board)) != len(self.board):
            raise FormatError("board: 3, 4 or 5 different cards")
        self.pot = _num(g["pot"])
        self.dead = _num(g.get("dead", 0.0))
        self.contrib0 = np.array([_num(x) for x in g["contrib"]]) if "contrib" in g else np.full(k, (self.pot - self.dead) / k)
        if len(self.contrib0) != k or abs(self.contrib0.sum() + self.dead - self.pot) > EPS * max(1, self.pot):
            raise FormatError("contrib + dead must add up to pot")
        st = g.get("stacks", g.get("stack"))
        self.stacks = np.array([_num(x) for x in st]) if isinstance(st, (list, tuple)) else np.full(k, _num(st))
        self.bb = _num(g.get("bb", 1.0))
        if len(g["ranges"]) != k:
            raise FormatError("one range per player")
        try:
            self.r0full = np.stack([parse_range(r) for r in g["ranges"]])      # [k, 1326]
        except ValueError as e:
            raise FormatError(f"ranges: {e}")
        on = set(self.board)
        live = np.array([a not in on and b not in on for a, b in COMBOS])
        self.r0full = self.r0full * live
        if "hands" in doc:
            self.hands = np.array([int(h) for h in doc["hands"]], dtype=np.int64)
            if len(set(self.hands.tolist())) != len(self.hands):
                raise FormatError("hands: repeated combo")
            missing = np.nonzero((self.r0full.sum(0) > 0) & ~np.isin(np.arange(NCOMBO), self.hands))[0]
            if len(missing):
                raise FormatError(f"{len(missing)} combos in a range have no strategy column")
        else:
            self.hands = np.nonzero(self.r0full.sum(0) > 0)[0]
        self.H = len(self.hands)
        self.r0 = self.r0full[:, self.hands]
        self.hc = COMBOS[self.hands]
        self.ndec = 0
        self.root = self._build(doc["tree"])
        self._load_strategy(doc, base_dir, arrays)

    # ---- tree, rebuilt and checked against the rules ----
    def _build(self, tree):
        k = self.k
        state = dict(active=[True] * k, street=[0.0] * k, total=list(self.contrib0), acted=[False] * k,
                     nboard=len(self.board), ndeal=0)
        return self._node(tree, state, "root")

    def _closed(self, s):
        ins = [q for q in range(self.k) if s["active"][q]]
        if len(ins) == 1:
            return True
        cur = max(s["street"][q] for q in ins)
        live = [q for q in ins if not self._allin(s, q)]
        if len(live) <= 1 and all(s["street"][q] >= cur - EPS for q in live):
            return True        # nobody left to bet against: no more decisions this hand
        for q in live:
            if not s["acted"][q] or s["street"][q] < cur - EPS:
                return False
        return True

    def _allin(self, s, q):
        return s["total"][q] - self.contrib0[q] >= self.stacks[q] - EPS

    def _node(self, t, s, path):
        n = Node()
        n.active = list(s["active"])
        n.contrib = np.array(s["total"])
        n.nboard = s["nboard"]
        ins = [q for q in range(self.k) if s["active"][q]]
        if "player" in t:
            p = t["player"]
            if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or not 0 <= p < self.k:
                raise FormatError(f"{path}: player {p!r} isn't one of 0..{self.k - 1}")
            p = int(p)
            if self._closed(s):
                raise FormatError(f"{path}: betting is over here, but the tree has player {p} acting")
            if not s["active"][p] or self._allin(s, p):
                raise FormatError(f"{path}: player {p} can't act (folded or all-in)")
            acts, kids = t["actions"], t["children"]
            if len(acts) != len(kids) or len(acts) < 1:
                raise FormatError(f"{path}: one child per action")
            n.kind, n.player, n.acts, n.kids = "dec", p, [], []
            n.id = self.ndec
            self.ndec += 1
            cur = max(s["street"][q] for q in ins)
            behind = self.stacks[p] - (s["total"][p] - self.contrib0[p])     # chips p still has
            cap = s["street"][p] + behind
            for a, child in zip(acts, kids):
                parts = a.split()
                kind = parts[0].lower()
                s2 = {key: (list(v) if isinstance(v, list) else v) for key, v in s.items()}
                facing = cur > s["street"][p] + EPS
                if kind == "fold":
                    if not facing:
                        raise FormatError(f"{path}: fold when nothing is bet")
                    s2["active"][p] = False
                elif kind == "check":
                    if facing:
                        raise FormatError(f"{path}: check facing a bet")
                elif kind == "call":
                    if not facing:
                        raise FormatError(f"{path}: call with nothing to call")
                    to = min(cur, cap)
                    s2["total"][p] += to - s["street"][p]; s2["street"][p] = to
                elif kind in ("bet", "raise", "allin"):
                    to = cap if kind == "allin" else _num(parts[1])
                    if to > cap + EPS:
                        raise FormatError(f"{path}: {a} is more than player {p}'s stack")
                    if to <= cur + EPS:
                        raise FormatError(f"{path}: {a} doesn't raise the amount to match ({cur:g})")
                    to = min(to, cap)
                    s2["total"][p] += to - s["street"][p]; s2["street"][p] = to
                    s2["acted"] = [False] * self.k
                else:
                    raise FormatError(f"{path}: unknown action {a!r}")
                s2["acted"][p] = True
                n.acts.append(a)
                n.kids.append(self._node(child, s2, f"{path}/{a}"))
            return n
        if "deal" in t:
            if not self._closed(s):
                raise FormatError(f"{path}: a card is dealt before the betting is over")
            if s["nboard"] >= 5:
                raise FormatError(f"{path}: no card left to deal")
            if len(ins) < 2:
                raise FormatError(f"{path}: a card is dealt after everyone else folded")
            s2 = {key: (list(v) if isinstance(v, list) else v) for key, v in s.items()}
            s2["street"] = [0.0] * self.k
            s2["acted"] = [False] * self.k
            s2["nboard"] += 1
            s2["ndeal"] += 1
            n.kind = "deal"
            n.child = self._node(t["deal"], s2, f"{path}/deal")
            return n
        if not self._closed(s):
            raise FormatError(f"{path}: the hand ends before the betting is over")
        if len(ins) >= 2 and s["nboard"] < 5:
            raise FormatError(f"{path}: showdown before the river (an all-in needs its cards dealt)")
        if len(ins) >= 2 and len({round(s['total'][q], 9) for q in ins}) > 1:
            # an uncalled part of a bet goes back; with equal stacks this never happens
            raise FormatError(f"{path}: players still in have different chips in (side pots aren't supported)")
        n.kind = "end"
        return n

    # ---- strategies ----
    def _load_strategy(self, doc, base_dir, arrays=None):
        self.strat = {}
        if arrays is not None:
            src = arrays
        elif "strategy_file" in doc:
            z = np.load(os.path.join(base_dir, doc["strategy_file"]))
            src = {int(key[1:]): z[key] for key in z.files if key.startswith("s")}
        else:
            src = {int(key): np.asarray(v, dtype=np.float64) for key, v in doc["strategy"].items()}
        self.sum_dev = 0.0
        self._attach(self.root, src, 0)
        missing = [i for i in range(self.ndec) if i not in self.strat]
        if missing:
            raise FormatError(f"no strategy for decision nodes {missing[:10]}")

    def _attach(self, n, src, depth):
        if n.kind == "dec":
            if n.id not in src:
                return
            a = np.asarray(src[n.id], dtype=np.float64)
            want = tuple([52] * depth) + (len(n.acts), self.H)
            if a.shape != want:
                raise FormatError(f"strategy for node {n.id}: shape {a.shape}, want {want}")
            if not np.isfinite(a).all():
                raise FormatError(f"strategy for node {n.id}: not a finite number")
            if (a < -1e-12).any():
                raise FormatError(f"strategy for node {n.id}: negative probability")
            a = np.maximum(a, 0.0)
            tot = a.sum(-2, keepdims=True)
            # rows that sum to 0 (hands that never get here) play uniformly; the rest are normalized
            self.sum_dev = max(self.sum_dev, float(np.abs(np.where(tot > 0, tot, 1.0) - 1.0).max()))
            self.strat[n.id] = np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 1.0 / len(n.acts))
            for c in n.kids:
                self._attach(c, src, depth)
        elif n.kind == "deal":
            self._attach(n.child, src, depth + 1)

    # ---- the measurement ----
    def solve_values(self):
        """one walk: (ev [k, H], br [k, H]) at the root, unnormalized counterfactual values"""
        bd = self._board(tuple())
        R = self.r0 * bd.live
        return self._walk(self.root, tuple(), R)

    def _board(self, dealt):
        key = dealt
        if not hasattr(self, "_bcache"):
            self._bcache = {}
        if key not in self._bcache:
            if len(self._bcache) > 4096:
                self._bcache.clear()
            self._bcache[key] = Board(self.board + list(dealt), self.hands)
        return self._bcache[key]

    def _walk(self, n, dealt, R):
        k = self.k
        if n.kind == "end":
            bd = self._board(dealt)
            hl = (self.r0 > 0) & bd.live[None, :]
            pot_total = float(n.contrib.sum() + self.dead)
            v = values(bd, R, hl, np.array(n.active), n.contrib, pot_total)
            return v, v
        if n.kind == "deal":
            bd = self._board(dealt)
            nrem = 52 - len(bd.board) - 2 * k
            ev = np.zeros_like(R); br = np.zeros_like(R)
            for c in range(52):
                if c in bd.board:
                    continue
                keep = ~((self.hc[:, 0] == c) | (self.hc[:, 1] == c))
                e, b = self._walk(n.child, dealt + (c,), R * keep)
                ev += e * keep; br += b * keep
            return ev / nrem, br / nrem
        p = n.player
        sig = self.strat[n.id]
        for c in dealt:
            sig = sig[c]
        ev = np.zeros_like(R); br = np.zeros_like(R)
        brp = None
        for a, child in enumerate(n.kids):
            Ra = R.copy()
            Ra[p] = R[p] * sig[a]
            e, b = self._walk(child, dealt, Ra)
            for q in range(k):
                if q == p:
                    ev[q] += sig[a] * e[q]
                else:
                    ev[q] += e[q]
                    br[q] += b[q]
            brp = b[p] if brp is None else np.maximum(brp, b[p])
        br[p] = brp
        return ev, br

    def check(self):
        bd = self._board(tuple())
        R = self.r0 * bd.live
        Z = float((R[0] * weight_total(bd, R, 0, R[0] > 0)).sum())
        # Z comes out of inclusion-exclusion, so "no possible deal" shows up as rounding noise around 0: compare it
        # with the weight before card removal (the product of the range totals)
        scale = float(np.prod(R.sum(1)))
        if not Z > 1e-12 * scale:
            raise FormatError("no deal where every player holds a hand from their range")
        ev, br = self.solve_values()
        EV = (self.r0 * ev).sum(1) / Z
        BR = (self.r0 * br).sum(1) / Z
        gain = BR - EV
        return dict(players=self.k, Z=Z, ev=EV.tolist(), br=BR.tolist(), gain_chips=gain.tolist(),
                    gain_pct_pot=(gain / self.pot * 100).tolist(), gain_bb=(gain / self.bb).tolist(),
                    max_pct_pot=float((gain / self.pot * 100).max()), mean_pct_pot=float((gain / self.pot * 100).mean()),
                    zero_sum_check=float(EV.sum()), strategy_sum_dev=self.sum_dev, decision_nodes=self.ndec,
                    hands=self.H)


def load(path):
    with open(path) as f:
        doc = json.load(f)
    return Game(doc, os.path.dirname(os.path.abspath(path))), doc
