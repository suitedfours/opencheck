"""Load a strategy file, rebuild the game from its own rules, and measure each player's exact best-response gain.

The walk is written here from the poker rules: chips per player are recomputed from the action strings (a call
matches the largest street amount, capped by the stack; bets and raises name the street total), every line is
checked against the rules (who may fold, check, call, bet; when a street must end), and terminal payoffs come from
the pot this module builds, not from anything in the file. All arithmetic is float64.
"""
import itertools
import json
import os

import numpy as np

from .cards import COMBOS, NCOMBO, HandList, cards as parse_cards, parse_range
from .runouts import SUIT_PERMS, Symmetry, hand_map
from .showdown import Payout
from .walk import Walk

EPS = 1e-9


def side_pots(total, ins, dead):
    """[(players who can win it, chips)]: the main pot with the dead money, then a side pot for each higher all-in"""
    levels = sorted({round(total[q], 9) for q in ins})
    pots, prev = [], 0.0
    for level in levels:
        chips = sum(min(t, level) - min(t, prev) for t in total)
        pots.append((tuple(q for q in ins if total[q] >= level - EPS), chips))
        prev = level
    pots[0] = (pots[0][0], pots[0][1] + dead)
    pots[-1] = (pots[-1][0], pots[-1][1] + sum(max(0.0, t - prev) for t in total))
    return pots


class FormatError(Exception):
    pass


class Node:
    __slots__ = ("kind", "player", "acts", "kids", "id", "depth", "pay", "child")


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise FormatError(f"not a number: {x!r}")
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
        try:
            self.board = parse_cards(g["board"])
        except ValueError as e:
            raise FormatError(f"board: {e}")
        if len(self.board) not in (3, 4, 5) or len(set(self.board)) != len(self.board):
            raise FormatError("board: 3, 4 or 5 different cards")
        self.pot = _num(g["pot"])
        if self.pot <= 0:
            raise FormatError("pot must be more than 0")
        self.dead = _num(g.get("dead", 0.0))
        self.contrib0 = np.array([_num(x) for x in g["contrib"]]) if "contrib" in g else np.full(k, (self.pot - self.dead) / k)
        if len(self.contrib0) != k or abs(self.contrib0.sum() + self.dead - self.pot) > EPS * max(1, self.pot):
            raise FormatError("contrib + dead must add up to pot")
        if ("stack" in g) == ("stacks" in g):
            raise FormatError("give stack (the same for everyone) or stacks (one per player)")
        self.stacks = np.array([_num(x) for x in g["stacks"]]) if "stacks" in g else np.full(k, _num(g["stack"]))
        if len(self.stacks) != k:
            raise FormatError("stacks: one per player")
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
        self.hl = HandList(self.hands)
        self.r0 = self.r0full[:, self.hands]
        self.hc = COMBOS[self.hands]
        self.ndec = 0
        self.root = self._build(doc["tree"])
        self._load_strategy(doc, base_dir, arrays)
        self.symmetry = self._symmetry()

    # ---- tree, rebuilt and checked against the rules ----
    def _build(self, tree):
        k = self.k
        state = dict(active=[True] * k, street=[0.0] * k, total=list(self.contrib0), acted=[False] * k,
                     nboard=len(self.board), ndeal=0, last=-1)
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

    def _to_act(self, s):
        """the next player after the last one to act who is still in, has chips, and hasn't matched the bet"""
        cur = max(s["street"][q] for q in range(self.k) if s["active"][q])
        for i in range(1, self.k + 1):
            q = (s["last"] + i) % self.k
            if s["active"][q] and not self._allin(s, q) and (not s["acted"][q] or s["street"][q] < cur - EPS):
                return q

    def _allin(self, s, q):
        return s["total"][q] - self.contrib0[q] >= self.stacks[q] - EPS

    def _node(self, t, s, path):
        n = Node()
        n.depth = s["ndeal"]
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
            if p != self._to_act(s):
                raise FormatError(f"{path}: player {p} acts, but it's player {self._to_act(s)}'s turn")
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
                kind = parts[0].lower() if parts else ""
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
                    if len(parts) != (1 if kind == "allin" else 2):
                        raise FormatError(f"{path}: {a!r} should be like 'bet 7.5', 'raise 20' or 'allin'")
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
                s2["last"] = p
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
            s2["last"] = -1
            s2["nboard"] += 1
            s2["ndeal"] += 1
            n.kind = "deal"
            n.child = self._node(t["deal"], s2, f"{path}/deal")
            return n
        if not self._closed(s):
            raise FormatError(f"{path}: the hand ends before the betting is over")
        if len(ins) >= 2 and s["nboard"] < 5:
            raise FormatError(f"{path}: showdown before the river (an all-in needs its cards dealt)")
        top = max(s["total"][q] for q in ins)
        short = [q for q in ins if s["total"][q] < top - EPS and not self._allin(s, q)]
        if len(ins) >= 2 and short:
            raise FormatError(f"{path}: player {short[0]} has fewer chips in than the others but isn't all-in")
        n.kind = "end"
        n.pay = Payout(np.array(s["active"]), np.array(s["total"]), side_pots(s["total"], ins, self.dead))
        return n

    # ---- strategies ----
    def _load_strategy(self, doc, base_dir, arrays=None):
        if arrays is not None:
            src = arrays
        elif "strategy_file" in doc:
            z = np.load(os.path.join(base_dir, doc["strategy_file"]), allow_pickle=False)
            src = {int(key[1:]): z[key] for key in z.files if key.startswith("s")}
        else:
            src = {int(key): np.asarray(v, dtype=np.float64) for key, v in doc["strategy"].items()}
        self.strat = {}
        self.sum_dev = 0.0
        self._attach(self.root, src)
        missing = [i for i in range(self.ndec) if i not in self.strat]
        if missing:
            raise FormatError(f"no strategy for decision nodes {missing[:10]}")

    def _attach(self, n, src):
        if n.kind == "deal":
            self._attach(n.child, src)
        if n.kind != "dec":
            return
        for c in n.kids:
            self._attach(c, src)
        if n.id not in src:
            return
        a = np.asarray(src[n.id], dtype=np.float64)
        want = (52,) * n.depth + (len(n.acts), self.H)
        if a.shape != want:
            raise FormatError(f"strategy for node {n.id}: shape {a.shape}, want {want}")
        for block in (a if n.depth else [a]):              # one leading card at a time: no full-size temporaries
            if not np.isfinite(block).all():
                raise FormatError(f"strategy for node {n.id}: not a finite number")
            if (block < -1e-12).any():
                raise FormatError(f"strategy for node {n.id}: negative probability")
            tot = np.maximum(block, 0.0).sum(-2)
            if (tot > 0).any():
                self.sum_dev = max(self.sum_dev, float(np.abs(tot[tot > 0] - 1.0).max()))
        self.strat[n.id] = a

    def _symmetry(self):
        """suit permutations that fix the board and leave the ranges, the hand list and every strategy unchanged"""
        if not self._has_deal(self.root):
            return Symmetry.trivial(self.H)
        board = sorted(self.board)
        cmaps, hmaps = [SUIT_PERMS[0]], [np.arange(self.H)]
        for cm in SUIT_PERMS[1:]:
            if sorted(cm[self.board]) != board:
                continue
            hm = hand_map(cm, self.hands)
            if hm is None or not (self.r0[:, hm] == self.r0).all():
                continue
            if all(self._invariant(n, cm, hm) for n in self._decisions(self.root)):
                cmaps.append(cm)
                hmaps.append(hm)
        return Symmetry(cmaps, hmaps)

    def _invariant(self, n, cm, hm):
        a = self.strat[n.id]
        if n.depth == 0:
            return bool((a[:, hm] == a).all())
        free = np.setdiff1d(np.arange(52), self.board)
        seqs = np.array([x for x in itertools.permutations(free, n.depth)]) if n.depth > 1 else free[:, None]
        for chunk in np.array_split(seqs, max(1, len(seqs) // 256)):
            if not (a[tuple(cm[chunk].T)][..., hm] == a[tuple(chunk.T)]).all():
                return False
        return True

    def _has_deal(self, n):
        if n.kind == "deal":
            return True
        return n.kind == "dec" and any(self._has_deal(c) for c in n.kids)

    def _decisions(self, n):
        if n.kind == "deal":
            yield from self._decisions(n.child)
        elif n.kind == "dec":
            yield n
            for c in n.kids:
                yield from self._decisions(c)

    # ---- the measurement ----
    def check(self):
        w = Walk(self)
        Z = w.total_weight()
        # Z comes out of inclusion-exclusion, so "no possible deal" shows up as rounding noise around 0: compare it
        # with the weight before card removal (the product of the range totals)
        scale = float(np.prod((w.reach()[0]).sum(1)))
        if not Z > 1e-12 * scale:
            raise FormatError("no deal where every player holds a hand from their range")
        ev, br = w.run()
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
