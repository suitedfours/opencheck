"""Load a strategy file, rebuild the game from its own rules, and measure each player's exact best-response gain.

The walk is written here from the poker rules: chips per player are recomputed from the action strings (a call
matches the largest street amount, capped by the stack; bets and raises name the street total), every line is
checked against the rules (who may fold, check, call, bet; when a street must end), and terminal payoffs come from
the pot this module builds, not from anything in the file. All arithmetic is float64.
"""
import os

import numpy as np

from .cards import COMBOS, NCOMBO, HandList, cards as parse_cards, parse_range
from .runouts import Symmetry
from .schema import errors as schema_errors
from .showdown import Payout

EPS = 1e-9


def side_pots(total, ins, dead):
    """[(players who can win it, chips)]: the main pot, then a side pot for each higher all-in. dead: chips from players
    who folded before this. One number: anyone can win all of it, so it's in the main pot. A list, what each of them
    put in: a player all in for less wins only as much from each of them as he put in himself, like from anyone else"""
    gone = list(dead) if isinstance(dead, (list, tuple)) else []
    total = list(total) + gone
    levels = sorted({round(total[q], 9) for q in ins})
    pots, prev = [], 0.0
    for level in levels:
        chips = sum(min(t, level) - min(t, prev) for t in total)
        pots.append((tuple(q for q in ins if total[q] >= level - EPS), chips))
        prev = level
    pots[0] = (pots[0][0], pots[0][1] + (0.0 if isinstance(dead, (list, tuple)) else dead))
    pots[-1] = (pots[-1][0], pots[-1][1] + sum(max(0.0, t - prev) for t in total))
    return pots


def uncalled(street, active):
    """(seat, chips) of the last bet nobody called, None when it was called: the highest bet of the street less the next highest one,
    whoever made that and whether they have folded since. "Uncalled bets, or bet amounts, are not in the pot. For example, a player bets
    $15, gets raised to $50, and folds. That counts as $30 in the pot, for the $15 bet and called amount" (New Hampshire Lottery, Texas
    Hold'em version 9, Rake Policy). street: what each seat bet on this street"""
    order = sorted(range(len(street)), key=lambda q: -street[q])
    q = order[0]
    over = street[q] - (street[order[1]] if len(order) > 1 else 0.0)
    return (q, over) if over > EPS and active[q] else None


def raked(pots, back, rate, cap):
    """the pots after a share of them goes to the house, no flop no drop being the caller's. "An uncalled final bet shall not be considered part of
    the pot for purposes of calculating the amount of rake", and it is "extracted from a pot and any side pots" (Massachusetts Gaming Commission,
    Rules of Poker, sections 14(d) and 14(b)(1)). So: rate x all the chips but `back`, the ones nobody called, and at most cap a hand (0: no cap);
    every pot gives up the same share of its own chips. The ones nobody called are in the last pot, whose only winner they go back to"""
    whole = [chips - (back if j == len(pots) - 1 else 0.0) for j, (_, chips) in enumerate(pots)]
    P = sum(whole)
    if rate <= 0 or P <= 0:
        return pots
    share = min(rate, cap / P) if cap > 0 else rate
    return [(who, chips - share * w) for (who, chips), w in zip(pots, whole)]


class FormatError(Exception):
    pass


class Node:
    __slots__ = ("kind", "player", "acts", "kids", "id", "depth", "groups", "m", "pay", "child", "path", "total")


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise FormatError(f"not a number: {x!r}")
    if not np.isfinite(v):
        raise FormatError(f"not a finite number: {x!r}")
    return v


class Game:
    def __init__(self, doc, arrays=None, strategies=True):
        """arrays: {node id: strategy array}, in place of the document's strategy (big strategies, or the
        strategy_file an adapter has read). strategies=False reads only the game and tree (for adapters that
        need the hand list and decision nodes)."""
        try:
            problem = schema_errors(doc)
        except RecursionError:
            raise FormatError("the tree is nested too deeply")
        if problem:
            raise FormatError(problem)
        self._read_spot(doc["game"])
        self.sums = bool(doc.get("strategy_sums", False))   # rows are a solver's strategy sums, not normalized
        self.locks = {}                                     # node locks (_load_locks): none unless the file has some
        self.lock_dev, self.lock_entries, self.lock_list = 0.0, 0, []
        self._read_ranges(doc["game"]["ranges"])
        self._read_hands(doc)
        self._read_tree(doc["tree"])
        self.doc_rule = doc.get("off_menu_rule")
        if not strategies:
            return
        if "core_tree" in doc:                  # strategies for a core menu's tree, the rest by off_menu_rule
            from .coremenu import attach
            attach(self, Game(core_doc(doc), arrays=arrays))
            self.symmetry = Symmetry.trivial(self.H)
            return
        self._load_strategy(doc, arrays)
        self._load_locks(doc.get("locks"))
        # a lock need not be suit-symmetric: a locked file is walked runout by runout
        self.symmetry = Symmetry.find(self) if self.ndeal and not self.locks else Symmetry.trivial(self.H)

    # ---- the hand: what a file and a question (question.py) are both read with ----
    def _read_spot(self, g):
        """everything of the game block but the ranges"""
        self.k = k = int(g["players"])
        if not 2 <= k <= 6:
            raise FormatError("2 to 6 players")
        try:
            self.board = parse_cards(g["board"])
        except ValueError as e:
            raise FormatError(f"board: {e}")
        if len(self.board) not in (0, 3, 4, 5) or len(set(self.board)) != len(self.board):
            raise FormatError("board: none (preflop), or 3, 4 or 5 different cards")
        self.pot = _num(g["pot"])
        if self.pot <= 0:
            raise FormatError("pot must be more than 0")
        gone = g.get("dead", 0.0)
        self.deads = [_num(x) for x in gone] if isinstance(gone, list) else None      # what each folded player put in
        self.dead = _num(gone) if self.deads is None else sum(self.deads)             # all of it
        rk = g.get("rake") or {}
        self.rake = (_num(rk.get("percent", 0.0)) / 100.0, _num(rk.get("cap", 0.0)))   # pot rake: rate, cap (0: none)
        if self.rake[0] < 0 or self.rake[1] < 0 or self.rake[0] >= 1:
            raise FormatError("game.rake: percent in [0, 100) and cap from 0 up")
        self.contrib0 = np.array([_num(x) for x in g["contrib"]]) if "contrib" in g else np.full(k, (self.pot - self.dead) / k)
        if len(self.contrib0) != k or abs(self.contrib0.sum() + self.dead - self.pot) > EPS * max(1, self.pot):
            raise FormatError("contrib + dead must add up to pot")
        if ("stack" in g) == ("stacks" in g):
            raise FormatError("give stack (the same for everyone) or stacks (one per player)")
        self.stacks = np.array([_num(x) for x in g["stacks"]]) if "stacks" in g else np.full(k, _num(g["stack"]))
        if len(self.stacks) != k:
            raise FormatError("stacks: one per player")
        if self.deads and max(self.deads) > (self.contrib0 + self.stacks).max() + EPS:
            raise FormatError("dead: a player who folded put in more than anyone still in can")
        self.bb = _num(g.get("bb", 1.0))
        self.icm = None
        if "icm" in g:                      # tournament payoffs (icm.py): every result is worth its prize equity
            from .icm import ICM, ICMError
            try:
                self.icm = ICM(self.stacks + self.contrib0, [_num(x) for x in g["icm"].get("others", [])],
                               [_num(x) for x in g["icm"]["payouts"]], self.dead)
            except ICMError as e:
                raise FormatError(str(e))

    def _read_ranges(self, ranges):
        if len(ranges) != self.k:
            raise FormatError("one range per player")
        try:
            self.r0full = np.stack([parse_range(r) for r in ranges])      # [k, 1326]
        except ValueError as e:
            raise FormatError(f"ranges: {e}")
        on = set(self.board)
        live = np.array([a not in on and b not in on for a, b in COMBOS])
        self.r0full = self.r0full * live

    def _read_hands(self, doc):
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

    def _read_tree(self, tree):
        self.ndec = self.nend = self.ndeal = 0
        self.pot_max = self.pot
        self.root = self._build(tree)

    # ---- tree, rebuilt and checked against the rules ----
    def _build(self, tree):
        k = self.k
        preflop = not self.board
        state = dict(active=[True] * k, street=list(self.contrib0) if preflop else [0.0] * k,
                     total=list(self.contrib0), acted=[False] * k, nboard=len(self.board), ndeal=0, groups=(),
                     first=0, last=-1, back=0.0)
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
        n.depth, n.groups = s["ndeal"], s["groups"]
        n.total = tuple(s["total"])                 # chips each player has put in when the node is reached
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
            n.kind, n.player, n.acts, n.kids, n.path = "dec", p, [], [], path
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
            # deals in a row with no decision between put their cards out together, as one unordered set
            s2 = {key: (list(v) if isinstance(v, list) else v) for key, v in s.items()}
            m = 0
            while "deal" in t:
                if not self._closed(s2):
                    raise FormatError(f"{path}: a card is dealt before the betting is over")
                if s2["nboard"] >= 5:
                    raise FormatError(f"{path}: no card left to deal")
                if len(ins) < 2:
                    raise FormatError(f"{path}: a card is dealt after everyone else folded")
                if s2["nboard"] == 0:
                    s2["first"] = 1 if self.k == 2 else self.k - 2
                s2["back"] += (uncalled(s2["street"], s2["active"]) or (0, 0.0))[1]
                s2["street"] = [0.0] * self.k
                s2["acted"] = [False] * self.k
                s2["last"] = s2["first"] - 1
                s2["nboard"] += 1
                s2["ndeal"] += 1
                m += 1
                t = t["deal"]
                path += "/deal"
            s2["groups"] = s2["groups"] + (m,)
            n.kind, n.m = "deal", m
            self.ndeal = max(self.ndeal, s2["ndeal"])
            n.child = self._node(t, s2, path)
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
        self.nend += 1
        self.pot_max = max(self.pot_max, sum(s["total"]) + self.dead)
        dead = self.dead if self.deads is None else self.deads
        pots = side_pots(s["total"], ins, dead)
        if self.rake[0] > 0 and s["nboard"] >= 3:                  # no flop, no drop
            pots = raked(pots, s["back"] + (uncalled(s["street"], s["active"]) or (0, 0.0))[1], *self.rake)
        n.pay = Payout(np.array(s["active"]), np.array(s["total"]), pots)
        return n

    # ---- strategies ----
    def _load_strategy(self, doc, arrays=None):
        if arrays is not None:
            src = arrays
        elif "strategy_file" in doc:
            raise FormatError("strategy_file is read by opencheck.game.load, which knows the file's folder")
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
        if n.id in src:
            self._attach_one(n, src[n.id])

    def _attach_one(self, n, a):
        a = np.asarray(a, dtype=np.float64)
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

    # ---- node locks ----
    def _load_locks(self, raw):
        """locks: [{"node": id, "hands": [index into hands], "runouts": [[cards dealt since the board], ...] (left
        out: every runout), "strategy": [probability per action]}]. A locked hand must play that strategy in the
        file (checked here, to 1e-9 per action), and its own player's best response keeps it there: that player's
        gain covers only its unlocked hands. Every other player's gain is the usual one."""
        self.locks = {}                                  # node id -> bool mask [52]*depth + [H]
        self.lock_dev = 0.0
        self.lock_entries = 0
        if raw is None:
            return
        if not isinstance(raw, list):
            raise FormatError("locks is a list")
        self.lock_list = raw
        nodes = {n.id: n for n in self.decisions()}
        for j, L in enumerate(raw):
            if not isinstance(L, dict) or not isinstance(L.get("node"), int) or L["node"] not in nodes:
                raise FormatError(f"lock {j}: node is a decision node id")
            n = nodes[L["node"]]
            hands = L.get("hands")
            if not isinstance(hands, list) or not hands or not all(isinstance(h, int) and 0 <= h < self.H for h in hands):
                raise FormatError(f"lock {j}: hands is a list of indices into hands")
            prob = L.get("strategy")
            if not isinstance(prob, list) or len(prob) != len(n.acts) or not all(isinstance(x, (int, float)) for x in prob):
                raise FormatError(f"lock {j}: strategy has one number per action ({len(n.acts)})")
            prob = np.array(prob, dtype=np.float64)
            if (prob < 0).any() or not np.isfinite(prob).all() or abs(prob.sum() - 1.0) > 1e-9:
                raise FormatError(f"lock {j}: strategy is probabilities that add up to 1")
            if "runouts" in L:
                rs = L["runouts"]
                if not isinstance(rs, list) or not rs:
                    raise FormatError(f"lock {j}: runouts is a list of card lists")
                try:
                    dealt = np.array([parse_cards("".join(r)) for r in rs], dtype=np.int64).reshape(len(rs), n.depth)
                except (ValueError, TypeError):
                    raise FormatError(f"lock {j}: each runout is {n.depth} card(s) dealt since the board")
            else:                                        # every runout: every ordered deal of cards off the board
                import itertools
                free = [c for c in range(52) if c not in set(int(x) for x in self.board)]
                dealt = (np.array(list(itertools.permutations(free, n.depth)), dtype=np.int64) if n.depth
                         else np.zeros((1, 0), dtype=np.int64))
            if np.isin(dealt, self.board).any() or any(len(set(r.tolist())) != len(r) for r in dealt):
                raise FormatError(f"lock {j}: a runout repeats a card or one on the board")
            m = self.locks.get(n.id)
            if m is None:
                m = self.locks[n.id] = np.zeros((52,) * n.depth + (self.H,), dtype=bool)
            hs = np.array(hands, dtype=np.int64)
            a = self.strat[n.id]
            hc = self.hc[hs]                              # [h, 2] the locked hands' cards
            worst = 0.0
            for r in dealt:
                m[tuple(r) + (hs,)] = True
                ok = ~np.isin(hc, r).any(1)               # a hand holding a dealt card never gets here
                if not ok.any():
                    continue
                rows = np.maximum(a[tuple(r)][:, hs[ok]] if n.depth else a[:, hs[ok]], 0.0)   # [A, h]
                tot = rows.sum(0)
                if (tot <= 0).any():
                    raise FormatError(f"lock {j}: a locked hand has no strategy in the file")
                worst = max(worst, float(np.abs(rows / tot - prob[:, None]).max()))
            self.lock_dev = max(self.lock_dev, worst)
            self.lock_entries += 1
        if self.lock_dev > 1e-9:
            raise FormatError(f"the strategy breaks its locks: a locked hand is off by {self.lock_dev:.3g}")

    def lock_mask(self, node_id, dealt):
        """[N, H] bool for the runouts in dealt [N, d], or None when nothing at the node is locked"""
        m = self.locks.get(node_id)
        if m is None:
            return None
        return m[tuple(dealt.T)] if dealt.shape[1] else m[None]

    def decisions(self, n=None):
        n = self.root if n is None else n
        if n.kind == "deal":
            yield from self.decisions(n.child)
        elif n.kind == "dec":
            yield n
            for c in n.kids:
                yield from self.decisions(c)

    def check(self, best_response=False, jobs=1, progress=False):
        """jobs > 1: the runouts of the first deal are walked in that many processes (not with best_response);
        progress: a line on stderr every 10 s with the first deal's runouts done, elapsed time and ETA"""
        from .measure import measure
        return measure(self, best_response, jobs, progress)


def core_doc(doc):
    """the document of a core menu's game: the same game with core_tree as its tree"""
    out = {key: v for key, v in doc.items() if key not in ("core_tree", "off_menu_rule")}
    out["tree"] = doc["core_tree"]
    return out


def load(path, adapter="opencheck"):
    from .adapters import get
    doc, arrays = get(adapter).load(path)
    if "strategy_shards" in doc and arrays is None:
        from .shards import attach
        g = Game(core_doc(doc) if "core_tree" in doc else doc, strategies=False)
        attach(g, os.path.join(os.path.dirname(os.path.abspath(path)), doc["strategy_shards"]))
        g.symmetry = Symmetry.trivial(g.H)
        if "core_tree" in doc:
            from .coremenu import attach as attach_core
            full = Game(doc, strategies=False)
            attach_core(full, g)
            full.symmetry = Symmetry.trivial(full.H)
            return full, doc
        return g, doc
    return Game(doc, arrays=arrays), doc
