"""A second best-response calculator, written apart from the package to check it: plain Python over explicit deals.

It reads only the JSON document and the strategy arrays. Its own card names, hand ranking (the best 5 of the 7
cards, compared as tuples), chip counting from the action strings, side pots built from scratch, and chance
weights: every next card is equally likely among the cards nobody holds, counted per deal rather than by formula.
Nothing from the opencheck package is imported. Exact rationals (Fraction) throughout. For small spots only."""
import itertools
from fractions import Fraction
from functools import lru_cache

RANKS, SUITS = "23456789TJQKA", "cdhs"


def card(s):
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def parse_cards(x):
    if isinstance(x, (list, tuple)):
        return [c if isinstance(c, int) else card(c) for c in x]
    x = x.replace(" ", "").replace(",", "")
    return [card(x[i:i + 2]) for i in range(0, len(x), 2)]


def five(cs):
    """rank tuple of a 5-card hand: (category, tiebreak ranks...)"""
    r = sorted((c // 4 for c in cs), reverse=True)
    flush = len({c % 4 for c in cs}) == 1
    u = sorted(set(r), reverse=True)
    straight = None
    if len(u) == 5 and u[0] - u[4] == 4:
        straight = u[0]
    if u == [12, 3, 2, 1, 0]:
        straight = 3
    groups = sorted(((r.count(x), x) for x in u), reverse=True)
    shape = [g[0] for g in groups]
    ranks = [g[1] for g in groups]
    if straight is not None and flush:
        return (8, straight)
    if shape == [4, 1]:
        return (7, *ranks)
    if shape == [3, 2]:
        return (6, *ranks)
    if flush:
        return (5, *r)
    if straight is not None:
        return (4, straight)
    if shape == [3, 1, 1]:
        return (3, *ranks)
    if shape == [2, 2, 1]:
        return (2, *ranks)
    if shape == [2, 1, 1, 1]:
        return (1, *ranks)
    return (0, *r)


@lru_cache(maxsize=None)
def best(seven):
    return max(five(c) for c in itertools.combinations(seven, 5))


def combo(c):
    """'AsKd' -> frozenset of two cards"""
    return frozenset(parse_cards(c))


def ranges_of(doc):
    """explicit combo dicts only: [{frozenset: Fraction}] per player"""
    out = []
    for r in doc["game"]["ranges"]:
        assert isinstance(r, dict), "brute force reads ranges written as {combo: weight}"
        d = {}
        for key, w in r.items():
            assert len(key) == 4
            d[combo(key)] = Fraction(w)
        out.append(d)
    return out


class Spot:
    def __init__(self, doc, arrays, hand_cols):
        """hand_cols: list of frozensets, the strategy column of each combo (the document's "hands" order)"""
        g = doc["game"]
        self.k = k = g["players"]
        self.board = tuple(parse_cards(g["board"]))
        gone = g.get("dead", 0.0)                                    # a list: what each player who folded earlier put in
        self.gone = [Fraction(x) for x in gone] if isinstance(gone, list) else []
        self.dead = Fraction(0) if self.gone else Fraction(gone or 0)
        rk = g.get("rake") or {}
        self.rate, self.cap = Fraction(rk.get("percent", 0.0)) / 100, Fraction(rk.get("cap", 0.0))
        pot = Fraction(g["pot"])
        self.c0 = [Fraction(x) for x in g["contrib"]] if "contrib" in g else [(pot - self.dead - sum(self.gone)) / k] * k
        st = g["stacks"] if "stacks" in g else [g["stack"]] * k
        self.stack = [Fraction(x) for x in st]
        self.ranges = ranges_of(doc)
        # tournament payoffs: every result is worth lam * (prize equity after - at the start), written out here from
        # the definition (every finishing order of the players with chips, its Malmuth-Harville probability)
        ic = g.get("icm")
        self.icm = None
        if ic is not None:
            self.start0 = [self.stack[q] + self.c0[q] for q in range(k)]
            self.others = [Fraction(x) for x in ic.get("others", [])]
            self.payouts = [Fraction(x) for x in ic["payouts"]]
            n = k + len(self.others)
            self.lam = (sum(self.start0) + sum(self.others) + self.dead + sum(self.gone)) / sum(self.payouts[:n])
            e0 = self.equity(tuple(self.start0))
            self.icm = [self.lam * e0[q] for q in range(k)]
        self.col = {h: i for i, h in enumerate(hand_cols)}
        self.arrays = arrays
        self.tree = doc["tree"]
        # number decision nodes in preorder
        self.ids = {}
        def number(t):
            if "player" in t:
                self.ids[id(t)] = len(self.ids)
                for c in t["children"]:
                    number(c)
            elif "deal" in t:
                number(t["deal"])
        number(self.tree)

    locked = frozenset()          # node locks: (node id, card index tuple, hand column); see is_locked

    def lock_key(self, t, hand, dealt, groups):
        idx, at = [], 0
        for m in groups:
            idx += sorted(dealt[at:at + m])
            at += m
        return self.ids[id(t)], tuple(idx), self.col[hand]

    def probs(self, t, hand, dealt, groups):
        """strategy at decision t for a hand after these dealt cards; each group of cards dealt together is sorted"""
        a = self.arrays[self.ids[id(t)]]
        idx, at = [], 0
        for m in groups:
            idx += sorted(dealt[at:at + m])
            at += m
        row = a[tuple(idx)] if idx else a
        raw = [max(Fraction(float(x)), Fraction(0)) for x in row[:, self.col[hand]]]
        tot = sum(raw)
        return [x / tot for x in raw] if tot else [Fraction(1, len(raw))] * len(raw)

    @lru_cache(maxsize=None)
    def equity(self, ends):
        """prize equity of each spot player when they hold `ends` chips and the others keep theirs"""
        st = list(ends) + self.others
        first = list(self.start0) + self.others
        n = len(st)
        pay = self.payouts + [Fraction(0)] * n
        alive = [i for i in range(n) if st[i] > 0]
        out = [Fraction(0)] * n
        for order in itertools.permutations(alive):
            pr, left = Fraction(1), sum(st[i] for i in alive)
            for i in order:
                pr *= st[i] / left
                left -= st[i]
            for place, i in enumerate(order):
                out[i] += pr * pay[place]
        busted = [i for i in range(n) if st[i] <= 0]
        place = len(alive)
        for start in sorted({first[i] for i in busted}, reverse=True):
            tie = [i for i in busted if first[i] == start]
            for i in tie:
                out[i] = sum(pay[place:place + len(tie)]) / len(tie)
            place += len(tie)
        return out

    def payoff(self, put, folded, seats, board):
        net = self.chips(put, folded, seats, board)
        if self.icm is None:
            return net
        e = self.equity(tuple(self.start0[q] + net[q] for q in range(self.k)))
        return [self.lam * e[q] - self.icm[q] for q in range(self.k)]

    def chips(self, put, folded, seats, board):
        """net chips for every player: pots built level by level from what each player put in"""
        k = self.k
        live = [q for q in range(k) if not folded[q]]
        net = [-put[q] for q in range(k)]
        # pot rake once a flop is out: rate x (all chips in less the ones nobody called), at most cap (0: none). A player's chips lie on each other in
        # the order he put them in. One is called when somebody else in the file has as many, or when it was in before the file starts
        P = sum(put) + self.dead + sum(self.gone)
        U = sum((max(Fraction(0), put[q] - max([put[r] for r in range(k) if r != q] + [self.c0[q]])) for q in live), Fraction(0))
        R = self.rate * (P - U) if len(board) >= 3 else Fraction(0)
        if self.cap > 0:
            R = min(R, self.cap)
        if len(live) == 1:
            net[live[0]] += P - R
            return net
        val = {q: best(tuple(sorted(seats[q])) + tuple(board)) for q in live}
        levels = sorted(set(put[q] for q in live))
        prev = Fraction(0)
        for i, lv in enumerate(levels):
            chips = sum(min(x, lv) - min(x, prev) for x in list(put) + self.gone)
            if i == 0:
                chips += self.dead
            if R > 0:
                chips -= R * (chips - (U if i == len(levels) - 1 else 0)) / (P - U)
            elig = [q for q in live if put[q] >= lv]
            top = max(val[q] for q in elig)
            win = [q for q in elig if val[q] == top]
            for q in win:
                net[q] += chips / len(win)
            prev = lv
        return net

    def solve(self):
        """(ev, br) per player, normalized by the total weight of deals"""
        k = self.k
        sup = [list(r) for r in self.ranges]
        deals = []
        for seats in itertools.product(*sup):
            used = set(self.board)
            ok = True
            for h in seats:
                if used & h:
                    ok = False
                    break
                used |= h
            if ok:
                w = Fraction(1)
                for q in range(k):
                    w *= self.ranges[q][seats[q]]
                if w:
                    deals.append((seats, w))
        Z = sum(w for _, w in deals)
        EV, BR = [], []
        for p in range(k):
            ev = br = Fraction(0)
            for h in sup[p]:
                states = [(s, w) for s, w in deals if s[p] == h]
                if not states:
                    continue
                e, b = self.walk(self.tree, p, states, self.start(), (), ())
                ev += e
                br += b
            EV.append(ev / Z)
            BR.append(br / Z)
        return EV, BR

    def start(self):
        k = self.k
        pre = len(self.board) == 0
        return dict(put=list(self.c0), street=list(self.c0) if pre else [Fraction(0)] * k, folded=[False] * k)

    def walk(self, t, p, states, s, dealt, groups):
        """states: [(seats, weight)], all with the same hand for p; weights carry everyone's reach and chance"""
        if not states:
            return Fraction(0), Fraction(0)
        if "end" in t:
            v = sum(w * self.payoff(s["put"], s["folded"], seats, self.board + dealt)[p] for seats, w in states)
            return v, v
        if "deal" in t:
            m = 0
            while "deal" in t:
                m += 1
                t = t["deal"]
            ev = br = Fraction(0)
            gone = set(self.board) | set(dealt)
            by_cards = {}
            for seats, w in states:
                held = set().union(*seats)
                free = [c for c in range(52) if c not in gone and c not in held]
                n = len(list(itertools.combinations(free, m)))
                for cs in itertools.combinations(free, m):
                    by_cards.setdefault(cs, []).append((seats, w / n))
            s2 = dict(put=list(s["put"]), street=[Fraction(0)] * self.k, folded=list(s["folded"]))
            for cs, sub in by_cards.items():
                e, b = self.walk(t, p, sub, s2, dealt + cs, groups + (m,))
                ev += e
                br += b
            return ev, br
        q = t["player"]
        kids = []
        for a in t["actions"]:
            kids.append(self.act(s, q, a))
        if q == p:
            pr = self.probs(t, states[0][0][p], dealt, groups)
            vals = [self.walk(c, p, states, s2, dealt, groups) for c, s2 in zip(t["children"], kids)]
            if self.locked and self.lock_key(t, states[0][0][p], dealt, groups) in self.locked:
                # a locked hand plays its lock in its own best response too
                return sum(x * v[0] for x, v in zip(pr, vals)), sum(x * v[1] for x, v in zip(pr, vals))
            return sum(x * v[0] for x, v in zip(pr, vals)), max(v[1] for v in vals)
        pr = [self.probs(t, seats[q], dealt, groups) for seats, _ in states]
        ev = br = Fraction(0)
        for i, (c, s2) in enumerate(zip(t["children"], kids)):
            sub = [(seats, w * x[i]) for (seats, w), x in zip(states, pr) if x[i]]
            e, b = self.walk(c, p, sub, s2, dealt, groups)
            ev += e
            br += b
        return ev, br

    def act(self, s, q, a):
        s2 = dict(put=list(s["put"]), street=list(s["street"]), folded=list(s["folded"]))
        left = self.stack[q] - (s["put"][q] - self.c0[q])
        top = max(s["street"][x] for x in range(self.k) if not s["folded"][x])
        parts = a.split()
        if parts[0] == "fold":
            s2["folded"][q] = True
        elif parts[0] == "check":
            pass
        else:
            if parts[0] == "call":
                to = min(top, s["street"][q] + left)
            elif parts[0] == "allin":
                to = s["street"][q] + left
            else:
                to = Fraction(float(parts[1]))
            s2["put"][q] += to - s["street"][q]
            s2["street"][q] = to
        return s2
