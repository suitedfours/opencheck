"""Exact rational arithmetic for small spots: every deal listed one by one, every chip and probability a Fraction
(floats from the file convert exactly), the best response picked by comparing exact values per information set.
It shares only the rules (the tree, already checked) and the hand evaluator with the float64 path, and exists to
verify it."""
import itertools
from fractions import Fraction
from math import comb

from .evaluator import strength

LIMIT = 3_000_000


class TooBigForExact(Exception):
    pass


def exact(game):
    """(ev, br) per player as Fractions, normalized like the float result"""
    g = game
    k = g.k
    cards = [frozenset(map(int, c)) for c in g.hl.hc]
    board = frozenset(g.board)
    sup = [[h for h in range(g.H) if g.r0[q, h] > 0] for q in range(k)]
    r0 = [{h: Fraction(float(g.r0[q, h])) for h in sup[q]} for q in range(k)]
    cost = sum(len(sup[p]) for p in range(k)) * max(1, _deals(sup)) * (52 - len(board)) ** g.ndeal * g.nend
    if cost > LIMIT:
        raise TooBigForExact(f"about {cost:.2g} steps; exact mode is for small spots (under {LIMIT:.0g})")
    ranks = {}

    def rank(h, dealt):
        key = (h, dealt)
        if key not in ranks:
            ranks[key] = int(strength(sorted(cards[h]) + sorted(board) + list(dealt)))
        return ranks[key]

    def probs(n, dealt, h):
        raw = g.strat[n.id][tuple(dealt)][:, h] if dealt else g.strat[n.id][:, h]
        a = [max(Fraction(float(x)), Fraction(0)) for x in raw]
        tot = sum(a)
        return [x / tot for x in a] if tot else [Fraction(1, len(a))] * len(a)

    def settle(n, seat, dealt):
        """net chips for every player at a terminal, seat[q] = q's hand"""
        net = [-Fraction(float(c)) for c in n.pay.contrib]
        for who, amount in n.pay.pots:
            best = max(rank(seat[q], dealt) for q in who) if len(who) > 1 else None
            win = [q for q in who if len(who) == 1 or rank(seat[q], dealt) == best]
            for q in win:
                net[q] += Fraction(float(amount)) / len(win)
        return net

    def walk(n, p, h, dealt, states):
        """states: [(seat, weight)] for the other players' hands; returns (ev, br) summed over them"""
        if n.kind == "end":
            v = sum((w * settle(n, seat, dealt)[p] for seat, w in states), Fraction(0))
            return v, v
        if n.kind == "deal":
            left = comb(52 - len(board) - len(dealt) - 2 * k, n.m)
            free = [c for c in range(52) if c not in board and c not in dealt]
            ev = br = Fraction(0)
            for cs in itertools.combinations(free, n.m):
                sub = [(seat, w) for seat, w in states if all(not cards[x] & set(cs) for x in seat)]
                e, b = walk(n.child, p, h, dealt + cs, sub)
                ev, br = ev + e, br + b
            return ev / left, br / left
        if n.player == p:
            pr = probs(n, dealt, h)
            vals = [walk(c, p, h, dealt, states) for c in n.kids]
            return sum((s * e for s, (e, _) in zip(pr, vals)), Fraction(0)), max(b for _, b in vals)
        ev = br = Fraction(0)
        pr = [probs(n, dealt, seat[n.player]) for seat, _ in states]
        for a, c in enumerate(n.kids):
            sub = [(seat, w * x[a]) for (seat, w), x in zip(states, pr)]
            e, b = walk(c, p, h, dealt, sub)
            ev, br = ev + e, br + b
        return ev, br

    Z = Fraction(0)
    for seat in itertools.product(*sup):
        if _disjoint(seat, cards, board):
            w = Fraction(1)
            for q in range(k):
                w *= r0[q][seat[q]]
            Z += w
    EV, BR = [], []
    for p in range(k):
        ev = br = Fraction(0)
        for h in sup[p]:
            if cards[h] & board:
                continue
            states = []
            for rest in itertools.product(*[sup[q] if q != p else [h] for q in range(k)]):
                if _disjoint(rest, cards, board):
                    w = Fraction(1)
                    for q in range(k):
                        if q != p:
                            w *= r0[q][rest[q]]
                    states.append((rest, w))
            e, b = walk(g.root, p, h, (), states)
            ev, br = ev + r0[p][h] * e, br + r0[p][h] * b
        EV.append(ev / Z)
        BR.append(br / Z)
    return EV, BR


def _disjoint(seat, cards, board):
    used = set(board)
    for h in seat:
        if used & cards[h]:
            return False
        used |= cards[h]
    return True


def _deals(sup):
    n = 1
    for s in sup:
        n *= len(s)
    return n
