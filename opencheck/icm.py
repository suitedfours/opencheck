"""Tournament payoffs: the Independent Chip Model (Malmuth-Harville).

A spot with `game.icm` is measured in prize money instead of chips. When the hand ends, every player's chips turn
into a share of the prize pool: first place goes to a player with probability equal to their share of the chips,
second place the same way among the rest, and so on, and a player's equity is the prize of each place times the
chance of finishing there. Players not in the hand (`others`, their chips behind) count too. Players who end the
hand with no chips finish below everyone who has some; two of them busting in the same hand finish in order of the
chips they started the hand with, and equal starting stacks split those places.

Payoffs are reported in chips at the table's average price, so they read like a chip game's: a result is worth
lam * (equity after the hand - equity at the start of it), lam = all chips at the table / the prizes they can win.
With one prize (winner takes all) that is exactly the chips won or lost. Gains are in the same units; divide by
lam for prize money.

Terminal values here enumerate every deal of the hero and of all but one opponent explicitly; the last opponent
is summed in closed form per strength interval between the enumerated players' hands (inclusion-exclusion on the
enumerated cards), and each interval decides the order of finish at the showdown, so the payoff of every deal is
the ICM value of exactly what that deal pays. Heads-up the opponent's sums by strength (below, tied, above) come
straight from prefix sums. Float64 throughout."""
from functools import lru_cache

import numpy as np

EPS = 1e-9


class ICMError(ValueError):
    pass


def finish_equity(stacks, payouts, start):
    """each player's prize equity. stacks: chips after the hand; start: chips at its start (orders busted players)"""
    return np.array(_equity(tuple(float(x) for x in stacks), tuple(float(x) for x in payouts),
                            tuple(float(x) for x in start)))


@lru_cache(maxsize=1 << 15)
def _equity(stacks, payouts, start):
    n = len(stacks)
    prize = list(payouts[:n]) + [0.0] * (n - len(payouts[:n]))
    alive = tuple(i for i in range(n) if stacks[i] > 0)
    eq = [0.0] * n
    gone = sorted((i for i in range(n) if stacks[i] <= 0), key=lambda i: start[i], reverse=True)
    at = len(alive)
    while gone:                                     # busted players: the bottom places, best start first, ties split
        same = [i for i in gone if start[i] == start[gone[0]]]
        for i in same:
            eq[i] = sum(prize[at:at + len(same)]) / len(same)
        at += len(same)
        gone = gone[len(same):]
    paid = max([j + 1 for j in range(len(alive)) if prize[j] != 0.0], default=0)

    @lru_cache(maxsize=None)
    def rest(left):
        """expected prize per player in `left` (a tuple), who fight for places n_alive - len(left) onward"""
        place = len(alive) - len(left)
        if place >= paid:
            return (0.0,) * len(left)
        tot = sum(stacks[i] for i in left)
        out = [0.0] * len(left)
        for a, i in enumerate(left):
            pi = stacks[i] / tot
            out[a] += pi * prize[place]
            sub = rest(left[:a] + left[a + 1:])
            for b in range(len(left)):
                if b != a:
                    out[b] += pi * sub[b - (b > a)]
        return tuple(out)

    if alive:
        for i, x in zip(alive, rest(alive)):
            eq[i] = x
    return tuple(eq)


class ICM:
    """one spot's payoff rule. start: chips each player in the spot has at the start of the hand (behind plus put
    in), in acting order; others: chips of the other players at the table; payouts: prize per place; dead: chips in
    the pot from players who folded earlier in the hand"""

    def __init__(self, start, others, payouts, dead):
        self.start = [float(x) for x in start]
        self.others = [float(x) for x in others]
        self.payouts = [float(x) for x in payouts]
        self.k = len(self.start)
        n = self.k + len(self.others)
        if not self.payouts or min(self.payouts) < 0 or sum(self.payouts[:n]) <= 0:
            raise ICMError("icm payouts: amounts from 0 up, some prize for the players at the table")
        if any(x <= 0 for x in self.others):
            raise ICMError("icm others: every other player at the table has chips")
        if n > 12:
            raise ICMError("icm: at most 12 players at the table")
        self.lam = (sum(self.start) + sum(self.others) + float(dead)) / sum(self.payouts[:n])
        e0 = self.equity(self.start)
        self.base = [self.lam * e0[p] for p in range(self.k)]
        self._memo = {}

    def equity(self, spot_stacks):
        return finish_equity(list(spot_stacks) + self.others, self.payouts, self.start + self.others)

    def value(self, pay, order):
        """every spot player's payoff (chips at the table's price) when the pots of `pay` go by `order`: {player
        still in: rank}, higher wins, equal ranks split"""
        key = (id(pay), tuple(sorted(order.items())))
        if key not in self._memo:
            won = [0.0] * self.k
            for who, amount in pay.pots:
                top = max(order[q] for q in who)
                best = [q for q in who if order[q] == top]
                for q in best:
                    won[q] += amount / len(best)
            end = [self.start[q] - float(pay.contrib[q]) + won[q] for q in range(self.k)]
            if min(end) < -EPS * max(1.0, max(self.start)):
                raise ICMError("a terminal leaves a player below 0 chips: stacks and the tree disagree")
            e = self.equity([max(0.0, x) for x in end])
            self._memo[key] = (pay, [self.lam * e[q] - self.base[q] for q in range(self.k)])
        return self._memo[key][1]

    def to_prize(self, chips):
        return [(chips[p] + self.base[p]) / self.lam for p in range(self.k)]


def values(ro, R, hero, pay, icm):
    """showdown.values with ICM payoffs: v [N, k, H], zero where hero is False"""
    from .showdown import Payout, values as chip_values, disjoint_weight
    N, k, H = R.shape
    ins = [q for q in range(k) if pay.active[q]]
    out = np.zeros_like(R)
    if len(ins) == 1:                                   # nobody left to contest: one outcome, times the deal weight
        u = icm.value(pay, {ins[0]: 0})
        for p in range(k):
            if hero[:, p].any():
                one = Payout(np.eye(k, dtype=bool)[p], np.zeros(k), [((p,), 1.0)])
                out[:, p] = u[p] * chip_values(ro, R, hero, one)[:, p]
        return np.where(hero, out, 0.0)
    s = ro.strength()
    if k == 2:
        lt, le = {}, {}
        for p in (0, 1):
            if not hero[:, p].any():
                continue
            q = 1 - p
            f = R[:, q]
            W = disjoint_weight(f, ro.hl)
            a, b = ro.ranked().below(f)
            u = [icm.value(pay, {p: 1, q: 0})[p], icm.value(pay, {p: 0, q: 0})[p], icm.value(pay, {p: 0, q: 1})[p]]
            out[:, p] = u[0] * a + u[1] * (b - a) + u[2] * (W - b)
        return np.where(hero, out, 0.0)
    for p in range(k):
        if hero[:, p].any():
            for b in range(N):
                out[b, p] = _explicit(ro.hl, s[b], R[b], hero[b, p], p, pay, icm, ins)
    return np.where(hero, out, 0.0)


def _levels(s):
    """dense strength levels on one board: 0 the weakest"""
    u, inv = np.unique(s, return_inverse=True)
    return inv.astype(np.int64), len(u)


def _explicit(hl, s, R, hero, p, pay, icm, ins):
    """player p's values on one board: [H]"""
    k, H = R.shape
    lv, L = _levels(s)
    others = [q for q in range(k) if q != p]
    sup = {q: np.nonzero(R[q] > 0)[0] for q in others}
    c = max(others, key=lambda q: (len(sup[q]), -q))           # the opponent summed in closed form
    enum = [q for q in others if q != c]
    # explicit tuples: the hero's hand, then one hand per enumerated opponent, pairwise disjoint
    t_hand = np.nonzero(hero)[0]
    cols = [t_hand]
    m = hl.mask[t_hand]
    w = np.ones(len(t_hand))
    for q in enum:
        x = sup[q]
        ti, xi = np.repeat(np.arange(len(m)), len(x)), np.tile(x, len(m))
        ok = (m[ti] & hl.mask[xi]) == 0
        ti, xi = ti[ok], xi[ok]
        cols = [col[ti] for col in cols] + [xi]
        m, w = m[ti] | hl.mask[xi], w[ti] * R[q, xi]
    out = np.zeros(H)
    T = len(w)
    if T == 0:
        return out
    seat = [p] + enum
    F = np.concatenate([hl.hc[col] for col in cols], 1)                # [T, f] cards held by the tuple
    # the closed opponent's weight per (level, card) and per level, cumulative with a leading zero row
    rc = R[c]
    per = np.zeros((L, 52))
    np.add.at(per, (lv, hl.hc[:, 0]), rc)
    np.add.at(per, (lv, hl.hc[:, 1]), rc)
    CA = np.zeros((L + 1, 52))
    np.cumsum(per, 0, out=CA[1:])
    CT = np.zeros(L + 1)
    np.cumsum(np.bincount(lv, rc, minlength=L), out=CT[1:])
    # hands made of two of the tuple's cards: the closed opponent's weight on them and their level
    f = F.shape[1]
    iu, ju = np.triu_indices(f, 1)
    ph = hl.at[F[:, iu] * 52 + F[:, ju]]                                # H where the pair isn't a listed hand
    rp = np.append(rc, 0.0)[ph]
    lp = np.append(lv, -1)[ph]

    def weight(a, b):
        """closed opponent's weight on hands with level in [a, b] that avoid the tuple's cards; [T]"""
        ok = a <= b
        a2, b2 = np.clip(a, 0, L), np.clip(b + 1, 0, L)
        tot = CT[b2] - CT[a2]
        cards = (CA[b2[:, None], F] - CA[a2[:, None], F]).sum(1)
        pairs = (rp * ((lp >= a[:, None]) & (lp <= b[:, None]))).sum(1)
        return np.where(ok, tot - cards + pairs, 0.0)

    live_enum = [j for j, q in enumerate(seat) if q in ins]           # positions in the tuple of players still in
    lvl = np.stack([lv[cols[j]] for j in live_enum], 1)                 # [T, m]
    names = [seat[j] for j in live_enum]
    if c in ins:
        srt = np.sort(lvl, 1)
        mm = srt.shape[1]
        slots = []                                                      # (a, b, the closed hand's rank stand-in)
        for i in range(mm + 1):
            lo = srt[:, i - 1] + 1 if i else np.zeros(T, np.int64)
            hi = srt[:, i] - 1 if i < mm else np.full(T, L - 1)
            rep = (srt[:, i] - 0.5) if i < mm else (srt[:, mm - 1] + 0.5)
            slots.append((lo, hi, rep))
            if i < mm:
                first = srt[:, i] != srt[:, i - 1] if i else np.ones(T, bool)
                at = np.where(first, srt[:, i], 0)
                slots.append((at, np.where(first, srt[:, i], -1), srt[:, i].astype(float)))
        names = names + [c]
    else:
        slots = [(np.zeros(T, np.int64), np.full(T, L - 1), None)]
    total = np.zeros(T)
    for a, b, rep in slots:
        wt = weight(a, b)
        ranks = lvl.astype(float) if rep is None else np.concatenate([lvl, rep[:, None]], 1)
        keys, inv = np.unique(ranks, axis=0, return_inverse=True)
        u = np.array([icm.value(pay, dict(zip(names, row)))[p] for row in keys])
        total += u[inv.ravel()] * wt
    np.add.at(out, cols[0], w * total)
    return out
