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

Three players: closed form, no hand enumerated (_values3): the chip game's class sums plus two ordered pair sums
per region (both other players weaker than the hero, or both stronger), so it costs about what the chip showdown
does. Four or more: terminal values enumerate every deal of the hero and of all but one opponent explicitly; the last opponent
is summed in closed form per strength interval between the enumerated players' hands (inclusion-exclusion on the
enumerated cards), and each interval decides the order of finish at the showdown, so the payoff of every deal is
the ICM value of exactly what that deal pays. Heads-up the opponent's sums by strength (below, tied, above) come
straight from prefix sums. Float64 throughout."""
import os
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
    if k == 3 and FAST3:
        return np.where(hero, _values3(ro, R, [p for p in range(3) if hero[:, p].any()], pay, icm), 0.0)
    for p in range(k):
        if hero[:, p].any():
            for b in range(N):
                out[b, p] = _explicit(ro.hl, s[b], R[b], hero[b, p], p, pay, icm, ins)
    return np.where(hero, out, 0.0)


# ---- 3 players ----
#
# Player p's payoff from a deal depends on the class of each other player's hand against p's (0 weaker, 1 tied,
# 2 stronger) and, when both are weaker or both stronger, on which of the two is stronger (who wins the pot, or a
# side pot, decides everyone's stacks). Write the payoff of a deal as K3[cx, cy, o], o = 0 if x is weaker than
# y, 1 tied, 2 stronger. In the cells cx = cy = i (i = 0 or 2), with a, b, c = K3[i, i, 2], K3[i, i, 0], K3[i, i, 1],
#   a [x > y] + b [x < y] + c [x = y] = (a + b) / 2 + (a - b) / 2 sgn(s_x - s_y) + (c - (a + b) / 2) [x = y]
# so the value is the chip game's 3 x 3 class sum (showdown._classes3) with K[i, i] = (a + b) / 2, plus per
# region two ordered pair sums over x, y in it, disjoint from each other and from the hero's hand:
#   D = sum g(x) h(y) sgn(s_x - s_y),   E = sum g(x) h(y) [s_x = s_y]
# (see _ordered). Everything is per (board, level, card) table lookups, like the chip sums: no hand is enumerated.

FAST3 = os.environ.get("OPENCHECK_ICM_EXPLICIT") != "1"     # 1: the enumeration below for 3 players too


def _kernel3(icm, pay, p, q):
    """K3 [3, 3, 3] player p's payoff by (class of q[0], class of q[1], order of q[0] against q[1])"""
    K = np.zeros((3, 3, 3))
    base = {0: 0.0, 1: 10.0, 2: 20.0}
    for cx in range(3):
        for cy in range(3):
            for o in range(3):
                if cx != cy and o != (1 + (cx > cy) - (cx < cy)):
                    continue
                if cx == cy == 1 and o != 1:
                    continue
                rx, ry = base[cx], base[cy]
                if cx == cy:
                    rx += (o - 1) * 0.5
                order = {p: 10.0, q[0]: rx, q[1]: ry}
                K[cx, cy, o] = icm.value(pay, {w: order[w] for w in range(3) if pay.active[w]})[p]
    for cx in range(3):                                 # cells where the order is implied: fill every o
        for cy in range(3):
            if cx != cy or cx == 1:
                o = 1 + (cx > cy) - (cx < cy)
                K[cx, cy, :] = K[cx, cy, o]
    return K


def _values3(ro, R, players, pay, icm):
    from .showdown import _xp, _host, _dev, _classes3
    out = np.zeros_like(R)
    xp = _xp()
    nb = _dev(ro.hl)["nb"]
    jobs = {}
    for p in players:
        q = [x for x in range(3) if x != p]
        K3 = _kernel3(icm, pay, p, q)
        K = K3[:, :, 1].copy()
        corr = []
        for i in (0, 2):
            a, b, c = K3[i, i, 2], K3[i, i, 0], K3[i, i, 1]
            K[i, i] = 0.5 * (a + b)
            corr.append((0.5 * (a - b), c - 0.5 * (a + b)))
        jobs[p] = (q, K, corr)
    sx = _ext(ro.hl)
    for rows, c in ro.classes():
        n = rows.stop - rows.start
        Rb = xp.asarray(R[rows])
        one, two, ordd = {}, {}, {}
        for q, _, _ in jobs.values():
            for x in q:
                if x not in one:
                    W = Rb[:, x]
                    rc, tt = c.tables(W)
                    Wp = xp.concatenate([W, xp.zeros((n, 1))], 1)
                    one[x] = (W, rc, c.hero(rc, tt, W), Wp[:, nb["z"]], Wp[:, nb["pt"]], tt)
            pair = tuple(q)
            if pair not in two:
                W = Rb[:, q[0]] * Rb[:, q[1]]
                rc, tt = c.tables(W)
                two[pair] = (W, c.hero(rc, tt, W), tt)
        for p, (q, K, corr) in jobs.items():
            v = _classes3(c, one[q[0]], one[q[1]], two[tuple(q)], xp.asarray(K), nb)
            for (ai, bi), rev in zip(corr, (False, True)):
                if ai == 0.0 and bi == 0.0:
                    continue
                key = (tuple(q), rev)
                if key not in ordd:
                    ordd[key] = _ordered(xp, c, Rb[:, q[0]], Rb[:, q[1]], nb, sx, rev, ro.hl)
                D, E = ordd[key]
                v = v + ai * D + bi * E
            out[rows, p] = _host(v)
    return out


def _ext(hl):
    """per neighbour slot: the hero card the two hands share (e) and the hero's other card (f)"""
    from .showdown import _xp
    xp = _xp()
    key = ("icm3", xp.__name__)
    got = getattr(hl, "_icm3", None)
    if got is not None and got[0] == key:
        return got[1]
    nb = hl.neighbours()
    o, z = nb["owner"], nb["z"]
    h0, h1 = hl.hc[o, 0], hl.hc[o, 1]
    in0 = (hl.hc[z, 0] == h0) | (hl.hc[z, 1] == h0)
    e = np.where(in0, h0, h1)
    f = np.where(in0, h1, h0)
    d = {"e": e, "f": f}
    if xp is not np:
        d = {k2: xp.asarray(v) for k2, v in d.items()}
    hl._icm3 = (key, d)
    return d


def _ordered(xp, c, g, h, nb, sx, rev, hl):
    """D, E [n, H]: for each hero hand (level t on its board), over x (weights g) and y (weights h) both weaker
    than it (rev: both stronger), disjoint from each other and from the hero's cards e1, e2:
    D = sum g(x) h(y) sgn(s_x - s_y), E = sum g(x) h(y) [s_x = s_y].
    Inclusion-exclusion on the hero's cards: with U = x u y, [U misses e1, e2] = 1 - [e1 in U] - [e2 in U] +
    [both in U]. The first term is per (board, level) prefix sums; the others go over the hero's neighbour slots
    z (a hand sharing card e with the hero, other card c; f the hero's other card, pt = {f, c}):
      [e in x]: z is x, y anything below t avoiding z;  [e in y]: z is y, x avoiding z;
      [e1 in x, e2 in y] (and swapped): z is x, y holds f, less y = pt (it shares c with x).
    Hands at the hero's own level never count (x, y strictly below), so x or y = the hero's hand drops out."""
    n, H = g.shape
    L = c.L
    lvl = (L - 1 - c.lvl) if rev else c.lvl
    from .showdown import _dev
    hc = _dev(hl)["hc"]
    base = (xp.arange(n) * L)[:, None] + lvl
    flat = base.ravel()

    def tables(w):
        wr = w.ravel()
        per = (xp.bincount((base * 52 + hc[None, :, 0]).ravel(), wr, minlength=n * L * 52)
               + xp.bincount((base * 52 + hc[None, :, 1]).ravel(), wr, minlength=n * L * 52)).reshape(n, L, 52)
        tot = xp.bincount(flat, wr, minlength=n * L).reshape(n, L)
        lt = xp.zeros((n, L + 1, 52))
        xp.cumsum(per, 1, out=lt[:, 1:])
        tlt = xp.zeros((n, L + 1))
        xp.cumsum(tot, 1, out=tlt[:, 1:])
        return per, lt, tot, tlt

    Gc, Gclt, G, Glt = tables(g)
    Hc, Hclt, Hh, Hlt = tables(h)
    GH = xp.bincount(flat, (g * h).ravel(), minlength=n * L).reshape(n, L)

    def pre(x):
        o = xp.zeros((n, L + 1))
        xp.cumsum(x, 1, out=o[:, 1:])
        return o

    S = pre(G * Hlt[:, :L] - Hh * Glt[:, :L]) - pre((Gc * Hclt[:, :L] - Hc * Gclt[:, :L]).sum(2))
    T = pre(G * Hh) - pre((Gc * Hc).sum(2)) + pre(GH)
    D = xp.take_along_axis(S, lvl, 1)
    E = xp.take_along_axis(T, lvl, 1)

    o, z, cc, pt = nb["owner"], nb["z"], nb["c"], nb["pt"]
    e, f = sx["e"], sx["f"]
    b = xp.arange(n)[:, None]
    t = lvl[:, o]
    uz = lvl[:, z]
    m = uz < t
    gz, hz = g[:, z], h[:, z]
    hp = xp.concatenate([h, xp.zeros((n, 1))], 1)[:, pt]
    lp = xp.concatenate([lvl, xp.full((n, 1), L + 1, lvl.dtype)], 1)[:, pt]

    def at3(tab, u, card):
        return tab[b, u, card[None, :]]

    def at2(tab, u):
        return xp.take_along_axis(tab, u, 1)

    # sgn: sum over y < t holding `card` of h(y) sgn(u - s_y) = 2 Hc<(u) + Hc(u) - Hc<(t)
    hw = 2 * at2(Hlt, uz) + at2(Hh, uz) - at2(Hlt, t)
    gw = 2 * at2(Glt, uz) + at2(G, uz) - at2(Glt, t)

    def hcw(card):
        return 2 * at3(Hclt, uz, card) + at3(Hc, uz, card) - at3(Hclt, t, card)

    def gcw(card):
        return 2 * at3(Gclt, uz, card) + at3(Gc, uz, card) - at3(Gclt, t, card)

    A = gz * (hw - hcw(e) - hcw(cc))
    B = -hz * (gw - gcw(e) - gcw(cc))
    C = gz * (hcw(f) - hp * xp.sign(uz - lp) * (lp < t))
    sd = xp.where(m, C - A - B, 0.0)
    A = gz * (at2(Hh, uz) - at3(Hc, uz, e) - at3(Hc, uz, cc) + hz)
    B = hz * (at2(G, uz) - at3(Gc, uz, e) - at3(Gc, uz, cc) + gz)
    C = gz * (at3(Hc, uz, f) - hp * (lp == uz))
    se = xp.where(m, C - A - B, 0.0)
    D = D + _seg(xp, sd, nb, H)
    E = E + _seg(xp, se, nb, H)
    return (-D if rev else D), E


def _seg(xp, a, nb, H):
    """sum slot values [n, P] by owner -> [n, H]"""
    out = xp.zeros((a.shape[0], H))
    if xp is np:
        out[:, nb["heads"]] = np.add.reduceat(a, nb["starts"], axis=1)
    else:
        import cupyx
        cupyx.scatter_add(out, (slice(None), nb["owner"]), a)
    return out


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
