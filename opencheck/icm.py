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
does. Four to six: the players split into two groups and every deal is a pair of the groups' hands (_halves): one
group's part of a deal is summed up by its best hand and who holds it, so the other group reads its weight from
prefix sums by strength, with no hand pair listed. Pots that don't nest fall back to enumerating every deal of the
hero and of all but one opponent explicitly; the last opponent is summed in closed form per strength interval
between the enumerated players' hands (inclusion-exclusion on the enumerated cards), and each interval decides the
order of finish at the showdown, so the payoff of every deal is the ICM value of exactly what that deal pays. Heads-up the opponent's sums by strength (below, tied, above) come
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
    if k >= 4 and HALVES:
        v = _values_halves(ro, R, hero, pay, icm, ins)
        if v is not None:
            return np.where(hero, v, 0.0)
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


# ---- 4 to 6 players ----
#
# Split the players into two groups, A and B, and deal each group its hands (a "half", deals.halves): a deal is a
# half a of A and a half b of B with no card in common. With one pot the winners of a deal are the winners of the
# stronger half (both on a tie); with side pots, put the players who can win every pot in B. Then B's part of the
# deal is summed up by two numbers: m_b, the strength of B's best hand, and pi_b, which of B's players hold it. A's
# part fixes, per pot, the strength of A's best hand in that pot (tau, rising as the pots grow), and the payoff of
# the deal depends only on where m_b falls among A's taus (below, on, or between them) and on pi_b. So
#   p in A:  sum over b of PB(b) payoff = sum over regions and pi of payoff * (B's weight with m_b in the region),
#   p in B:  sum over a of PA(a) payoff, the payoff a step function of m_b with steps at a's taus,
# and both are prefix sums over the other group's halves sorted by strength. No shared card: inclusion-exclusion on
# the card sets S both halves hold, sum over S in a and b of (-1)^|S| (deals._subsets), so the sums are kept per S.
# Nothing is approximated: every deal is counted once, with its own payoff.

HALVES = os.environ.get("OPENCHECK_ICM_EXPLICIT") != "1"
HALF_ENTRIES = 2 ** 23        # most (card set, half) entries per board batch


def _pot_sets(pay, ins):
    """the players who can win each contested pot, largest first, if they nest (side pots do); else None"""
    sets = sorted({frozenset(w) for w, _ in pay.pots if len(w) > 1}, key=len, reverse=True)
    if not sets:
        sets = [frozenset(ins)]
    if any(not sets[i + 1] <= sets[i] for i in range(len(sets) - 1)):
        return None
    return sets


def _split(k, ins, sets, sizes):
    """groups (A, B): B holds only players in every pot (or folded); the fewest (card set, half) entries"""
    import itertools
    core = set(sets[-1]) | (set(range(k)) - set(ins))
    best = None
    for na in range(1, k):
        for A in itertools.combinations(range(k), na):
            B = tuple(q for q in range(k) if q not in A)
            if not set(B) <= core:
                continue
            cost = (float(np.prod([sizes[q] for q in A])) * 4 ** len(A)
                    + float(np.prod([sizes[q] for q in B])) * 4 ** len(B))
            if best is None or cost < best[0]:
                best = (cost, A, B)
    return None if best is None else best[1:]


def street(ro, Rs, pays, heroes, icm):
    """every terminal of a street on the rows of ro at once: Rs [N, k, H] each -> values [N, k, H] each. 4 to 6
    players share the halves, their sort and every read position between terminals with the same players in the
    same pots; anything else goes through values() one terminal at a time."""
    N, k, H = Rs[0].shape
    out = [None] * len(Rs)
    groups = {}
    for t, pay in enumerate(pays):
        ins = tuple(q for q in range(k) if pay.active[q])
        sets = _pot_sets(pay, ins) if k >= 4 and HALVES and len(ins) > 1 else None
        if sets is None:
            out[t] = values(ro, Rs[t], heroes[t], pays[t], icm)
            continue
        groups.setdefault((ins, tuple(tuple(sorted(e)) for e in sets)), []).append(t)
    for (ins, _), ts in groups.items():
        hero = np.logical_or.reduce([heroes[t] for t in ts])
        sets = _pot_sets(pays[ts[0]], ins)
        v = _halves(ro, [Rs[t] for t in ts], [pays[t] for t in ts], hero, icm, ins, sets)
        for c, t in enumerate(ts):
            out[t] = values(ro, Rs[t], heroes[t], pays[t], icm) if v is None else np.where(heroes[t], v[c], 0.0)
    return out


def _values_halves(ro, R, hero, pay, icm, ins):
    sets = _pot_sets(pay, ins)
    if sets is None:
        return None
    v = _halves(ro, [R], [pay], hero, icm, ins, sets)
    return None if v is None else v[0]


COL_BYTES = 2 ** 28           # bytes of running sums kept at once


class _Scan:
    """running sums over entries sorted by key = block * BIG + strength, one block per (board, card set). Each block
    starts from its own zero row (the previous block's sum taken off there), so a read, a difference of two sums in
    one block, carries the rounding of that block's sums, not of everything sorted before it. The sort and the read
    positions are worked out once; apply() then sums any number of columns of values."""

    def __init__(self, key, col, m):
        self.o = o = np.argsort(key, kind="stable")
        self.key = key = key[o]
        n = len(key)
        blk = key // BIG
        new = np.ones(n, bool)
        new[1:] = blk[1:] != blk[:-1]
        self.starts = starts = np.flatnonzero(new)
        self.blocks = blk[starts]
        bi = np.cumsum(new) - 1
        self.dest = np.arange(n) + bi + 1                    # row of each sorted entry
        self.zero = starts[1:] + np.arange(1, len(starts))   # zero row of each block but the first
        self.col = col[o]
        self.m, self.n = m, n + len(starts)

    def where(self, qblock, reads):
        """[queries, 1 + len(reads)] rows: the start of each query's block, then per (qkey, side) in reads the row
        after its entries with key below qkey (side right: up to it). A query whose block has no entries reads the
        zero row throughout."""
        bi = np.searchsorted(self.blocks, qblock)
        ok = bi < len(self.blocks)
        ok[ok] = self.blocks[bi[ok]] == qblock[ok]
        bi = np.minimum(bi, max(len(self.blocks) - 1, 0))
        pos = [np.searchsorted(self.key, qblock * BIG) + bi]
        pos += [np.searchsorted(self.key, qk, side) + bi for qk, side in reads]
        return np.where(ok[:, None], np.stack(pos, 1), self.n)

    def apply(self, val):
        """val [entries, C] in the entries' original order -> running sums [rows + 1, m, C] (the last row zero)"""
        C = val.shape[1]
        c = np.zeros((self.n + 1, self.m, C))
        c[self.dest, self.col] = val[self.o]
        if len(self.starts) > 1:
            sums = np.add.reduceat(c[self.dest], self.starts, 0)
            c[self.zero] -= sums[:-1]
        np.cumsum(c[:self.n], 0, out=c[:self.n])
        return c


def _halves(ro, Rs, pays, hero, icm, ins, sets):
    """[C][N, k, H] values of terminals with the same players in the same pots"""
    from .deals import Side, _subsets
    from .cards import COMBO_MASK
    N, k, H = Rs[0].shape
    Ct = len(Rs)
    hl = ro.hl
    masks = COMBO_MASK[hl.ids].astype(np.uint64)
    anyR = np.logical_or.reduce([R > 0 for R in Rs])
    support = [np.nonzero((ro.live & (anyR[:, q] | hero[:, q])).any(0))[0] for q in range(k)]
    sp = _split(k, ins, sets, [len(x) for x in support])
    if sp is None:
        return None
    A, B = sp
    sa, sb = Side(A, support, masks), Side(B, support, masks)
    out = np.zeros((Ct, N, k, H))
    if sa.n == 0 or sb.n == 0:
        return out
    UA, UB = _subsets(np, sa, sb)
    s = ro.strength()
    P = len(sets)
    liveA = [i for i, q in enumerate(A) if q in ins]
    liveB = [i for i, q in enumerate(B) if q in ins]
    pis = [m for m in range(1 << len(B)) if m and not m & ~sum(1 << i for i in liveB)] or [0]
    npi = len(pis)
    pidx = np.zeros(1 << len(B), np.int64)
    pidx[pis] = np.arange(npi)
    tabs = [_payoff_table(icm, pay, k, A, B, ins, liveA, sets, pis) for pay in pays]
    lut = tabs[0][0]
    T = np.stack([x[1] for x in tabs])                          # [Ct, codes, 2P + 1, npi, k]
    nc = T.shape[1]
    nr = 2 * P + 1
    inA = [[i for i, q in enumerate(A) if q in E and q in ins] for E in reversed(sets)]     # tau_j: smallest pot first
    ea = np.lexsort((UA.rows, UA.cols))                          # A's entries by half, B's too
    eb = np.lexsort((UB.rows, UB.cols))
    SA, aA, gA = UA.rows[ea].astype(np.int64), UA.cols[ea], UA.val[ea]
    SB, bB = UB.rows[eb].astype(np.int64), UB.cols[eb]
    a0 = np.flatnonzero(np.r_[True, aA[1:] != aA[:-1]])         # every half holds the empty set: one run each
    b0 = np.flatnonzero(np.r_[True, bB[1:] != bB[:-1]])
    nS = int(max(SA.max(), SB.max())) + 1
    heroA = [(i, q) for i, q in enumerate(A) if hero[:, q].any()]
    heroB = [(i, q) for i, q in enumerate(B) if hero[:, q].any()]
    qs = [q for _, q in heroB]
    if heroB:
        Ftop = T[:, :, 2 * P][..., qs]                                                      # [Ct, nc, npi, nq]
        D1 = np.stack([T[:, :, 2 * j + 1] - T[:, :, 2 * j + 2] for j in range(P)], 2)[..., qs]  # [Ct, nc, P, npi, nq]
        D2 = np.stack([T[:, :, 2 * j] - T[:, :, 2 * j + 1] for j in range(P)], 2)[..., qs]
        DD = np.concatenate([D1, D2], 2)                                                    # [Ct, nc, 2P, npi, nq]
    per = max(1, HALF_ENTRIES // max(1, P * len(SA) + len(SB) + sa.n + sb.n))
    for lo in range(0, N, per):
        rows = np.arange(lo, min(N, lo + per))
        nb = len(rows)
        lv = s[rows].astype(np.int64) + 2                       # 0: no hand; dead hands are 1, live 2 and up
        boff = (np.arange(nb) * nS)[:, None]
        if liveB:
            SBv = lv[:, sb.X[:, liveB]]                         # [nb, nB, live]
            mb = SBv.max(2)
            pib = pidx[((SBv == mb[..., None]) * (1 << np.array(liveB))).sum(2)]
        else:
            mb = np.zeros((nb, sb.n), np.int64)
            pib = np.zeros((nb, sb.n), np.int64)
        SAv = lv[:, sa.X]                                       # [nb, nA, |A|]
        if liveA:
            L = SAv[..., liveA]
            rk = (L[..., None, :] < L[..., :, None]).sum(3)
            code = lut[(rk * (len(liveA) + 1) ** np.arange(len(liveA))).sum(2)]
        else:
            code = np.zeros((nb, sa.n), np.int64)
        tau = np.zeros((nb, sa.n, P), np.int64)
        for j, cols in enumerate(inA):
            if cols:
                tau[..., j] = SAv[..., cols].max(2)
        bA = np.repeat(np.arange(nb), len(SA))
        hA = np.tile(aA, nb)
        qS = (boff + SA[None]).ravel()                           # A's entries as (board, card set)
        tq = tau[bA, hA]                                         # [nb * nEA, P]
        bq = np.repeat(np.arange(nb), len(SB))
        hb = np.tile(bB, nb)
        sq = (boff + SB[None]).ravel()
        mq = mb[bq, hb]
        pv = pib[bq, hb]
        ra = (np.arange(nb)[:, None] * len(SA) + a0[None]).ravel()     # runs of A's entries, one per (board, a)
        rb = (np.arange(nb)[:, None] * len(SB) + b0[None]).ravel()
        if heroA:
            # B's weight per (board, card set) in strength order, by pi; A's entries read it at their taus
            scB = _Scan(sq * BIG + mq, pv, npi)
            reads = []
            for j in range(P):
                reads += [(qS * BIG + tq[:, j], "left"), (qS * BIG + tq[:, j], "right")]
            atB = scB.where(qS, reads + [(qS * BIG + BIG - 1, "right")])      # region r lies between reads r and r+1
            cf = code.ravel()
        if heroB:
            # A's weight per (board, card set) by code at each tau; B's entries read the steps above m_b
            scA = _Scan((qS[:, None] * BIG + tq).ravel(), (code[bA, hA][:, None] * P + np.arange(P)).ravel(), nc * P)
            atA = scA.where(sq, [(sq * BIG + mq, "left"), (sq * BIG + mq, "right"), (sq * BIG + BIG - 1, "right")])
            gpi = [np.flatnonzero(pv == c) for c in range(npi)]
        width = max(len(SB) * npi, len(SA) * P * nc * P) * nb
        step = max(1, COL_BYTES // (8 * 4 * max(1, width)))
        for c0 in range(0, Ct, step):
            ts = np.arange(c0, min(Ct, c0 + step))
            Cc = len(ts)
            Rc = np.stack([Rs[t][rows] for t in ts], 1).reshape(nb * Cc, k, H)     # columns (board, terminal)
            PA = sa.product(np, Rc).reshape(sa.n, nb, Cc)
            PB = sb.product(np, Rc).reshape(sb.n, nb, Cc)
            Xb = (np.arange(nb)[:, None] * H)
            if heroA:
                cum = scB.apply(PB[hb, bq])                           # [rows, npi, Cc]
                x = np.diff(cum[atB], axis=1)                               # [nb * nEA, nr, npi, Cc]
                x *= np.tile(gA, nb)[:, None, None, None]
                mass = np.add.reduceat(x, ra, 0)                            # [nb * nA, nr, npi, Cc]
                mass = mass.reshape(nb * sa.n, nr * npi, Cc)
                for i, q in heroA:
                    W = T[ts][..., q].reshape(Cc, nc, nr * npi)
                    Y = np.zeros((nb * sa.n, Cc))
                    for c in range(nc):
                        sel = np.flatnonzero(cf == c)
                        if len(sel):
                            Y[sel] = np.einsum("axt,tx->at", mass[sel], W[:, c])
                    w = sa.product(np, Rc, skip=q).reshape(sa.n, nb, Cc).transpose(1, 0, 2).reshape(nb * sa.n, Cc) * Y
                    idx = (Xb + sa.X[None, :, i]).ravel()
                    for c, t in enumerate(ts):
                        out[t, rows, q] = np.bincount(idx, w[:, c], minlength=nb * H).reshape(nb, H)
            if heroB:
                val = np.tile(gA, nb)[:, None] * PA[hA, bA]                   # [nb * nEA, Cc]
                cum = scA.apply(np.repeat(val, P, 0))                       # [rows, nc * P, Cc]
                x = cum[atA]                                                # [nb * nEB, 4, nc * P, Cc]
                en = (x[:, 3] - x[:, 0]).reshape(-1, nc, P, Cc)
                G = np.concatenate([(x[:, 3] - x[:, 1]).reshape(-1, nc, P, Cc),      # tau >= m_b
                                    (x[:, 3] - x[:, 2]).reshape(-1, nc, P, Cc)], 2)   # tau > m_b
                Z = np.zeros((len(sq), len(qs), Cc))
                for c, sel in enumerate(gpi):
                    if len(sel):
                        Z[sel] = (np.einsum("ext,txq->eqt", en[sel][:, :, 0], Ftop[ts][:, :, c])
                                  + np.einsum("ext,txq->eqt", G[sel].reshape(len(sel), nc * 2 * P, Cc),
                                              DD[ts][:, :, :, c].reshape(Cc, nc * 2 * P, len(qs))))
                Zb = np.add.reduceat(Z, rb, 0)                              # [nb * nB, nq, Cc]
                for c2, (i, q) in enumerate(heroB):
                    w = sb.product(np, Rc, skip=q).reshape(sb.n, nb, Cc).transpose(1, 0, 2).reshape(nb * sb.n, Cc) \
                        * Zb[:, c2]
                    idx = (Xb + sb.X[None, :, i]).ravel()
                    for c, t in enumerate(ts):
                        out[t, rows, q] = np.bincount(idx, w[:, c], minlength=nb * H).reshape(nb, H)
    return out


BIG = 1 << 24       # strengths (plus 2) stay below this


def _payoff_table(icm, pay, k, A, B, ins, liveA, sets, pis):
    """every player's payoff by the order of A's live hands (a code), the region of B's best hand among A's taus
    (below tau_1, on it, between tau_1 and tau_2, ...) and pi, which of B's players hold it: lut [(n+1)^n] code of
    a rank vector, T [codes, 2P + 1, npi, k]"""
    import itertools
    n = len(liveA)
    P = len(sets)
    ranks = sorted({tuple(sum(v < x for v in r) for x in r) for r in itertools.product(range(max(n, 1)), repeat=n)})
    lut = np.zeros((n + 1) ** n, np.int64)
    nr = 2 * P + 1
    T = np.zeros((len(ranks), nr, len(pis), k))
    for c, rk in enumerate(ranks):
        lut[sum(x * (n + 1) ** i for i, x in enumerate(rk))] = c
        lvA = {A[i]: 4 * x + 4 for i, x in zip(liveA, rk)}
        tau = [max([lvA[q] for q in E if q in lvA], default=0) for E in reversed(sets)]
        rep = [tau[0] - 0.5]
        for j in range(P):
            rep += [tau[j], (tau[j] + tau[j + 1]) / 2 if j + 1 < P else tau[j] + 0.5]
        for r in range(nr):
            for c2, m in enumerate(pis):
                order = dict(lvA)
                for i, q in enumerate(B):
                    if q in ins:
                        order[q] = rep[r] if m >> i & 1 else -1.0
                T[c, r, c2] = icm.value(pay, order)
    return lut, T
