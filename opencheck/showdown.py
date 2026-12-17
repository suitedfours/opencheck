"""Exact terminal values with card removal between every player, float64.

At a terminal, player p's value for hand h sums, over every deal of the other players' hands that is disjoint
from h, from the board and from each other, the product of their reaches times p's payoff. A payoff is the sum
over pots of pot * (p's share of it) minus the chips p put in, so one pot or several (side pots) work the same
way. Values for p never use p's own reach, so one pass gives what both p's expected value and p's best response
need.

- 2 players: hands sorted by strength with prefix sums per card, card removal by inclusion-exclusion on the
  hero's two cards, every board at once.
- 3 to 6 players: the hero's hand and all but two of the others are listed explicitly; the last two are summed
  in closed form (`Pair`), exact for any set F of forbidden cards by inclusion-exclusion on F. Ties among
  those two are split exactly by expanding their weights as a polynomial in the number of tied players.
"""
import numpy as np

_numpy = np


def _xp():
    """the array module the 3- and 4-player showdowns run on (numpy, or cupy after opencheck.four.use_gpu())"""
    from . import four
    return four.xp


def _host(a):
    return a.get() if hasattr(a, "get") else a


def _dev(hl):
    """the hand list's index tables on the current array module"""
    xp = _xp()
    key = xp.__name__
    if getattr(hl, "_dev", (None,))[0] != key:
        nb = hl.neighbours()
        hl._dev = (key, {"nb": {k: xp.asarray(v) if xp is not np else v for k, v in nb.items()},
                         "hc": xp.asarray(hl.hc), "cards": xp.asarray(hl.cards)})
    return hl._dev[1]

ENUM_LIMIT = 30_000_000      # largest explicit tuple list per (terminal, board, player); bigger spots are refused
LEVEL_CHUNK = 64             # hero strength levels per batch of closed-form sums
TUPLE_BATCH = 2 ** 20        # explicit tuples per batch of boards (each carries about 600 bytes of indices)
LAZY_CAP = 2 ** 22           # most rows-of-G entries gathered at once, 16 bytes each with their indices


class TooBig(Exception):
    pass


class Payout:
    """who is still in, what each player put in, and the pots: [(players who can win it, chips)]"""
    __slots__ = ("active", "contrib", "pots")

    def __init__(self, active, contrib, pots):
        self.active, self.contrib, self.pots = active, contrib, pots


def card_matrices(W, hc, xp=None):
    """weights [B, H] -> symmetric [B, 52, 52], M[b, x, y] = weight of combo {x, y} (on xp, else the showdown's)"""
    M = (xp or _xp()).zeros((W.shape[0], 52, 52))
    M[:, hc[:, 0], hc[:, 1]] = W
    M[:, hc[:, 1], hc[:, 0]] = W
    return M


def disjoint_weight(f, hl):
    """f [N, H] one player's weights per board -> [N, H]: their total weight on hands disjoint from each hand"""
    per_card = f @ hl.cards
    return f.sum(1, keepdims=True) - per_card[:, hl.hc[:, 0]] - per_card[:, hl.hc[:, 1]] + f


class Ranked:
    """Heads-up showdown sums on N complete boards: for each hand h, the opponent's weight on hands disjoint from
    h that are weaker (lt) or not stronger (le). Total minus the two card groups plus h itself, each a prefix sum
    in strength order, read through index arrays built once per board set."""

    def __init__(self, s, hc, xp=np):
        """s [N, H] strengths (on xp), hc [H, 2] the hands' cards. xp: numpy, or cupy for many() on the GPU (the same
        integer index arrays, built there)"""
        N, H = s.shape
        self.N, self.H = N, H
        ar = lambda m: xp.arange(m, dtype=np.int64)
        order = _sort(s, xp)
        ss = xp.take_along_axis(s, order, 1)
        first, last = _runs(ss, xp)
        rows = ar(N)[:, None]
        lo, hi = xp.empty_like(first), xp.empty_like(last)
        lo[rows, order] = first
        hi[rows, order] = last + 1
        self.order = order + rows * H
        base = rows * (H + 1)
        self.lo, self.hi = lo + base, hi + base
        # two entries per hand (one per card), sorted by card and then by strength
        hc = xp.asarray(hc)
        card = xp.concatenate([hc[:, 0], hc[:, 1]])
        key = card[None, :] * H + xp.concatenate([lo, lo], 1)
        eo = _sort(key, xp)
        ks = xp.take_along_axis(key, eo, 1)
        gfirst, glast = _runs(xp.take_along_axis(xp.broadcast_to(card, key.shape), eo, 1), xp)
        rfirst, rlast = _runs(ks, xp)
        pos = xp.empty_like(eo)
        pos[rows, eo] = xp.broadcast_to(ar(2 * H), eo.shape)
        base = rows * (2 * H + 1)
        pick = lambda a: xp.take_along_axis(a, pos, 1) + base
        self.entry = eo + rows * (2 * H)
        self.g0, self.r0, self.r1, self.g1 = pick(gfirst), pick(rfirst), pick(rlast + 1), pick(glast + 1)

    def below(self, f):
        """f [N, H] -> (lt, le) [N, H]"""
        N, H = self.N, self.H
        C = np.zeros((N, H + 1))
        np.cumsum(f.ravel()[self.order], 1, out=C[:, 1:])
        C = C.ravel()
        E = np.zeros((N, 2 * H + 1))
        np.cumsum(np.concatenate([f, f], 1).ravel()[self.entry], 1, out=E[:, 1:])
        E = E.ravel()
        g0 = E[self.g0]
        lt_cards, le_cards = E[self.r0] - g0, E[self.r1] - g0
        lt = C[self.lo] - lt_cards[:, :H] - lt_cards[:, H:]
        le = C[self.hi] - le_cards[:, :H] - le_cards[:, H:] + f
        return lt, le


    def many(self, f):
        """f [T, N, H] on the current array module -> lt + le [T, N, H]: below() for T weight sets at once"""
        xp = _xp()
        key = xp.__name__
        if getattr(self, "_on", (None,))[0] != key:
            self._on = (key, {a: xp.asarray(getattr(self, a)) for a in ("order", "lo", "hi", "entry", "g0", "r0", "r1")})
        d = self._on[1]
        T, N, H = f.shape
        C = xp.zeros((T, N, H + 1))
        xp.cumsum(f.reshape(T, N * H)[:, d["order"]], 2, out=C[:, :, 1:])
        C = C.reshape(T, -1)
        E = xp.zeros((T, N, 2 * H + 1))
        xp.cumsum(xp.concatenate([f, f], 2).reshape(T, 2 * N * H)[:, d["entry"]], 2, out=E[:, :, 1:])
        E = E.reshape(T, -1)
        g0 = E[:, d["g0"]]
        lt_cards, le_cards = E[:, d["r0"]] - g0, E[:, d["r1"]] - g0
        lt = C[:, d["lo"]] - lt_cards[:, :, :H] - lt_cards[:, :, H:]
        le = C[:, d["hi"]] - le_cards[:, :, :H] - le_cards[:, :, H:] + f
        return lt + le


def values2_rows(ro, Rn, node, p, a1, a2):
    """2 players, one row per (node, player): Rn [V, N, 2, H] reaches on the array module, node [J], p [J], and per
    row the chips won in pots p holds alone (a1) and in pots both contest (a2) -> [J, N, H], p's winnings (the pots
    only: chips put in aren't charged) for every hand (hands that can't be dealt: anything)"""
    xp = _xp()
    d = _dev(ro.hl)
    f = Rn[xp.asarray(node), :, xp.asarray(1 - p)]                  # [J, N, H] the opponent's reach
    pc = f @ d["cards"]
    out = f.sum(-1, keepdims=True) - pc[..., d["hc"][:, 0]] - pc[..., d["hc"][:, 1]] + f
    out *= xp.asarray(a1)[:, None, None]
    sd = np.nonzero(a2)[0]
    if len(sd):
        ranked = ro.ranked(xp)
        J, N, H = f.shape
        step = max(1, CHUNK_BYTES // (N * H * 8))
        for lo in range(0, len(sd), step):
            j = xp.asarray(sd[lo:lo + step])
            out[j] += ranked.many(f[j]) * xp.asarray(a2[sd[lo:lo + step]])[:, None, None]
    return out


def pots2(pay, p):
    """(chips p wins in pots p holds alone, half the chips of the pots both players contest that p is in)"""
    a1 = a2 = 0.0
    for who, amount in pay.pots:
        if p in who:
            if len(who) == 1:
                a1 += amount
            else:
                a2 += 0.5 * amount
    return a1, a2


CHUNK_BYTES = 2 ** 27        # bytes of opponent reaches per batch of heads-up terminals (the sums take ~8x that)


def _sort(a, xp=np):
    """a stable argsort along axis 1 of an int64 array [N, M] (ties broken by position, so any sort gives it)"""
    M = a.shape[1]
    lo = a.min()
    return xp.argsort((a - lo) * M + xp.arange(M, dtype=np.int64)[None], axis=1)


def _runs(a, xp=np):
    """a [N, M] sorted along axis 1 -> (first, last) index of each element's run of equal values"""
    N, M = a.shape
    idx = xp.broadcast_to(xp.arange(M, dtype=np.int64), a.shape)
    new = xp.ones(a.shape, bool)
    new[:, 1:] = a[:, 1:] != a[:, :-1]
    end = xp.ones(a.shape, bool)
    end[:, :-1] = new[:, 1:]
    run = xp.cumsum(new, 1) - 1                          # each element's run, numbered along the row
    at = (xp.arange(N, dtype=np.int64)[:, None] * M + run)
    starts, ends = xp.zeros(N * M, np.int64), xp.zeros(N * M, np.int64)
    starts[at[new]] = idx[new]
    ends[at[end]] = idx[end]
    return starts[at], ends[at]


def values(ro, R, hero, pay):
    """ro: Runouts (the boards); R [N, k, H] reach, zero on hands that touch the board; hero [N, k, H] bool,
    hands whose value is wanted; pay: Payout. Returns v [N, k, H], zero where hero is False."""
    N, k, H = R.shape
    if k == 2:
        out = _values2(ro, R, pay)
    elif k == 3:
        out = _values3(ro, R, [p for p in range(3) if hero[:, p].any()], pay)
    elif k == 4:
        from .four import values4
        out = values4(ro.levels, ro.hc, [R], [pay], [hero])[0]
    else:
        out = np.zeros_like(R)
        for p in range(k):
            out[:, p] = _values_multi(ro, R, p, hero[:, p], pay)
    return np.where(hero, out, 0.0)


def _values2(ro, R, pay):
    out = np.empty_like(R)
    for p in (0, 1):
        f = R[:, 1 - p]
        W = disjoint_weight(f, ro.hl)
        v = -pay.contrib[p] * W
        for who, amount in pay.pots:
            if p not in who:
                continue
            if len(who) == 1:
                v += amount * W
            else:
                lt, le = ro.ranked().below(f)
                v += 0.5 * amount * (lt + le)
        out[:, p] = v
    return out


# ---- 3 players ----
#
# Hero h = {e1, e2}; the other two players hold x (weights g) and y (weights h). Each of x and y falls in a class
# by strength against the hero's hand: 0 weaker, 1 tied, 2 stronger. What the hero gets from a deal depends only
# on the two classes, so the hero's value is sum over x, y disjoint from h and from each other of
# g(x) h(y) K[cx, cy], with K the 3 x 3 payoff kernel of the terminal. With A_i = g on class i, B_j = h on class j,
# and O = the pairs (x != y) that share exactly one card, both avoiding h:
#
#   value = sum_ij K_ij [T(A_i') T(B_j') - sum_{x avoids h} A_i(x) B_j(x) - O_ij]
#
# T(A') is A's weight on hands avoiding h. O is all pairs sharing one card, sum_c r_A(c) r_B(c) - 2 sum_x A B
# (r: per-card sums), less the pairs that touch h. By inclusion-exclusion on the three cards of a pair
# x = {c, a}, y = {c, b}, those are, for each e in h, the pairs sharing c = e (r_A(e) r_B(e) - sum_{x ∋ e} A B),
# plus the pairs where one hand holds a hero card: each such hand z = {e, c'} (a neighbour of h) adds
# B(z) r_A(c') + A(z) r_B(c') - 2 A(z) B(z), and a pair of neighbours {e1, c}, {e2, c} was counted twice and adds
# back A(z) B({e2, c}). Per-card sums by class at the hero's level come from tables over (level, card), so all of
# it costs a few operations per (hero, neighbour) slot. With no strength in the payoff (folds, pots nobody
# contests), K is one number and the same sums come from 52 x 52 card matrices.

SLOTS = 2 ** 21              # (hero, neighbour) slots or table entries per batch of boards in the 3-player showdown
KAPPA = {(): np.ones((3, 3)), (0,): np.array([[1.0] * 3, [0.5] * 3, [0.0] * 3]),
         (0, 1): np.array([[1.0, 0.5, 0.0], [0.5, 1 / 3, 0.0], [0.0, 0.0, 0.0]])}
KAPPA[(1,)] = KAPPA[(0,)].T.copy()


def kernel(pay, p, q):
    """K [3, 3]: player p's payoff by the classes of q[0] and q[1] against p's hand"""
    K = np.full((3, 3), -float(pay.contrib[p]))
    for who, amount in pay.pots:
        if p in who:
            K += amount * KAPPA[tuple(i for i in (0, 1) if q[i] in who)]
    return K


class Classes:
    """per batch of boards: each hand's strength level (dense rank on its board), L levels, and for every
    (hero, neighbour) slot its flat index into [3, n, L, 52] class tables at (class of the neighbour against the
    hero, board, hero's level, the neighbour's other card), and the classes of (neighbour, pt) as an index into K"""

    def __init__(self, s, hl):
        nb = hl.neighbours()
        n, H = s.shape
        self.n = n
        order = np.argsort(s, axis=1, kind="stable")
        ss = np.take_along_axis(s, order, 1)
        new = np.ones(ss.shape, bool)
        new[:, 1:] = ss[:, 1:] != ss[:, :-1]
        lvl = np.empty(s.shape, np.int64)
        np.put_along_axis(lvl, order, np.cumsum(new, 1) - 1, 1)
        self.lvl, self.L = lvl, int(lvl.max()) + 1
        L = self.L
        base = (np.arange(n) * L)[:, None] + lvl                             # [n, H] board and level
        self.flat = base.ravel()
        self.card = [(base * 52 + hl.hc[None, :, j]).ravel() for j in (0, 1)]
        lo = lvl[:, nb["owner"]]
        cz = np.sign(lvl[:, nb["z"]] - lo) + 1
        lvp = np.concatenate([lvl, np.zeros((n, 1), np.int64)], 1)
        cpt = np.where(nb["pt"] == H, 0, np.sign(lvp[:, nb["pt"]] - lo) + 1)
        self.tix = cz * (n * L * 52) + base[:, nb["owner"]] * 52 + nb["c"]          # intp: gathers don't convert
        self.kzp = (cz * 3 + cpt).astype(np.int8)
        xp = _xp()
        if xp is not np:                                # on the GPU: the tables live there
            for key in ("lvl", "flat", "tix", "kzp"):
                setattr(self, key, xp.asarray(getattr(self, key)))
            self.card = [xp.asarray(x) for x in self.card]

    @classmethod
    def batches(cls, s, hl):
        """[(rows, Classes)] covering every row, each batch within SLOTS"""
        P = len(hl.neighbours()["z"])
        ss = np.sort(s, 1)
        levels = 1 + (ss[:, 1:] != ss[:, :-1]).sum(1)
        out, lo = [], 0
        while lo < len(s):
            hi, L = lo + 1, levels[lo]
            while hi < len(s) and (hi + 1 - lo) * max(P, 156 * max(L, levels[hi])) <= SLOTS:
                L = max(L, levels[hi])
                hi += 1
            out.append((slice(lo, hi), cls(s[lo:hi], hl)))
            lo = hi
        return out

    def tables(self, W):
        """W [n, H] -> rc [3, n * L * 52]: per (board, level, card) the weight of hands holding the card that are
        weaker than, as strong as, stronger than the level; tt [3, n, L] the same over all hands"""
        np = _xp()
        n, L = self.n, self.L
        M = n * L * 52
        w = W.ravel()
        at = (np.bincount(self.card[0], w, minlength=M) + np.bincount(self.card[1], w, minlength=M)).reshape(n, L, 52)
        cum = np.cumsum(at, 1)
        rc = np.empty((3, n, L, 52))
        np.subtract(cum, at, out=rc[0])
        rc[1] = at
        np.subtract(cum[:, -1:], cum, out=rc[2])
        tat = np.bincount(self.flat, w, minlength=n * L).reshape(n, L)
        tc = np.cumsum(tat, 1)
        return rc.reshape(3, M), np.stack([tc - tat, tat, tc[:, -1:] - tc])

    def hero(self, rc, tt, W):
        """per hero, at its level: class sums over hands avoiding its cards [3, n, H], and at each of its cards"""
        np = _xp()
        tv = np.take_along_axis(tt, self.lvl[None], 2)
        r1, r2 = rc[:, self.card[0]].reshape(tv.shape), rc[:, self.card[1]].reshape(tv.shape)
        t = tv - r1 - r2
        t[1] += W                                       # the hero's own combo, tied with itself
        return t, r1, r2


def _values3(ro, R, players, pay, dev=False):
    """values [N, 3, H] for the players listed; the per-player tables are built once and shared. dev: R and the
    result on the current array module (else on the host)"""
    out = _xp().zeros(R.shape) if dev else np.zeros_like(R)
    ks = {}
    for p in players:
        q = [x for x in range(3) if x != p]
        K = kernel(pay, p, q)
        if (K == K[0, 0]).all():
            out[:, p] = K[0, 0] * _flat3(R[:, q[0]], R[:, q[1]], ro.hl, dev)
        else:
            ks[p] = (q, K)
    if not ks:
        return out
    xp = _xp()
    nb = _dev(ro.hl)["nb"]
    for rows, c in ro.classes():
        n = rows.stop - rows.start
        Rb = xp.asarray(R[rows])
        one, two = {}, {}
        for q, _ in ks.values():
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
        for p, (q, K) in ks.items():
            v = _classes3(c, one[q[0]], one[q[1]], two[tuple(q)], xp.asarray(K), nb)
            out[rows, p] = v if dev else _host(v)
    return out


def _classes3(c, G, Hh, GH, K, nb):
    """one player's values on one batch of boards, from the other two players' tables G and Hh and their product's"""
    g, rg, (Ag, g1, g2), gz, _, _ = G
    h, rh, (Ah, h1, h2), hz, hpt, _ = Hh
    gh, (Agh, gh1, gh2), tgh = GH
    n = len(g)
    np = _xp()
    dK = np.diag(K)
    quad = lambda a, b: (a * np.tensordot(K, b, 1)).sum(0)
    diag = lambda a: np.tensordot(dK, a, 1)
    RA = K.T @ rg                                       # RA[j] = sum_i K[i, j] r_g,i
    RB = K @ rh                                         # RB[i] = sum_j K[i, j] r_h,j
    S = (RA * rh).sum(0).reshape(n, c.L, 52).sum(2)     # sum_c r_g(c)^T K r_h(c), per level
    O = np.take_along_axis(S - 2 * diag(tgh), c.lvl, 1)
    O -= quad(g1, h1) + quad(g2, h2) - diag(gh1 + gh2)
    O += 2 * diag(gh1 + gh2) - 4 * dK[1] * gh            # neighbours' own A(z) B(z) K[cz, cz]
    term = hz * RA.ravel()[c.tix]
    term += gz * (RB.ravel()[c.tix] - hpt * K.ravel()[c.kzp])
    if np is _numpy:
        O[:, nb["heads"]] -= np.add.reduceat(term, nb["starts"], axis=1)
    else:
        import cupyx
        seg = np.zeros_like(O)
        cupyx.scatter_add(seg, (slice(None), nb["owner"]), term)
        O -= seg
    return quad(Ag, Ah) - diag(Agh) - O


# ---- 3 players, many terminals on the same boards at once ----
# The same sums as _values3 / _classes3, with a leading axis over terminals: every table and slot gather of one batch
# of boards is done for a group of terminals together, each with its own kernel K.

TERM_BYTES = 2 ** 31         # bytes of per-terminal slot and table arrays in one group of 3-player terminals


def values3_many(ro, Rs, pays, players):
    """Rs [T, N, 3, H] reaches on the array module, pays [T] Payouts, players [T] lists of players whose values are
    wanted (their K must depend on strength) -> [T, N, 3, H] on the array module, zero for the other players"""
    xp = _xp()
    T, N, _, H = Rs.shape
    out = xp.zeros(Rs.shape)
    nb = _dev(ro.hl)["nb"]
    P = len(ro.hl.neighbours()["z"])
    for p in range(3):
        ts = [t for t in range(T) if p in players[t]]
        if not ts:
            continue
        q = [x for x in range(3) if x != p]
        K = np.stack([kernel(pays[t], p, q) for t in ts])
        for rows, c in ro.classes():
            n = rows.stop - rows.start
            per = n * (P * 6 + c.L * 52 * 12 + H * 30) * 8
            step = max(1, TERM_BYTES // per)
            for lo in range(0, len(ts), step):
                tsel = ts[lo:lo + step]
                Rb = Rs[xp.asarray(np.array(tsel)), rows]                   # [Tc, n, 3, H]
                G, Hh = (_one_many(c, Rb[:, :, x], nb) for x in q)
                GH = _pair_many(c, Rb[:, :, q[0]] * Rb[:, :, q[1]])
                out[xp.asarray(np.array(tsel)), rows, p] = _classes3_many(c, G, Hh, GH, xp.asarray(K[lo:lo + step]), nb)
    return out


def _tables_many(c, W):
    """Classes.tables for W [Tc, n, H]: rc [3, Tc, n * L * 52], tt [3, Tc, n, L]"""
    xp = _xp()
    Tc, n, H = W.shape
    L = c.L
    M = n * L * 52
    w = W.ravel()
    off = xp.arange(Tc)[:, None] * M
    at = (xp.bincount((c.card[0][None] + off).ravel(), w, minlength=Tc * M)
          + xp.bincount((c.card[1][None] + off).ravel(), w, minlength=Tc * M)).reshape(Tc, n, L, 52)
    cum = xp.cumsum(at, 2)
    rc = xp.empty((3, Tc, n, L, 52))
    xp.subtract(cum, at, out=rc[0])
    rc[1] = at
    xp.subtract(cum[:, :, -1:], cum, out=rc[2])
    tat = xp.bincount((c.flat[None] + xp.arange(Tc)[:, None] * (n * L)).ravel(), w, minlength=Tc * n * L).reshape(Tc, n, L)
    tc = xp.cumsum(tat, 2)
    return rc.reshape(3, Tc, M), xp.stack([tc - tat, tat, tc[:, :, -1:] - tc])


def _hero_many(c, rc, tt, W):
    """Classes.hero for a group of terminals: [3, Tc, n, H] each"""
    Tc, n, H = W.shape
    tv = tt.reshape(3, Tc, n * c.L)[:, :, c.flat].reshape(3, Tc, n, H)
    r1 = rc[:, :, c.card[0]].reshape(3, Tc, n, H)
    r2 = rc[:, :, c.card[1]].reshape(3, Tc, n, H)
    t = tv - r1 - r2
    t[1] += W
    return t, r1, r2


def _one_many(c, W, nb):
    xp = _xp()
    rc, tt = _tables_many(c, W)
    Wp = xp.concatenate([W, xp.zeros(W.shape[:2] + (1,))], 2)
    return W, rc, _hero_many(c, rc, tt, W), Wp[:, :, nb["z"]], Wp[:, :, nb["pt"]], tt


def _pair_many(c, W):
    rc, tt = _tables_many(c, W)
    return W, _hero_many(c, rc, tt, W), tt


def _classes3_many(c, G, Hh, GH, K, nb):
    """_classes3 for a group of terminals, K [Tc, 3, 3] -> [Tc, n, H]"""
    g, rg, (Ag, g1, g2), gz, _, _ = G
    h, rh, (Ah, h1, h2), hz, hpt, _ = Hh
    gh, (Agh, gh1, gh2), tgh = GH
    xp = _xp()
    Tc, n, H = g.shape
    L = c.L
    M = n * L * 52
    dK = xp.stack([K[:, i, i] for i in range(3)], 1)                 # [Tc, 3]

    def quad(a, b):
        return (a * xp.einsum("tij,jt...->it...", K, b)).sum(0)

    def diag(a):
        return xp.einsum("ti,it...->t...", dK, a)

    RA = xp.einsum("tij,itm->jtm", K, rg)                              # RA[j] = sum_i K[i, j] r_g,i
    RB = xp.einsum("tij,jtm->itm", K, rh)                              # RB[i] = sum_j K[i, j] r_h,j
    S = (RA * rh).sum(0).reshape(Tc, n, L, 52).sum(3)                 # [Tc, n, L]
    O = (S - 2 * diag(tgh)).reshape(Tc, n * L)[:, c.flat].reshape(Tc, n, H)
    O -= quad(g1, h1) + quad(g2, h2) - diag(gh1 + gh2)
    O += 2 * diag(gh1 + gh2) - 4 * dK[:, 1, None, None] * gh
    RAt = xp.moveaxis(RA, 1, 0).reshape(Tc, 3 * M)
    RBt = xp.moveaxis(RB, 1, 0).reshape(Tc, 3 * M)
    term = hz * RAt[:, c.tix]
    term += gz * (RBt[:, c.tix] - hpt * K.reshape(Tc, 9)[:, c.kzp])
    if xp is _numpy:
        O[:, :, nb["heads"]] -= np.add.reduceat(term, nb["starts"], axis=2)
    else:
        import cupyx
        seg = xp.zeros_like(O)
        cupyx.scatter_add(seg, (slice(None), slice(None), nb["owner"]), term)
        O -= seg
    return quad(Ag, Ah) - diag(Agh) - O


def _flat3(g, h, hl, dev=False):
    """sum over x, y disjoint from each hand and each other of g(x) h(y), [N, H] (dev: on the array module)"""
    np = _xp()
    d = _dev(hl)
    out = np.empty(g.shape) if dev else _numpy.empty(g.shape)
    step = max(1, SLOTS // 2704)
    e1, e2 = d["hc"][:, 0], d["hc"][:, 1]
    cards = d["cards"]
    for lo in range(0, len(g), step):
        G, Hh = np.asarray(g[lo:lo + step]), np.asarray(h[lo:lo + step])
        gh = G * Hh
        rg, rh, rgh = G @ cards, Hh @ cards, gh @ cards
        Gm, Hm = card_matrices(G, d["hc"]), card_matrices(Hh, d["hc"])
        uH = np.einsum("nec,nc->ne", Hm, rg)
        uG = np.einsum("nec,nc->ne", Gm, rh)
        M = Gm @ Hm
        Tg = G.sum(1, keepdims=True) - rg[:, e1] - rg[:, e2] + G
        Th = Hh.sum(1, keepdims=True) - rh[:, e1] - rh[:, e2] + Hh
        Y = gh.sum(1, keepdims=True) - rgh[:, e1] - rgh[:, e2] + gh
        O = (rg * rh).sum(1, keepdims=True) - 2 * gh.sum(1, keepdims=True)
        O = O - (rg[:, e1] * rh[:, e1] + rg[:, e2] * rh[:, e2] - rgh[:, e1] - rgh[:, e2])
        O -= (uH[:, e1] + uH[:, e2] - Hh * (rg[:, e1] + rg[:, e2]) + uG[:, e1] + uG[:, e2] - G * (rh[:, e1] + rh[:, e2])
              - M[:, e1, e2] - M[:, e2, e1])
        O += 2 * (rgh[:, e1] + rgh[:, e2] - 2 * gh)
        v = Tg * Th - Y - O
        out[lo:lo + step] = v if dev else _host(v)
    return out


class Mat:
    """one player's weights per batch entry, W [B, H], and the per-card sums every pair built on it needs. G is
    the symmetric card matrix of W: G[b, x, y] = weight of combo {x, y}."""

    def __init__(self, W, hl):
        self.W, self.B, self.hl = W, W.shape[0], hl
        self.r = W @ hl.cards                       # r[c] = sum of G's row c
        self.T = W.sum(1)
        self.Wp = np.concatenate([W, np.zeros((self.B, 1))], 1).ravel()     # padded: index hl.n reads 0

    def G(self):
        return card_matrices(self.W, self.hl.hc, np)              # the explicit-tuple path runs on the host


class Pair:
    """sum over pairs of disjoint hands (x for one player, y for another), both avoiding F, of g(x) h(y):

    D2 = T_F(g) T_F(h) - sum_{c not in F} rg_F(c) rh_F(c) + sum_{x avoids F} g(x) h(x), with every F-restricted
    quantity written as the unrestricted one minus corrections that only touch rows and columns in F. What is
    left per tuple is T_F(g) T_F(h) + c0 + sum_{e in F} [z(e) + (rg(e) - gF(e)) (rh(e) - hF(e))] + X_F, where
    gF(e) = sum_{e' in F} G[e, e'] and X_F is the F x F block sum of G o H / 2 - G H.

    X_F is either precomputed per batch entry (52^3 each) or summed per tuple from the rows of G and H at F
    (52 f each), whichever is cheaper for the tuple count at hand, as long as those rows fit in LAZY_CAP."""

    def __init__(self, g, h, ntuples, f):
        self.g, self.h = g, h
        hl = g.hl
        a, b = hl.hc[:, 0], hl.hc[:, 1]
        gh = g.W * h.W
        q = gh @ hl.cards                                               # q[c] = sum_d G[c, d] H[c, d]
        # u[d] = sum_c G[c, d] rh[c] + H[c, d] rg[c]: each hand {a, b} adds g * rh[b] to u[a] and g * rh[a] to u[b]
        u = ((g.W * h.r[:, b] + h.W * g.r[:, b]) @ hl.one_a + (g.W * h.r[:, a] + h.W * g.r[:, a]) @ hl.one_b)
        self.c0 = gh.sum(1) - (g.r * h.r).sum(1)
        self.B = max(g.B, h.B)
        self.z = np.broadcast_to(u - q, (self.B, 52)).ravel()
        self.lazy = ntuples * (f + 1) < self.B * 2704 and ntuples * f * 52 <= LAZY_CAP
        if not self.lazy:
            G, H = g.G(), h.G()
            X = 0.5 * G * H - G @ H
            X = X + np.swapaxes(X, 1, 2)
            idx = np.arange(52)
            X[:, idx, idx] *= 0.5
            self.X = X.ravel()


class Tuples:
    """forbidden cards F [T, f] of the explicit tuples, with li [T] the batch entry of each, and the gathers every
    Pair evaluation on them shares"""

    def __init__(self, F, li, hl):
        self.F, self.li, self.hl = F, li, hl
        T, f = F.shape
        iu, ju = np.triu_indices(f, 1)
        self.inc = np.zeros((len(iu), f))
        self.inc[np.arange(len(iu)), iu] = 1
        self.inc[np.arange(len(iu)), ju] = 1
        self.zero = np.zeros(T, dtype=np.int64)
        self.pair_hand = hl.at[F[:, iu] * 52 + F[:, ju]]              # hand index of each card pair in F
        self._idx = {}

    def idx(self, kind, one):
        """flat indices: into [B, 52] per card of F (card), into padded [B, H + 1] per card pair of F (pair) or
        per card of F and card of the deck (rows), into [B, 52, 52] on and above the diagonal of F x F (diag)"""
        key = (kind, one)
        if key not in self._idx:
            F, hl = self.F, self.hl
            if kind == "card":
                x, width = F, 52
            elif kind == "pair":
                x, width = self.pair_hand, hl.n + 1
            elif kind == "rows":
                x, width = hl.at.reshape(52, 52)[F], hl.n + 1
            else:
                i, j = np.triu_indices(F.shape[1], 0)
                x, width = F[:, i] * 52 + F[:, j], 2704
            self._idx[key] = x if one else x + (self.li * width).reshape((-1,) + (1,) * (x.ndim - 1))
        return self._idx[key]

    def mat(self, m, lazy, memo):
        """per-matrix pieces: T_F, rg(e) - gF(e) [T, f], G above the diagonal of F x F, the rows of G at F if lazy.
        memo holds them for one batch of evaluations, while every Mat in it is alive."""
        key = (id(m), lazy)
        if key not in memo:
            one = m.B == 1
            tri = m.Wp[self.idx("pair", one)]
            rF = m.r.ravel()[self.idx("card", one)]
            TF = m.T[self.zero if one else self.li] - rF @ np.ones(rF.shape[1]) + tri @ np.ones(tri.shape[1])
            rows = m.Wp[self.idx("rows", one)].sum(1) if lazy else None
            memo[key] = (TF, rF - tri @ self.inc, tri, rows)
        return memo[key]

    def eval(self, pr, memo):
        TFg, dg, tg, rowg = self.mat(pr.g, pr.lazy, memo)
        TFh, dh, th, rowh = self.mat(pr.h, pr.lazy, memo)
        one = pr.B == 1
        if pr.lazy:
            X = np.einsum("ij,ij->i", tg, th) - np.einsum("ij,ij->i", rowg, rowh)
        else:
            d = self.idx("diag", one)
            X = pr.X[d] @ np.ones(d.shape[1])
        card = self.idx("card", one)
        return (TFg * TFh + pr.c0[self.zero if one else self.li] + pr.z[card] @ np.ones(card.shape[1])
                + np.einsum("ij,ij->i", dg, dh) + X)


def _values_multi(ro, R, p, hero, pay):
    """R [N, k, H] on N boards, hero [N, H] -> p's values [N, H]. Tuples from many boards are summed together, each
    tagged with its board, so the closed-form sums run once per batch of boards."""
    N, k, H = R.shape
    support = R > 0
    others = sorted((q for q in range(k) if q != p), key=lambda q: (support[:, q].sum(), q))
    enum, closed = others[:k - 3], others[k - 3:]
    est = hero.sum(1)
    for q in enum:
        est = est * np.maximum(1, support[:, q].sum(1))
    if est.max() > ENUM_LIMIT * 4:
        raise TooBig(f"{est.max():.3g} hand tuples for player {p} on one board")
    s = ro.strength() if any(len(who) > 1 for who, _ in pay.pots) else None
    out = np.empty((N, H))
    group = (np.cumsum(est) - est) // TUPLE_BATCH
    starts = np.flatnonzero(np.diff(group, prepend=-1))
    for lo, hi in zip(starts, np.append(starts[1:], N)):
        out[lo:hi] = _batch_values(ro.hl, None if s is None else s[lo:hi], R[lo:hi], support[lo:hi], p,
                                   hero[lo:hi], pay, enum, closed)
    return out


def _batch_values(hl, s, R, support, p, hero, pay, enum, closed):
    N, k, H = R.shape
    mask, hc = hl.mask, hl.hc
    c1, c2 = closed
    # explicit tuples: board, hero hand, and one hand for each enumerated player, pairwise disjoint
    T_row, hands = np.nonzero(hero)
    T_m, T_w, T_idx = mask[hands], np.ones(len(hands)), [hands]
    for q in enum:
        rows, hands = np.nonzero(support[:, q])
        count = np.bincount(rows, minlength=N)[T_row]
        ti = np.repeat(np.arange(len(T_row)), count)
        first = np.repeat(np.searchsorted(rows, T_row) - np.cumsum(count) + count, count)
        xi = hands[first + np.arange(len(ti))]
        ok = (T_m[ti] & mask[xi]) == 0
        ti, xi = ti[ok], xi[ok]
        if len(ti) > ENUM_LIMIT:
            raise TooBig(f"{len(ti):,} hand tuples for player {p}")
        T_row, T_m, T_w = T_row[ti], T_m[ti] | mask[xi], T_w[ti] * R[T_row[ti], q, xi]
        T_idx = [x[ti] for x in T_idx] + [xi]
    out = np.zeros(N * H)
    if len(T_row) == 0:
        return out.reshape(N, H)
    F = np.concatenate([hc[x] for x in T_idx], 1)
    W = Tuples(F, T_row, hl).eval(Pair(Mat(R[:, c1], hl), Mat(R[:, c2], hl), len(T_row), F.shape[1]), {})
    total = -pay.contrib[p] * W
    for who, amount in pay.pots:
        if p not in who:
            continue
        if len(who) == 1:
            total = total + amount * W
        else:
            total = total + amount * _share(s, R, hl, T_row, T_idx, F, enum, closed, who)
    return np.bincount(T_row * H + T_idx[0], T_w * total, minlength=N * H).reshape(N, H)


def _share(s, R, hl, T_row, T_idx, F, enum, closed, who):
    """per tuple: the hero's expected fraction of a pot contested by `who`, summed over the closed players' hands.
    The closed players' weights are split by the hero's strength level on each board: one batch entry per
    (board, level)."""
    T_h = T_idx[0]
    sh = s[T_row, T_h]
    blocked = np.zeros(len(T_h), bool)
    t0 = np.zeros(len(T_h))
    for j, q in enumerate(enum):
        if q in who:
            sq = s[T_row, T_idx[j + 1]]
            blocked |= sq > sh
            t0 += sq == sh
    share = np.zeros(len(T_h))
    keep = np.nonzero(~blocked)[0]
    entries, li = np.unique(T_row[keep] << 23 | sh[keep], return_inverse=True)       # strengths are below 2^23
    f = F.shape[1]
    step = max(LEVEL_CHUNK, 2 ** 20 // R.shape[2])
    for lo in range(0, len(entries), step):
        row, lv = entries[lo:lo + step] >> 23, entries[lo:lo + step] & (2 ** 23 - 1)
        sel = (li >= lo) & (li < lo + len(row))
        tuples = keep[sel]
        tu = Tuples(F[tuples], li[sel] - lo, hl)
        mats = []
        for q in closed:
            if q in who:
                mats.append((Mat(R[row, q] * (s[row] < lv[:, None]), hl), Mat(R[row, q] * (s[row] == lv[:, None]), hl)))
            else:
                mats.append((Mat(R[row, q], hl), None))
        (a1, b1), (a2, b2) = mats
        memo = {}
        pair = lambda g, h: tu.eval(Pair(g, h, len(tuples), f), memo)
        c0, c1, c2 = pair(a1, a2), 0.0, 0.0
        if b2 is not None:
            c1 = c1 + pair(a1, b2)
        if b1 is not None:
            c1 = c1 + pair(b1, a2)
        if b1 is not None and b2 is not None:
            c2 = pair(b1, b2)
        t = t0[tuples]
        share[tuples] = c0 / (1 + t) + c1 / (2 + t) + c2 / (3 + t)
    return share
