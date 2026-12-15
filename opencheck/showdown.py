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


def card_matrices(W, hc):
    """weights [B, H] -> symmetric [B, 52, 52], M[b, x, y] = weight of combo {x, y}"""
    M = np.zeros((W.shape[0], 52, 52))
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

    def __init__(self, s, hc):
        N, H = s.shape
        self.N, self.H = N, H
        order = np.argsort(s, axis=1, kind="stable")
        ss = np.take_along_axis(s, order, 1)
        first, last = _runs(ss)
        lo, hi = np.empty_like(first), np.empty_like(last)
        np.put_along_axis(lo, order, first, 1)
        np.put_along_axis(hi, order, last + 1, 1)
        self.order = order + np.arange(N)[:, None] * H
        base = np.arange(N)[:, None] * (H + 1)
        self.lo, self.hi = lo + base, hi + base
        # two entries per hand (one per card), sorted by card and then by strength
        card = np.concatenate([hc[:, 0], hc[:, 1]])
        key = card[None, :] * H + np.concatenate([lo, lo], 1)
        eo = np.argsort(key, axis=1, kind="stable")
        ks = np.take_along_axis(key, eo, 1)
        gfirst, glast = _runs(np.take_along_axis(np.broadcast_to(card, key.shape), eo, 1))
        rfirst, rlast = _runs(ks)
        pos = np.empty_like(eo)
        np.put_along_axis(pos, eo, np.broadcast_to(np.arange(2 * H), eo.shape), 1)
        base = np.arange(N)[:, None] * (2 * H + 1)
        pick = lambda a: np.take_along_axis(a, pos, 1) + base
        self.entry = eo + np.arange(N)[:, None] * (2 * H)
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


def _runs(a):
    """a [N, M] sorted along axis 1 -> (first, last) index of each element's run of equal values"""
    N, M = a.shape
    idx = np.broadcast_to(np.arange(M), a.shape)
    new = np.ones(a.shape, bool)
    new[:, 1:] = a[:, 1:] != a[:, :-1]
    first = np.maximum.accumulate(np.where(new, idx, 0), 1)
    end = np.ones(a.shape, bool)
    end[:, :-1] = new[:, 1:]
    last = M - 1 - np.maximum.accumulate(np.where(end[:, ::-1], idx, 0), 1)[:, ::-1]
    return first, last


def values(ro, R, hero, pay):
    """ro: Runouts (the boards); R [N, k, H] reach, zero on hands that touch the board; hero [N, k, H] bool,
    hands whose value is wanted; pay: Payout. Returns v [N, k, H], zero where hero is False."""
    N, k, H = R.shape
    if k == 2:
        out = _values2(ro, R, pay)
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


class Mat:
    """one player's weights per batch entry, W [B, H], and the per-card sums every pair built on it needs. G is
    the symmetric card matrix of W: G[b, x, y] = weight of combo {x, y}."""

    def __init__(self, W, hl):
        self.W, self.B, self.hl = W, W.shape[0], hl
        self.r = W @ hl.cards                       # r[c] = sum of G's row c
        self.T = W.sum(1)
        self.Wp = np.concatenate([W, np.zeros((self.B, 1))], 1).ravel()     # padded: index hl.n reads 0

    def G(self):
        return card_matrices(self.W, self.hl.hc)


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
