"""Exact terminal values with card removal between every player, float64.

For a terminal on a board, each player p and each of p's hands h:

    v_p(h) = sum over deals of the other players' hands (pairwise disjoint, disjoint from h and the board)
             of prod_{q != p} R_q(h_q) * payoff_p(deal)

where R_q is player q's reach at the terminal (range weight times q's action probabilities on the way). The
payoff is net of the chips p put in. Values for p never use p's own reach, so one pass gives what both the
average-strategy EV and p's best response need.

How the sum is done (nothing here comes from a solver's code):
- 2 players: a sort by strength and per-card prefix sums (the usual heads-up showdown, card removal by
  inclusion-exclusion on the hero's two cards).
- 3 to 6 players: the hero's hand and the k-3 smallest other ranges are enumerated explicitly (tuples of pairwise
  disjoint hands); the last two players are summed in closed form, `pair_sum`, which is exact for any set F of
  forbidden cards (inclusion-exclusion on F, O(|F|^3) per tuple after O(52^3) set-up). Ties among the closed
  players are split exactly by expanding their weights as a polynomial in the number of tied players.
- `brute_values` enumerates every deal directly. Tests compare all three on random spots.

Side pots are not handled: every player still in at a showdown must have the same chips in (true whenever
stacks are equal). The game loader checks this.
"""
import numpy as np

from .cards import COMBOS, COMBO_MASK
from .evaluator import strength

ENUM_LIMIT = 30_000_000      # largest explicit tuple list per (terminal, player); bigger spots are refused
LEVEL_CHUNK = 64             # hero strength levels per batch of closed-form sums


class TooBig(Exception):
    pass


def card_matrix(vec, hc):
    """weights over hands -> symmetric 52x52 matrix, M[a, b] = weight of combo {a, b}"""
    M = np.zeros((52, 52))
    M[hc[:, 0], hc[:, 1]] = vec
    M[hc[:, 1], hc[:, 0]] = vec
    return M


class Closed1:
    """sum of one player's weights over hands that avoid a card set F"""

    def __init__(self, G):
        self.G, self.r, self.T = G, G.sum(1), G.sum() / 2

    def eval(self, F):
        G = self.G
        return self.T - self.r[F].sum(1) + 0.5 * G[F[:, :, None], F[:, None, :]].sum((1, 2))


class FSet:
    """forbidden card sets [T, f] with their flat 52x52 pair indices, shared by every closed sum on them"""

    def __init__(self, F):
        self.F = F
        self.flat = F[:, :, None] * 52 + F[:, None, :]

    def rows(self, idx):
        x = FSet.__new__(FSet)
        x.F, x.flat = self.F[idx], self.flat[idx]
        return x


class Closed2:
    """sum over pairs of disjoint hands (x for one player, y for another), both avoiding F, of g(x) h(y).

    D2 = T_F(g) T_F(h) - sum_{c not in F} rg_F(c) rh_F(c) + sum_{x avoids F} g(x) h(x), with every F-restricted
    quantity written as the unrestricted one minus corrections that only touch rows and columns in F.

    G, H: [52, 52] or a batch [B, 52, 52] (one pair of weight matrices per hero strength level); eval takes the
    batch index of each tuple."""

    def __init__(self, G, H):
        G, H = np.broadcast_arrays(G if G.ndim == 3 else G[None], H if H.ndim == 3 else H[None])
        self.G, self.H = np.ascontiguousarray(G), np.ascontiguousarray(H)
        G, H = self.G, self.H
        self.rg, self.rh = G.sum(2), H.sum(2)                          # [B, 52]
        self.Tg, self.Th = G.sum((1, 2)) / 2, H.sum((1, 2)) / 2
        GH = G * H
        self.P = GH.sum((1, 2)) / 2
        self.q = GH.sum(2)
        self.RR = (self.rg * self.rh).sum(1)
        # u[d] = sum_c G[c, d] rh[c] + H[c, d] rg[c]
        self.u = np.einsum("bcd,bc->bd", G, self.rh) + np.einsum("bcd,bc->bd", H, self.rg)
        self.X = 0.5 * GH - G @ H                                      # pair terms over F x F
        self.B = G.shape[0]

    def eval(self, F, li=None):
        """F: forbidden cards [T, f] or an FSet; li: [T] batch index per tuple (default 0)"""
        if not isinstance(F, FSet):
            F = FSet(F)
        F, flat = F.F, F.flat
        if li is None or self.B == 1:
            li = np.zeros(len(F), dtype=np.int64)
        fb = flat + (li * 2704)[:, None, None]
        gF = np.take(self.G, fb).sum(2)          # [T, f]: gF[c] = sum_{e in F} G[c, e], c in F
        hF = np.take(self.H, fb).sum(2)
        lr = li[:, None]
        rgF, rhF = self.rg[lr, F], self.rh[lr, F]
        TFg = self.Tg[li] - rgF.sum(1) + 0.5 * gF.sum(1)
        TFh = self.Th[li] - rhF.sum(1) + 0.5 * hF.sum(1)
        # D2 = TFg TFh - S + PF, with
        #   PF = P - sum_F q + 1/2 sum_{FxF} G o H
        #   S  = RR - sum_F rg rh - [sum_F u - sum_{c in F} (gF rh + hF rg)] + [sum_{FxF} GH - sum_{c in F} gF hF]
        return (TFg * TFh + self.P[li] - self.q[lr, F].sum(1) - self.RR[li] + (rgF * rhF).sum(1) + self.u[lr, F].sum(1)
                - (gF * rhF + hF * rgF).sum(1) + (gF * hF).sum(1) + np.take(self.X, fb).sum((1, 2)))


def card_matrices(W, hc):
    """weights [B, H] -> [B, 52, 52]"""
    M = np.zeros((W.shape[0], 52, 52))
    M[:, hc[:, 0], hc[:, 1]] = W
    M[:, hc[:, 1], hc[:, 0]] = W
    return M


class Board:
    """one complete or partial board and the game's hand list"""

    def __init__(self, board, hands):
        self.board = list(board)
        self.hands = np.asarray(hands)
        self.hc = COMBOS[self.hands]                                   # [H, 2]
        self.mask = COMBO_MASK[self.hands]
        bm = np.uint64(0)
        for c in board:
            bm |= np.uint64(1) << np.uint64(c)
        self.live = (self.mask & bm) == 0                              # hand misses the board
        if len(board) == 5:
            cards7 = np.concatenate([self.hc, np.broadcast_to(np.array(board), (len(self.hands), 5))], 1)
            self.s = strength(cards7)
            self.s[~self.live] = -1
        else:
            self.s = None


def values(bd, R, hero_live, active, contrib, pot_total):
    """bd: Board; R [k, H] reach (zero on hands that touch the board); hero_live [k, H] bool, hands whose value
    is wanted per player; active [k] bool; contrib [k] chips each player has in; pot_total = sum(contrib) + dead.
    Returns v [k, H] (zero where hero_live is False)."""
    k = R.shape[0]
    act = [q for q in range(k) if active[q]]
    showdown = len(act) >= 2
    if showdown:
        if bd.s is None:
            raise ValueError("showdown before the river")
        cs = {round(float(contrib[q]), 9) for q in act}
        if len(cs) > 1:
            raise ValueError("side pots (players still in with different chips in) are not supported")
    if k == 2:
        return _values2(bd, R, hero_live, active, contrib, pot_total, showdown)
    out = np.zeros_like(R)
    for p in range(k):
        out[p] = _values_multi(bd, R, p, hero_live[p], active, contrib, pot_total, showdown)
    return out


def _values2(bd, R, hero_live, active, contrib, P, showdown):
    out = np.zeros_like(R)
    hc = bd.hc
    for p in (0, 1):
        o = 1 - p
        f = R[o]
        G = card_matrix(f, hc)
        r = G.sum(1)
        W = f.sum() - r[hc[:, 0]] - r[hc[:, 1]] + f          # opponent weight disjoint from each hand
        if not showdown:
            pay = (P - contrib[p]) if active[p] else -contrib[p]
            v = pay * W
        else:
            s = bd.s
            lv_vals, lv = np.unique(s, return_inverse=True)
            L = len(lv_vals)
            tot = np.bincount(lv, f, minlength=L)
            card = np.zeros((52, L))
            np.add.at(card, (hc[:, 0], lv), f)
            np.add.at(card, (hc[:, 1], lv), f)
            tot_lt = np.concatenate([[0.0], np.cumsum(tot)[:-1]])
            card_lt = np.concatenate([np.zeros((52, 1)), np.cumsum(card, 1)[:, :-1]], 1)
            a, b = hc[:, 0], hc[:, 1]
            lt = tot_lt[lv] - card_lt[a, lv] - card_lt[b, lv]
            eq = tot[lv] - card[a, lv] - card[b, lv] + f       # f(h) itself was taken off twice
            v = P * (lt + 0.5 * eq) - contrib[p] * W
        out[p] = np.where(hero_live[p], v, 0.0)
    return out


def _values_multi(bd, R, p, hero_live, active, contrib, P, showdown):
    k = R.shape[0]
    H = len(bd.hands)
    others = [q for q in range(k) if q != p]
    support = {q: np.nonzero(R[q] > 0)[0] for q in others}
    others.sort(key=lambda q: (len(support[q]), q))
    enum, (c1, c2) = others[:k - 3], others[k - 3:]
    hero = np.nonzero(hero_live)[0]
    if len(hero) == 0:
        return np.zeros(H)
    est = len(hero)
    for q in enum:
        est *= max(1, len(support[q]))
    if est > ENUM_LIMIT * 4:
        raise TooBig(f"{est:.3g} hand tuples for player {p}")
    # explicit tuples: hero hand + one hand for each enumerated player, pairwise disjoint
    T_h = hero.copy()
    T_m = bd.mask[hero].copy()
    T_w = np.ones(len(hero))
    T_idx = [hero.copy()]
    for q in enum:
        sq = support[q]
        ok = (T_m[:, None] & bd.mask[sq][None, :]) == 0
        ti, qi = np.nonzero(ok)
        if len(ti) > ENUM_LIMIT:
            raise TooBig(f"{len(ti):,} hand tuples for player {p}")
        T_h, T_m, T_w = T_h[ti], T_m[ti] | bd.mask[sq][qi], T_w[ti] * R[q][sq][qi]
        T_idx = [x[ti] for x in T_idx] + [sq[qi]]
    if len(T_h) == 0:
        return np.zeros(H)
    F = FSet(np.concatenate([bd.hc[x] for x in T_idx], 1))               # [T, 2(k-2)] forbidden cards
    hc = bd.hc
    W = Closed2(card_matrix(R[c1], hc), card_matrix(R[c2], hc)).eval(F)
    if not showdown:
        pay = (P - contrib[p]) if active[p] else -contrib[p]
        v = np.bincount(T_h, T_w * W * pay, minlength=H)
        return v
    if not active[p]:
        return np.bincount(T_h, T_w * W * (-contrib[p]), minlength=H)
    s = bd.s
    sh = s[T_h]
    blocked = np.zeros(len(T_h), bool)
    t0 = np.zeros(len(T_h))
    for j, q in enumerate(enum):
        if active[q]:
            sq = s[T_idx[j + 1]]
            blocked |= sq > sh
            t0 += sq == sh
    share = np.zeros(len(T_h))
    keep = np.nonzero(~blocked)[0]
    levels, li = np.unique(sh[keep], return_inverse=True)
    # one batch of weight matrices per hero strength level, LEVEL_CHUNK levels at a time
    for lo in range(0, len(levels), LEVEL_CHUNK):
        lv = levels[lo:lo + LEVEL_CHUNK]
        sel = (li >= lo) & (li < lo + len(lv))
        rows, bi = keep[sel], li[sel] - lo
        parts = []
        for q in (c1, c2):
            if active[q]:
                parts.append((card_matrices(R[q][None, :] * (s[None, :] < lv[:, None]), hc),
                              card_matrices(R[q][None, :] * (s[None, :] == lv[:, None]), hc)))
            else:
                parts.append((card_matrix(R[q], hc)[None], None))
        (a1, b1), (a2, b2) = parts
        Fr = F.rows(rows)
        coef = [Closed2(a1, a2).eval(Fr, bi), 0.0, 0.0]
        if b2 is not None:
            coef[1] = coef[1] + Closed2(a1, b2).eval(Fr, bi)
        if b1 is not None:
            coef[1] = coef[1] + Closed2(b1, a2).eval(Fr, bi)
        if b1 is not None and b2 is not None:
            coef[2] = Closed2(b1, b2).eval(Fr, bi)
        t = t0[rows]
        share[rows] = coef[0] / (1 + t) + coef[1] / (2 + t) + coef[2] / (3 + t)
    v = np.bincount(T_h, T_w * (P * share - contrib[p] * W), minlength=H)
    return v


def brute_values(board, hands, R, hero_live, active, contrib, pot_total):
    """every deal enumerated, for tests (tiny ranges only)"""
    k, H = R.shape
    bd = Board(board, hands)
    sup = [np.nonzero(R[q] > 0)[0] for q in range(k)]
    out = np.zeros((k, H))
    import itertools
    for p in range(k):
        heroes = np.nonzero(bd.live & hero_live[p])[0]
        for h in heroes:
            others = [q for q in range(k) if q != p]
            for tup in itertools.product(*[sup[q] for q in others]):
                idx = dict(zip(others, tup)); idx[p] = h
                m = np.uint64(0); ok = True
                for q in range(k):
                    mq = bd.mask[idx[q]]
                    if (m & mq) != 0 or not bd.live[idx[q]]:
                        ok = False; break
                    m |= mq
                if not ok:
                    continue
                w = 1.0
                for q in others:
                    w *= R[q][idx[q]]
                act = [q for q in range(k) if active[q]]
                if len(act) == 1:
                    pay = pot_total * (p == act[0]) - contrib[p]
                elif not active[p]:
                    pay = -contrib[p]
                else:
                    best = max(bd.s[idx[q]] for q in act)
                    win = [q for q in act if bd.s[idx[q]] == best]
                    pay = (pot_total / len(win) if p in win else 0.0) - contrib[p]
                out[p, h] += w * pay
    return out


def weight_total(bd, R, p, hero_live):
    """W_p(h): total weight of the other players' deals disjoint from h, per hand of p"""
    k = R.shape[0]
    act = np.zeros(k, bool)
    act[p] = True
    contrib = np.zeros(k)
    hl = np.zeros_like(R, dtype=bool)
    hl[p] = hero_live
    v = values(bd, R, hl, act, contrib, 1.0)    # one player in, wins a pot of 1, nothing in: value = weight
    return v[p]
