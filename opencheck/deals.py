"""Terminal values for 5 and 6 players from every deal, as matrix products over all of a street's terminals.

Split the players into two groups, A and B. A "half" deals every player of a group a hand from their range, with
no card twice; a deal is a half of A and a half of B with no card in common. At a terminal, player p's value for
hand h is

  v_p(h) = sum over deals where p holds h of  prod_(q != p) R_q(x_q) * payoff_p(deal)

with payoff_p = sum over the pots p can win of amount * share - p's chips in, and share = 1 / (hands in the pot
tied with p's) when no hand in the pot beats p's, else 0. For p in A this is

  v_p(h) = sum over halves a with p holding h of  PA_-p(a) * sum over b of K(a, b) PB(b)

where PA_-p is the product of the other A players' reaches on a, PB the product of the B players' reaches on b,
and K(a, b) is 0 when a and b share a card and the payoff otherwise. The inner sum over b is a matrix times a
vector, and with every terminal of a street as one column it is a matrix times a matrix. K is built in blocks of
halves of B from the halves' card masks and hand strengths; nothing is approximated and no deal is skipped, so
the only error is float64 rounding in sums of nonnegative terms. Players in B are the same with the roles swapped.

The kernels are: the deals with no shared card (D), for each player's chips in and any pot only they can win, and
for each pot `who` with two or more players and each p in it, D times p's share. A pot whose other players are
all in p's group needs no product of its own: p's share is then known from the half of p's group alone.

On a GPU (CuPy) this is the default for 5 and 6 players: the 6-way river w6-checked + a 2/3-pot bet (2,917
terminals, 23,274 x 23,797 halves) takes about 20 s on an L40. On a CPU the showdown sums are faster, so it's off
there unless walk.DEALS is True."""
import numpy as np

from .cards import COMBO_MASK

LIMIT = 2 * 10 ** 10        # most pairs of halves on one board; bigger spots use the showdown in showdown.py
BLOCK_BYTES = 2 ** 28       # bytes of one block of K
COL_BYTES = 2 ** 31         # bytes of per-terminal columns kept at once (numpy); on the GPU half its free memory


def _xp():
    from . import four
    return four.xp


def _host(a):
    return a.get() if hasattr(a, "get") else a


def halves(players, support, masks):
    """every way to deal `players` one hand each from their support with no card twice: hand indices [n, len],
    card masks [n]"""
    X = np.zeros((1, 0), np.int64)
    M = np.zeros(1, np.uint64)
    for q in players:
        s = support[q]
        i, j = np.nonzero((M[:, None] & masks[s][None]) == 0)
        X = np.concatenate([X[i], s[j][:, None]], 1)
        M = M[i] | masks[s][j]
    return X, M


def split(k, support):
    """the groups (A, B), A with k // 2 players, that make the fewest pairs of halves; their half counts"""
    import itertools
    sizes = [len(s) for s in support]
    best = None
    for A in itertools.combinations(range(k), k // 2):
        B = tuple(q for q in range(k) if q not in A)
        est = float(np.prod([sizes[q] for q in A])) * float(np.prod([sizes[q] for q in B]))
        if best is None or est < best[0]:
            best = (est, A, B)
    return best[1], best[2]


def pairs_estimate(k, support):
    A, B = split(k, support)
    return float(np.prod([len(support[q]) for q in A])) * float(np.prod([len(support[q]) for q in B]))


class Side:
    """one group's halves: hands X [n, g] and card masks; the reach products per column"""

    def __init__(self, players, support, masks):
        self.players = players
        self.X, self.M = halves(players, support, masks)
        self.n = len(self.M)

    def at(self, q):
        return self.players.index(q)

    def product(self, xp, R, skip=None):
        """R [C, k, H] (on xp) -> [n, C]: the product of this group's reaches on each half, leaving out player skip"""
        if not hasattr(self, "_X") or self._X[0] is not xp:
            self._X = (xp, xp.asarray(self.X))
        X = self._X[1]
        out = xp.ones((self.n, R.shape[0]))
        for i, q in enumerate(self.players):
            if q != skip:
                out *= R[:, q, :].T[X[:, i]]
        return out

    def best(self, s, who, skip=None):
        """s [H] strengths on one board -> for the players of `who` in this group (but skip): the strongest strength
        on each half (-1 if none) and how many hold it"""
        idx = [i for i, q in enumerate(self.players) if q in who and q != skip]
        if not idx:
            return np.full(self.n, -1, np.int64), np.zeros(self.n)
        S = s[self.X[:, idx]]
        m = S.max(1)
        return m.astype(np.int64), (S == m[:, None]).sum(1).astype(np.float64)


def board_values(hl, s, live, R, pays, hero):
    """N boards that differ in their last cards: s [N, H] strengths, live [N, H] hands that miss the board, R [N, T,
    k, H] reaches at T terminals, pays their Payouts, hero [N, T, k, H] hands whose values are wanted -> values
    [N, T, k, H]. Every board shares one list of halves (a hand that touches a board has no reach there), and each
    (board, terminal) is a column."""
    xp = _xp()
    N, T, k, H = R.shape
    masks = COMBO_MASK[hl.ids].astype(np.uint64)
    support = [np.nonzero((live[:, None] & ((R[:, :, q] > 0) | hero[:, :, q])).any((0, 1)))[0] for q in range(k)]
    A, B = split(k, support)
    sa, sb = Side(A, support, masks), Side(B, support, masks)
    out = np.zeros((N * T, k, H))
    if sa.n == 0 or sb.n == 0:
        return out.reshape(N, T, k, H)
    # what each column needs: c1 [N T, k] times the no-shared-card kernel, and (board, p, who) -> [(column, amount)]
    c1 = np.zeros((N * T, k))
    jobs = {}
    for t, pay in enumerate(pays):
        c1[t::T] -= pay.contrib
        for who, amount in pay.pots:
            if len(who) == 1:
                c1[t::T, who[0]] += amount
                continue
            for r in range(N):
                for p in who:
                    jobs.setdefault((r, p, tuple(who)), []).append((r * T + t, amount))
    budget = COL_BYTES if xp is np else xp.cuda.Device().mem_info[0] // 2
    nS = _subsets(xp, sa, sb)[0].shape[0]
    per_col = 8 * (sa.n + sb.n) * (6 + k) + 8 * (sa.n * len(A) + sb.n * len(B)) * 4 + 16 * nS
    C = N * T
    step = max(1, min(C, budget // max(1, per_col)))
    Rf = R.reshape(C, k, H)
    for lo in range(0, C, step):
        cols = slice(lo, min(C, lo + step))
        sub = {key: [(c - lo, a) for c, a in v if lo <= c < cols.stop] for key, v in jobs.items()}
        sub = {key: v for key, v in sub.items() if v}
        out[cols] = _columns(xp, sa, sb, s, Rf[cols], c1[cols], sub, H, k)
    return np.where(hero, out.reshape(N, T, k, H), 0.0)


def _columns(xp, sa, sb, s, R, c1, jobs, H, k):
    T = R.shape[0]
    dev = (lambda a: xp.asarray(a)) if xp is not np else (lambda a: a)
    clock = Clock(xp)
    Rd = dev(R)
    PA, PB = sa.product(xp, Rd), sb.product(xp, Rd)
    MA, MB = dev(sa.M), dev(sb.M)
    # each job: its side, the kernel's per-half factors, the columns and their amounts
    work = {"A": [], "B": []}
    UA, UB = _subsets(xp, sa, sb)
    # the no-shared-card products by inclusion-exclusion on the shared cards: sum over b avoiding a of PB(b) is
    # sum over card sets S in a of (-1)^|S| times the PB weight of halves b that hold all of S
    YA1, YB1 = UA.T @ (UB @ PB), UB.T @ (UA @ PA)
    for (r, p, who), cols in jobs.items():
        own, other = (sa, sb) if p in sa.players else (sb, sa)
        L = s[r][own.X[:, own.at(p)]].astype(np.int64)
        m_own, c_own = own.best(s[r], who, skip=p)
        ok = (m_own <= L).astype(np.float64)
        t_own = np.where(m_own == L, c_own, 0.0)
        idx = dev(np.array([t for t, _ in cols]))
        amt = np.array([a for _, a in cols])
        m_oth, c_oth = other.best(s[r], who)
        local = bool((m_oth < 0).all())
        work["A" if own is sa else "B"].append(dict(
            p=p, idx=idx, amt=amt, local=local, L=dev(L[:, None]), ok=dev(ok[:, None]), t=dev(t_own[:, None]),
            m=dev(m_oth[None, :]), c=dev(c_oth[None, :]), Y=None if local else xp.zeros((own.n, len(idx)))))
    for side, name in ((sb, "A"), (sa, "B")):           # each job's columns of the other side's products, once
        P = PB if name == "A" else PA
        for j in work[name]:
            if not j["local"]:
                j["P"] = P[:, j["idx"]]
    clock("setup")
    bt = max(1, min(sb.n, BLOCK_BYTES // (8 * max(1, sa.n))))
    for lo in range(0, sb.n, bt):
        bl = slice(lo, min(sb.n, lo + bt))
        if not any(not j["local"] for j in work["A"] + work["B"]):
            break
        D = _disjoint(xp, MA[:, None], MB[None, bl])
        for j in work["A"]:
            if not j["local"]:
                K = _share(xp, D, j["L"], j["ok"], j["t"], j["m"][:, bl], j["c"][:, bl])
                j["Y"] += K @ j["P"][bl]
        for j in work["B"]:
            if not j["local"]:
                K = _share(xp, D.T, j["L"][bl], j["ok"][bl], j["t"][bl], j["m"], j["c"])
                j["Y"][bl] = K @ j["P"]
    clock("products")
    out = np.zeros((T, k, H))
    for side, Y1, name in ((sa, YA1, "A"), (sb, YB1, "B")):
        for p in side.players:
            acc = Y1 * dev(c1[:, p][None, :])
            for j in work[name]:
                if j["p"] != p:
                    continue
                amt = dev(j["amt"][None, :])
                if j["local"]:
                    f = j["ok"] / (1.0 + j["t"])
                    acc[:, j["idx"]] += amt * f * Y1[:, j["idx"]]
                else:
                    acc[:, j["idx"]] += amt * j["Y"]
            acc *= side.product(xp, Rd, skip=p)
            E = np.zeros((H, side.n))
            E[side.X[:, side.at(p)], np.arange(side.n)] = 1.0
            out[:, p, :] = _host(dev(E) @ acc).T
    clock("read out")
    return out


class Clock:
    """OPENCHECK_PROFILE=1: seconds per phase of the deal products on stderr"""

    def __init__(self, xp):
        import os, time
        self.on, self.xp, self.time = bool(os.environ.get("OPENCHECK_PROFILE")), xp, time
        self.t = time.perf_counter()

    def __call__(self, what):
        if not self.on:
            return
        import sys
        if self.xp is not np:
            self.xp.cuda.Device().synchronize()
        now = self.time.perf_counter()
        print(f"deals: {what} {now - self.t:.3f} s", file=sys.stderr, flush=True)
        self.t = now


def _subsets(xp, sa, sb):
    """sparse UA [S, nA], UB [S, nB]: UB[S, b] = 1 when half b holds every card of S, UA[S, a] = (-1)^|S| when half
    a does, over the card sets S both sides hold (the empty set included). Then (UA^T UB)[a, b] = sum over S in
    a and b of (-1)^|S| = 1 if a and b share no card, else 0."""
    key = getattr(sa, "_subsets", None)
    if key is not None and key[0] is sb and key[1] is xp:
        return key[2]
    sets = []
    for side in (sa, sb):
        cards = np.sort(np.unpackbits(side.M.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").nonzero()[1]
                        .reshape(side.n, -1), 1).astype(np.uint64)
        m = cards.shape[1]
        sub = np.zeros((side.n, 1 << m), np.uint64)
        size = np.zeros(1 << m, np.int64)
        for j in range(1, 1 << m):
            low = j & -j
            i = low.bit_length() - 1
            sub[:, j] = sub[:, j ^ low] | (np.uint64(1) << cards[:, i])
            size[j] = size[j ^ low] + 1
        sets.append((sub, size))
    common = np.intersect1d(np.unique(sets[0][0]), np.unique(sets[1][0]))
    out = []
    for side, (sub, size), sign in ((sa, sets[0], True), (sb, sets[1], False)):
        pos = np.searchsorted(common, sub)
        hit = (pos < len(common)) & (common[np.minimum(pos, len(common) - 1)] == sub)
        rows, cols = pos[hit], np.nonzero(hit)[0]
        val = np.where(size[np.nonzero(hit)[1]] % 2, -1.0, 1.0) if sign else np.ones(len(rows))
        if xp is np:
            out.append(_Sparse(rows, cols, val, (len(common), side.n)))
        else:
            from cupyx.scipy.sparse import csr_matrix
            rows, cols, val = xp.asarray(rows), xp.asarray(cols), xp.asarray(val)
            out.append(csr_matrix((val, (rows, cols)), shape=(len(common), side.n)))
    sa._subsets = (sb, xp, tuple(out))
    return sa._subsets[2]


class _Sparse:
    """a sparse matrix from (row, column, value) entries, enough of one for the products above (numpy only)"""

    def __init__(self, rows, cols, val, shape):
        self.rows, self.cols, self.val, self.shape = rows, cols, val, shape

    @property
    def T(self):
        return _Sparse(self.cols, self.rows, self.val, self.shape[::-1])

    def __matmul__(self, P):
        out = np.zeros((self.shape[0], P.shape[1]))
        np.add.at(out, self.rows, self.val[:, None] * P[self.cols])
        return out


def _disjoint(xp, ma, mb):
    if xp is np:
        return ((ma & mb) == 0).astype(np.float64)
    return _gpu_kernels()["disjoint"](ma, mb)


def _share(xp, D, L, ok, t, m, c):
    """D times p's share: ok and no stronger hand of the other group (m <= L), split with every tied hand"""
    if xp is np:
        return D * np.where(m <= L, ok / (1.0 + t + np.where(m == L, c, 0.0)), 0.0)
    return _gpu_kernels()["share"](D, L, ok, t, m, c)


_K = {}


def _gpu_kernels():
    if not _K:
        import cupy
        _K["disjoint"] = cupy.ElementwiseKernel(
            "uint64 ma, uint64 mb", "float64 d", "d = (ma & mb) == 0 ? 1.0 : 0.0", "oc_disjoint")
        _K["share"] = cupy.ElementwiseKernel(
            "float64 d, int64 L, float64 ok, float64 t, int64 m, float64 c", "float64 k",
            "k = m <= L ? d * (ok / (1.0 + t + (m == L ? c : 0.0))) : 0.0", "oc_share")
    return _K


def street(ro, Rs, pays, heroes):
    """every terminal of a street on the rows of ro: Rs [N, k, H] each -> values [N, k, H] each"""
    N = len(ro)
    R = np.stack(Rs, 1)                       # [N, T, k, H]
    hero = np.stack(heroes, 1)
    contested = any(len(who) > 1 for pay in pays for who, _ in pay.pots)
    s = ro.strength() if contested else np.zeros((N, ro.hl.n), np.int64)
    out = board_values(ro.hl, s, ro.live, R, pays, hero)
    return [out[:, t] for t in range(len(Rs))]


def fits(ro, R, hero):
    """whether this street's boards are small enough for the deal products (all its boards share one list of halves)"""
    k = R.shape[1]
    support = [np.nonzero((ro.live & ((R[:, q] > 0) | hero[:, q])).any(0))[0] for q in range(k)]
    return pairs_estimate(k, support) <= LIMIT
