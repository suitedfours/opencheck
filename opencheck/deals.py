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
the only error is float64 rounding. Players in B are the same with the roles swapped.

Two kinds of products. The deals with no shared card (for each player's chips in and any pot only they can win)
are summed by inclusion-exclusion over the card sets the two halves share, as two sparse products. For each pot
with two or more players and each p in it, K is built in blocks from the halves' card masks and strengths, only
on own halves where p beats the rest of its group, sorted by p's strength against the other side's halves sorted
by their strongest hand in the pot, so each block only meets the own halves strong enough to win anything. A pot
whose other players are all in p's group needs no product of its own: p's share is then known from the half of
p's group alone.

On a GPU (CuPy) this is the default for 5 and 6 players: the 6-way river w6-checked + a 2/3-pot bet (2,917
terminals, 23,274 x 23,797 halves) takes about 4 s on an A100. On a CPU the showdown sums are faster, so it's off
there unless walk.DEALS is True."""
import numpy as np

from .cards import COMBO_MASK

LIMIT = 2 * 10 ** 10        # most pairs of halves on one board (dense blocks); bigger spots use showdown.py
HALVES_LIMIT = 6 * 10 ** 7  # with PREFIX: most halves (product of the supports, both groups together)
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

    def dev_X(self, xp):
        if not hasattr(self, "_X") or self._X[0] is not xp:
            self._X = (xp, xp.asarray(self.X))
        return self._X[1]

    def dbest(self, xp, s, who, skip, key):
        """best() on xp with s on xp: kept per board like best()"""
        memo = self.__dict__.setdefault("_dbest", {})
        if memo.get("board", key) != key:
            memo.clear()
        memo["board"] = key
        k = (xp, tuple(q for q in who if q in self.players and q != skip))
        if k not in memo:
            idx = [i for i, q in enumerate(self.players) if q in k[1]]
            if not idx:
                memo[k] = (xp.full(self.n, -1, np.int64), xp.zeros(self.n, np.int64))
            else:
                S = s[self.dev_X(xp)[:, idx]]
                m = S.max(1)
                memo[k] = (m, (S == m[:, None]).sum(1).astype(np.int64))
        return memo[k]

    def cells(self, xp, ix):
        """this side's (half, subset) pairs whose subset both sides hold, in half order: subset index (int32), half
        (int32) and ones, and the row pointer per half"""
        got = getattr(self, "_cells", None)
        if got is None or got[4] is not xp:
            ok = ix >= 0
            cnt = ok.sum(1)
            ptr = xp.concatenate([xp.zeros(1, np.int64), xp.cumsum(cnt)]).astype(np.int32)
            vb = xp.nonzero(ok)[0].astype(np.int32)
            self._cells = got = (ix[ok], vb, xp.ones(len(vb)), ptr, xp)
        return got[0], got[1], got[2]

    def best(self, s, who, skip=None, key=None):
        """s [H] strengths on one board -> for the players of `who` in this group (but skip): the strongest strength
        on each half (-1 if none) and how many hold it. With a key (the board), kept for the next call."""
        if key is not None:
            memo = self.__dict__.setdefault("_best", {})
            if memo.get("board", key) != key:          # one board at a time (callers go board by board)
                memo.clear()
            memo["board"] = key
            k = (key, tuple(q for q in who if q in self.players and q != skip))
            if k not in memo:
                memo[k] = self.best(s, who, skip)
            return memo[k]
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
    if xp is np:
        budget = COL_BYTES
    else:               # free device memory, counting what CuPy's pool holds but isn't using
        budget = int((xp.cuda.Device().mem_info[0] + xp.get_default_memory_pool().free_bytes()) * 0.6)
    nS = common_index(xp, sa, sb)[2]
    if PREFIX:          # PA, PB, YA1, YB1, a player's sums and the read-out (the pots are done by _pots)
        per_col = 8 * (sa.n + sb.n) * 4 + 8 * (sa.n * len(A) + sb.n * len(B)) + 16 * max(sa.n, sb.n) + 16 * nS
    else:
        per_col = 8 * (sa.n + sb.n) * (6 + k) + 8 * (sa.n * len(A) + sb.n * len(B)) * 4 + 16 * nS
    C = N * T
    step = max(1, min(C, budget // max(1, per_col)))
    Rf = R.reshape(C, k, H)
    for lo in range(0, C, step):
        cols = slice(lo, min(C, lo + step))
        sub = {key: [(c - lo, a) for c, a in v if lo <= c < cols.stop] for key, v in jobs.items()}
        sub = {key: v for key, v in sub.items() if v}
        out[cols] = _columns(xp, sa, sb, s, Rf[cols], c1[cols], sub, H, k)
    if PREFIX:
        _pots(xp, sa, sb, s, Rf, jobs, out)
    return np.where(hero, out.reshape(N, T, k, H), 0.0)


def _columns(xp, sa, sb, s, R, c1, jobs, H, k):
    T = R.shape[0]
    dev = (lambda a: xp.asarray(a)) if xp is not np else (lambda a: a)
    clock = Clock(xp)
    Rd = dev(R)
    PA, PB = sa.product(xp, Rd), sb.product(xp, Rd)
    # each job: its side, the kernel's per-half factors, the columns and their amounts
    work = {"A": [], "B": []}
    # the no-shared-card products by inclusion-exclusion on the shared cards: sum over b avoiding a of PB(b) is
    # sum over card sets S in a of (-1)^|S| times the PB weight of halves b that hold all of S (_subsets' UA, UB, a
    # chunk of halves at a time)
    ia, ib, nS = common_index(xp, sa, sb)
    YA1, YB1 = _through(xp, ia, ib, nS, PB, True), _through(xp, ib, ia, nS, PA, False)
    for (r, p, who), cols in sorted(jobs.items(), key=lambda kv: kv[0][0]):
        own, other = (sa, sb) if p in sa.players else (sb, sa)
        if PREFIX and bool((other.dbest(xp, dev(s[r].astype(np.int64)), who, None, r)[0] >= 0).any()):
            continue                                    # a pot with players on both sides: _pots does it
        L = s[r][own.X[:, own.at(p)]].astype(np.int64)
        m_own, c_own = own.best(s[r], who, skip=p, key=r)
        ok = (m_own <= L).astype(np.float64)
        t_own = np.where(m_own == L, c_own, 0.0)
        idx = dev(np.array([t for t, _ in cols]))
        amt = np.array([a for _, a in cols])
        m_oth, c_oth = other.best(s[r], who, key=r)
        j = dict(p=p, idx=idx, amt=amt, local=bool((m_oth < 0).all()), ok=dev(ok[:, None]), t=dev(t_own[:, None]))
        work["A" if own is sa else "B"].append(j)
        if j["local"]:
            continue
        # p's share is 0 unless p beats the rest of its own group (ok) and every hand of the other group's players
        # in the pot (m <= L).
        rows = np.nonzero(ok)[0]
        if PREFIX:                      # done by _pots, over every column at once
            j["done"] = True
            continue
        # Dense blocks: own halves with ok, by p's strength, and the other group's halves by m: each block of the
        # other side then only meets a run of the strongest own halves.
        rows = rows[np.argsort(L[rows], kind="stable")]
        order = np.argsort(m_oth, kind="stable")
        P = (PB if own is sa else PA)[dev(order)][:, idx]
        Y = xp.zeros((len(rows), len(cols)))
        Mr, Lr, tr = dev(own.M[rows][:, None]), L[rows], dev(t_own[rows][:, None])
        Lr_d = dev(Lr[:, None])
        Mo, mo, co = dev(other.M[order][None, :]), m_oth[order], dev(c_oth[order][None, :])
        mo_d = dev(mo[None, :])
        bt = max(1, min(other.n, BLOCK_BYTES // (8 * max(1, len(rows)))))
        for lo in range(0, other.n, bt):
            hi = min(other.n, lo + bt)
            first = int(np.searchsorted(Lr, mo[lo], "left"))       # own halves strong enough for this block
            if first == len(rows):
                break
            K = _share(xp, Mr[first:], Mo[:, lo:hi], Lr_d[first:], tr[first:], mo_d[:, lo:hi], co[:, lo:hi])
            Y[first:] += K @ P[lo:hi]
        j["Y"] = (dev(rows), Y)
    clock("products")
    out = np.zeros((T, k, H))
    for side, Y1, name in ((sa, YA1, "A"), (sb, YB1, "B")):
        for p in side.players:
            acc = Y1 * dev(c1[:, p][None, :])
            for j in work[name]:
                if j["p"] != p or j.get("done"):
                    continue
                amt = dev(j["amt"][None, :])
                if j["local"]:
                    f = j["ok"] / (1.0 + j["t"])
                    acc[:, j["idx"]] += amt * f * Y1[:, j["idx"]]
                else:
                    rows, Y = j["Y"]
                    sub = acc[:, j["idx"]]
                    sub[rows] += amt * Y
                    acc[:, j["idx"]] = sub
            acc *= side.product(xp, Rd, skip=p)
            rd = side.__dict__.setdefault("_readout", {})
            if (p, xp) not in rd:
                rd[(p, xp)] = _csr(xp, dev(side.X[:, side.at(p)]), dev(np.arange(side.n)), H, side.n)
            E = rd[(p, xp)]
            out[:, p, :] = _host(E @ acc).T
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


def common_index(xp, sa, sb):
    """for each side, [n, 2^c] int32: the index of each card subset of each half in the sorted list of card sets
    both sides hold (the empty set included), -1 when only this side holds it; and that list's length. The subsets
    are made HALF_CHUNK halves at a time, so their uint64 masks never exist for every half at once."""
    got = getattr(sa, "_cidx", None)
    if got is not None and got[0] is sb and got[1] is xp:
        return got[2]
    uniq = []
    for side in (sa, sb):
        parts = [xp.unique(sub) for _, _, sub in _sub_chunks(xp, side)]
        uniq.append(xp.unique(xp.concatenate(parts)) if parts else xp.zeros(0, np.uint64))
    common = uniq[0][_member(xp, uniq[1], uniq[0])] if len(uniq[1]) else uniq[0][:0]
    out = []
    for side in (sa, sb):
        idx = None
        for lo, hi, sub in _sub_chunks(xp, side):
            if idx is None:
                idx = xp.empty((side.n, sub.shape[1]), np.int32)
            pos = xp.searchsorted(common, sub)
            hit = (pos < len(common)) & (common[xp.minimum(pos, len(common) - 1)] == sub)
            idx[lo:hi] = xp.where(hit, pos, -1)
            del pos, hit, sub
        out.append(idx if idx is not None else xp.zeros((0, 1), np.int32))
    sa._cidx = (sb, xp, (out[0], out[1], len(common)))
    return sa._cidx[2]


def _sub_chunks(xp, side):
    """(lo, hi, every card subset of halves lo:hi as uint64 masks [hi - lo, 2^c]) over the side's halves"""
    for lo in range(0, side.n, HALF_CHUNK):
        hi = min(side.n, lo + HALF_CHUNK)
        sub, _ = submasks_of(xp, side.M[lo:hi])
        yield lo, hi, sub


def _u_chunks(xp, idx, nS, signed):
    """the side's rows of UA / UB (see _subsets) HALF_CHUNK halves at a time: (lo, hi, U [nS, hi - lo]) on xp"""
    J = idx.shape[1]
    sign = xp.asarray(np.where(np.array([bin(x).count("1") for x in range(J)]) % 2, -1.0, 1.0))
    for lo in range(0, idx.shape[0], HALF_CHUNK):
        hi = min(idx.shape[0], lo + HALF_CHUNK)
        part = idx[lo:hi]
        ok = part >= 0
        if xp is np:
            rows, j = np.nonzero(ok)
            yield lo, hi, _Sparse(part[rows, j], rows, sign[j] if signed else np.ones(len(rows)), (nS, hi - lo))
            continue
        from cupyx.scipy.sparse import csr_matrix
        ptr = xp.concatenate([xp.zeros(1, np.int64), xp.cumsum(ok.sum(1))]).astype(np.int32)
        val = (xp.broadcast_to(sign, part.shape) if signed else xp.ones(part.shape))[ok]
        yield lo, hi, csr_matrix((val, part[ok], ptr), shape=(hi - lo, nS)).T
        del ok, val, ptr


def _through(xp, io, ix, nS, P, own_signed):
    """U_own^T (U_other P): for each own half, the sum over card sets S it holds (signed (-1)^|S| on whichever side
    _subsets signs, side A) of the P weight of the other side's halves holding S"""
    acc = xp.zeros((nS, P.shape[1]))
    for lo, hi, U in _u_chunks(xp, ix, nS, not own_signed):
        acc += U @ P[lo:hi]
    out = xp.empty((io.shape[0], P.shape[1]))
    for lo, hi, U in _u_chunks(xp, io, nS, own_signed):
        out[lo:hi] = U.T @ acc
    return out


HALF_CHUNK = 2 ** 20        # halves whose card subsets (and their sparse rows) are made at once


def _subsets(xp, sa, sb):
    """sparse UA [S, nA], UB [S, nB]: UB[S, b] = 1 when half b holds every card of S, UA[S, a] = (-1)^|S| when half
    a does, over the card sets S both sides hold (the empty set included). Then (UA^T UB)[a, b] = sum over S in
    a and b of (-1)^|S| = 1 if a and b share no card, else 0."""
    key = getattr(sa, "_subsets", None)
    if key is not None and key[0] is sb and key[1] is xp:
        return key[2]
    ia, ib, nS = common_index(xp, sa, sb)
    out = []
    for side, idx, signed in ((sa, ia, True), (sb, ib, False)):
        sign = np.where(np.array([bin(x).count("1") for x in range(idx.shape[1])]) % 2, -1.0, 1.0)
        if xp is np:
            rows, j = np.nonzero(idx >= 0)
            out.append(_Sparse(idx[rows, j], rows, sign[j] if signed else np.ones(len(rows)), (nS, side.n)))
            continue
        # the transpose as CSR with rows (halves) in order, so no sort and no int64 coordinate lists
        from cupyx.scipy.sparse import csr_matrix
        ok = idx >= 0
        ptr = xp.concatenate([xp.zeros(1, np.int64), xp.cumsum(ok.sum(1))]).astype(np.int32)
        val = (xp.broadcast_to(xp.asarray(sign), idx.shape) if signed else xp.ones(idx.shape))[ok]
        out.append(csr_matrix((val, idx[ok], ptr), shape=(side.n, nS)).T)
        del ok, val
    sa._subsets = (sb, xp, tuple(out))
    return sa._subsets[2]


def _sp(xp, r, c, v, shape):
    if xp is np:
        return _Sparse(r, c, v, shape)
    from cupyx.scipy.sparse import csr_matrix
    return csr_matrix((v, (r, c)), shape=shape)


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


PREFIX = True       # the pot products by inclusion-exclusion and strength prefix sums (_prefix); False: dense blocks


def submasks(xp, side):
    """every card subset of each half: masks [n, 2^c] (uint64, on xp) and (-1)^|S| per subset index [2^c]"""
    got = getattr(side, "_sub", None)
    if got is not None and got[0] is xp:
        return got[1], got[2]
    sub, sign = submasks_of(xp, side.M)
    side._sub = (xp, sub, sign)
    return sub, sign


def submasks_of(xp, M):
    """every card subset of each card mask in M [n] (uint64, each with the same card count): [n, 2^c] and signs"""
    n = len(M)
    c = int(np.unpackbits(M[:1].view(np.uint8)).sum()) if n else 0
    cards = np.sort(np.unpackbits(M.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").nonzero()[1]
                    .reshape(n, -1), 1).astype(np.uint64) if n else np.zeros((0, c), np.uint64)
    bits = [xp.asarray(np.uint64(1) << cards[:, i]) for i in range(c)]
    sub = xp.zeros((n, 1 << c), np.uint64)
    size = np.zeros(1 << c, np.int64)
    for j in range(1, 1 << c):
        low = j & -j
        i = low.bit_length() - 1
        sub[:, j] = sub[:, j ^ low] | bits[i]
        size[j] = size[j ^ low] + 1
    sign = np.where(size % 2, -1.0, 1.0)
    return sub, sign


def _pots(xp, sa, sb, s, R, jobs, out):
    """the pots with players on both sides, added to out [C, k, H]: per (board, pot, side), the other side's cells
    are built once and every column of the pot goes through them in chunks; a player's values for a chunk are read
    out at once, so nothing per column outlives its chunk. Everything per half stays on xp."""
    clock = Clock(xp)
    dev = (lambda a: xp.asarray(a)) if xp is not np else (lambda a: a)
    H = out.shape[2]
    ia, ib, nS = common_index(xp, sa, sb)
    groups = {}
    for (r, p, who), cols in jobs.items():
        groups.setdefault((r, who, p in sa.players), []).append((p, cols))
    board = None
    for (r, who, a_own), ps in sorted(groups.items(), key=lambda kv: kv[0][0]):
        own, other = (sa, sb) if a_own else (sb, sa)
        if r != board:
            board, sd = r, dev(s[r].astype(np.int64))
            ud = xp.unique(sd)
            G = len(ud) + 1                                 # level slots: 0 for no pot player, rank + 1
        m_oth, c_oth = other.dbest(xp, sd, who, None, r)
        if not bool((m_oth >= 0).any()):
            continue                                        # done in _columns: no pot player on the other side
        slot = xp.where(m_oth < 0, 0, xp.searchsorted(ud, m_oth) + 1).astype(np.int32)
        cache = {}
        idx = np.array([c for c, _ in ps[0][1]])
        amt = np.array([a for _, a in ps[0][1]])
        prep = []
        for p, cols in ps:
            X = own.dev_X(xp)
            L = sd[X[:, own.at(p)]]
            m_own, c_own = own.dbest(xp, sd, who, p, r)
            rows = xp.nonzero(m_own <= L)[0]
            La = xp.searchsorted(ud, L[rows]).astype(np.int64)
            t = xp.where(m_own == L, c_own, 0).astype(np.int64)[rows]
            prep.append((p, rows, La, t, X[rows, own.at(p)]))
        free = COL_BYTES if xp is np else int((xp.cuda.Device().mem_info[0] +
                                                xp.get_default_memory_pool().free_bytes()) * 0.5)
        per_col = 8 * (2 * other.n + 4 * own.n)
        step = max(1, min(len(idx), free // per_col))
        for lo in range(0, len(idx), step):
            ci = idx[lo:lo + step]
            Rd = dev(R[ci])
            Po = other.product(xp, Rd)
            Ys = _prefix(xp, (ia, ib, nS) if a_own else (ib, ia, nS), other, G, [x[1:4] for x in prep], slot, c_oth,
                         Po, cache, clock)
            for (p, rows, La, t, hand), Y in zip(prep, Ys):
                Y *= own.product(xp, Rd, skip=p)[rows] * dev(amt[None, lo:lo + step])
                out[ci, p, :] += _host(_by_hand(xp, hand, Y, H)).T
            del Ys, Y
            del Po, Rd
        clock("pots")


def _by_hand(xp, hand, Y, H):
    """sum the rows of Y [n, C] by hand index [n] -> [H, C]"""
    res = xp.zeros((H, Y.shape[1]))
    if xp is np:
        np.add.at(res, hand, Y)
    else:
        import cupyx
        cupyx.scatter_add(res, hand, Y)
    return res


def _prefix(xp, cidx, other, G, own, slot, c_oth, P, cache, clock):
    """[Y [len(rows), C]] for each (rows, La, t) in own: for own halves `rows`, sum over other halves b with no card in common and m_b <= L of
    P(b) / (1 + t + [m_b = L] c_b). [a and b share no card] = sum over card sets S held by both of (-1)^|S|, so on
    a grid of (S, level) cells:
      Y(a) = sum over S in a of (-1)^|S| (Cum(S, < L_a) / (1 + t_a) + sum over c of Q_c(S, L_a) / (1 + t_a + c))
    Cum(S, < L) = sum of P(b) over b holding S with m_b < L (a prefix sum over S's G level slots), and Q_c(S, L) =
    sum of P(b) over b holding S with m_b = L and c_b = c. La: own ranks (Cum at slot La, Q at La + 1), t: own ties,
    slot: the other halves' slots, c_oth their tie counts. cidx: own and other halves' subset indices into the
    common card sets (common_index). `cache` keeps the other side's cells for one (board, pot)."""
    io, ix, nS = cidx
    if "blocks" not in cache:
        # the other side's (cell, half) incidence, a chunk of halves at a time; kept when it fits in E_BYTES
        nnz = int((ix >= 0).sum())
        cache["E"] = list(_cell_chunks(xp, ix, nS, G, slot)) if nnz * 16 <= E_BYTES else None
        nb = max(1, int(c_oth.max()))                   # tie counts in the other half: 1 to nb
        cw = c_oth.astype(np.float64)
        cache["blocks"] = [None] if nb == 1 else [None] + [cw == cc for cc in range(1, nb + 1)]
        clock("prefix: cells")
    E, blocks = cache["E"], cache["blocks"]
    nblk = len(blocks)
    J = io.shape[1]
    C = P.shape[1]
    Ys = [xp.zeros((len(rows), C)) for rows, _, _ in own]
    budget = COL_CHUNK if xp is np else min(COL_CHUNK, int((xp.cuda.Device().mem_info[0] +
                                                             xp.get_default_memory_pool().free_bytes()) * 0.25))
    # per column: the right-hand sides X and V, Cum, and the products' temporaries
    cstep = max(1, min(C, budget // max(1, (nblk + 1) * 8 * (other.n + 3 * nS * G))))
    lo = 0
    while lo < C:
        hi = min(C, lo + cstep)
        c = hi - lo
        try:
            V, Cum = _cells_times(xp, P[:, lo:hi], blocks, E, ix, nS, G, slot, nblk, c)
        except Exception as e:                         # out of GPU memory: the same columns in smaller pieces
            if xp is np or "OutOfMemory" not in type(e).__name__ or cstep == 1:
                raise
            xp.get_default_memory_pool().free_all_blocks()
            cstep = max(1, cstep // 2)
            continue
        clock("prefix: cells x P")
        for (rows, La, t), Y in zip(own, Ys):
            if xp is np:
                Yc = Y[:, lo:hi]
                sign = np.where(np.array([bin(x).count("1") for x in range(J)]) % 2, -1.0, 1.0)
                for j in range(J):
                    k = io[rows, j].astype(np.int64)
                    a = k >= 0
                    base = k[a] * G + La[a]
                    ta = t[a][:, None].astype(np.float64)
                    eq = V[base + 1]
                    y = Cum[base] / (1.0 + ta)
                    if nblk == 1:
                        y += eq[:, :c] / (2.0 + ta)
                    for b in range(1, nblk):
                        y += eq[:, b * c:(b + 1) * c] / (1.0 + ta + b)
                    Yc[a] += sign[j] * y
            else:
                Yc = xp.empty((len(rows), c))
                n = len(rows)
                _gpu_kernels()["gather"]((-(-(n * c) // 256),), (256,), (io, rows.astype(np.int64), La, t, Cum, V, Yc,
                                                                         np.int64(n), np.int32(J), np.int32(c),
                                                                         np.int64(G), np.int32(nblk)))
                Y[:, lo:hi] = Yc
                del Yc
        del V, Cum
        clock("prefix: gather")
        lo = hi
    return Ys


def _cell_chunks(xp, ix, nS, G, slot):
    """(lo, hi, E [nS G, hi - lo]): halves lo:hi's cells, (card set both sides hold, level slot), as a 0/1 matrix"""
    for lo in range(0, ix.shape[0], HALF_CHUNK):
        hi = min(ix.shape[0], lo + HALF_CHUNK)
        part = ix[lo:hi]
        ok = part >= 0
        cols = (part.astype(np.int64) * G + slot[lo:hi, None])[ok]
        if xp is np:
            rows = np.nonzero(ok)[0]
            yield lo, hi, _Sparse(cols, rows, np.ones(len(rows)), (nS * G, hi - lo))
            continue
        from cupyx.scipy.sparse import csr_matrix
        ptr = xp.concatenate([xp.zeros(1, np.int64), xp.cumsum(ok.sum(1))]).astype(np.int32)
        yield lo, hi, csr_matrix((xp.ones(len(cols)), cols.astype(np.int32), ptr), shape=(hi - lo, nS * G)).T
        del ok, cols, ptr


E_BYTES = 2 ** 31           # most bytes of the other side's cells kept for all of a pot's columns


def _cells_times(xp, Pc, blocks, E, ix, nS, G, slot, nblk, c):
    """V [nS G, nblk c]: the other side's cells times the columns Pc (and Pc on each tie count), and Cum, V's prefix
    sums over the level slots of each card set"""
    X = xp.concatenate([Pc if b is None else Pc * b[:, None] for b in blocks], 1)
    V = xp.zeros((nS * G, X.shape[1]))
    for lo2, hi2, Ec in (E if E is not None else _cell_chunks(xp, ix, nS, G, slot)):
        V += Ec @ X[lo2:hi2]
    del X
    V = xp.ascontiguousarray(V)                        # the sparse product may come back column-major
    Cum = xp.ascontiguousarray(xp.cumsum(V.reshape(nS, G, nblk * c)[:, :, :c], axis=1).reshape(nS * G, c))
    return V, Cum


def _last(holder, key):
    """one cache entry: the other side's keys for the latest (side, board, pot), shared by the pot's players"""
    got = getattr(holder, "_pcache", None)
    if got is None or got[0] != key:
        holder._pcache = got = (key, {})
    return got[1]


COL_CHUNK = 2 ** 33         # bytes of _prefix's right-hand sides and key table per pass of columns


def _member(xp, sorted_set, x):
    pos = xp.minimum(xp.searchsorted(sorted_set, x), len(sorted_set) - 1)
    return sorted_set[pos] == x


def _csr(xp, rows, cols, nr, nc):
    if xp is np:
        return _Sparse(rows, cols, np.ones(len(rows)), (nr, nc))
    from cupyx.scipy.sparse import csr_matrix
    return csr_matrix((xp.ones(len(rows)), (rows, cols)), shape=(nr, nc))


def _segcumsum(xp, V, seg):
    """inclusive prefix sums of V's rows within runs of equal seg (each run summed on its own)"""
    start = xp.ones(len(seg), bool)
    start[1:] = seg[1:] != seg[:-1]
    out = V.copy()
    run = xp.cumsum(start) - 1
    first = xp.nonzero(start)[0]
    length = xp.diff(xp.concatenate([first, xp.asarray([len(seg)])]))
    offs = xp.arange(len(seg)) - first[run]
    for d in range(1, int(length.max()) if len(seg) else 0):
        sel = xp.nonzero(offs == d)[0]
        out[sel] += out[sel - 1]
    return out


def _share(xp, ma, mb, L, t, m, c):
    """own halves (masks ma, p's strength L, ties t in p's group) x other halves (masks mb, strongest m in the pot,
    c of them): p's share of the deal, 0 when the halves share a card or m > L"""
    if xp is np:
        return np.where(((ma & mb) == 0) & (m <= L), 1.0 / (1.0 + t + np.where(m == L, c, 0.0)), 0.0)
    return _gpu_kernels()["share"](ma, mb, L, t, m, c)


_K = {}


def _gpu_kernels():
    if not _K:
        import cupy
        _K["share"] = cupy.ElementwiseKernel(
            "uint64 ma, uint64 mb, int64 L, float64 t, int64 m, float64 c", "float64 k",
            "k = ((ma & mb) == 0 && m <= L) ? 1.0 / (1.0 + t + (m == L ? c : 0.0)) : 0.0", "oc_share")
        # Y[a, c] = sum over subsets j of a (in order) of (-1)^|j| (Cum[lt] / (1 + t_a) + Q_(t_a)[eq])
        _K["gather"] = cupy.RawKernel(r"""
extern "C" __global__ void oc_gather(const int* io, const long long* rows, const long long* La, const long long* t,
                                     const double* Cum, const double* V, double* Y, long long n, int J, int C,
                                     long long G, int nblk) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n * C) return;
    long long a = i / C;
    int c = (int)(i % C);
    long long r = rows[a], l = La[a];
    double ta = (double)t[a], lt = 0.0, eq[4] = {0.0, 0.0, 0.0, 0.0};
    for (int j = 0; j < J; j++) {               // sums over the subsets first, one division per tie count after
        int k = io[r * J + j];
        if (k < 0) continue;
        double sg = (__popc(j) & 1) ? -1.0 : 1.0;
        long long cell = (long long)k * G + l;
        lt += sg * Cum[cell * C + c];
        const double* q = V + (cell + 1) * nblk * C + c;
        for (int b = 0; b < nblk; b++) eq[b] += sg * q[(long long)b * C];
    }
    double y = lt / (1.0 + ta);
    if (nblk == 1) y += eq[0] / (2.0 + ta);
    for (int b = 1; b < nblk; b++) y += eq[b] / (1.0 + ta + b);
    Y[i] = y;
}""", "oc_gather")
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
    if PREFIX:
        A, B = split(k, support)
        return sum(float(np.prod([len(support[q]) for q in G])) for G in (A, B)) <= HALVES_LIMIT
    return pairs_estimate(k, support) <= LIMIT
