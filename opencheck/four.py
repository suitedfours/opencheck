"""4-player terminal values in closed form: no hand is enumerated.

The hero's share of a pot with t tied contesting opponents is 1/(1+t), or 0 if one is stronger. 1/(1+t) is the
integral of s^t over [0, 1], and 2-point Gauss-Legendre quadrature is exact for t <= 3, so each pot's share is
sum_m w_m prod_(contesting opponents o) phi_(s_m)(o), with phi_s = 1 for a weaker hand, s for a tied one, 0 for a
stronger one (one node, s = 1/2, when one opponent contests). A player's value is then a sum of terms
lambda * F_h(a, b, c), where a, b, c are the three opponents' reaches, each either as is or times phi_s of its
strength against the hero's, and

  F_h(a, b, c) = sum over x, y, z avoiding the hero's hand h and each other of a(x) b(y) c(z).

Card removal by inclusion-exclusion on the three pairwise conflicts, with every opponent sum restricted to hands
avoiding h (a', r_a' = per-card sums, T_a' = totals, A = card matrix of a):

  F_h = T_a T_b T_c - T_c conf(a, b) - T_b conf(a, c) - T_a conf(b, c) + 2 sum_p r_a r_b r_c
        + r_b' A r_c' + r_a' B r_c' + r_a' C r_b' - 2 (r_ab . r_c + r_ac . r_b + r_bc . r_a) + 4 T_abc - Tri

with conf(a, b) = r_a . r_b - T_ab (pairs that share a card), r_ab the per-card sums of a(x) b(x), and Tri the
triangles a({p,q}) b({p,r}) c({q,r}). Avoiding h is a correction through the rows of A, B, C and of the products
AC, AB, BC at h's two cards.

phi depends on the hero's strength, so the matrices are built up level by level in strength order (a sweep): each
hand is added with weight s, the heroes at that level read their values, then the hand's other 1 - s is added.
Every product is updated exactly with rank-2 steps, so the sweep costs a few 52-long row updates per hand. All the
terminals of a street, every player and every term, are separate problems swept together."""
import numpy as np

xp = np                                     # the array module the sweep runs on: numpy, or cupy after use_gpu()


def use_gpu():
    """run the 4-player showdown on the GPU through CuPy (same code, same float64 arithmetic)"""
    global xp, BATCH
    import cupy
    xp, BATCH = cupy, 2 ** 16


def free():
    """bytes this GPU can still give: what nobody holds, and what CuPy holds for reuse"""
    return xp.cuda.Device().mem_info[0] + xp.get_default_memory_pool().free_bytes()


def host(a):
    return a.get() if hasattr(a, "get") else a


G2 = ((0.5, 0.5 - 3 ** 0.5 / 6), (0.5, 0.5 + 3 ** 0.5 / 6))


def terms(pay, p, q):
    """[(thresholds per opponent in q, lambda)]: p's payoff as a sum of products of per-opponent weights; a
    threshold is s for phi_s, None for the reach as is"""
    out, const = {}, -float(pay.contrib[p])
    for who, amount in pay.pots:
        if p not in who:
            continue
        S = tuple(o in who for o in q)
        if not any(S):
            const += amount
            continue
        for wt, s in (((1.0, 0.5),) if sum(S) == 1 else G2):
            key = tuple(s if x else None for x in S)
            out[key] = out.get(key, 0.0) + amount * wt
    res = [((None, None, None), const)] if const else []
    return res + list(out.items())


class State:
    """card matrices A, B, C [n, 52, 52] of the three weights, their products AC, AB, BC, per-card sums of each
    weight and of their products, A r_c, B r_c, C r_b, and Tri, for n independent problems"""

    def __init__(self, A, B, C):
        self.A, self.B, self.C = A, B, C
        self.AC, self.AB, self.BC = A @ C, A @ B, B @ C
        self.ra, self.rb, self.rc = A.sum(2), B.sum(2), C.sum(2)
        self.rab, self.rac, self.rbc, self.rabc = (A * B).sum(2), (A * C).sum(2), (B * C).sum(2), (A * B * C).sum(2)
        self.Arc = xp.einsum("npq,nq->np", A, self.rc)
        self.Brc = xp.einsum("npq,nq->np", B, self.rc)
        self.Crb = xp.einsum("npq,nq->np", C, self.rb)
        self.tri = (A * self.BC).sum((1, 2))

    def add_a(self, i, p, q, al):
        A, B, C = self.A, self.B, self.C
        a2 = al[:, None]
        bpq, cpq = B[i, p, q], C[i, p, q]
        self.ra[i, p] += al; self.ra[i, q] += al
        self.rab[i, p] += al * bpq; self.rab[i, q] += al * bpq
        self.rac[i, p] += al * cpq; self.rac[i, q] += al * cpq
        self.rabc[i, p] += al * bpq * cpq; self.rabc[i, q] += al * bpq * cpq
        self.tri[i] += al * (self.BC[i, p, q] + self.BC[i, q, p])
        self.AC[i, p] += a2 * C[i, q]; self.AC[i, q] += a2 * C[i, p]
        self.AB[i, p] += a2 * B[i, q]; self.AB[i, q] += a2 * B[i, p]
        self.Arc[i, p] += al * self.rc[i, q]; self.Arc[i, q] += al * self.rc[i, p]
        A[i, p, q] += al; A[i, q, p] += al

    def add_b(self, i, p, q, be):
        A, B, C = self.A, self.B, self.C
        b2 = be[:, None]
        apq, cpq = A[i, p, q], C[i, p, q]
        self.rb[i, p] += be; self.rb[i, q] += be
        self.rab[i, p] += be * apq; self.rab[i, q] += be * apq
        self.rbc[i, p] += be * cpq; self.rbc[i, q] += be * cpq
        self.rabc[i, p] += be * apq * cpq; self.rabc[i, q] += be * apq * cpq
        self.tri[i] += be * (xp.einsum("ij,ij->i", A[i, p], C[i, q]) + xp.einsum("ij,ij->i", A[i, q], C[i, p]))
        self.AB[i, :, p] += b2 * A[i, :, q]; self.AB[i, :, q] += b2 * A[i, :, p]
        self.BC[i, p] += b2 * C[i, q]; self.BC[i, q] += b2 * C[i, p]
        self.Brc[i, p] += be * self.rc[i, q]; self.Brc[i, q] += be * self.rc[i, p]
        self.Crb[i] += b2 * (C[i, :, p] + C[i, :, q])
        B[i, p, q] += be; B[i, q, p] += be

    def add_c(self, i, p, q, ga):
        A, B, C = self.A, self.B, self.C
        g2 = ga[:, None]
        apq, bpq = A[i, p, q], B[i, p, q]
        self.rc[i, p] += ga; self.rc[i, q] += ga
        self.rac[i, p] += ga * apq; self.rac[i, q] += ga * apq
        self.rbc[i, p] += ga * bpq; self.rbc[i, q] += ga * bpq
        self.rabc[i, p] += ga * apq * bpq; self.rabc[i, q] += ga * apq * bpq
        self.tri[i] += ga * (xp.einsum("ij,ij->i", A[i, :, p], B[i, :, q]) + xp.einsum("ij,ij->i", A[i, :, q], B[i, :, p]))
        self.AC[i, :, p] += g2 * A[i, :, q]; self.AC[i, :, q] += g2 * A[i, :, p]
        self.BC[i, :, p] += g2 * B[i, :, q]; self.BC[i, :, q] += g2 * B[i, :, p]
        self.Arc[i] += g2 * (A[i, :, p] + A[i, :, q])
        self.Brc[i] += g2 * (B[i, :, p] + B[i, :, q])
        self.Crb[i, p] += ga * self.rb[i, q]; self.Crb[i, q] += ga * self.rb[i, p]
        C[i, p, q] += ga; C[i, q, p] += ga

    def read(self, i, e1, e2):
        """F_h for heroes {e1, e2} in problems i"""
        m = len(i)
        k = xp.arange(m)
        d = xp.ones((m, 52))
        d[k, e1] = 0
        d[k, e2] = 0
        col = lambda M, e: M[i, :, e]
        row = lambda M, e: M[i, e, :]
        dot = lambda u, v: xp.einsum("ij,ij->i", u, v)
        y = lambda v, e: v[k, e]
        x = lambda v, e: v[k, e][:, None]
        a1, a2, b1, b2 = col(self.A, e1), col(self.A, e2), col(self.B, e1), col(self.B, e2)
        c1, c2 = col(self.C, e1), col(self.C, e2)
        ra = d * (self.ra[i] - a1 - a2)
        rb = d * (self.rb[i] - b1 - b2)
        rc = d * (self.rc[i] - c1 - c2)
        rab = d * (self.rab[i] - a1 * b1 - a2 * b2)
        rac = d * (self.rac[i] - a1 * c1 - a2 * c2)
        rbc = d * (self.rbc[i] - b1 * c1 - b2 * c2)
        tabc = (d * (self.rabc[i] - a1 * b1 * c1 - a2 * b2 * c2)).sum(1) / 2
        Ta, Tb, Tc = ra.sum(1) / 2, rb.sum(1) / 2, rc.sum(1) / 2
        Tab, Tac, Tbc = rab.sum(1) / 2, rac.sum(1) / 2, rbc.sum(1) / 2
        rcf, rbf = self.rc[i], self.rb[i]
        Arc = (self.Arc[i] - a1 * x(rcf, e1) - a2 * x(rcf, e2) - col(self.AC, e1) - col(self.AC, e2)
               + a2 * x(c2, e1) + a1 * x(c1, e2))
        Brc = (self.Brc[i] - b1 * x(rcf, e1) - b2 * x(rcf, e2) - col(self.BC, e1) - col(self.BC, e2)
               + b2 * x(c2, e1) + b1 * x(c1, e2))
        Crb = (self.Crb[i] - c1 * x(rbf, e1) - c2 * x(rbf, e2) - row(self.BC, e1) - row(self.BC, e2)
               + c2 * x(b2, e1) + c1 * x(b1, e2))
        # triangles through a hero card (rows of A, B, C at e are their columns), and through both
        tau = (dot(row(self.AC, e1), b1) + dot(row(self.AB, e1), c1) + dot(col(self.AB, e1), c1)
               + dot(row(self.AC, e2), b2) + dot(row(self.AB, e2), c2) + dot(col(self.AB, e2), c2))
        tri = (self.tri[i] - tau + y(a2, e1) * (dot(b1, c2) + dot(b2, c1)) + y(b2, e1) * (dot(a1, c2) + dot(a2, c1))
               + y(c2, e1) * (dot(a1, b2) + dot(a2, b1)))
        conf = lambda r1, r2, T: dot(r1, r2) - T
        return (Ta * Tb * Tc - (Tc * conf(ra, rb, Tab) + Tb * conf(ra, rc, Tac) + Ta * conf(rb, rc, Tbc))
                + 2 * xp.einsum("ij,ij,ij->i", ra, rb, rc) + dot(rb, Arc) + dot(ra, Brc) + dot(ra, Crb)
                - 2 * (dot(rab, rc) + dot(rac, rb) + dot(rbc, ra)) + 4 * tabc - tri)


def card_matrix(W, hc):
    M = xp.zeros((W.shape[0], 52, 52))
    M[:, hc[:, 0], hc[:, 1]] = W
    M[:, hc[:, 1], hc[:, 0]] = W
    return M


class Levels:
    """per batch of boards: the hands in strength order, by level, for the sweep"""

    def __init__(self, s):
        n, H = s.shape
        order = np.argsort(s, axis=1, kind="stable")
        ss = np.take_along_axis(s, order, 1)
        new = np.ones(ss.shape, bool)
        new[:, 1:] = ss[:, 1:] != ss[:, :-1]
        lv = np.cumsum(new, 1) - 1
        pos = np.arange(H)[None] - np.maximum.accumulate(np.where(new, np.arange(H), 0), 1)
        self.n, self.H = n, H
        self.order = order                  # hands in strength order, per board
        L = int(lv.max()) + 1
        self.bounds = np.full((n, L + 1), H)    # first position of each level, H past the board's last
        for b in range(n):
            starts = np.flatnonzero(new[b])
            self.bounds[b, :len(starts)] = starts
        self.steps = []                     # per level: ([(boards, hands) for each position in the run], all of it)
        for l in range(int(lv.max()) + 1):
            b, j = np.nonzero(lv == l)
            hand, ps = order[b, j], pos[b, j]
            self.steps.append(([(b[ps == r], hand[ps == r]) for r in range(int(ps.max()) + 1)], (b, hand)))


BATCH = 2 ** 11                             # problem-board pairs swept at once (each holds six 52 x 52 matrices)
MATRICES = 10                               # 52 x 52 matrices a pair takes at its peak: the six, and what it takes to make them
READS = 2 ** 19                             # heroes read at once (each read keeps ~30 52-long vectors)


def batch():
    """BATCH, and on a GPU no more than half of the free memory holds: 8 GB cards sweep the same pairs in more turns"""
    return BATCH if xp is np else max(1, min(BATCH, free() // 2 // (MATRICES * 52 * 52 * 8)))


def values4(levels, hc, Rs, pays, heroes):
    """terminal values for 4 players at several terminals on the same boards: Rs [T][n, 4, H] reaches, pays [T],
    heroes [T][n, 4, H] -> [T][n, 4, H] (numpy). levels() gives the boards' Levels (only asked for when a pot is
    contested)"""
    n, _, H = Rs[0].shape
    flat, swept, shared = [], {1: [], 2: [], 3: []}, {}
    for t, (R, pay, hero) in enumerate(zip(Rs, pays, heroes)):
        for p in range(4):
            if not hero[:, p].any():
                continue
            q = [o for o in range(4) if o != p]
            for th, lam in terms(pay, p, q):
                order = sorted(range(3), key=lambda j: th[j] is None)          # thresholded opponents first
                qq, tt = [q[j] for j in order], [th[j] for j in order]
                nt = sum(x is not None for x in tt)
                if nt >= 2 and SHARED and xp is np:     # the contesting players' sweep, shared by their heroes
                    S = tuple(sorted([p] + qq[:nt]))
                    shared.setdefault((S, tt[0]), {}).setdefault(t, []).append((p, lam))
                    continue
                (flat if nt == 0 else swept[nt]).append((t, p, qq, tt, lam))
    dR = [xp.asarray(R) for R in Rs]
    dhc = xp.asarray(hc)
    outs = [xp.zeros((n, 4, H)) for _ in Rs]
    per = max(1, batch() // n) if xp is not np else max(1, min(BATCH // n, READS // (n * H)))
    for lo in range(0, len(flat), per):                 # no pot contested: one read of every hero, no sweep
        part = flat[lo:lo + per]
        st = State(*[xp.concatenate([card_matrix(dR[t][:, qq[j]], dhc) for t, p, qq, tt, lam in part]) for j in range(3)])
        m = len(part) * n
        if xp is not np:
            from . import fourgpu
            v = fourgpu.read_all(st, xp.ascontiguousarray(dhc.astype(xp.int64).ravel()), n, H, len(part))
        else:
            v = st.read(xp.repeat(xp.arange(m), H), xp.tile(dhc[:, 0], m), xp.tile(dhc[:, 1], m)).reshape(len(part), n, H)
        for k, (t, p, qq, tt, lam) in enumerate(part):
            outs[t][:, p] += lam * v[k]
    per = max(1, batch() // n)
    for nt, probs in swept.items():
        if not probs:
            continue
        lev = levels()
        for lo in range(0, len(probs), per):
            _sweep(lev, dhc, dR, probs[lo:lo + per], nt, outs)
    for (S, s), by_t in shared.items():
        lev = levels()
        ts = sorted(by_t)
        for lo in range(0, len(ts), per):
            _shared_sweep(lev, dhc, dR, S, s, [(t, by_t[t]) for t in ts[lo:lo + per]], outs)
    return [host(o) for o in outs]


SHARED = False      # numpy: one sweep per terminal and set of contesting players, read by each of them. Exact
                    # (6e-16 of the per-hero sweeps); in numpy about even (0.65-0.84x on an M-series Mac, 1.22x on an
                    # x86 VM: more, smaller ops). Off until the GPU kernel uses it: it does about half the update
                    # work when all 4 contest a pot, about the same when 3 do


class Shared:
    """the State of every player at once, for n problems: card matrices M[x], products P[x, y] = M[x] M[y] (x < y),
    per-card sums r[x], r[x, y] (of M[x] * M[y]), r[x, y, z], MR[x, y] = M[x] r[y], tri[x, y, z] = trace(M[x] M[y]
    M[z]). A hero reads the triple of the other three through view(), with State.read's formula."""

    def __init__(self, M):
        self.M = M
        pairs = [(x, y) for x in range(4) for y in range(x + 1, 4)]
        self.P = {(x, y): M[x] @ M[y] for x, y in pairs}
        self.r = [m.sum(2) for m in M]
        self.rr = {(x, y): (M[x] * M[y]).sum(2) for x, y in pairs}
        self.trip = [tuple(sorted(set(range(4)) - {p})) for p in range(4)]
        self.rrr = {T: (M[T[0]] * M[T[1]] * M[T[2]]).sum(2) for T in self.trip}
        self.MR = {(x, y): xp.einsum("npq,nq->np", M[x], self.r[y]) for x in range(4) for y in range(4) if x != y}
        self.tri = {T: (M[T[0]] * self.P[T[1], T[2]]).sum((1, 2)) for T in self.trip}

    def prod(self, x, y):
        return self.P[x, y] if x < y else self.P[y, x].swapaxes(1, 2)

    def add(self, x, i, p, q, w):
        """w onto entry {p, q} of M[x] in problems i (one hand per problem)"""
        M, w2 = self.M, w[:, None]
        Mx = M[x]
        for y in range(4):
            if y == x:
                continue
            My = M[y]
            if x < y:                                   # rows p, q of M[x] M[y]
                P = self.P[x, y]
                P[i, p] += w2 * My[i, q]; P[i, q] += w2 * My[i, p]
            else:                                       # columns p, q of M[y] M[x]
                P = self.P[y, x]
                P[i, :, p] += w2 * My[i, :, q]; P[i, :, q] += w2 * My[i, :, p]
            k = (min(x, y), max(x, y))
            ypq = My[i, p, q]
            self.rr[k][i, p] += w * ypq; self.rr[k][i, q] += w * ypq
            self.MR[x, y][i, p] += w * self.r[y][i, q]; self.MR[x, y][i, q] += w * self.r[y][i, p]
            self.MR[y, x][i] += w2 * (My[i, :, p] + My[i, :, q])
        for T in self.trip:
            if x not in T:
                continue
            y, z = [o for o in T if o != x]
            v = w * M[y][i, p, q] * M[z][i, p, q]
            self.rrr[T][i, p] += v; self.rrr[T][i, q] += v
            Pyz = self.P[y, z]
            self.tri[T][i] += w * (Pyz[i, p, q] + Pyz[i, q, p])
        self.r[x][i, p] += w; self.r[x][i, q] += w
        Mx[i, p, q] += w; Mx[i, q, p] += w

    def view(self, p):
        """what State.read needs for hero p: the other three as A, B, C"""
        a, b, c = self.trip[p]
        T = self.trip[p]
        return _View(A=self.M[a], B=self.M[b], C=self.M[c], AC=self.prod(a, c), AB=self.prod(a, b), BC=self.prod(b, c),
                     ra=self.r[a], rb=self.r[b], rc=self.r[c], rab=self.rr[a, b], rac=self.rr[a, c], rbc=self.rr[b, c],
                     rabc=self.rrr[T], Arc=self.MR[a, c], Brc=self.MR[b, c], Crb=self.MR[c, b], tri=self.tri[T])


class _View:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    read = State.read


def _shared_sweep(lev, hc, Rs, S, s, group, outs):
    """terminals `group` [(t, [(hero, lambda)])] whose players S contest a pot at Gauss point s: S's hands are swept
    in, the others' reaches count as they are"""
    n, H = lev.n, lev.H
    G = len(group)
    M = [xp.concatenate([xp.zeros((n, 52, 52)) if x in S else card_matrix(Rs[t][:, x], hc) for t, _ in group])
         for x in range(4)]
    st = Shared(M)
    W = {x: xp.concatenate([Rs[t][:, x] for t, _ in group]) for x in S}
    heroes = sorted({p for _, hs in group for p, _ in hs})
    V = {p: xp.zeros(G * n * H) for p in heroes}
    tile = lambda b: (np.arange(G)[:, None] * n + b[None]).ravel()
    for runs, (b, hand) in lev.steps:
        plan = [(tile(rb), np.tile(rh, G)) for rb, rh in runs]
        for first, f in ((True, s), (False, 1 - s)):
            for i, h in plan:
                p_, q_ = hc[h, 0], hc[h, 1]
                for x in S:
                    st.add(x, i, p_, q_, f * W[x][i, h])
            if first:
                pb, ph = tile(b), np.tile(hand, G)
                for p in heroes:
                    V[p][pb * H + ph] += st.view(p).read(pb, hc[ph, 0], hc[ph, 1])
    for p in heroes:
        V[p] = V[p].reshape(G, n, H)
    for k, (t, hs) in enumerate(group):
        for p, lam in hs:
            outs[t][:, p] += lam * V[p][k]


def _sweep(lev, hc, Rs, probs, nt, outs):
    n, H = lev.n, lev.H
    P = len(probs)
    mats = [xp.concatenate([card_matrix(Rs[t][:, qq[j]], hc) if j >= nt else xp.zeros((n, 52, 52))
                            for t, p, qq, tt, lam in probs]) for j in range(3)]
    st = State(*mats)
    W = [xp.concatenate([Rs[t][:, qq[j]] for t, p, qq, tt, lam in probs]) for j in range(nt)]
    sv = xp.asarray(np.repeat([tt[0] for t, p, qq, tt, lam in probs], n))
    if xp is not np:                                    # two fused kernels per strength level on the GPU
        from . import fourgpu
        if getattr(lev, "plan", None) is None:
            lev.plan = fourgpu.Plan(lev, host(hc))
        V = fourgpu.sweep(st, lev.plan, n, H, nt, W, sv, P)
    else:
        adds = (st.add_a, st.add_b, st.add_c)[:nt]
        V = xp.zeros(P * n * H)
        tile = lambda b: (np.arange(P)[:, None] * n + b[None]).ravel()
        for runs, (b, hand) in lev.steps:
            plan = [(tile(rb), np.tile(rh, P)) for rb, rh in runs]
            for first in (True, False):
                f = sv if first else 1 - sv
                for i, h in plan:
                    fi = f[i]
                    p_, q_ = hc[h, 0], hc[h, 1]
                    for add, w in zip(adds, W):
                        add(i, p_, q_, fi * w[i, h])
                if first:
                    pb, ph = tile(b), np.tile(hand, P)
                    V[pb * H + ph] += st.read(pb, hc[ph, 0], hc[ph, 1])
    V = V.reshape(P, n, H)
    for k, (t, p, qq, tt, lam) in enumerate(probs):
        outs[t][:, p] += lam * V[k]
