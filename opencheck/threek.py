"""3-player terminal values as one CUDA kernel (CuPy): one thread block per problem, like opencheck.fourk.

A problem is one board (a row of a Runouts), one hero p and the other two players' weights a, b at one terminal.
The hero's value for hand h is a sum of terms lambda * F_h(a', b'), with a', b' each either the reach as is or times
phi_s of its strength against the hero's (four.py: 1 weaker, s tied, 0 stronger; two Gauss-Legendre points make
1 / (1 + ties) exact), and

  F_h(a, b) = sum over x, y avoiding h and each other of a(x) b(y)
            = T_a' T_b' - (sum_j r_a'(j) r_b'(j) - T_ab'),

where ' means restricted to hands avoiding h: r_a'(j) = r_a(j) - A[j, e1] - A[j, e2] for a card j not in h (A the
card matrix of a, e1 e2 the hero's cards), T_a' = sum_j r_a'(j) / 2, and r_ab(j) = sum_m A[j, m] B[j, m] gives
T_ab' the same way. Pairs that share one card are counted once in sum_j r_a' r_b', pairs x = y twice, so
subtracting T_ab' leaves every pair that isn't disjoint.

The block keeps A, B, r_a, r_b and r_ab in shared memory and sweeps the board's hands in strength order: a strength
level's hands go in at weight s, the level's heroes read F, then the rest goes in. Each added hand changes one entry
of A (or B) and four per-card sums, so the sweep is O(hands) and each read O(cards). float64 throughout."""
import numpy as np

from .four import G2

_SRC = r'''
#define MAXC 52
#define CHUNK 128
#define NT 128
#ifndef LPH
#define LPH 8            // lanes per hero read
#endif
#define SI(i, j) ((i) < (j) ? (i) * (2 * C - (i) - 1) / 2 + (j) - (i) - 1 : (j) * (2 * C - (j) - 1) / 2 + (i) - (j) - 1)
#define S(M, i, j) ((i) == (j) ? 0.0 : (M)[SI(i, j)])

extern "C" __global__ void sweep3(
    const int nprob, const int H, const int C, const int L1,
    const int *__restrict__ pi,           // [nprob, 5]: row, hero p, o0, o1, nt
    const long long *__restrict__ poff,   // [nprob, 3]: offset of the [3, H] reaches, of the hero's [H] out, and of
                                          // an [H] in out2 that gets the hero's sum with every hand in (-1: none)
    const double *__restrict__ plam,      // [nprob]: chips per unit of the disjoint sum
    const double *__restrict__ R, double *__restrict__ out, double *__restrict__ out2,
    const unsigned char *__restrict__ hpq,  // [rows, H, 2]: the hand's cards as indices among the row's C live cards
    const short *__restrict__ order,      // [rows, H]: live hands, weakest first
    const short *__restrict__ bounds,     // [rows, L1]: first position of each level; nlive after the last
    const short *__restrict__ nlev,       // [rows]
    const unsigned char *__restrict__ hero,   // [3, H]: hands whose values are wanted
    const double s1, const double s2) {
  extern __shared__ double sm[];
  const int PP = C * (C - 1) / 2;
  double *A = sm, *B = A + PP;
  double *ra = B + PP, *rb = ra + MAXC, *rab = rb + MAXC;
  double *sw = rab + MAXC;                // [2][H] the thresholded opponents' weights
  short *sord = (short *)(sw + 2 * H);    // [H] live hands, weakest first
  unsigned char *spq = (unsigned char *)(sord + H);    // [2H] hand cards
  unsigned char *shm = spq + 2 * H;                    // [H] hero hands

  const int k = blockIdx.x;
  if (k >= nprob) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = NT / 32;
  const int row = pi[5 * k], p = pi[5 * k + 1], nt = pi[5 * k + 4];
  const int opp[2] = {pi[5 * k + 2], pi[5 * k + 3]};
  const double *W[2];
  for (int x = 0; x < 2; x++) W[x] = R + poff[3 * k] + (long long)opp[x] * H;
  double *o = out + poff[3 * k + 1];
  const long long woff = poff[3 * k + 2];
  const double lam = plam[k];
  const unsigned char *pq = hpq + (long long)row * H * 2;
  const short *ord = order + (long long)row * H;
  const short *bnd = bounds + (long long)row * L1;
  const int nl = nlev[row], nlive = bnd[nl];
  const unsigned char *hm = hero + p * H;
  double *M[2] = {A, B};
  for (int h = tid; h < H; h += NT) {
    spq[2 * h] = pq[2 * h]; spq[2 * h + 1] = pq[2 * h + 1]; shm[h] = hm[h];
    for (int x = 0; x < nt; x++) sw[x * H + h] = W[x][h];
  }
  for (int i = tid; i < nlive; i += NT) sord[i] = ord[i];
  for (int i = tid; i < 2 * PP + 3 * MAXC; i += NT) sm[i] = 0.0;
  __syncthreads();
  // the players that count as they are go in at full weight; the thresholded ones start empty
  for (int x = nt; x < 2; x++)
    for (int i = tid; i < nlive; i += NT) {
      int h = sord[i];
      M[x][SI(spq[2 * h], spq[2 * h + 1])] = W[x][h];
    }
  __syncthreads();
  if (tid < C) {
    int j = tid;
    double a_ = 0, b_ = 0, ab = 0;
    for (int m = 0; m < C; m++) {
      double a = S(A, j, m), b = S(B, j, m);
      a_ += a; b_ += b; ab += a * b;
    }
    ra[j] = a_; rb[j] = b_; rab[j] = ab;
  }
  __syncthreads();

  // hero reads: LPH lanes per hero hand, each lane a share of the cards
  const int G = 32 / LPH, grp = lane / LPH, gl = lane % LPH;
  auto read = [&](int lo, int hi, double coef, double *o) {
    for (int i0 = lo + warp * G; i0 < hi; i0 += nwarp * G) {
      const int i = i0 + grp;
      const int h = sord[i < hi ? i : lo];
      const bool ok = i < hi && shm[h];
      const int e1 = spq[2 * h], e2 = spq[2 * h + 1];
      double sa = 0, sb = 0, sab = 0, d = 0;
      for (int j = gl; j < C; j += LPH) {
        if (j == e1 || j == e2) continue;
        double a1 = S(A, j, e1), a2 = S(A, j, e2), b1 = S(B, j, e1), b2 = S(B, j, e2);
        double xa = ra[j] - a1 - a2, xb = rb[j] - b1 - b2;
        sa += xa; sb += xb; sab += rab[j] - a1 * b1 - a2 * b2; d += xa * xb;
      }
      for (int s = LPH / 2; s > 0; s >>= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, s); sb += __shfl_xor_sync(0xffffffffu, sb, s);
        sab += __shfl_xor_sync(0xffffffffu, sab, s); d += __shfl_xor_sync(0xffffffffu, d, s);
      }
      if (gl == 0 && ok) {
        double F = (sa / 2) * (sb / 2) - (d - sab / 2);
        atomicAdd(o + h, coef * F);
      }
    }
  };

  if (nt == 0) {
    read(0, nlive, lam, o);
    return;
  }

  // the sweep: a level's hands in at fraction f of their weight, opponent 0 then opponent 1 (an entry of B is read
  // while A changes and the other way round, so r_ab picks up every product once)
  const int npass = nt == 1 ? 2 : 3;
  const double frac[3] = {nt == 1 ? 0.5 : s1, nt == 1 ? 0.5 : s2 - s1, 1.0 - s2};
  const double gw = nt == 1 ? 1.0 : 0.5;
  for (int L = 0; L < nl; L++) {
    const int lo = bnd[L], hi = bnd[L + 1];
    for (int pass = 0; pass < npass; pass++) {
      const double f = frac[pass];
      for (int x = 0; x < nt; x++) {
        double *Mx = M[x], *Oy = M[1 - x], *rx = x == 0 ? ra : rb;
        for (int i = lo + tid; i < hi; i += NT) {
          int h = sord[i];
          double w = f * sw[x * H + h];
          if (w == 0.0) continue;
          int a = spq[2 * h], b = spq[2 * h + 1];
          Mx[SI(a, b)] += w;                            // one entry per hand: no two threads share it
          double y = S(Oy, a, b);
          atomicAdd(rx + a, w); atomicAdd(rx + b, w);
          atomicAdd(rab + a, w * y); atomicAdd(rab + b, w * y);
        }
        __syncthreads();
      }
      if (pass < npass - 1) {
        read(lo, hi, lam * gw, o);
        __syncthreads();
      }
    }
  }
  if (woff >= 0) read(0, nlive, 1.0, out2 + woff);     // every hand is in: the sum with no threshold
}
'''

_K = {}


def _smem(C, H):
    return 8 * (C * (C - 1) + 3 * 52 + 2 * H) + 2 * H + 3 * H + 64


def _kernel():
    import cupy
    if "k" not in _K:
        import os
        lph = os.environ.get("OPENCHECK_LPH3", "8")
        k = cupy.RawModule(code=_SRC, options=("-std=c++17", f"-DLPH={lph}")).get_function("sweep3")
        k.max_dynamic_shared_size_bytes = cupy.cuda.runtime.getDeviceProperties(0)["sharedMemPerBlockOptin"]
        _K["k"] = k
    return _K["k"]


def _problems(pay, p):
    """[(opponents, thresholded first; how many are thresholded; chips)] for hero p at a terminal paying pay"""
    q = [o for o in range(3) if o != p]
    out, const = [], -float(pay.contrib[p])
    for who, amount in pay.pots:
        if p not in who:
            continue
        th = [o for o in q if o in who]
        if not th:
            const += amount
            continue
        out.append((th + [o for o in q if o not in who], len(th), float(amount)))
    if const:
        out.append((q, 0, const))
    return out


def plan(ro, probs, players_out, ends_w=None):
    """pi [n, 5] (row, hero, opponents, nt), poff [n, 3], lam [n]: one problem per (probs entry, row). probs:
    [(node i, hero p, opponents (2, thresholded first), nt, chips)]; reaches at node i on row r are R[i, r] ([3, H]);
    the hero's values are added to out[i, r, p] (players_out) or out[i, r]"""
    N, H = len(ro), ro.hl.n
    P = np.array([(i, p, *opp, nt) for i, p, opp, nt, _ in probs], np.int64)
    lam = np.array([pr[4] for pr in probs], np.float64)
    n = len(P)
    rr = np.arange(N)[None]
    pi = np.empty((n, N, 5), np.int32)
    pi[..., 0] = rr
    pi[..., 1:] = P[:, None, 1:]
    node = P[:, 0][:, None]
    roff = (node * N + rr) * 3 * H
    ooff = (node * N + rr) * 3 * H + P[:, 1][:, None] * H if players_out else (node * N + rr) * H
    woff = np.full((n, N), -1, np.int64)
    if ends_w:
        for j, node in ends_w.items():
            woff[j] = (node * N + np.arange(N)) * H
    poff = np.stack([roff, ooff, woff], 2).astype(np.int64)
    return pi.reshape(n * N, 5), poff.reshape(n * N, 3), np.repeat(lam, N)


def launch(ro, R, out, probs, hero_r0, players_out, out2=None, ends_w=None):
    """run the problems probs (see plan) on the GPU, adding into out (and the full sums of ends_w's into out2)"""
    import cupy
    from .fourk import rows
    if not probs:
        return
    H = ro.hl.n
    rw = rows(ro, levels=any(pr[3] > 0 for pr in probs))
    pi, poff, lam = plan(ro, probs, players_out, ends_w)
    k = _kernel()
    hero = cupy.asarray(np.ascontiguousarray(hero_r0, dtype=np.uint8))
    for nt in range(3):                                  # one launch per kind of problem: blocks of similar length
        sel = np.flatnonzero(pi[:, 4] == nt)
        if not len(sel):
            continue
        k((len(sel),), (128,), (np.int32(len(sel)), np.int32(H), np.int32(rw.C), np.int32(rw.L1),
                                cupy.asarray(pi[sel].reshape(-1)), cupy.asarray(poff[sel].reshape(-1)),
                                cupy.asarray(lam[sel]), R, out, out if out2 is None else out2, rw.hpq, rw.order,
                                rw.bounds, rw.nlev, hero, np.float64(G2[0][1]), np.float64(G2[1][1])),
          shared_mem=_smem(rw.C, H))


def ends(ro, R, EV, ends, hero_r0, Wn=None, wat=None):
    """EV[i] += each active player's winnings at terminal i (pay.contrib is ignored), for [(i, Payout)]. wat:
    {(terminal i, player p): decision node n}: Wn[n] = W_p(n) is read off p's sweep at i once every hand is in"""
    probs, ends_w = [], {}
    for i, pay in ends:
        free = type(pay)(pay.active, np.zeros(3), pay.pots)
        for p in range(3):
            if not pay.active[p]:
                continue
            mine = [(int(i), p, opp, nt, lam) for opp, nt, lam in _problems(free, p)]
            if wat and (int(i), p) in wat:
                j = next(j for j, pr in enumerate(mine) if pr[3] > 0)
                ends_w[len(probs) + j] = wat[int(i), p]
            probs += mine
    launch(ro, R, EV, probs, hero_r0, True, Wn, ends_w)


def weights(ro, R, Wn, charged, hero_r0):
    """Wn[i] = W_p at node i (the weight of the other players' deals for each of p's hands), for [(i, p)]"""
    probs = [(int(i), p, [o for o in range(3) if o != p], 0, 1.0) for i, p in charged]
    launch(ro, R, Wn, probs, hero_r0, False)
