"""The 4-player sweep on a GPU (CuPy): one kernel adds a strength level's hands, one reads its heroes.

Same updates and the same read formula as opencheck.four, in float64. A block of 64 threads works on one
problem-board: thread j owns card column j of the rows a hand {p, q} touches (or row j of its columns), thread 0
the per-card and scalar updates and the matrix entries, and sums over the 52 cards go through shared memory. The
hands of one level are added in order inside the block, so a level costs one launch instead of one per hand."""
import cupy

_SRC = r'''
#define IDX(i, r, c) ((size_t)(i) * 2704 + (r) * 52 + (c))
#define V(i, c) ((size_t)(i) * 52 + (c))

__device__ double block_sum(double *s, double v, int j) {
  s[j] = v;
  __syncthreads();
  for (int h = 32; h > 0; h >>= 1) { if (j < h) s[j] += s[j + h]; __syncthreads(); }
  double r = s[0];
  __syncthreads();
  return r;
}

__device__ double warp2_sum(double *sh, double x, int j) {
  for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffff, x, o);
  if ((j & 31) == 0) sh[j >> 5] = x;
  __syncthreads();
  return sh[0] + sh[1];
}

// add hand h to problem-board i with weights fi * W[i, h] (nt weights). Threads 0-51 update card column j of the
// touched rows; threads 52-63 do the per-card and scalar updates, one each.
__device__ void add_hand(int nt, int H, long long i, long long h, const long long *hc, double fi,
    const double *W0, const double *W1, const double *W2,
    double *A, double *B, double *C, double *AC, double *AB, double *BC,
    double *ra, double *rb, double *rc, double *rab, double *rac, double *rbc, double *rabc,
    double *Arc, double *Brc, double *Crb, double *tri, double *sh, int j) {
    long long p = hc[2 * h], q = hc[2 * h + 1];
    if (nt >= 1) {
      double al = fi * W0[(size_t)i * H + h];
      if (j < 52) {
        AC[IDX(i, p, j)] += al * C[IDX(i, q, j)]; AC[IDX(i, q, j)] += al * C[IDX(i, p, j)];
        AB[IDX(i, p, j)] += al * B[IDX(i, q, j)]; AB[IDX(i, q, j)] += al * B[IDX(i, p, j)];
      } else if (j == 52) { ra[V(i, p)] += al; ra[V(i, q)] += al; }
      else if (j == 53) { double x = al * B[IDX(i, p, q)]; rab[V(i, p)] += x; rab[V(i, q)] += x; }
      else if (j == 54) { double x = al * C[IDX(i, p, q)]; rac[V(i, p)] += x; rac[V(i, q)] += x; }
      else if (j == 55) { double x = al * B[IDX(i, p, q)] * C[IDX(i, p, q)]; rabc[V(i, p)] += x; rabc[V(i, q)] += x; }
      else if (j == 56) tri[i] += al * (BC[IDX(i, p, q)] + BC[IDX(i, q, p)]);
      else if (j == 57) { Arc[V(i, p)] += al * rc[V(i, q)]; Arc[V(i, q)] += al * rc[V(i, p)]; }
      else if (j == 58) { A[IDX(i, p, q)] += al; A[IDX(i, q, p)] += al; }
      __syncthreads();
    }
    if (nt >= 2) {
      double be = fi * W1[(size_t)i * H + h];
      double t2 = 0.0;
      if (j < 52) {
        t2 = A[IDX(i, p, j)] * C[IDX(i, q, j)] + A[IDX(i, q, j)] * C[IDX(i, p, j)];
        AB[IDX(i, j, p)] += be * A[IDX(i, q, j)]; AB[IDX(i, j, q)] += be * A[IDX(i, p, j)];
        BC[IDX(i, p, j)] += be * C[IDX(i, q, j)]; BC[IDX(i, q, j)] += be * C[IDX(i, p, j)];
        Crb[V(i, j)] += be * (C[IDX(i, p, j)] + C[IDX(i, q, j)]);
      } else if (j == 52) { rb[V(i, p)] += be; rb[V(i, q)] += be; }
      else if (j == 53) { double x = be * A[IDX(i, p, q)]; rab[V(i, p)] += x; rab[V(i, q)] += x; }
      else if (j == 54) { double x = be * C[IDX(i, p, q)]; rbc[V(i, p)] += x; rbc[V(i, q)] += x; }
      else if (j == 55) { double x = be * A[IDX(i, p, q)] * C[IDX(i, p, q)]; rabc[V(i, p)] += x; rabc[V(i, q)] += x; }
      else if (j == 57) { Brc[V(i, p)] += be * rc[V(i, q)]; Brc[V(i, q)] += be * rc[V(i, p)]; }
      else if (j == 58) { B[IDX(i, p, q)] += be; B[IDX(i, q, p)] += be; }
      double tsum = warp2_sum(sh, t2, j);
      if (j == 56) tri[i] += be * tsum;
      __syncthreads();
    }
    if (nt >= 3) {
      double ga = fi * W2[(size_t)i * H + h];
      double t3 = 0.0;
      if (j < 52) {
        t3 = A[IDX(i, p, j)] * B[IDX(i, q, j)] + A[IDX(i, q, j)] * B[IDX(i, p, j)];
        AC[IDX(i, j, p)] += ga * A[IDX(i, q, j)]; AC[IDX(i, j, q)] += ga * A[IDX(i, p, j)];
        BC[IDX(i, j, p)] += ga * B[IDX(i, q, j)]; BC[IDX(i, j, q)] += ga * B[IDX(i, p, j)];
        Arc[V(i, j)] += ga * (A[IDX(i, p, j)] + A[IDX(i, q, j)]);
        Brc[V(i, j)] += ga * (B[IDX(i, p, j)] + B[IDX(i, q, j)]);
      } else if (j == 52) { rc[V(i, p)] += ga; rc[V(i, q)] += ga; }
      else if (j == 53) { double x = ga * A[IDX(i, p, q)]; rac[V(i, p)] += x; rac[V(i, q)] += x; }
      else if (j == 54) { double x = ga * B[IDX(i, p, q)]; rbc[V(i, p)] += x; rbc[V(i, q)] += x; }
      else if (j == 55) { double x = ga * A[IDX(i, p, q)] * B[IDX(i, p, q)]; rabc[V(i, p)] += x; rabc[V(i, q)] += x; }
      else if (j == 57) { Crb[V(i, p)] += ga * rb[V(i, q)]; Crb[V(i, q)] += ga * rb[V(i, p)]; }
      else if (j == 58) { C[IDX(i, p, q)] += ga; C[IDX(i, q, p)] += ga; }
      double tsum = warp2_sum(sh, t3, j);
      if (j == 56) tri[i] += ga * tsum;
      __syncthreads();
    }
}

// add every hand of this level to problem-board i
extern "C" __global__ void level_add(int nt, int n, int H, const long long *off, const long long *hand,
    const long long *hc, const double *f, const double *W0, const double *W1, const double *W2,
    double *A, double *B, double *C, double *AC, double *AB, double *BC,
    double *ra, double *rb, double *rc, double *rab, double *rac, double *rbc, double *rabc,
    double *Arc, double *Brc, double *Crb, double *tri) {
  __shared__ double sh[2];
  long long i = blockIdx.x;
  int b = (int)(i % n), j = threadIdx.x;
  double fi = f[i];
  for (long long t = off[b]; t < off[b + 1]; t++)
    add_hand(nt, H, i, hand[t], hc, fi, W0, W1, W2, A, B, C, AC, AB, BC, ra, rb, rc, rab, rac, rbc, rabc,
             Arc, Brc, Crb, tri, sh, j);
}

// F for hero h in problem-board i (every thread returns it)
__device__ double read_hero(long long i, long long h, const long long *hc,
    const double *A, const double *B, const double *C, const double *AC, const double *AB, const double *BC,
    const double *ra_, const double *rb_, const double *rc_, const double *rab_, const double *rac_,
    const double *rbc_, const double *rabc_, const double *Arc_, const double *Brc_, const double *Crb_,
    const double *tri_, double (*w2)[24], int j) {
  int e1 = (int)hc[2 * h], e2 = (int)hc[2 * h + 1];
  double ra = 0, rb = 0, rc = 0, rab = 0, rac = 0, rbc = 0, tabc = 0, Arc = 0, Brc = 0, Crb = 0;
  double a1 = 0, a2 = 0, b1 = 0, b2 = 0, c1 = 0, c2 = 0, tau = 0;
  if (j < 52) {
    double d = (j != e1 && j != e2) ? 1.0 : 0.0;
    a1 = A[IDX(i, e1, j)]; a2 = A[IDX(i, e2, j)]; b1 = B[IDX(i, e1, j)]; b2 = B[IDX(i, e2, j)];
    c1 = C[IDX(i, e1, j)]; c2 = C[IDX(i, e2, j)];
    ra = d * (ra_[V(i, j)] - a1 - a2); rb = d * (rb_[V(i, j)] - b1 - b2); rc = d * (rc_[V(i, j)] - c1 - c2);
    rab = d * (rab_[V(i, j)] - a1 * b1 - a2 * b2); rac = d * (rac_[V(i, j)] - a1 * c1 - a2 * c2);
    rbc = d * (rbc_[V(i, j)] - b1 * c1 - b2 * c2);
    tabc = d * (rabc_[V(i, j)] - a1 * b1 * c1 - a2 * b2 * c2);
    double c12 = C[IDX(i, e1, e2)], b12 = B[IDX(i, e1, e2)];
    Arc = Arc_[V(i, j)] - a1 * rc_[V(i, e1)] - a2 * rc_[V(i, e2)] - AC[IDX(i, j, e1)] - AC[IDX(i, j, e2)]
          + a2 * c12 + a1 * c12;
    Brc = Brc_[V(i, j)] - b1 * rc_[V(i, e1)] - b2 * rc_[V(i, e2)] - BC[IDX(i, j, e1)] - BC[IDX(i, j, e2)]
          + b2 * c12 + b1 * c12;
    Crb = Crb_[V(i, j)] - c1 * rb_[V(i, e1)] - c2 * rb_[V(i, e2)] - BC[IDX(i, e1, j)] - BC[IDX(i, e2, j)]
          + c2 * b12 + c1 * b12;
    tau = AC[IDX(i, e1, j)] * b1 + AB[IDX(i, e1, j)] * c1 + AB[IDX(i, j, e1)] * c1
        + AC[IDX(i, e2, j)] * b2 + AB[IDX(i, e2, j)] * c2 + AB[IDX(i, j, e2)] * c2;
  }
  // the 24 sums over cards: shuffles within each warp, then the two warps' totals through shared memory
  double v[24] = {ra, rb, rc, rab, rac, rbc, tabc, ra * rb, ra * rc, rb * rc, ra * rb * rc, rb * Arc, ra * Brc,
                  ra * Crb, rab * rc + rac * rb + rbc * ra, tau, b1 * c2 + b2 * c1, a1 * c2 + a2 * c1,
                  a1 * b2 + a2 * b1, 0, 0, 0, 0, 0};
  for (int t = 0; t < 19; t++) {
    double x = v[t];
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffff, x, o);
    if ((j & 31) == 0) w2[j >> 5][t] = x;
  }
  __syncthreads();
  double S[19];
  for (int t = 0; t < 19; t++) S[t] = w2[0][t] + w2[1][t];
  double Sra = S[0], Srb = S[1], Src = S[2], Srab = S[3], Srac = S[4], Srbc = S[5], Stabc = S[6];
  double dab = S[7], dac = S[8], dbc = S[9], dabc = S[10], Xa = S[11], Xb = S[12], Xc = S[13], q1 = S[14];
  double Tau = S[15], bc = S[16], ac = S[17], ab = S[18];
  {
    double Ta = Sra / 2, Tb = Srb / 2, Tc = Src / 2, Tab = Srab / 2, Tac = Srac / 2, Tbc = Srbc / 2;
    double tri = tri_[i] - Tau + A[IDX(i, e1, e2)] * bc + B[IDX(i, e1, e2)] * ac + C[IDX(i, e1, e2)] * ab;
    return Ta * Tb * Tc - (Tc * (dab - Tab) + Tb * (dac - Tac) + Ta * (dbc - Tbc)) + 2 * dabc + Xa + Xb + Xc
             - 2 * q1 + 4 * (Stabc / 2) - tri;
  }
}

extern "C" __global__ void level_read(int n, int m, const long long *hb, const long long *hh, const long long *hc,
    const double *A, const double *B, const double *C, const double *AC, const double *AB, const double *BC,
    const double *ra_, const double *rb_, const double *rc_, const double *rab_, const double *rac_,
    const double *rbc_, const double *rabc_, const double *Arc_, const double *Brc_, const double *Crb_,
    const double *tri_, double *out) {
  __shared__ double w2[2][24];
  long long k = blockIdx.x;
  long long prob = k / m, x = k % m;
  long long i = prob * n + hb[x];
  double F = read_hero(i, hh[x], hc, A, B, C, AC, AB, BC, ra_, rb_, rc_, rab_, rac_, rbc_, rabc_, Arc_, Brc_, Crb_,
                       tri_, w2, threadIdx.x);
  if (threadIdx.x == 0) out[k] = F;
}

// the whole sweep for problem-board i: per strength level, add its hands with weight s, read its heroes, add 1 - s
extern "C" __global__ void sweep_all(int nt, int n, int H, const long long *ord, const long long *bnd, int L1,
    const long long *hc, const double *sv, const double *W0, const double *W1, const double *W2,
    double *A, double *B, double *C, double *AC, double *AB, double *BC,
    double *ra, double *rb, double *rc, double *rab, double *rac, double *rbc, double *rabc,
    double *Arc, double *Brc, double *Crb, double *tri, double *out) {
  __shared__ double sh[2];
  __shared__ double w2[2][24];
  long long i = blockIdx.x;
  int b = (int)(i % n), j = threadIdx.x;
  double s = sv[i];
  const long long *o = ord + (size_t)b * H, *bd = bnd + (size_t)b * L1;
  for (int l = 0; l + 1 < L1 && bd[l] < H; l++) {
    long long s0 = bd[l], s1 = bd[l + 1];
    for (long long t = s0; t < s1; t++)
      add_hand(nt, H, i, o[t], hc, s, W0, W1, W2, A, B, C, AC, AB, BC, ra, rb, rc, rab, rac, rbc, rabc,
               Arc, Brc, Crb, tri, sh, j);
    for (long long t = s0; t < s1; t++) {
      double F = read_hero(i, o[t], hc, A, B, C, AC, AB, BC, ra, rb, rc, rab, rac, rbc, rabc, Arc, Brc, Crb, tri, w2, j);
      if (j == 0) out[(size_t)i * H + o[t]] = F;
      __syncthreads();
    }
    for (long long t = s0; t < s1; t++)
      add_hand(nt, H, i, o[t], hc, 1 - s, W0, W1, W2, A, B, C, AC, AB, BC, ra, rb, rc, rab, rac, rbc, rabc,
               Arc, Brc, Crb, tri, sh, j);
  }
}
'''

_mod = cupy.RawModule(code=_SRC)
_add, _read, _all = _mod.get_function("level_add"), _mod.get_function("level_read"), _mod.get_function("sweep_all")


class Plan:
    """a Levels on the device: each board's hands in strength order with its level bounds, and per level the hands
    of each board (CSR) and the (board, hand) list of heroes"""

    def __init__(self, lev, hc):
        import numpy as np
        self.hc = cupy.asarray(np.ascontiguousarray(hc, dtype=np.int64).ravel())
        self.ord = cupy.asarray(np.ascontiguousarray(lev.order, dtype=np.int64))
        self.bnd = cupy.asarray(np.ascontiguousarray(lev.bounds, dtype=np.int64))
        self.levels = []
        for runs, (b, hand) in lev.steps:
            order = np.lexsort((np.zeros(len(b)), b))           # by board, keeping the order within the level
            bb, hh = b[order], hand[order]
            off = np.zeros(lev.n + 1, np.int64)
            np.add.at(off, bb + 1, 1)
            self.levels.append((cupy.asarray(np.cumsum(off)), cupy.asarray(hh.astype(np.int64)),
                                cupy.asarray(b.astype(np.int64)), cupy.asarray(hand.astype(np.int64)), len(b)))


def sweep(st, plan, n, H, nt, W, sv, P):
    """the whole sweep for P problems on n boards in one kernel: a block per problem-board walks every level"""
    import numpy as np
    out = cupy.zeros(P * n * H)
    Ws = [cupy.ascontiguousarray(w) for w in W] + [cupy.zeros(1)] * (3 - len(W))
    arrays = (st.A, st.B, st.C, st.AC, st.AB, st.BC, st.ra, st.rb, st.rc, st.rab, st.rac, st.rbc, st.rabc,
              st.Arc, st.Brc, st.Crb, st.tri)
    _all((P * n,), (64,), (np.int32(nt), np.int32(n), np.int32(H), plan.ord, plan.bnd, np.int32(plan.bnd.shape[1]),
                           plan.hc, cupy.ascontiguousarray(sv)) + tuple(Ws) + arrays + (out,))
    return out


def sweep_levels(st, plan, n, H, nt, W, sv, P):
    """the whole sweep for P problems on n boards: returns F per (problem, board, hand) of every level's heroes"""
    import numpy as np
    out = cupy.zeros(P * n * H)
    Ws = [cupy.ascontiguousarray(w) for w in W] + [cupy.zeros(1)] * (3 - len(W))
    f1, f2 = cupy.ascontiguousarray(sv), cupy.ascontiguousarray(1 - sv)
    arrays = (st.A, st.B, st.C, st.AC, st.AB, st.BC, st.ra, st.rb, st.rc, st.rab, st.rac, st.rbc, st.rabc,
              st.Arc, st.Brc, st.Crb, st.tri)
    for off, hh, rb_, rh_, m in plan.levels:
        args = (np.int32(nt), np.int32(n), np.int32(H), off, hh, plan.hc)
        _add((P * n,), (64,), args + (f1,) + tuple(Ws) + arrays)
        v = cupy.empty(P * m)
        _read((P * m,), (64,), (np.int32(n), np.int32(m), rb_, rh_, plan.hc) + arrays + (v,))
        slot = (cupy.arange(P)[:, None] * n + rb_[None]) * H + rh_[None]
        out[slot.ravel()] += v
        _add((P * n,), (64,), args + (f2,) + tuple(Ws) + arrays)
    return out


def read_all(st, hc, n, H, P):
    """F for every hand of every board in P problems (no pot contested, so no sweep): [P, n, H]"""
    import numpy as np
    hb = cupy.repeat(cupy.arange(n, dtype=cupy.int64), H)
    hh = cupy.tile(cupy.arange(H, dtype=cupy.int64), n)
    v = cupy.empty(P * n * H)
    arrays = (st.A, st.B, st.C, st.AC, st.AB, st.BC, st.ra, st.rb, st.rc, st.rab, st.rac, st.rbc, st.rabc,
              st.Arc, st.Brc, st.Crb, st.tri)
    _read((P * n * H,), (64,), (np.int32(n), np.int32(n * H), hb, hh, hc) + arrays + (v,))
    return v.reshape(P, n, H)
