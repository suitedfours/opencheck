"""opencheck.four's 4-player terminal values as one CUDA kernel (CuPy): one thread block per problem.

A problem is one board (a row of a Runouts), one hero p and the other three players' weights at one terminal. The
first nt of the three are thresholded (p contests a pot with them); the others count as they are. The block holds
four.State in shared memory (card matrices A, B, C, the products AC and BC, per-card sums), sweeps the board's
hands in strength order, and each hero hand reads State.read's formula at its strength level. The math is
four.py's in float64, with three changes in the order of work that don't change what is computed:

- AB isn't kept. State.read only uses it for the triangles through a hero card, so the block keeps t[e], the
  triangles (one edge from each of A, B, C) through card e, for every card.
- At a strength level, the level's hands are added one player at a time, all of that player's hands at once.
  Thread j owns card j's entries of everything an added hand changes, so hands that share a card don't collide.
- The two Gauss-Legendre points are one sweep: weights go in at s1, heroes read, s2 - s1 more, heroes read, then
  the rest (1/2 and 1/2 with one opponent thresholded).
A problem can also ask for its hero's sum once every hand is in, with no threshold: walk4 takes W_p at the decision
node right above a showdown that way instead of from a problem of its own.
"""
import sys

import numpy as np

from .four import G2
from .showdown import TooBig

_SRC = r'''
#define MAXC 52
#define CHUNK 64
#define NT 256
#ifndef LPH
#define LPH 8            // lanes per hero read
#endif
// A, B and C are symmetric with zero diagonals: kept as their upper triangles
#define SI(i, j) ((i) < (j) ? (i) * (2 * C - (i) - 1) / 2 + (j) - (i) - 1 : (j) * (2 * C - (j) - 1) / 2 + (i) - (j) - 1)
#define S(M, i, j) ((i) == (j) ? 0.0 : (M)[SI(i, j)])

__device__ __forceinline__ double warp_sum(double x) {
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

// shared memory: three packed and two full C x C matrices, eleven per-card vectors, the chunk of hands being added
struct Vec { double ra[MAXC], rb[MAXC], rc[MAXC], rab[MAXC], rac[MAXC], rbc[MAXC], rabc[MAXC],
             Arc[MAXC], Brc[MAXC], Crb[MAXC], t[MAXC]; };

extern "C" __global__ void sweep4(
    const int nprob, const int H, const int C, const int L1,
    const int *__restrict__ pi,           // [nprob, 6]: row, hero p, o0, o1, o2, nt
    const long long *__restrict__ poff,   // [nprob, 3]: offset of the [4, H] reaches, of the hero's [H] out, and of
                                          // an [H] in out2 that gets the hero's sum with every hand in (-1: none)
    const double *__restrict__ plam,      // [nprob]: chips per unit of the disjoint sum
    const double *__restrict__ R, double *__restrict__ out, double *__restrict__ out2,
    const unsigned char *__restrict__ hpq,  // [rows, H, 2]: the hand's cards as indices among the row's C live cards
    const short *__restrict__ order,      // [rows, H]: live hands, weakest first
    const short *__restrict__ bounds,     // [rows, L1]: first position of each level; nlive after the last
    const short *__restrict__ nlev,       // [rows]
    const unsigned char *__restrict__ hero,   // [4, H]: hands whose values are wanted
    const double s1, const double s2) {
  extern __shared__ double sm[];
  const int CC = C * C, PP = C * (C - 1) / 2;
  double *A = sm, *B = A + PP, *Cm = B + PP, *AC = Cm + PP, *BC = AC + CC;
  Vec *v = (Vec *)(BC + CC);
  double *cw = (double *)(v + 1);         // [3][CHUNK] weights of the chunk's hands
  double *cs = cw + 3 * CHUNK;            // [CHUNK] per-hand sums for C's triangles
  double *tri = cs + CHUNK;               // [1]
  int *cp = (int *)(tri + 2);             // [CHUNK] cards of the chunk's hands
  int *cq = cp + CHUNK;

  const int k = blockIdx.x;
  if (k >= nprob) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = NT / 32;
  const int row = pi[6 * k], p = pi[6 * k + 1], nt = pi[6 * k + 5];
  const int opp[3] = {pi[6 * k + 2], pi[6 * k + 3], pi[6 * k + 4]};
  const double *W[3];
  for (int x = 0; x < 3; x++) W[x] = R + poff[3 * k] + (long long)opp[x] * H;
  double *o = out + poff[3 * k + 1];
  const long long woff = poff[3 * k + 2];
  const double lam = plam[k];
  const unsigned char *pq = hpq + (long long)row * H * 2;
  const short *ord = order + (long long)row * H;
  const short *bnd = bounds + (long long)row * L1;
  const int nl = nlev[row], nlive = bnd[nl];
  const unsigned char *hm = hero + p * H;
  double *M[3] = {A, B, Cm};
  double *sw = (double *)(((size_t)(cq + CHUNK) + 63) & ~(size_t)63);   // [3][H] thresholded weights
  short *sord = (short *)(sw + 3 * H);                 // [H] live hands, weakest first
  unsigned char *spq = (unsigned char *)(sord + H);    // [2H] hand cards
  unsigned char *shm = spq + 2 * H;                    // [H] hero hands
  for (int h = tid; h < H; h += NT) {
    spq[2 * h] = pq[2 * h]; spq[2 * h + 1] = pq[2 * h + 1]; shm[h] = hm[h];
    for (int x = 0; x < nt; x++) sw[x * H + h] = W[x][h];
  }
  for (int i = tid; i < nlive; i += NT) sord[i] = ord[i];

  // ---- the players that count as they are go in at full weight; the thresholded ones start empty ----
  for (int i = tid; i < 3 * PP + 2 * CC; i += NT) sm[i] = 0.0;
  __syncthreads();
  for (int x = nt; x < 3; x++)
    for (int i = tid; i < nlive; i += NT) {
      int h = sord[i];
      int a = spq[2 * h], b = spq[2 * h + 1];
      double w = W[x][h];
      M[x][SI(a, b)] = w;
    }
  __syncthreads();
  if (tid < C) {
    int j = tid;
    double ra = 0, rb = 0, rc = 0, rab = 0, rac = 0, rbc = 0, rabc = 0;
    for (int m = 0; m < C; m++) {
      double a = S(A, j, m), b = S(B, j, m), c = S(Cm, j, m);
      ra += a; rb += b; rc += c; rab += a * b; rac += a * c; rbc += b * c; rabc += a * b * c;
    }
    v->ra[j] = ra; v->rb[j] = rb; v->rc[j] = rc; v->rab[j] = rab; v->rac[j] = rac; v->rbc[j] = rbc; v->rabc[j] = rabc;
  }
  __syncthreads();
  if (tid < C) {
    int j = tid;
    double arc = 0, brc = 0, crb = 0;
    for (int m = 0; m < C; m++) {
      arc += S(A, j, m) * v->rc[m]; brc += S(B, j, m) * v->rc[m]; crb += S(Cm, j, m) * v->rb[m];
    }
    v->Arc[j] = arc; v->Brc[j] = brc; v->Crb[j] = crb;
  }
  if (nt == 0)                                          // AC = A C, only when both are full
    for (int i = tid; i < CC; i += NT) {
      int r = i / C, c = i - r * C;
      double s = 0;
      for (int m = 0; m < C; m++) s += S(A, r, m) * S(Cm, m, c);
      AC[i] = s;
    }
  if (nt <= 1)                                          // BC = B C
    for (int i = tid; i < CC; i += NT) {
      int r = i / C, c = i - r * C;
      double s = 0;
      for (int m = 0; m < C; m++) s += S(B, r, m) * S(Cm, m, c);
      BC[i] = s;
    }
  __syncthreads();
  if (tid < C) {                                        // triangles through card e
    int e = tid;
    double s = 0;
    for (int j = 0; j < C; j++) s += S(A, e, j) * (BC[e * C + j] + BC[j * C + e]) + S(B, e, j) * AC[j * C + e];
    v->t[e] = s;
  }
  if (warp == 0) {                                      // tri = sum A * BC
    double s = 0;
    for (int i = lane; i < CC; i += 32) s += S(A, i / C, i % C) * BC[i];
    s = warp_sum(s);
    if (lane == 0) tri[0] = s;
  }
  __syncthreads();

  // ---- hero reads: LPH lanes per hero hand (32 / LPH heroes per warp), each lane a share of the cards ----
  const int G = 32 / LPH, grp = lane / LPH, gl = lane % LPH;
  auto read = [&](int lo, int hi, double coef, double *o) {
#ifdef NOREAD
    return;
#endif
    for (int i0 = lo + warp * G; i0 < hi; i0 += nwarp * G) {
      const int i = i0 + grp;
      const int h = sord[i < hi ? i : lo];
      const bool ok = i < hi && shm[h];
      int e1 = spq[2 * h], e2 = spq[2 * h + 1];
      double Auv = S(A, e1, e2), Buv = S(B, e1, e2), Cuv = S(Cm, e1, e2);
      double rc1 = v->rc[e1], rc2 = v->rc[e2], rb1 = v->rb[e1], rb2 = v->rb[e2];
      double sa = 0, sb = 0, sc = 0, sab = 0, sac = 0, sbc = 0, sabc = 0, dab = 0, dac = 0, dbc = 0, d3 = 0;
      double dA = 0, dB = 0, dC = 0, q1 = 0, xbc = 0, xac = 0, xab = 0;
      for (int j = gl; j < C; j += LPH) {
        double a1 = S(A, j, e1), a2 = S(A, j, e2), b1 = S(B, j, e1), b2 = S(B, j, e2);
        double c1 = S(Cm, j, e1), c2 = S(Cm, j, e2);
        xbc += b1 * c2 + b2 * c1; xac += a1 * c2 + a2 * c1; xab += a1 * b2 + a2 * b1;
        if (j == e1 || j == e2) continue;
        double ra = v->ra[j] - a1 - a2, rb = v->rb[j] - b1 - b2, rc = v->rc[j] - c1 - c2;
        double rab = v->rab[j] - a1 * b1 - a2 * b2, rac = v->rac[j] - a1 * c1 - a2 * c2, rbc = v->rbc[j] - b1 * c1 - b2 * c2;
        double arc = v->Arc[j] - a1 * rc1 - a2 * rc2 - AC[j * C + e1] - AC[j * C + e2] + (a1 + a2) * Cuv;
        double brc = v->Brc[j] - b1 * rc1 - b2 * rc2 - BC[j * C + e1] - BC[j * C + e2] + (b1 + b2) * Cuv;
        double crb = v->Crb[j] - c1 * rb1 - c2 * rb2 - BC[e1 * C + j] - BC[e2 * C + j] + (c1 + c2) * Buv;
        sa += ra; sb += rb; sc += rc; sab += rab; sac += rac; sbc += rbc;
        sabc += v->rabc[j] - a1 * b1 * c1 - a2 * b2 * c2;
        dab += ra * rb; dac += ra * rc; dbc += rb * rc; d3 += ra * rb * rc;
        dA += rb * arc; dB += ra * brc; dC += ra * crb;
        q1 += rab * rc + rac * rb + rbc * ra;
      }
      for (int o = LPH / 2; o > 0; o >>= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, o); sb += __shfl_xor_sync(0xffffffffu, sb, o);
        sc += __shfl_xor_sync(0xffffffffu, sc, o); sab += __shfl_xor_sync(0xffffffffu, sab, o);
        sac += __shfl_xor_sync(0xffffffffu, sac, o); sbc += __shfl_xor_sync(0xffffffffu, sbc, o);
        sabc += __shfl_xor_sync(0xffffffffu, sabc, o); dab += __shfl_xor_sync(0xffffffffu, dab, o);
        dac += __shfl_xor_sync(0xffffffffu, dac, o); dbc += __shfl_xor_sync(0xffffffffu, dbc, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o); dA += __shfl_xor_sync(0xffffffffu, dA, o);
        dB += __shfl_xor_sync(0xffffffffu, dB, o); dC += __shfl_xor_sync(0xffffffffu, dC, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o); xbc += __shfl_xor_sync(0xffffffffu, xbc, o);
        xac += __shfl_xor_sync(0xffffffffu, xac, o); xab += __shfl_xor_sync(0xffffffffu, xab, o);
      }
      if (gl == 0 && ok) {
        double Ta = sa / 2, Tb = sb / 2, Tc = sc / 2, Tab = sab / 2, Tac = sac / 2, Tbc = sbc / 2, Tabc = sabc / 2;
        double trih = tri[0] - (v->t[e1] + v->t[e2]) + Auv * xbc + Buv * xac + Cuv * xab;
        double F = Ta * Tb * Tc - (Tc * (dab - Tab) + Tb * (dac - Tac) + Ta * (dbc - Tbc)) + 2 * d3 + dA + dB + dC
                   - 2 * q1 + 4 * Tabc - trih;
        atomicAdd(o + h, coef * F);
      }
    }
  };

  if (nt == 0) {
    read(0, nlive, lam, o);
    return;
  }

  // ---- the sweep ----
  const int npass = nt == 1 ? 2 : 3;
  const double frac[3] = {nt == 1 ? 0.5 : s1, nt == 1 ? 0.5 : s2 - s1, 1.0 - s2};
  const double gw = nt == 1 ? 1.0 : 0.5;
  for (int L = 0; L < nl; L++) {
    const int lo = bnd[L], hi = bnd[L + 1];
    for (int pass = 0; pass < npass; pass++) {
      const double f = frac[pass];
      for (int c0 = lo; c0 < hi; c0 += CHUNK) {
        const int n = min(CHUNK, hi - c0);
        if (tid < n) {
          int h = sord[c0 + tid];
          cp[tid] = spq[2 * h]; cq[tid] = spq[2 * h + 1];
          for (int x = 0; x < nt; x++) cw[x * CHUNK + tid] = f * sw[x * H + h];
        }
        __syncthreads();
        // A: thread j < C updates column j of AC's rows p, q and t[j]; the last thread the per-hand entries
        if (nt >= 1) {
          if (tid < C) {
            int j = tid;
            for (int i = 0; i < n; i++) {
              double w = cw[i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              AC[a * C + j] += w * S(Cm, b, j); AC[b * C + j] += w * S(Cm, a, j);
              double dt = S(B, a, j) * S(Cm, b, j) + S(B, b, j) * S(Cm, a, j);
              if (j == a || j == b) dt += BC[a * C + b] + BC[b * C + a];
              v->t[j] += w * dt;
            }
          } else if (tid == NT - 1) {
            for (int i = 0; i < n; i++) {
              double w = cw[i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              double bpq = S(B, a, b), cpq = S(Cm, a, b);
              v->ra[a] += w; v->ra[b] += w;
              v->rab[a] += w * bpq; v->rab[b] += w * bpq;
              v->rac[a] += w * cpq; v->rac[b] += w * cpq;
              v->rabc[a] += w * bpq * cpq; v->rabc[b] += w * bpq * cpq;
              tri[0] += w * (BC[a * C + b] + BC[b * C + a]);
              v->Arc[a] += w * v->rc[b]; v->Arc[b] += w * v->rc[a];
              A[SI(a, b)] += w;
            }
          }
          __syncthreads();
        }
        if (nt >= 2) {                                  // B
          if (tid < C) {
            int j = tid;
            for (int i = 0; i < n; i++) {
              double w = cw[CHUNK + i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              BC[a * C + j] += w * S(Cm, b, j); BC[b * C + j] += w * S(Cm, a, j);
              v->Crb[j] += w * (S(Cm, j, a) + S(Cm, j, b));
              double dt = S(A, a, j) * S(Cm, b, j) + S(A, b, j) * S(Cm, a, j);
              if (j == a || j == b) dt += AC[a * C + b] + AC[b * C + a];
              v->t[j] += w * dt;
            }
          } else if (tid == NT - 1) {
            for (int i = 0; i < n; i++) {
              double w = cw[CHUNK + i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              double apq = S(A, a, b), cpq = S(Cm, a, b);
              v->rb[a] += w; v->rb[b] += w;
              v->rab[a] += w * apq; v->rab[b] += w * apq;
              v->rbc[a] += w * cpq; v->rbc[b] += w * cpq;
              v->rabc[a] += w * apq * cpq; v->rabc[b] += w * apq * cpq;
              tri[0] += w * (AC[a * C + b] + AC[b * C + a]);
              v->Brc[a] += w * v->rc[b]; v->Brc[b] += w * v->rc[a];
              B[SI(a, b)] += w;
            }
          }
          __syncthreads();
        }
        if (nt >= 3) {                                  // C: first each hand's triangle sum over A and B
          for (int i = warp; i < n; i += nwarp) {
            int a = cp[i], b = cq[i];
            double s = 0;
            for (int r = lane; r < C; r += 32) s += S(A, a, r) * S(B, b, r) + S(A, b, r) * S(B, a, r);
            s = warp_sum(s);
            if (lane == 0) cs[i] = s;
          }
          __syncthreads();
          if (tid < C) {
            int j = tid;
            for (int i = 0; i < n; i++) {
              double w = cw[2 * CHUNK + i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              double ja = S(A, j, a), jb = S(A, j, b), ka = S(B, j, a), kb = S(B, j, b);
              AC[j * C + a] += w * jb; AC[j * C + b] += w * ja;
              BC[j * C + a] += w * kb; BC[j * C + b] += w * ka;
              v->Arc[j] += w * (ja + jb); v->Brc[j] += w * (ka + kb);
              double dt = ja * kb + jb * ka;
              if (j == a || j == b) dt += cs[i];
              v->t[j] += w * dt;
            }
          } else if (tid == NT - 1) {
            for (int i = 0; i < n; i++) {
              double w = cw[2 * CHUNK + i];
              if (w == 0.0) continue;
              int a = cp[i], b = cq[i];
              double apq = S(A, a, b), bpq = S(B, a, b);
              v->rc[a] += w; v->rc[b] += w;
              v->rac[a] += w * apq; v->rac[b] += w * apq;
              v->rbc[a] += w * bpq; v->rbc[b] += w * bpq;
              v->rabc[a] += w * apq * bpq; v->rabc[b] += w * apq * bpq;
              tri[0] += w * cs[i];
              v->Crb[a] += w * v->rb[b]; v->Crb[b] += w * v->rb[a];
              Cm[SI(a, b)] += w;
            }
          }
          __syncthreads();
        }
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
TIMES = []          # with OPENCHECK_TIMING: (nt, blocks, start event, end event) per launch


def _event():
    import os
    if not os.environ.get("OPENCHECK_TIMING"):
        return None
    import cupy
    e = cupy.cuda.Event()
    e.record()
    return e


def report():
    """seconds and blocks by number of thresholded opponents (OPENCHECK_TIMING)"""
    import cupy
    out = {}
    for nt, nb, a, b in TIMES:
        b.synchronize()
        t, c = out.get(nt, (0.0, 0))
        out[nt] = (t + cupy.cuda.get_elapsed_time(a, b) / 1000, c + nb)
    return out


def _smem(C, H):
    return 8 * (3 * (C * (C - 1) // 2) + 2 * C * C + 11 * 52 + 4 * 64 + 2) + 4 * 2 * 64 + 64 + 29 * H


def room():
    """the most shared memory one thread block can have on this GPU: 64 KB on a T4, 99 on a 4090, 163 on an A100"""
    if "room" not in _K:
        import cupy
        card = cupy.cuda.runtime.getDeviceProperties(0)
        _K["room"] = max(card["sharedMemPerBlock"], card["sharedMemPerBlockOptin"])
    return _K["room"]


def fits(C, H):
    """whether this GPU can run the kernel for H hands with C cards still live. When it can't, walk4 has four.values4 do
    the same sums on the GPU in many small steps: the same numbers, later. That's said once"""
    if _smem(C, H) <= room():
        return True
    if "said" not in _K:
        _K["said"] = True
        print(f"this GPU has {room() // 1024} KB of shared memory for a thread block and the fast 4-player kernel needs "
              f"{-(-_smem(C, H) // 1024)} KB here: the showdowns take the slower way on it, with the same numbers", file=sys.stderr)
    return False


def _kernel(C):
    import cupy
    if "k" not in _K:
        import os
        lph = os.environ.get("OPENCHECK_LPH", "8")
        extra = tuple(os.environ.get("OPENCHECK_KFLAGS", "").split())          # profiling switches
        k = cupy.RawModule(code=_SRC, options=("-std=c++17", f"-DLPH={lph}") + extra).get_function("sweep4")
        k.max_dynamic_shared_size_bytes = room()
        _K["k"] = k
    return _K["k"]


class Rows:
    """one Runouts' boards, as the kernel reads them: each hand's cards among the row's live cards, the live hands in
    strength order, and where each strength level starts"""

    def __init__(self, ro, levels=True, gpu=True):
        if gpu:
            import cupy
        N, H = len(ro), ro.hl.n
        hc = ro.hc
        self.C = C = 52 - ro.ncards
        local = np.cumsum(~ro.on, axis=1) - 1                  # [N, 52]: card -> index among the live cards
        pq = np.stack([local[np.arange(N)[:, None], hc[None, :, 0]], local[np.arange(N)[:, None], hc[None, :, 1]]], 2)
        pq = np.where(ro.live[..., None], pq, 255).astype(np.uint8)
        self.host = {"hpq": pq}
        self.hpq = cupy.asarray(pq) if gpu else None
        if levels:
            s = ro.strength()
        else:
            s = np.where(ro.live, 0, -1)
        key = np.where(s >= 0, s, np.iinfo(np.int64).max)
        order = np.argsort(key, axis=1, kind="stable")
        ss = np.take_along_axis(key, order, 1)
        nlive = ro.live.sum(1)
        new = np.ones(ss.shape, bool)
        new[:, 1:] = ss[:, 1:] != ss[:, :-1]
        new &= np.arange(H)[None] < nlive[:, None]
        nl = new.sum(1)
        self.L1 = L1 = int(nl.max()) + 1
        bounds = np.empty((N, L1), np.int16)
        for r in range(N):
            st = np.flatnonzero(new[r])
            bounds[r, :len(st)] = st
            bounds[r, len(st):] = nlive[r]
        self.host.update(order=order.astype(np.int16), bounds=bounds, nlev=nl.astype(np.int16))
        if gpu:
            self.order = cupy.asarray(self.host["order"])
            self.bounds = cupy.asarray(bounds)
            self.nlev = cupy.asarray(self.host["nlev"])


def rows(ro, levels=True):
    have = getattr(ro, "_fourk", None)
    if have is None or (levels and not have[1]):
        have = (Rows(ro, levels), levels)
        ro._fourk = have
    return have[0]


def _problems(pay, p):
    """[(opponents, thresholded first; how many are thresholded; chips)] for hero p at a terminal paying pay"""
    q = [o for o in range(4) if o != p]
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
    """the kernel's problem arrays (host): pi [n, 6] (row, hero, opponents, nt), poff [n, 2], lam [n], one problem
    per (probs entry, row). probs: [(node i, hero p, opponents (3, thresholded first), nt, chips)]. Reaches at node i
    on row r are R[i, r] ([4, H]); the hero's values are added to out[i, r, p] (players_out) or out[i, r]."""
    N, H = len(ro), ro.hl.n
    P = np.array([(i, p, *opp, nt) for i, p, opp, nt, _ in probs], np.int64)
    lam = np.array([pr[4] for pr in probs], np.float64)
    n = len(P)
    rr = np.arange(N)[None]
    pi = np.empty((n, N, 6), np.int32)
    pi[..., 0] = rr
    pi[..., 1:] = P[:, None, 1:]
    node = P[:, 0][:, None]
    roff = (node * N + rr) * 4 * H
    ooff = (node * N + rr) * 4 * H + P[:, 1][:, None] * H if players_out else (node * N + rr) * H
    woff = np.full((n, N), -1, np.int64)
    if ends_w:                                         # {problem index: decision node} -> W at that node, row r
        for j, node in ends_w.items():
            woff[j] = (node * N + np.arange(N)) * H
    poff = np.stack([roff, ooff, woff], 2).astype(np.int64)
    return pi.reshape(n * N, 6), poff.reshape(n * N, 3), np.repeat(lam, N)


def launch(ro, R, out, probs, hero_r0, players_out, out2=None, ends_w=None):
    """run the problems probs (see plan) on the GPU, adding into out (and the full sums of ends_w's into out2)"""
    import cupy
    if not probs:
        return
    H = ro.hl.n
    if not fits(52 - ro.ncards, H):
        raise TooBig(f"the 4-player kernel with {H} hands on this GPU")
    rw = rows(ro, levels=any(pr[3] > 0 for pr in probs))
    pi, poff, lam = plan(ro, probs, players_out, ends_w)
    k, smem = _kernel(rw.C), _smem(rw.C, H)
    hero = cupy.asarray(np.ascontiguousarray(hero_r0, dtype=np.uint8))
    for nt in range(4):                                  # one launch per kind of problem: blocks of similar length
        sel = np.flatnonzero(pi[:, 5] == nt)
        if not len(sel):
            continue
        t0 = _event()
        k((len(sel),), (256,), (np.int32(len(sel)), np.int32(H), np.int32(rw.C), np.int32(rw.L1),
                                cupy.asarray(pi[sel].reshape(-1)), cupy.asarray(poff[sel].reshape(-1)),
                                cupy.asarray(lam[sel]), R, out, out if out2 is None else out2, rw.hpq, rw.order, rw.bounds, rw.nlev, hero,
                                np.float64(G2[0][1]), np.float64(G2[1][1])),
          shared_mem=smem)
        if t0 is not None:
            TIMES.append((nt, len(sel), t0, _event()))


def ends(ro, R, EV, ends, hero_r0, Wn=None, wat=None):
    """EV[i] += each active player's winnings at terminal i (pay.contrib is ignored), for [(i, Payout)]. wat:
    {(terminal i, player p): decision node n}: Wn[n] = W_p(n) is read off p's sweep at i once every hand is in"""
    probs, ends_w = [], {}
    for i, pay in ends:
        free = type(pay)(pay.active, np.zeros(4), pay.pots)
        for p in range(4):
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
    probs = [(int(i), p, [o for o in range(4) if o != p], 0, 1.0) for i, p in charged]
    launch(ro, R, Wn, probs, hero_r0, False)


def values4(ro, Rs, pays, heroes, hero_r0):
    """four.values4's interface: Rs [T][N, 4, H] reaches, pays [T], heroes [T][N, 4, H] -> [T][N, 4, H] (cupy).
    hero_r0 [4, H]: the hands with range weight (values elsewhere are left at zero)"""
    import cupy
    T = len(Rs)
    N, _, H = Rs[0].shape
    R = cupy.ascontiguousarray(cupy.stack([cupy.asarray(x) for x in Rs]))
    out = cupy.zeros((T, N, 4, H))
    probs = []
    for t, (pay, h) in enumerate(zip(pays, heroes)):
        want = np.asarray(cupy.asnumpy(h) if hasattr(h, "get") else h).any(axis=(0, 2))
        for p in range(4):
            if want[p]:
                probs += [(t, p, opp, nt, lam) for opp, nt, lam in _problems(pay, p)]
    launch(ro, R, out, probs, hero_r0, True)
    return [cupy.where(cupy.asarray(h), out[t], 0.0) for t, h in enumerate(heroes)]
