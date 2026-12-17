"""Hand strength, written for this package (no lookup tables shared with any solver).

strength(cards) takes an int array [..., m] of m = 5, 6 or 7 distinct cards and returns an int64 array [...]:
a larger number is a better poker hand, equal numbers tie. Value = category * 13**5 + five kicker ranks in base 13,
category 0 high card .. 8 straight flush.
"""
import numpy as np

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
_B = 13


def _pack(cat, k):
    """cat [N], k [N, 5] kicker ranks (unused = 0)"""
    v = cat.astype(np.int64)
    for j in range(5):
        v = v * _B + k[:, j]
    return v


def _straight_top(mask, xp=np):
    """mask [N] int64 rank bits (bit r = rank r present). Highest straight's top rank, or -1. The wheel (A-5) has top 3."""
    ext = (mask << 1) | ((mask >> 12) & 1)      # bit 0 = ace played low, bit r + 1 = rank r
    top = xp.full(mask.shape, -1, dtype=np.int64)
    for hi in range(13, 3, -1):                 # window bits hi-4 .. hi, top rank = hi - 1
        w = np.int64(0b11111) << (hi - 4)
        hit = ((ext & w) == w) & (top < 0)
        top[hit] = hi - 1
    return top


def _top_bits(mask, n, xp=np):
    """the n highest set rank bits of mask [N], as ranks [N, n] (0 when there are fewer)"""
    out = xp.zeros((mask.shape[0], n), dtype=np.int64)
    m = mask.copy()
    for j in range(n):
        r = xp.full(mask.shape, -1, dtype=np.int64)
        for rank in range(12, -1, -1):
            hit = (r < 0) & (((m >> rank) & 1) == 1)
            r[hit] = rank
        has = r >= 0
        out[has, j] = r[has]
        m[has] &= ~(np.int64(1) << r[has])
    return out


def strength(cards, xp=np):
    """xp: the array module to work on (numpy, or cupy: the same integer arithmetic)"""
    c = xp.asarray(cards, dtype=np.int64)
    shape = c.shape[:-1]
    c = c.reshape(-1, c.shape[-1])
    N, m = c.shape
    if not 5 <= m <= 7:
        raise ValueError("5 to 7 cards")
    rank, suit = c // 4, c % 4
    counts = (rank[:, :, None] == xp.arange(13)[None, None, :]).sum(1).astype(np.int64)
    rmask = xp.zeros(N, dtype=np.int64)
    for r in range(13):
        rmask |= (counts[:, r] > 0).astype(np.int64) << r
    # flush: the suit with 5+ cards (at most one with 7 cards)
    fmask = xp.zeros(N, dtype=np.int64)
    for s in range(4):
        ins = suit == s
        n_s = ins.sum(1)
        bits = xp.zeros(N, dtype=np.int64)
        for j in range(m):
            bits |= xp.where(ins[:, j], np.int64(1) << rank[:, j], 0)
        fmask = xp.where(n_s >= 5, bits, fmask)
    has_flush = fmask != 0
    sf_top = xp.where(has_flush, _straight_top(fmask, xp), -1)
    st_top = _straight_top(rmask, xp)

    # rank groups ordered by (count, rank), largest first
    key = xp.where(counts > 0, counts * 16 + xp.arange(13)[None, :], -1)
    order = xp.argsort(-key, axis=1)                 # keys of present ranks are all different
    g_rank = order                                   # rank of each group, best group first
    g_cnt = xp.take_along_axis(counts, order, 1)
    c1, c2 = g_cnt[:, 0], g_cnt[:, 1]
    r_ = lambda i: g_rank[:, i]

    def best_rest(skip):
        """highest rank among groups from index `skip` on (count > 0), per hand"""
        sub = xp.where(g_cnt[:, skip:] > 0, g_rank[:, skip:], -1)
        return sub.max(1)

    cat = xp.full(N, HIGH, dtype=np.int64)
    k = xp.zeros((N, 5), dtype=np.int64)

    def put(mask, category, kick):
        cat[mask] = category
        k[mask] = kick[mask]

    z = xp.zeros(N, dtype=np.int64)
    stack = lambda *cols: xp.stack(list(cols) + [z] * (5 - len(cols)), 1)
    # lowest category first; later (better) categories overwrite
    hi5 = _top_bits(rmask, 5, xp)
    put(c1 == 1, HIGH, hi5)
    put((c1 == 2) & (c2 == 1), PAIR, stack(r_(0), r_(1), r_(2), r_(3)))
    put((c1 == 2) & (c2 == 2), TWO_PAIR, stack(r_(0), r_(1), best_rest(2)))
    put((c1 == 3) & (c2 == 1), TRIPS, stack(r_(0), r_(1), r_(2)))
    put(st_top >= 0, STRAIGHT, stack(st_top))
    put(has_flush, FLUSH, _top_bits(fmask, 5, xp))
    put((c1 == 3) & (c2 >= 2), FULL_HOUSE, stack(r_(0), r_(1)))
    put(c1 == 4, QUADS, stack(r_(0), best_rest(1)))
    put(sf_top >= 0, STRAIGHT_FLUSH, stack(sf_top))
    return _pack(cat, k).reshape(shape)


def category(value):
    return np.asarray(value) // _B ** 5
