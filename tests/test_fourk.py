"""opencheck.fourk (one CUDA kernel) against opencheck.four (numpy) on random 4-player terminals: river, turn and
flop boards, no pot contested, 2, 3 and 4 players contesting, side pots. Needs CuPy and a GPU."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from opencheck import fourk                                 # noqa: E402
from opencheck.cards import HandList, NCOMBO                # noqa: E402
from opencheck.four import values4                          # noqa: E402
from opencheck.runouts import Runouts, Symmetry             # noqa: E402
from opencheck.showdown import Payout                       # noqa: E402


def case(rng, nboard, H, pays_kind):
    import cupy
    hands = np.sort(rng.choice(NCOMBO, H, replace=False))
    hl = HandList(hands)
    cards = rng.choice(52, nboard + 2, replace=False)
    board, dealt = cards[:3], cards[3:nboard].reshape(1, -1)
    rows = 3
    dealt = np.stack([rng.choice(np.setdiff1d(np.arange(52), board), nboard - 3, replace=False)
                      for _ in range(rows)]) if nboard > 3 else np.zeros((1, 0), np.int64)
    ro = Runouts(board, dealt.astype(np.int64), tuple([1] * (nboard - 3)), hl, Symmetry.trivial(H))
    N = len(ro)
    T = 5
    Rs, pays, heroes = [], [], []
    r0 = rng.random((4, H)) < 0.85
    for t in range(T):
        R = rng.random((N, 4, H)) ** 2 * (rng.random((N, 4, H)) < 0.8) * ro.live[:, None, :]
        Rs.append(R)
        contrib = rng.integers(1, 20, 4).astype(float)
        if pays_kind == "flat":
            p = int(rng.integers(4))
            pays.append(Payout(np.eye(4, dtype=bool)[p], np.zeros(4), [((p,), 1.0)]))
        elif pays_kind == "side":
            pays.append(Payout(np.ones(4, bool), contrib, [((0, 1, 2, 3), 10.0), ((1, 2, 3), 6.0), ((2, 3), 4.0)]))
        else:
            m = int(pays_kind)
            who = tuple(sorted(rng.choice(4, m, replace=False).tolist()))
            pays.append(Payout(np.isin(np.arange(4), who), contrib, [(who, float(contrib.sum()))]))
        heroes.append(np.broadcast_to(r0[None] & ro.live[:, None, :], (N, 4, H)).copy())
    if nboard == 5 or pays_kind == "flat":
        ref = [np.where(h, v, 0.0) for h, v in zip(heroes, values4(ro.levels, ro.hc, Rs, pays, heroes))]
    else:
        return None
    got = fourk.values4(ro, [cupy.asarray(R) for R in Rs], pays, heroes, r0)
    scale = max(float(np.abs(r).max()) for r in ref) or 1.0
    return max(float(np.abs(cupy.asnumpy(g) - r).max()) for g, r in zip(got, ref)) / scale


def main():
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        print("fourk: skipped (no CuPy or no GPU)")
        return
    if not fourk.fits(47, 200):
        print("fourk: skipped, this GPU is too small for the kernel. What opencheck does there is in test_gpu.py")
        return
    rng = np.random.default_rng(7)
    worst = 0.0
    for nboard in (5, 4, 3):
        for kind in ("flat", "2", "3", "4", "side"):
            for H in (30, 200):
                d = case(rng, nboard, H, kind)
                if d is None:
                    continue
                worst = max(worst, d)
                print(f"board {nboard} cards, {kind:>4}, H {H}: max |diff| / max |value| = {d:.2e}")
                assert d < 1e-12, d
    print(f"fourk vs four: worst relative diff {worst:.2e}")


if __name__ == "__main__":
    main()
