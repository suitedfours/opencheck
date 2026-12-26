"""Strategies read from one file per first dealt card (opencheck.shards) and walked in several processes give the
same gains as the whole arrays in memory: a 3-way turn and a heads-up flop, every card written out, then only one
card per suit class on a two-suit flop (the rest read through suit swaps)."""
import itertools, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import COMBOS, card_str, cards, parse_range
from opencheck.game import Game, load
from opencheck.runouts import SUIT_PERMS, hand_map
from opencheck.shards import ShardError
from opencheck.tree import build


def shapes(t, depth=0):
    if "player" in t:
        yield depth, len(t["actions"])
        for c in t["children"]:
            yield from shapes(c, depth)
    elif "deal" in t:
        yield from shapes(t["deal"], depth + 1)


def spot(k, board, ranges, menu, seed, symmetric):
    game = {"players": k, "board": board, "pot": 2.0 * k, "stack": 6.0, "ranges": ranges}
    doc = {"format": "opencheck/1", "game": game, "tree": build(game, menu)}
    b = cards(board)
    held = np.nonzero(sum(parse_range(r) for r in ranges) > 0)[0]
    hands = [int(h) for h in held if not set(COMBOS[h].tolist()) & set(b)]
    doc["hands"] = hands
    perms = [(cm, hand_map(cm, np.array(hands))) for cm in SUIT_PERMS if sorted(cm[b]) == sorted(b)] if symmetric else []
    rng = np.random.default_rng(seed)
    arrays = {}
    for i, (d, A) in enumerate(shapes(doc["tree"])):
        a = rng.random((52,) * d + (A, len(hands)))
        for cm, hm in perms:
            img = a
            for ax in range(d):
                img = np.take(img, cm, axis=ax)
            a = np.maximum(a, img[..., hm])
        arrays[i] = a
    return doc, arrays, perms


def write(folder, doc, arrays, keep):
    os.makedirs(os.path.join(folder, "s"))
    depth = dict(enumerate(d for d, _ in shapes(doc["tree"])))
    np.savez(os.path.join(folder, "s", "root.npz"), **{f"s{i}": a for i, a in arrays.items() if depth[i] == 0})
    for c in keep:
        np.savez(os.path.join(folder, "s", card_str(c) + ".npz"),
                 **{f"s{i}": a[c].astype(np.float32 if c % 2 else np.float64) for i, a in arrays.items() if depth[i] > 0})
    import json
    with open(os.path.join(folder, "spot.json"), "w") as f:
        json.dump(dict(doc, strategy_shards="s"), f)


def check(k, board, ranges, menu, seed, symmetric=False):
    doc, arrays, perms = spot(k, board, ranges, menu, seed, symmetric)
    b = cards(board)
    free = [c for c in range(52) if c not in b]
    if symmetric:       # one card per class: the smallest image
        keep = sorted({min(int(cm[c]) for cm, _ in perms) for c in free})
    else:
        keep = free
    # the file holds float32 for odd cards: compare against the same rounding
    ref_arrays = {i: a.copy() for i, a in arrays.items()}
    for i, a in ref_arrays.items():
        if a.ndim > 2:
            for c in range(52):
                if c % 2:
                    a[c] = a[c].astype(np.float32).astype(np.float64)
    if symmetric:       # re-symmetrize after rounding so every card agrees with its class's file
        for i, a in ref_arrays.items():
            if a.ndim > 2:
                for c in free:
                    for cm, hm in perms:
                        if int(cm[c]) in keep:
                            img = a[int(cm[c])]
                            for ax in range(a.ndim - 3):
                                img = np.take(img, cm, axis=ax)
                            a[c] = img[..., hm]
                            break
    ref = Game(doc, arrays=ref_arrays)
    from opencheck.runouts import Symmetry
    ref.symmetry = Symmetry.trivial(ref.H)
    want = ref.check()
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, doc, ref_arrays, keep)
        worst = 0.0
        for jobs in (1, 3):
            g, _ = load(os.path.join(tmp, "spot.json"))
            got = g.check(jobs=jobs, progress=True)          # progress lines on stderr: they must not change anything
            worst = max(worst, max(abs(x - y) for key in ("ev", "br", "gain_chips")
                                   for x, y in zip(want[key], got[key])) / g.pot)
            assert 0 < got["strategy_sum_dev"] <= want["strategy_sum_dev"] + 1e-12     # rows of cards never dealt aren't read
    return worst, len(keep)


def test_weighted_suits():
    # On a club flop the spades can borrow diamonds. Hearts have the same
    # hands but a different frequency for player 0, and player 0 bets there.
    board = "2c3c4c"
    doc, arrays, _ = spot(2, board, ["JdTd,JhTh:0.5,JsTs", "AcKc"], [[[], [], 1]] * 3, 0, False)
    for a in arrays.values():
        a.fill(0)
        a[..., 0, :] = 1  # check or fold
    turn = next(a for a in arrays.values() if a.ndim == 3)
    hearts = [c for c in range(52) if card_str(c).endswith("h")]
    turn[hearts, 0, :] = 0
    turn[hearts, 1, :] = 1

    def gains(keep):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, doc, arrays, keep)
            g, _ = load(os.path.join(tmp, "spot.json"))
            return g.check()["gain_pct_pot"]

    free = [c for c in range(52) if c not in cards(board)]
    full = gains(free)
    compact = gains([c for c in free if not card_str(c).endswith("s")])
    print(f"weighted suits, % pot: compact {compact}, all 49 files {full}")
    np.testing.assert_allclose(compact, full, rtol=0, atol=1e-12)

    # Even one representable step below the other weights needs its own file.
    doc["game"]["ranges"][0] = "JdTd,JhTh:0.9999999999999999,JsTs"
    with np.testing.assert_raises(ShardError):
        gains([c for c in free if c not in hearts])


def test_roundtrips():
    w1, _ = check(3, "Kh8h4h2c", ["AA,KQ,JTs,98s", "QQ,AJ,98s,76s", "TT,KJ,76s,A5s"], [[[0.5], [], 1], [[0.75], [], 1]], 1)
    w2, _ = check(2, "Kh8d4c", ["AA,KK,QQ,AK,AQs,JTs,98s", "TT,99,AJ,KQ,QJs,76s"], [[[0.5], [], 1], [[0.66], [], 1], [[], [], 1]], 2)
    w3, n = check(2, "Kh8h4d", ["AA,KK,QQ,AK,AQs,JTs,98s", "TT,99,AJ,KQ,QJs,76s"], [[[0.5], [], 1], [[0.66], [], 1], [[], [], 1]], 3,
                  symmetric=True)
    worst = max(w1, w2, w3)
    assert worst < 1e-12, worst
    print(f"strategy shards, 1 and 3 processes: 3-way turn, heads-up flop, and a two-suit flop from {n} of 49 card files "
          f"match the arrays in memory to {worst:.1e} of the pot")


if __name__ == "__main__":
    test_weighted_suits()
    test_roundtrips()
