"""The GPU showdowns (--gpu, CuPy) against the numpy ones on the same terminals: 3 and 4 players, folds, side pots.
Skipped where CuPy or a GPU isn't available."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    print("gpu: skipped (no CuPy or no GPU)")
    sys.exit(0)
from opencheck import four
from opencheck.cards import COMBOS, HandList, combo_id
from opencheck.game import side_pots
from opencheck.runouts import Runouts, Symmetry
from opencheck.showdown import Payout, values

rng = np.random.default_rng(5)
worst = 0.0
for k in (3, 4):
    for t in range(6):
        board = [int(c) for c in rng.choice(52, 4, replace=False)]
        pool = [c for c in range(52) if c not in board]
        hands = np.array(sorted({combo_id(*rng.choice(pool, 2, replace=False)) for _ in range(120)}))
        make = lambda: Runouts(board, np.zeros((1, 0), dtype=np.int64), (), HandList(hands),
                               Symmetry.trivial(len(hands))).next(1).make(slice(None))
        ro = make()
        R = rng.random((len(ro), k, len(hands))) * ro.live[:, None, :]
        active = rng.random(k) < 0.7
        active[t % k] = True
        contrib = np.where(active, rng.choice([4.0, 6.0], k), 1.0)
        ins = [int(q) for q in np.nonzero(active)[0]]
        pay = Payout(active, contrib, side_pots(contrib.tolist(), ins, 0.5))
        hero = R > 0
        four.xp = np
        want = values(ro, R, hero, pay)
        four.use_gpu()
        got = values(make(), R, hero, pay)          # a fresh board set: its tables are built on the GPU
        four.xp = np
        worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
assert worst < 1e-13, worst
print(f"gpu: 3- and 4-player terminal values match numpy to {worst:.1e} (relative)")

# --gpu with --jobs: the processes fork before the parent first uses the GPU (a CUDA context doesn't survive a fork).
# A fresh process, since this one has used the GPU above.
import json, subprocess, tempfile
from opencheck.game import Game
from opencheck.tree import build
from opencheck.cards import cards, parse_range
game = {"players": 4, "board": "Ad8s8c5h", "pot": 8.0, "stack": 6.0,
        "ranges": ["AK,99", "KQ,66", "AJ,44", "AT,22"]}
tree = build(game, [[[], [], 0], [[], [], 0]])          # check or all-in, no raise: small and quick
b = cards(game["board"])
held = np.nonzero(sum(parse_range(r) for r in game["ranges"]) > 0)[0]
hands = [int(h) for h in held if not set(COMBOS[h].tolist()) & set(b)]


def nodes(t, d=0):
    if "player" in t:
        yield d, len(t["actions"])
        for c in t["children"]:
            yield from nodes(c, d)
    elif "deal" in t:
        yield from nodes(t["deal"], d + 1)


doc = {"format": "opencheck/1", "game": game, "hands": hands, "tree": tree}
arrays = {i: rng.random((52,) * d + (A, len(hands))) for i, (d, A) in enumerate(nodes(tree))}
four.xp = np
want = Game(doc, arrays=arrays).check()
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "spot.json")
    with open(path, "w") as f:
        json.dump(dict(doc, strategy={str(i): a.tolist() for i, a in arrays.items()}), f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-m", "opencheck", path, "--gpu", "--jobs", "3", "--json", path + ".out"],
                   cwd=root, check=True, capture_output=True)
    got = json.load(open(path + ".out"))
got = got[0] if isinstance(got, list) else got
gap = max(abs(x - y) for key in ("ev", "br", "gain_chips") for x, y in zip(want[key], got[key])) / game["pot"]
assert gap < 1e-12, gap
print(f"gpu: a 4-way turn with --gpu --jobs 3 matches numpy to {gap:.1e} of the pot")

# the same on a GPU with 64 KB of shared memory for a thread block, whatever this one has
from opencheck import fourk
fourk._K["room"] = 65536
four.use_gpu()
got = Game(doc, arrays=arrays).check()
four.xp = np
gap = max(abs(x - y) for key in ("ev", "br", "gain_chips") for x, y in zip(want[key], got[key])) / game["pot"]
assert "said" in fourk._K and gap < 1e-12, gap
print(f"gpu: the same turn the way a small GPU takes it matches numpy to {gap:.1e} of the pot")
