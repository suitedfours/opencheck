"""The 6-way river w6-checked (bench/sets/ours-river-multiway.json: check or all-in, 193 terminals, 68 hands) with a
seeded random strategy, graded with the showdown sums and with the deal products: every EV, best response and node
gain must agree within 1e-12 of the pot. The showdown sums take 6 to 12 minutes on one core.

python3 tests/test_deals_spot.py [--gpu] [--menu r66]   (--menu r66: a 2/3-pot bet too, 2,917 terminals; hours on a CPU)"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencheck import four, walk
from opencheck.game import Game
from opencheck.tree import build

MENUS = {"checked": [[[], [], 1]], "r66": [[[0.66], [], 1]]}
menu = sys.argv[sys.argv.index("--menu") + 1] if "--menu" in sys.argv else "checked"
spot = next(s for s in json.load(open(os.path.join(ROOT, "bench/sets/ours-river-multiway.json")))["spots"]
            if s["name"] == "w6-checked")
doc = {"format": "opencheck/1", "name": f"w6-{menu}", "game": spot["game"], "tree": build(spot["game"], MENUS[menu])}
g = Game(doc, strategies=False)
rng = np.random.default_rng(1)
strategy = {}
for n in g.decisions():
    a = rng.dirichlet(np.full(len(n.acts), 0.7), size=g.H).T
    a[rng.random(a.shape) < 0.08] = 0.0                     # some actions never taken
    strategy[n.id] = a
results = []
for deals in (False, True):
    walk.DEALS = deals
    if deals and "--gpu" in sys.argv:
        four.use_gpu()
    t = time.perf_counter()
    results.append(Game(doc, arrays=strategy).check())
    print(f"{'deal products' if deals else 'showdown sums'}{' (gpu)' if four.xp is not np else ''}: "
          f"{time.perf_counter() - t:.1f} s, max gain {results[-1]['max_pct_pot']:.12f}% of the pot", flush=True)
a, b = results
pot = g.pot
d = max(max(abs(x - y) for x, y in zip(a[key], b[key])) for key in ("ev", "br", "gain_chips"))
nodes = {x["node"]: x["gain_chips"] for x in a["worst_nodes"]}
d = max([d] + [abs(nodes[x["node"]] - x["gain_chips"]) for x in b["worst_nodes"] if x["node"] in nodes])
print(f"w6-{menu}: {g.nend} terminals, largest difference {d / pot:.1e} of the pot")
assert d <= 1e-12 * pot, d
