"""An adapter registered in-process runs over a benchmark set, and a file read through it checks the same as the
native format."""
import json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "examples")]
from opencheck import adapters, bench
import numpy as np
from opencheck.game import Game, load
from uniform_adapter import Uniform

adapters.register(Uniform())
rows = bench.run(os.path.join(ROOT, "bench/sets/gtow-3w-jj8.json"), "uniform", {"jj8-river"})
spot = bench.skeleton(next(s for s in bench.spots(os.path.join(ROOT, "bench/sets/gtow-3w-jj8.json")) if s["name"] == "jj8-river"))
g = Game(spot, strategies=False)
plain = Game(spot, arrays={n.id: np.full((len(n.acts), g.H), 0.5) for n in g.decisions()}).check()
assert len(rows) == 1 and abs(rows[0]["max_pct_pot"] - plain["max_pct_pot"]) < 1e-12, rows
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "spot.json")
    bench.main([os.path.join(ROOT, "bench/sets/gtow-3w-jj8.json"), "jj8-river", path])
    g, _ = load(path, "uniform")
    assert abs(g.check()["max_pct_pot"] - rows[0]["max_pct_pot"]) < 1e-12
try:
    adapters.get("no-such-solver")
    raise AssertionError("unknown adapter accepted")
except KeyError as e:
    assert "uniform" in str(e)
print("adapters: uniform solver over a bench set, --from loading, unknown names refused")
