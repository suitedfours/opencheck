"""The smallest adapter: a "solver" that plays every action equally often. It shows the interface and gives the
gain of a strategy that knows nothing, a baseline every solver should beat.

  python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json --solver examples/uniform_adapter.py:Uniform

Packaged, it would be found through an entry point:
  [project.entry-points."opencheck.adapters"]
  uniform = "uniform_adapter:Uniform"
"""
import json

import numpy as np

from opencheck.game import Game


class Uniform:
    name = "uniform"

    def solve(self, spot):
        g = Game(spot, strategies=False)
        arrays = {n.id: np.broadcast_to(1.0, (52,) * n.depth + (len(n.acts), g.H)) for n in g.decisions()}
        return spot, arrays

    def load(self, path):
        with open(path) as f:
            return self.solve(json.load(f))
