"""The frozen benchmark sets (bench/sets/*.json).

  python -m opencheck.bench bench/sets/gtow-3w-jj8.json                 # list spots and tree sizes
  python -m opencheck.bench bench/sets/gtow-3w-jj8.json jj8-river OUT   # write that spot's game + tree

A written spot is an opencheck/1 document without the strategy: a solver fills in "strategy" (or
"strategy_file") for the decision nodes, numbered in preorder, and the checker measures it.
"""
import json, sys

from .tree import build, count


def spots(path):
    return json.load(open(path))["spots"]


def skeleton(spot):
    return {"format": "opencheck/1", "name": spot["name"], "game": spot["game"], "menu": spot["menu"],
            "tree": build(spot["game"], spot["menu"])}


def main(argv):
    path = argv[0]
    if len(argv) == 1:
        for s in spots(path):
            d, t = count(build(s["game"], s["menu"]))
            g = s["game"]
            print(f"{s['name']:<28} {g['players']}p  {g['board']:<12} pot {g['pot']:<6g} {d:>7} decisions {t:>7} terminals")
        return
    s = next(x for x in spots(path) if x["name"] == argv[1])
    json.dump(skeleton(s), open(argv[2], "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1:])
