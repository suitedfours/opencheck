"""The frozen benchmark sets (bench/sets/*.json).

  python -m opencheck.bench SET                          list the spots and tree sizes
  python -m opencheck.bench SET SPOT OUT.json            write that spot for a solver to fill in
  python -m opencheck.bench SET --solver NAME [--spots A,B] [--csv OUT] [--json OUT]
                                                         solve each spot with an adapter and check it

A written spot is an opencheck/1 document without the strategy: a solver fills in "strategy" (or
"strategy_file") for the decision nodes, numbered in preorder, and the checker measures it.
"""
import argparse, csv, json, time

from .adapters import get
from .game import FormatError, Game
from .question import Question
from .tree import build, count


def spots(path):
    with open(path) as f:
        return json.load(f)["spots"]


def skeleton(spot):
    return {"format": "opencheck/1", "name": spot["name"], "game": spot["game"], "menu": spot["menu"],
            "tree": build(spot["game"], spot["menu"])}


def run(path, solver, names=None, out_csv="", out_json=""):
    adapter, rows = get(solver), []
    for s in spots(path):
        if names and s["name"] not in names:
            continue
        t0 = time.perf_counter()
        doc, arrays = adapter.solve(skeleton(s))
        t1 = time.perf_counter()
        g = Game(doc, arrays=arrays)
        wrong = Question(skeleton(s)).differs(g)
        if wrong:
            raise FormatError(f"{s['name']}: {solver} answered another hand\n  " + "\n  ".join(wrong))
        r = g.check()
        rows.append({"spot": s["name"], "players": r["players"], "decision_nodes": r["decision_nodes"],
                     "hands": r["hands"], "max_pct_pot": r["max_pct_pot"], "mean_pct_pot": r["mean_pct_pot"],
                     "solve_seconds": round(t1 - t0, 3), "check_seconds": round(time.perf_counter() - t1, 3)})
        x = rows[-1]
        print(f"{x['spot']:<28} {x['players']}p {x['max_pct_pot']:>11.5f} {x['mean_pct_pot']:>11.5f} "
              f"{x['solve_seconds']:>8.1f} s {x['check_seconds']:>8.1f} s", flush=True)
    if out_csv and rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if out_json:
        with open(out_json, "w") as f:
            json.dump({"set": path, "solver": solver, "spots": rows}, f, indent=1)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opencheck.bench")
    ap.add_argument("set")
    ap.add_argument("spot", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--solver", help="adapter that solves each spot")
    ap.add_argument("--spots", default="", help="comma-separated spot names (default: all)")
    ap.add_argument("--csv", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    names = {s["name"] for s in spots(a.set)}
    wanted = set(filter(None, a.spots.split(","))) | ({a.spot} if a.spot else set())
    if wanted - names:
        ap.error(f"no spot named {', '.join(sorted(wanted - names))} in {a.set}")
    if a.solver:
        print(f"{'spot':<28} {'':>2} {'max % pot':>11} {'mean % pot':>11} {'solve':>10} {'check':>10}")
        run(a.set, a.solver, wanted, a.csv, a.json)
    elif a.spot:
        if not a.out:
            ap.error("say where to write the spot")
        s = next(x for x in spots(a.set) if x["name"] == a.spot)
        with open(a.out, "w") as f:
            json.dump(skeleton(s), f, separators=(",", ":"))
    else:
        for s in spots(a.set):
            d, t = count(build(s["game"], s["menu"]))
            g = s["game"]
            print(f"{s['name']:<28} {g['players']}p  {g['board']:<12} pot {g['pot']:<6g} {d:>7} decisions {t:>7} terminals")


if __name__ == "__main__":
    main()
