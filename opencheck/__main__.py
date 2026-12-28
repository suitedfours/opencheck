"""python -m opencheck FILE [FILE ...] [--question Q.json] [--json OUT] [--csv OUT] [--best-response OUT.npz] [--exact] [--from ADAPTER]

One file: each player's exact best-response gain against the others' strategies in chips, % of the starting pot
and big blinds, the largest and the mean over players (GTO Wizard's "Nash distance" is the mean), and where the
gain comes from. Several files of the same spot (iterations of one solver, or different solvers): one row each.
"""
import argparse, csv, hashlib, json, os, sys, time

import numpy as np

from . import __version__
from .exact import TooBigForExact, exact
from .game import FormatError, load
from .measure import NumericError
from .question import load as load_question
from .showdown import TooBig


try:
    import resource
except ImportError:                                  # Windows
    resource = None


def peak_mb():
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def sha256(path, doc):
    """of the file and the strategy_file it names"""
    h = hashlib.sha256()
    for p in [path] + ([os.path.join(os.path.dirname(path), doc["strategy_file"])] if "strategy_file" in doc else []):
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def spot_key(doc):
    """the game and tree, so files of different spots aren't compared"""
    return hashlib.sha256(json.dumps([doc["game"], doc.get("hands"), doc["tree"]], sort_keys=True).encode()).hexdigest()


def run(path, args, question=None):
    t0 = time.perf_counter()
    g, doc = load(path, args.adapter)
    wrong = question.differs(g) if question else []
    if wrong:
        raise FormatError(f"not the hand asked for in {args.question}\n  " + "\n  ".join(wrong))
    r = g.check(best_response=bool(args.best_response), jobs=args.jobs, progress=not args.quiet)
    best = r.pop("_best", None)
    if args.exact and g.icm is not None:
        raise SystemExit("--exact doesn't take ICM payoffs (tests/brute.py checks them in exact rationals)")
    if args.exact:
        EV, BR = exact(g)
        r["exact_gain_chips"] = [float(b - e) for e, b in zip(EV, BR)]
        r["exact_max_diff_chips"] = max(abs(x - y) for x, y in zip(r["exact_gain_chips"], r["gain_chips"]))
    r.update(file=path, sha256=sha256(path, doc), opencheck=__version__, seconds=round(time.perf_counter() - t0, 3),
             peak_mb=peak_mb(), name=doc.get("name", path), solver=doc.get("solver"),
             question={"file": args.question, "sha256": sha256(args.question, {}), "left_out": question.left_out}
             if question else None)
    sv = doc.get("solver") or {}
    for key in ("claimed_gain_pct_pot", "claimed_mean_pct_pot", "claimed_br"):
        if sv.get(key) is not None:
            r[key] = sv[key]
    if "claimed_gain_pct_pot" in r:
        r["max_abs_diff_pct_pot"] = max(abs(x - y) for x, y in zip(r["gain_pct_pot"], r["claimed_gain_pct_pot"]))
    if best is not None:
        np.savez_compressed(args.best_response, **{f"s{i}": a for i, a in best.items()})
    return g, doc, r


def show(g, doc, r):
    board = doc["game"]["board"]
    claimed = (doc.get("solver") or {}).get("claimed_gain_pct_pot")
    t = r["tree"]
    print(f"{r['name']}: {g.k} players, board {' '.join(board) if isinstance(board, list) else board}, pot {g.pot:g}, "
          f"{t['decision_nodes']} decision nodes, {g.H} hands" + (f", {t['runouts'][-1]} runouts" if t["runouts"] else "")
          + (f" ({t['suit_symmetries']} suit symmetries)" if t["suit_symmetries"] > 1 else "") + f", {r['seconds']} s")
    q = r["question"]
    own = " and ".join({"ranges": "the ranges", "tree": "the bet sizes"}[x] for x in (q or {}).get("left_out", ()))
    print("  no question given: that this is the right hand is the file's own word (--question)" if q is None else
          f"  the hand asked for in {q['file']}" + (f", except that {own} are the file's own word" if own else ""))
    print(f"  {'player':>6} {'EV':>12} {'gain chips':>12} {'% pot':>10} {'bb':>10} {'+-':>8}"
          + (f" {'claimed %':>10} {'diff':>9}" if claimed else ""))
    for p in range(g.k):
        line = (f"  {p:>6} {r['ev'][p]:>12.6f} {r['gain_chips'][p]:>12.6f} {r['gain_pct_pot'][p]:>10.5f} "
                f"{r['gain_bb'][p]:>10.6f} {r['error_bound_chips'][p]:>8.0e}")
        if claimed:
            line += f" {claimed[p]:>10.5f} {r['gain_pct_pot'][p] - claimed[p]:>+9.2e}"
        print(line)
    rows = ("strategy rows are sums, normalized here" if r["strategy_sum_dev"] is None else
            f"strategy rows off by up to {r['strategy_sum_dev']:.1e} before normalizing")
    if g.icm is None:
        print(f"  max {r['max_pct_pot']:.5f}% of pot, mean {r['mean_pct_pot']:.5f}%; EVs sum to {r['zero_sum_check']:.3g} "
              f"(dead money {g.dead:g}); {rows}")
    else:
        pz = r["payoffs"]
        print(f"  max {r['max_pct_pot']:.5f}% of pot, mean {r['mean_pct_pot']:.5f}%; ICM payoffs (payouts "
              f"{', '.join('%g' % x for x in pz['payouts'])}; others {', '.join('%g' % x for x in pz['others']) or 'none'}), "
              f"chips per prize unit {pz['chips_per_prize']:.6g}; prize EV "
              f"{', '.join('%.6f' % x for x in pz['ev_prize'])}, prize gain {', '.join('%.3g' % x for x in pz['gain_prize'])}; "
              f"{rows}")
    streets = [s for s in ("preflop", "flop", "turn", "river") if any(s in d for d in r["by_street"])]
    if len(streets) > 1:
        print("  % pot by street  " + "".join(f"{s:>10}" for s in streets))
        for p in range(g.k):
            print(f"  {p:>15}  " + "".join(f"{r['by_street'][p].get(s, 0.0) / g.pot * 100:>10.5f}" for s in streets))
    print("  worst nodes: " + "; ".join(f"{n['path']} (player {n['player']}) {n['gain_pct_pot']:.4f}%"
                                        for n in r["worst_nodes"][:3]))
    print("  worst hands: " + "; ".join(f"player {p} " + ", ".join(h["hand"] for h in hs[:3])
                                        for p, hs in enumerate(r["hand_gain"])))
    sv = doc.get("solver") or {}
    if sv.get("claimed_mean_pct_pot") is not None:
        print(f"  solver's own mean {sv['claimed_mean_pct_pot']:.6f}% of pot, ours {r['mean_pct_pot']:.6f}%, "
              f"diff {r['mean_pct_pot'] - sv['claimed_mean_pct_pot']:+.2e}")
    if sv.get("claimed_br"):
        print("  best-response values, solver's own vs ours: "
              + ", ".join(f"{x:.6f} / {y:.6f}" for x, y in zip(sv["claimed_br"], r["br"])))
    if "exact_gain_chips" in r:
        print(f"  exact rational gains differ by up to {r['exact_max_diff_chips']:.1e} chips")


def row(r):
    return {"file": r["file"], "iterations": (r.get("solver") or {}).get("iterations"), "max_pct_pot": r["max_pct_pot"],
            "mean_pct_pot": r["mean_pct_pot"], **{f"gain_pct_pot_{p}": x for p, x in enumerate(r["gain_pct_pot"])},
            "seconds": r["seconds"]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opencheck")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--question", default="", metavar="Q.json",
                    help="the hand that was asked for, written by whoever asked: a file with another hand is refused")
    ap.add_argument("--json", default="", help="write the full result here")
    ap.add_argument("--csv", default="", help="write one row per file here")
    ap.add_argument("--best-response", default="", metavar="OUT.npz",
                    help="save each player's best response: s<node> = best action per runout and hand (-1: unreached)")
    ap.add_argument("--exact", action="store_true", help="also compute in exact rationals (small spots only)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="walk the first deal's runouts in this many processes (Linux and macOS; not with --best-response)")
    ap.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    ap.add_argument("--gpu", action="store_true", help="run the 4-player showdown on the GPU (needs CuPy)")
    ap.add_argument("--from", dest="adapter", default="opencheck", help="read the files with this adapter")
    a = ap.parse_args(argv)
    if a.gpu:
        from .four import use_gpu
        try:
            use_gpu()
        except ImportError:
            sys.exit("--gpu needs CuPy: pip install cupy-cuda12x (or cupy-cuda11x for CUDA 11)")
    if a.best_response and len(a.files) > 1:
        ap.error("--best-response takes one file")
    question = None
    if a.question:
        try:
            question = load_question(a.question)
        except (FormatError, OSError, ValueError, RecursionError) as e:
            sys.exit(f"{a.question}: {e}")
    results, key = [], None
    for path in a.files:
        try:
            g, doc, r = run(path, a, question)
        except (FormatError, TooBig, TooBigForExact, NumericError, OSError, ValueError, KeyError, RecursionError) as e:
            sys.exit(f"{path}: {e}")
        except Exception as e:
            if not (a.gpu and type(e).__module__.startswith("cupy")):
                raise
            sys.exit(f"{path}: the GPU stopped ({type(e).__name__}: {e})\n  Without --gpu opencheck runs on the processor.")
        k = spot_key(doc)
        if key not in (None, k):
            sys.exit(f"{path} is a different spot from {a.files[0]} (game, hands or tree differ)")
        key = k
        show(g, doc, r)
        results.append(r)
    if len(results) > 1:
        print(f"\n  {'file':<40} {'max % pot':>11} {'mean % pot':>11}")
        for r in results:
            print(f"  {r['file'][-40:]:<40} {r['max_pct_pot']:>11.5f} {r['mean_pct_pot']:>11.5f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results[0] if len(results) == 1 else {"spot": key, "runs": results}, f, indent=1)
    if a.csv:
        rows = [row(r) for r in results]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return results[0] if len(results) == 1 else results


if __name__ == "__main__":
    main()
