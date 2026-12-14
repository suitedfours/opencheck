"""python -m opencheck FILE.json [--json OUT] [--claimed]

Prints each player's exact best-response gain against the others' strategies in the file: chips, % of the
starting pot and big blinds, then the largest and the mean over players (GTO Wizard's "Nash distance" is the mean).
"""
import argparse, json, sys, time

from .game import load


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opencheck")
    ap.add_argument("file")
    ap.add_argument("--json", default="", help="write the result here too")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    g, doc = load(a.file)
    r = g.check()
    r["seconds"] = round(time.perf_counter() - t0, 2)
    r["file"] = a.file
    claimed = (doc.get("solver") or {}).get("claimed_gain_pct_pot")
    print(f"{doc.get('name', a.file)}: {g.k} players, board {' '.join(doc['game']['board']) if isinstance(doc['game']['board'], list) else doc['game']['board']}, "
          f"pot {g.pot:g}, {g.ndec} decision nodes, {g.H} hands, {r['seconds']} s")
    print(f"  {'player':>6} {'EV':>12} {'gain chips':>12} {'% pot':>10} {'bb':>10}" + (f" {'claimed %':>10} {'diff':>9}" if claimed else ""))
    for p in range(g.k):
        line = f"  {p:>6} {r['ev'][p]:>12.6f} {r['gain_chips'][p]:>12.6f} {r['gain_pct_pot'][p]:>10.5f} {r['gain_bb'][p]:>10.6f}"
        if claimed:
            line += f" {claimed[p]:>10.5f} {r['gain_pct_pot'][p] - claimed[p]:>+9.2e}"
        print(line)
    print(f"  max {r['max_pct_pot']:.5f}% of pot, mean {r['mean_pct_pot']:.5f}%; "
          f"EVs sum to {r['zero_sum_check']:.3g} (dead money {g.dead:g}); strategy rows off by up to {r['strategy_sum_dev']:.1e} before normalizing")
    sv = doc.get("solver") or {}
    if sv.get("claimed_mean_pct_pot") is not None:
        r["claimed_mean_pct_pot"] = sv["claimed_mean_pct_pot"]
        print(f"  solver's own mean {sv['claimed_mean_pct_pot']:.6f}% of pot, ours {r['mean_pct_pot']:.6f}%, diff {r['mean_pct_pot'] - sv['claimed_mean_pct_pot']:+.2e}")
    if sv.get("claimed_br"):
        r["claimed_br"] = sv["claimed_br"]
        print("  best-response values, solver's own vs ours: " + ", ".join(f"{x:.6f} / {y:.6f}" for x, y in zip(sv["claimed_br"], r["br"])))
    if claimed:
        r["claimed_gain_pct_pot"] = claimed
        r["max_abs_diff_pct_pot"] = max(abs(x - y) for x, y in zip(r["gain_pct_pot"], claimed))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
    return r


if __name__ == "__main__":
    main()
