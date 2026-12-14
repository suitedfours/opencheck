"""Adapter: run TexasSolver (github.com/bupticybee/TexasSolver, AGPL, an outside open-source HU solver) on a
heads-up river spot and turn its dumped average strategy into an opencheck/1 document.

  python3 adapters/texassolver.py SPOT.json OUT.json --iters 1000 [--bin console_solver] [--res resources/]

SPOT.json: {"name", "game": {players: 2, board (5 cards), pot, stack, ranges as class strings 'AA,AKs:0.5'},
            "menu": [[bets], [raises]]} (pot fractions; all-in is added).
Chips go to TexasSolver scaled to 100 a big blind (it rounds bets to whole chips). The tree is read back from its
dump, so the checker measures exactly the game TexasSolver solved (its rounding and all-in threshold included).
TexasSolver's own exploitability print (the mean of the two players' gains, % of pot) goes in solver.claimed_mean.
Its player 1 acts first; that is our player 0.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opencheck.cards import COMBOS, NCOMBO, card, cards as parse_cards, parse_range, combo_id   # noqa: E402
from opencheck.writer import doc as make_doc, save   # noqa: E402

SCALE = 100
BIN = os.environ.get("TEXASSOLVER_BIN", "console_solver")
RES = os.environ.get("TEXASSOLVER_RES", "resources")


def ts_range(spec):
    """class string -> TexasSolver string with every kept weight >= 0.01 (it drops weights <= 0.005), and the
    exact class weights it encodes"""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    ws = [(p.split(":")[0], float(p.split(":")[1]) if ":" in p else 1.0) for p in parts]
    m = min(w for _, w in ws if w > 0)
    s = max(1.0, 0.01 / m)
    out = [(c, float(f"{w * s:.8g}")) for c, w in ws if w > 0]
    return ",".join(f"{c}:{w:.8g}" for c, w in out), ",".join(f"{c}:{w:.8g}" for c, w in out)


def run(spot, iters, threads, binp, res):
    g = spot["game"]
    assert g["players"] == 2 and len(parse_cards(g["board"])) == 5, "heads-up rivers only"
    pct = lambda x: f"{x * 100:.6g}"
    r0, w0 = ts_range(g["ranges"][0])
    r1, w1 = ts_range(g["ranges"][1])
    bets, raises = spot["menu"]
    board = ",".join(g["board"][i:i + 2] for i in range(0, 10, 2)) if isinstance(g["board"], str) else ",".join(g["board"])
    L = [f"set_pot {g['pot'] * SCALE:.6g}", f"set_effective_stack {g['stack'] * SCALE:.6g}", f"set_board {board}",
         f"set_range_oop {r0}", f"set_range_ip {r1}"]
    for who in ("oop", "ip"):
        L.append(f"set_bet_sizes {who},river,bet" + "".join("," + pct(b) for b in bets))
        if who == "oop":
            L.append(f"set_bet_sizes {who},river,donk" + "".join("," + pct(b) for b in bets))
        L.append(f"set_bet_sizes {who},river,raise" + "".join("," + pct(r) for r in raises))
        L.append(f"set_bet_sizes {who},river,allin")
    L += ["set_allin_threshold 1.0", "build_tree", f"set_thread_num {threads}", "set_accuracy 0.000001",
          f"set_max_iteration {iters + 1}", f"set_print_interval {iters}", "set_use_isomorphism 1", "start_solve",
          "set_dump_rounds 1", "dump_result out.json"]
    d = tempfile.mkdtemp(prefix="ts_")
    open(os.path.join(d, "in.txt"), "w").write("\n".join(L) + "\n")
    t0 = time.time()
    with open(os.path.join(d, "stdout.txt"), "w") as fo:
        p = subprocess.run([binp, "-i", "in.txt", "-r", res], cwd=d, stdout=fo, stderr=subprocess.STDOUT)
    secs = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"TexasSolver exit {p.returncode}, see {d}/stdout.txt")
    out = open(os.path.join(d, "stdout.txt")).read()
    log = [json.loads(l) for l in open(os.path.join(d, "tmp_log.txt")) if l.strip()] if os.path.exists(os.path.join(d, "tmp_log.txt")) else []
    dump = json.load(open(os.path.join(d, "out.json")))
    shutil.rmtree(d)
    return dump, log, out, secs, (w0, w1)


def convert(spot, dump, weights):
    g = spot["game"]
    pot, stack = float(g["pot"]), float(g["stack"])
    board = parse_cards(g["board"])
    ranges = [parse_range(w) for w in weights]
    on = set(board)
    live = np.array([a not in on and b not in on for a, b in COMBOS])
    ranges = [r * live for r in ranges]
    hands = np.nonzero((ranges[0] > 0) | (ranges[1] > 0))[0]
    pos = {int(h): i for i, h in enumerate(hands)}
    strat = {}

    def rec(js, street):
        """street: chips each player has put in on the river so far (ours: 0 = first to act)"""
        if js is None or js.get("node_type") != "action_node":
            return {"end": True}
        q = 1 - js["player"]
        i = len(strat)
        strat[i] = None
        acts, kids = [], []
        cur = max(street)
        for a in js["actions"]:
            s2 = list(street)
            ch = js.get("childrens", {}).get(a)
            if a == "FOLD":
                acts.append("fold")
            elif a == "CHECK":
                acts.append("check")
            elif a == "CALL":
                acts.append("call"); s2[q] = min(cur, stack)
            else:
                typ, amt = a.split()
                s2[q] = street[q] + float(amt) / SCALE
                acts.append(f"{'bet' if typ == 'BET' else 'raise'} {s2[q]!r}")
            kids.append(rec(ch, s2))
        A = len(js["actions"])
        P = np.full((A, len(hands)), 1.0 / A)
        for key, v in js["strategy"]["strategy"].items():
            h = combo_id(card(key[:2]), card(key[2:]))
            if h in pos:
                P[:, pos[h]] = v
        strat[i] = P
        return {"player": q, "actions": acts, "children": kids}

    tree = rec(dump, [0.0, 0.0])
    return tree, strat, ranges, hands, board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spot")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--res", default=RES)
    a = ap.parse_args()
    spot = json.load(open(a.spot))
    dump, log, out, secs, weights = run(spot, a.iters, a.threads, a.bin, a.res)
    tree, strat, ranges, hands, board = convert(spot, dump, weights)
    expl = [float(x) for x in re.findall(r"Total exploitability ([-0-9.eE]+)", out)]
    per = [float(x) for x in re.findall(r"player (?:0|1) exploitability ([-0-9.eE]+)", out)][-2:]
    last = log[-1] if log else {}
    g = spot["game"]
    d = make_doc(f"TexasSolver {spot.get('name', '')}", 2, board, g["pot"], g["stack"], ranges, hands, tree, strategy=strat,
                 solver={"name": "TexasSolver v0.2.0 console (float32, its own tree, evaluator and best response)",
                         "iterations": a.iters, "seconds": round(secs, 1), "claimed_mean_pct_pot": expl[-1] if expl else None,
                         "claimed_br": [per[1] / SCALE, per[0] / SCALE] if len(per) == 2 else None,
                         "log_tail": log[-2:] if log else out[-400:]})
    save(d, a.out)
    print(f"{a.out}: {len(strat)} decision nodes, {len(hands)} hands, {secs:.1f} s, TexasSolver's own exploitability {d['solver']['claimed_mean_pct_pot']}")


if __name__ == "__main__":
    main()
