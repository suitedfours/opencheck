"""Core-menu documents (core_tree + off_menu_rule nearest-size-v1) on random small spots: a rich full menu graded
from random strategies on a smaller core menu. The full tree's strategies are also laid out here, by a separate
reading of the rule over the JSON trees with its own chip bookkeeping, and that full document is checked by the
package and by tests/brute.py.

python3 tests/test_coremenu.py [SPOTS] [SEED] [--gpu]   (--gpu: also the core as strategy shards, on the GPU)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from test_brute import random_spot, shapes
from opencheck.game import Game
from opencheck.tree import build

FULL = [[0.33, 0.5, 0.75, 1.0], [0.6, 1.0], 2]
CORE = [[0.5, 1.0], [1.0], 1]


def chips(game):
    k = game["players"]
    c0 = game["contrib"]
    st = game["stacks"]
    return k, list(c0), list(st), float(game.get("dead", 0.0))


def layout(game, full, core, carr, H):
    """the full tree's arrays from the core tree's, by nearest-size-v1, written from the JSON trees"""
    k, c0, st, dead = chips(game)
    out = []

    def info(t, put, street, p):
        """per action of node t: (kind, size, all-in)"""
        cur = max(street)
        pot = sum(put) + dead
        left = st[p] - (put[p] - c0[p])
        res = []
        for a in t["actions"]:
            w = a.split()
            if w[0] in ("fold", "check", "call"):
                res.append((w[0], 0.0, False))
                continue
            to = street[p] + left if w[0] == "allin" else min(float(w[1]), street[p] + left)
            res.append(("raise", (to - cur) / (pot + cur - street[p]), to - street[p] >= left - 1e-9))
        return res

    def step(t, put, street, p, a):
        put, street = list(put), list(street)
        w = t["actions"][a].split()
        cur = max(street)
        left = st[p] - (put[p] - c0[p])
        if w[0] == "call":
            to = min(cur, street[p] + left)
        elif w[0] in ("bet", "raise"):
            to = min(float(w[1]), street[p] + left)
        elif w[0] == "allin":
            to = street[p] + left
        else:
            return put, street
        put[p] += to - street[p]
        street[p] = to
        return put, street

    def go(f, c, fput, fst, cput, cst, depth, on):
        if c is not None and (("deal" in f) != ("deal" in c) or ("player" in f) != ("player" in c)):
            c = None
        if "deal" in f:
            m, ff, cc = 0, f, c
            while "deal" in ff:                     # cards dealt together are one deal: both sides must match
                ff, m = ff["deal"], m + 1
            mc = 0
            while cc is not None and "deal" in cc:
                cc, mc = cc["deal"], mc + 1
            go(ff, cc if mc == m else None, fput, [0.0] * k, cput, [0.0] * k, depth + m, on)
            return
        if "player" not in f:
            return
        p = f["player"]
        if c is not None and c["player"] != p:
            c = None
        if c is None:                               # no core line: check, else call
            acts = [x.split()[0] for x in f["actions"]]
            at = acts.index("check") if "check" in acts else acts.index("call")
            w = np.zeros((52,) * depth + (len(acts), H))
            w[..., at, :] = 1.0
            out.append(w)
            for a in range(len(acts)):
                fp, fs = step(f, fput, fst, p, a)
                go(f["children"][a], None, fp, fs, None, None, depth, False)
            return
        ci = order[id(c)]                          # the paired core node's index (preorder)
        fi = len(out)
        out.append(None)
        fk, ck = info(f, fput, fst, p), info(c, cput, cst, p)
        cmap = []
        for a, (kind, size, allin) in enumerate(fk):
            same = [j for j, lab in enumerate(c["actions"]) if lab == f["actions"][a] and ck[j][2] == allin]
            if not same:
                same = [j for j, (kk, _, al) in enumerate(ck) if kk == kind and (kind != "raise" or (allin and al))]
            if same:
                cmap.append((same[0], same[0], on))
                continue
            cand = [j for j, x in enumerate(ck) if x[0] == kind] or [j for j, x in enumerate(ck) if x[0] in ("check", "call")]
            near = sorted(cand, key=lambda j: (abs(ck[j][1] - size), ck[j][1]))[0]
            cmap.append((None if on else near, near, False))
        cA = carr[ci]
        cc = np.maximum(cA, 0.0)
        tot = cc.sum(-2, keepdims=True)
        sig = np.where(tot > 0, cc / np.where(tot > 0, tot, 1.0), 1.0 / cc.shape[-2])
        w = np.stack([sig[..., m, :] if m is not None else np.zeros_like(sig[..., 0, :]) for m, _, _ in cmap], -2)
        if not on:
            s = w.sum(-2, keepdims=True)
            w = np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / len(cmap))
        out[fi] = w
        for a, (_, near, child_on) in enumerate(cmap):
            fp, fs = step(f, fput, fst, p, a)
            cp, cs = step(c, cput, cst, p, near)
            go(f["children"][a], c["children"][near], fp, fs, cp, cs, depth, child_on)

    order = {}                                     # preorder index of every core decision node

    def number(t):
        if "player" in t:
            order[id(t)] = len(order)
            for c in t["children"]:
                number(c)
        elif "deal" in t:
            number(t["deal"])

    number(core)
    start = list(c0)
    street0 = [0.0] * k if game["board"] else list(c0)
    go(full, core, start, street0, start, street0, 0, True)
    return {i: a for i, a in enumerate(out)}


def run(n=12, seed=4):
    rng = np.random.default_rng(seed)
    worst_pkg = worst_brute = 0.0
    done = 0
    for i in range(n):
        k = 2 + i % 2
        nboard = 3 if SHARDS and i % 3 == 2 else (5, 4)[(i // 2) % 2]      # flops only with shards (no brute force)
        doc0, _, cols = random_spot(rng, k, nboard)
        game = doc0["game"]
        streets = 6 - nboard
        full = build(game, [FULL] * streets)
        core = build(game, [CORE] * streets)
        H = len(doc0["hands"])
        carr = {j: rng.random((52,) * d + (A, H)) ** 2 for j, (d, A) in enumerate(shapes(core))}
        doc = dict(doc0, tree=full, core_tree=core, off_menu_rule="nearest-size-v1")
        try:
            r = Game(doc, arrays=carr).check()
        except Exception as e:
            if "no deal" in str(e):
                continue
            raise
        farr = layout(game, full, core, carr, H)
        fdoc = dict(doc0, tree=full)
        r2 = Game(fdoc, arrays=farr).check()
        pot = game["pot"]
        d = max(abs(x - y) for key in ("ev", "br") for x, y in zip(r[key], r2[key])) / pot
        assert d <= 1e-12, (i, d)
        worst_pkg = max(worst_pkg, d)
        if SHARDS and nboard in (3, 4):                 # the core's strategies as shards: the walk reads and maps them
            import json, tempfile
            from opencheck.cards import card_str
            from opencheck.game import load
            depth = dict(enumerate(d for d, _ in shapes(core)))
            with tempfile.TemporaryDirectory() as tmp:
                os.makedirs(os.path.join(tmp, "s"))
                np.savez(os.path.join(tmp, "s", "root.npz"), **{f"s{j}": a for j, a in carr.items() if depth[j] == 0})
                board = Game(doc, arrays=carr).board
                for c in range(52):
                    if c not in board:
                        np.savez(os.path.join(tmp, "s", card_str(c) + ".npz"),
                                 **{f"s{j}": a[c] for j, a in carr.items() if depth[j] > 0})
                with open(os.path.join(tmp, "spot.json"), "w") as f:
                    json.dump(dict(doc, strategy_shards="s"), f)
                g3, _ = load(os.path.join(tmp, "spot.json"))
                r3 = g3.check()
            d3 = max(abs(x - y) for key in ("ev", "br") for x, y in zip(r[key], r3[key])) / pot
            assert d3 <= 1e-12, (i, "shards", d3)
            worst_pkg = max(worst_pkg, d3)
        if nboard == 3:
            done += 1
            continue
        EV, BR = brute.Spot(fdoc, farr, cols).solve()
        e = max(max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p])) for p in range(k)) / pot
        assert e <= 1e-12, (i, e)
        worst_brute = max(worst_brute, e)
        done += 1
    return done, worst_pkg, worst_brute


SHARDS = False


if __name__ == "__main__":
    if "--gpu" in sys.argv:                  # core strategies as shards too, read and mapped by the GPU walk
        from opencheck.four import use_gpu
        use_gpu()
        SHARDS = True
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    done, wp, wb = run(int(args[0]) if args else 12, int(args[1]) if len(args) > 1 else 4)
    print(f"core menus on {done} random spots (2-3 players, rivers and turns): vs the full layout {wp:.1e} of the pot, "
          f"vs brute force {wb:.1e}")
