"""The package against tests/brute.py, a separate best-response calculator over explicit deals in exact rationals, on
random small spots: 2 to 6 players, rivers, turns and flops, random betting trees (bets, raises, all-ins that
reopen the betting or don't, folds), uneven stacks and side pots, dead money, overlapping
weighted ranges, the hand columns in a random order, and half the turns and flops on one- or two-suit boards with
ranges and strategies that suit swaps leave unchanged, so the suit-isomorphic walk is checked too.

python3 tests/test_brute.py [SPOTS] [SEED] [--players 5,6]"""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brute
from opencheck import walk
from opencheck.game import Game

NAMES = [r + s for r in brute.RANKS for s in brute.SUITS]


def random_tree(rng, k, nboard, c0, stacks, max_bets):
    """a betting tree that follows the rules, built from its own bookkeeping (street totals, who acted)"""
    pre = nboard == 0
    nodes = [0]

    def node(put, street, folded, acted, last, nb, bets):
        live = [q for q in range(k) if not folded[q]]
        left = [stacks[q] - (put[q] - c0[q]) for q in range(k)]
        can = [q for q in live if left[q] > 1e-9]
        top = max(street[q] for q in live)
        closed = len(live) == 1 or (len(can) <= 1 and all(street[q] >= top - 1e-9 for q in can)) or \
            all(acted[q] and street[q] >= top - 1e-9 for q in can)
        if closed:
            if len(live) == 1 or nb == 5:
                return {"end": True}
            if len(can) <= 1:                       # nobody can bet: the rest of the board comes out at once
                t = {"end": True}
                for _ in range(5 - nb):
                    t = {"deal": t}
                return t
            first = (1 if k == 2 else k - 2) if nb == 0 else 0
            first = 0 if not pre else first
            return {"deal": node(put, [0.0] * k, folded, [False] * k, first - 1, nb + (3 if nb == 0 else 1), 0)}
        q = next((last + i) % k for i in range(1, k + 1)
                 if not folded[(last + i) % k] and left[(last + i) % k] > 1e-9
                 and (not acted[(last + i) % k] or street[(last + i) % k] < top - 1e-9))
        nodes[0] += 1
        acts = []
        if street[q] < top - 1e-9:
            acts += ["fold", "call"]
        else:
            acts += ["check"]
        cap = street[q] + left[q]
        if bets < max_bets and nodes[0] < 40 and cap > top + 1e-9:
            pot = sum(put)
            sizes = {float(np.round(top + f * pot, 2)) for f in rng.choice([0.33, 0.5, 1.0, 1.7], 2)}
            sizes = sorted(x for x in sizes if top + 1e-9 < x < cap - 1e-9)
            acts += [("bet " if top == 0 else "raise ") + repr(x) for x in sizes]
            if rng.random() < 0.6:
                acts.append("allin")
        if len(acts) > 1 and rng.random() < 0.15:
            acts = acts[:1] + list(rng.permutation(acts[1:]))[:1]
        kids = []
        for a in acts:
            p2, s2, f2, a2 = list(put), list(street), list(folded), list(acted)
            kind = a.split()[0]
            if kind == "fold":
                f2[q] = True
            elif kind == "call":
                to = min(top, cap)
                p2[q] += to - street[q]; s2[q] = to
            elif kind in ("bet", "raise", "allin"):
                to = cap if kind == "allin" else float(a.split()[1])
                p2[q] += to - street[q]; s2[q] = to
                a2 = [False] * k
            a2[q] = True
            kids.append(node(p2, s2, f2, a2, q, nb, bets + (kind in ("bet", "raise", "allin"))))
        return {"player": q, "actions": acts, "children": kids}

    preflop_street = list(c0) if pre else [0.0] * k
    return node(list(c0), preflop_street, [False] * k, [False] * k, -1, nboard, 0)


def shapes(t, depth=0):
    if "player" in t:
        yield depth, len(t["actions"])
        for c in t["children"]:
            yield from shapes(c, depth)
    elif "deal" in t:
        yield from shapes(t["deal"], depth + 1)


def suit_group(board):
    """card maps of the suit permutations that fix the board"""
    out = []
    for perm in itertools.permutations(range(4)):
        cm = np.array([c // 4 * 4 + perm[c % 4] for c in range(52)])
        if sorted(cm[board].tolist()) == sorted(board):
            out.append(cm)
    return out


def random_spot(rng, k, nboard, sym=False, wide=False):
    if sym:                    # a board in one or two suits, so some suit swaps fix it, and ranges closed under them
        suits = [0] if rng.random() < 0.5 else [0, 1]
        board = [int(x) for x in rng.choice([c for c in range(52) if c % 4 in suits], nboard, replace=False)]
    else:
        board = [int(x) for x in rng.permutation(52)[:nboard]]
    group = suit_group(board) if sym else [np.arange(52)]
    deck = [int(x) for x in rng.permutation(52) if x not in board]
    pool = deck[:2 * k + (5 if wide else 3)]                   # a small pool: lots of card removal
    ncombo = 3 if wide else 2 if (k >= 5 or nboard == 3) else 3
    ranges = []
    for _ in range(k):
        r = {}
        while len(r) < ncombo:
            a, b = rng.choice(pool, 2, replace=False)
            w = float(np.round(rng.random() * 0.9 + 0.1, 3))
            for cm in group:
                x, y = sorted((int(cm[a]), int(cm[b])), reverse=True)
                r[NAMES[x] + NAMES[y]] = w
        ranges.append(r)
    c0 = [float(rng.choice([1.0, 2.0, 0.5]))] * k
    dead = float(rng.choice([0.0, 0.5, 1.25]))
    stacks = [float(x) for x in rng.choice([1.5, 4.0, 9.0, 30.0], k)]
    game = {"players": k, "board": " ".join(NAMES[c] for c in board), "pot": sum(c0) + dead, "dead": dead,
            "contrib": c0, "stacks": stacks, "ranges": ranges}
    max_bets = {5: 2, 4: 1, 3: 1}[nboard] if k <= 3 else 1
    tree = random_tree(rng, k, nboard, c0, stacks, max_bets)
    combos = sorted({h for r in ranges for h in r if not brute.combo(h) & set(board)})
    combos = [combos[i] for i in rng.permutation(len(combos))]      # columns in a random order
    ids = [brute_id(h) for h in combos]
    doc = {"format": "opencheck/1", "game": game, "hands": ids, "tree": tree}
    H = len(ids)
    arrays = {}
    for i, (d, A) in enumerate(shapes(tree)):
        a = rng.random((52,) * d + (A, H)) ** 2
        if rng.random() < 0.3:
            a[..., 0, :] = 0.0                                       # some actions never taken
        if rng.random() < 0.1:
            a[...] = 0.0                                             # rows of zeros: uniform
        arrays[i] = a
    if sym:                                                          # a max over the group is exactly invariant
        pos = {brute_id(h): j for j, h in enumerate(combos)}
        for i, a in arrays.items():
            out = a
            for cm in group[1:]:
                hm = [pos[brute_id(NAMES[cm[x]] + NAMES[cm[y]])] for x, y in (sorted(brute.combo(h)) for h in combos)]
                img = a
                for ax in range(a.ndim - 2):
                    img = np.take(img, cm, axis=ax)
                out = np.maximum(out, img[..., hm])
            arrays[i] = out
    return doc, arrays, [brute.combo(h) for h in combos]


def brute_id(h):
    """combo id as the format defines it: index of (low card, high card) in lexicographic order"""
    a, b = sorted(brute.parse_cards(h))
    return a * 51 - a * (a - 1) // 2 + (b - a - 1)


def run(n=40, seed=11, players=None):
    rng = np.random.default_rng(seed)
    plan = [(2, 5), (3, 5), (4, 5), (5, 5), (6, 5), (2, 4), (3, 4), (4, 4), (2, 3), (3, 3)]
    if players:                                     # only these table sizes, rivers and turns
        plan = [(k, nb) for nb in (5, 4) for k in players]
    worst, done, syms = 0.0, 0, 0
    for i in range(n):
        k, nboard = plan[i % len(plan)]
        # --players: a wider pool and a third combo per range, so 5 and 6 players usually have a deal
        doc, arrays, cols = random_spot(rng, k, nboard, sym=nboard < 5 and i % 20 >= 10, wide=bool(players))
        syms += len(Game(doc, arrays=arrays).symmetry) > 1
        results = []
        try:
            # 5 and 6 players: the showdown sums (the CPU default) and the deal products (deals.py, the GPU default)
            for deals in ((False, True) if k > 4 else (None,)):
                walk.DEALS = deals
                results.append(Game(doc, arrays=arrays).check())
        except Exception as e:
            if "no deal" in str(e):
                continue
            raise
        finally:
            walk.DEALS = None
        EV, BR = brute.Spot(doc, arrays, cols).solve()
        pot = doc["game"]["pot"]
        for r in results:
            for p in range(k):
                d = max(abs(float(EV[p]) - r["ev"][p]), abs(float(BR[p]) - r["br"][p]))
                assert d <= 1e-12 * pot and d <= r["error_bound_chips"][p], (i, k, nboard, p, float(EV[p]),
                                                                              r["ev"][p], float(BR[p]), r["br"][p])
                worst = max(worst, d / pot)
        done += 1
    return done, worst, syms


if __name__ == "__main__":
    players = None
    if "--players" in sys.argv:                     # e.g. --players 5,6
        i = sys.argv.index("--players")
        players = [int(x) for x in sys.argv[i + 1].split(",")]
        del sys.argv[i:i + 2]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    done, worst, syms = run(n, seed, players)
    sizes = ", ".join(map(str, players)) + " players, turns and rivers" if players else "2-6 players, flops to rivers"
    print(f"against a separate brute-force best response: {done} random spots ({syms} with suit symmetry), "
          f"{sizes}; worst {worst:.1e} of the pot")
