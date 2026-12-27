"""Bet-menu trees for the benchmark spots: build(game, menu) -> the "tree" of an opencheck/1 document.

menu: one [bets, raises, max_raises] per street left (flop, turn, river from the spot's board). Bets are fractions
of the pot, raises are fractions of the pot after calling; all-in is always offered; once a street has seen
max_raises bets and raises, the last raise offered is all-in only. A bet that would leave a player more chips than
anyone still in can call is capped at what they can call. Short all-ins don't reopen the betting for players who
already acted. Player 0 acts first on every street. Chips are street totals (what the player has put in on this
street after the action).

least=True, which questions are built with (question.py), also keeps to the smallest bet and raise. A raise is at
least as big as the last bet or raise, a bet is at least the big blind when the game states one, and a smaller size
becomes that. An all-in for less than a big blind doesn't reopen the betting either. The benchmark sets are older than
that and frozen: one spot in them has a raise that's too small.

This is the convention the Suited Fours solvers use, written out here so any solver can be handed the same tree.
"""
import numpy as np

from .cards import cards

EPS = 1e-9


def build(game, menu, least=False):
    k = int(game["players"])
    nboard = len(cards(game["board"]))
    if nboard not in (3, 4, 5):
        raise ValueError("bet-menu trees start on the flop, turn or river")
    streets = 6 - nboard
    if len(menu) != streets:
        raise ValueError(f"menu needs {streets} streets")
    pot = float(game["pot"])
    dead = game.get("dead", 0.0)
    dead = float(sum(dead) if isinstance(dead, (list, tuple)) else dead)
    base = [float(x) for x in game["contrib"]] if "contrib" in game else [(pot - dead) / k] * k
    st = game.get("stacks", game.get("stack"))
    S0 = [float(x) for x in st] if isinstance(st, (list, tuple)) else [float(st)] * k
    blind = float(game.get("bb", 0.0)) if least else 0.0

    def street(si, base, active, S):
        bets, raises, max_raises = menu[si]
        bets, raises = [float(x) for x in bets], [float(x) for x in raises]
        potst = sum(base) + dead

        def close(active, put, how):
            if how == "fold" or si == streets - 1:
                return {"end": True}
            if how == "allin":
                x = {"end": True}
                for _ in range(streets - 1 - si):
                    x = {"deal": x}
                return x
            S2 = [S[q] - (put[q] - base[q]) for q in range(k)]
            S2 = [x if x > EPS * max(1.0, S[q]) else 0.0 for q, x in enumerate(S2)]     # 60.6 all in over 6 left 7e-15
            return {"deal": street(si + 1, put, active, S2)}

        def make(active, s, acted, to_act, nraise, seen, inc):
            ins = [p for p in range(k) if active[p]]
            cur = max(s[p] for p in ins)
            put = [base[p] + s[p] for p in range(k)]
            if len(ins) == 1:
                return close(active, put, "fold")
            if all((acted[p] and s[p] == cur) or s[p] >= S[p] for p in ins):
                left = sum(1 for p in ins if s[p] < S[p])
                return close(active, put, "allin" if left <= 1 else "close")
            p = to_act
            while not active[p] or (acted[p] and s[p] == cur) or s[p] >= S[p]:
                p = (p + 1) % k
            acts, kids = [], []
            nxt = (p + 1) % k
            a2 = list(acted); a2[p] = True
            sn = list(seen); sn[p] = cur
            if s[p] < cur:
                f2 = list(active); f2[p] = False
                acts.append("fold"); kids.append(make(f2, s, a2, nxt, nraise, sn, inc))
                s3 = list(s); s3[p] = min(cur, S[p])
                acts.append("call"); kids.append(make(active, s3, a2, nxt, nraise, sn, inc))
            else:
                acts.append("check"); kids.append(make(active, s, a2, nxt, nraise, sn, inc))
            cap = min(S[p], max((S[q] for q in range(k) if q != p and active[q]), default=0.0))
            reopen = cur == 0 or seen[p] is None or cur - seen[p] >= inc - EPS * max(1.0, inc)
            if cur < cap and nraise <= max_raises and reopen:
                fr = bets if cur == 0 else raises
                potnow = potst + sum(s)
                to_call = cur - s[p]
                low = (cur + inc if cur else blind) if least else 0.0
                sizes = {min(cap, max(low, cur + f * (potnow + to_call))) for f in fr} | {cap}
                if nraise == max_raises:
                    sizes = {cap}
                for t in sorted(sizes):
                    if t <= cur:
                        continue
                    s3 = list(s); s3[p] = t
                    a3 = [False] * k; a3[p] = True
                    se = list(seen); se[p] = t
                    inc2 = t - cur if t - cur >= inc - EPS * max(1.0, inc) else inc
                    acts.append(f"{'bet' if cur == 0 else 'raise'} {t!r}")
                    kids.append(make(active, s3, a3, nxt, nraise + 1, se, inc2))
            return {"player": p, "actions": acts, "children": kids}

        return make(list(active), [0.0] * k, [False] * k, 0, 0, [None] * k, blind)

    return street(0, base, [True] * k, S0)


def count(tree):
    """(decision nodes, terminals) of a tree"""
    if "player" in tree:
        d, t = 1, 0
        for c in tree["children"]:
            a, b = count(c); d += a; t += b
        return d, t
    if "deal" in tree:
        return count(tree["deal"])
    return 0, 1


def same(a, b, path="root", tol=1e-9):
    """first difference between two trees (action names, chip amounts within tol), or None"""
    ka = "player" if "player" in a else "deal" if "deal" in a else "end"
    kb = "player" if "player" in b else "deal" if "deal" in b else "end"
    if ka != kb:
        return f"{path}: {ka} vs {kb}"
    if ka == "deal":
        return same(a["deal"], b["deal"], path + "/deal", tol)
    if ka == "end":
        return None
    if a["player"] != b["player"] or len(a["actions"]) != len(b["actions"]):
        return f"{path}: player {a['player']} {a['actions']} vs {b['player']} {b['actions']}"
    for x, y, ca, cb in zip(a["actions"], b["actions"], a["children"], b["children"]):
        xs, ys = x.split(), y.split()
        xk = "bet" if xs[0] in ("bet", "raise") else xs[0]
        yk = "bet" if ys[0] in ("bet", "raise") else ys[0]
        if xk != yk or (xk == "bet" and abs(float(xs[1]) - float(ys[1])) > tol * max(1.0, abs(float(ys[1])))):
            return f"{path}: {x} vs {y}"
        r = same(ca, cb, f"{path}/{x}", tol)
        if r:
            return r
    return None
