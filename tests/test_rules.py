"""Inputs the checker must refuse, and range shorthand against hand-expanded combos."""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opencheck.cards import parse_range, combo_id, card, RANKS, SUITS
from opencheck.game import Game, FormatError

fails = 0


def check(label, ok):
    global fails
    if not ok:
        fails += 1
    print(("ok   " if ok else "FAIL ") + label)


def refused(doc, arrays=None):
    try:
        Game(doc, arrays=arrays).check()
    except FormatError:
        return True
    return False


# ---- range shorthand: every token against combos listed by hand ----
def combos(*classes):
    """explicit expansion: 'AKs' -> the 4 suited AK combos, etc., written out card by card"""
    out = set()
    for c in classes:
        r1, r2, kind = c[0], c[1], c[2:]
        for s1 in SUITS:
            for s2 in SUITS:
                if r1 == r2 and s1 >= s2:
                    continue
                if r1 != r2 and ((kind == "s" and s1 != s2) or (kind == "o" and s1 == s2)):
                    continue
                out.add(combo_id(card(r1 + s1), card(r2 + s2)))
    return out


def ids(spec):
    return set(np.nonzero(parse_range(spec) > 0)[0].tolist())


cases = {
    "TT+": combos("TT", "JJ", "QQ", "KK", "AA"),
    "22-55": combos("22", "33", "44", "55"),
    "55-22": combos("22", "33", "44", "55"),
    "ATs+": combos("ATs", "AJs", "AQs", "AKs"),
    "A2s-A5s": combos("A2s", "A3s", "A4s", "A5s"),
    "KTo+": combos("KTo", "KJo", "KQo"),
    "QT+": combos("QT", "QJ"),
    "T9s-T6s": combos("T6s", "T7s", "T8s", "T9s"),
    "AK": combos("AKs", "AKo"),
    "KAs": combos("AKs"),
    "AsKd": {combo_id(card("As"), card("Kd"))},
}
for spec, want in cases.items():
    check(f"range {spec!r}: {len(want)} combos", ids(spec) == want)
w = parse_range("TT+:0.5,AKs")
check("weights apply to every combo of a shorthand token", set(np.unique(w[list(combos("TT", "AA"))])) == {0.5}
      and w[list(combos("AKs"))].min() == 1.0)
for bad in ["AKx", "TTs", "A2s-K5s", "A2s-A5o", "22-A5s", "AK++", "XY", "A", "AsKx"]:
    try:
        parse_range(bad)
        check(f"range {bad!r} refused", False)
    except (ValueError, KeyError):
        check(f"range {bad!r} refused", True)

# ---- a small heads-up river to break ----
E = {"end": True}
tree = {"player": 0, "actions": ["check", "bet 1"], "children": [
    {"player": 1, "actions": ["check"], "children": [E]},
    {"player": 1, "actions": ["fold", "call"], "children": [E, E]}]}
base = {"format": "opencheck/1", "game": {"players": 2, "board": "2c 3d 7h 9s Jc", "pot": 1.0, "stack": 1.0,
                                          "ranges": ["AdAc,5s4h", "KsKh"]}, "tree": tree}
H = 3
arrays = {0: np.full((2, H), 0.5), 1: np.ones((1, H)), 2: np.full((2, H), 0.5)}
r = Game(copy.deepcopy(base), arrays=arrays).check()
check("baseline toy game: gains 0.125 / 0.125", np.allclose(r["gain_chips"], [0.125, 0.125], atol=1e-15))

# player numbers outside 0..k-1
for p in (-1, 2, 7, True, 0.0, "0"):
    d = copy.deepcopy(base)
    d["tree"]["player"] = p
    check(f"player {p!r} refused", refused(d, arrays))

# malformed games
for label, change in (("no stack", lambda d: d["game"].pop("stack")),
                      ("one stack for two players", lambda d: d["game"].update(stacks=[1.0])),
                      ("stack and stacks both", lambda d: d["game"].update(stacks=[1.0, 1.0])),
                      ("a bet with no amount", lambda d: d["tree"]["actions"].__setitem__(1, "bet")),
                      ("an empty action", lambda d: d["tree"]["actions"].__setitem__(1, "")),
                      ("a bet of 'abc'", lambda d: d["tree"]["actions"].__setitem__(1, "bet abc")),
                      ("a board of 3 and a half cards", lambda d: d["game"].update(board="2c3d7h9")),
                      ("a pot of 0", lambda d: d["game"].update(pot=0.0)),
                      ("a range token with two weights", lambda d: d["game"]["ranges"].__setitem__(1, "KsKh:0.5:9"))):
    d = copy.deepcopy(base)
    change(d)
    check(f"{label} refused", refused(d, arrays))

# turn order
d = copy.deepcopy(base)
d["tree"]["player"] = 1
d["tree"]["children"][0]["player"] = 0
d["tree"]["children"][1]["player"] = 0
check("player 1 acting first refused", refused(d, arrays))
d = copy.deepcopy(base)
d["tree"]["children"][1]["player"] = 0
check("player 0 acting twice in a row refused", refused(d, arrays))
three = {"format": "opencheck/1", "game": {"players": 3, "board": "2c 3d 7h 9s Jc", "pot": 3.0, "stack": 2.0,
         "ranges": ["AdAc", "KsKh", "QsQh"]},
         "tree": {"player": 0, "actions": ["bet 1"], "children": [{"player": 1, "actions": ["call"], "children": [
             {"player": 2, "actions": ["call"], "children": [E]}]}]}}
a3 = {i: np.ones((1, 3)) for i in range(3)}
check("3 players in turn: accepted", not refused(copy.deepcopy(three), a3))
d = copy.deepcopy(three)
d["tree"]["children"][0]["player"] = 2
d["tree"]["children"][0]["children"][0]["player"] = 1
check("3 players, player 2 answering before player 1 refused", refused(d, a3))

# side pots: player 0 calls all-in for 2 of player 1's bet of 4, the other 2 go back
side = copy.deepcopy(base)
side["game"].pop("stack")
side["game"]["stacks"] = [2.0, 5.0]
side["tree"] = {"player": 0, "actions": ["check"], "children": [{"player": 1, "actions": ["check", "bet 4"], "children": [
    E, {"player": 0, "actions": ["fold", "call"], "children": [E, E]}]}]}
r = Game(side, arrays={0: np.ones((1, H)), 1: np.full((2, H), .5), 2: np.full((2, H), .5)}).check()
check("side pot worked by hand: EVs -0.125 / 0.125, gains 0.625 / 0.125",
      np.allclose(r["ev"], [-0.125, 0.125], atol=1e-15) and np.allclose(r["gain_chips"], [0.625, 0.125], atol=1e-15))
d = copy.deepcopy(base)
d["game"]["contrib"] = [0.75, 0.25]
d["tree"] = {"player": 0, "actions": ["check"], "children": [{"player": 1, "actions": ["check"], "children": [E]}]}
check("showdown with fewer chips in and not all-in refused", refused(d, {0: np.ones((1, H)), 1: np.ones((1, H))}))

# the JSON Schema
for label, change in (("players as a string", lambda d: d["game"].update(players="2")),
                      ("missing tree", lambda d: d.pop("tree")),
                      ("a node that is neither a decision, a deal nor an end", lambda d: d["tree"]["children"].__setitem__(0, {"x": 1})),
                      ("a 1,325-weight range", lambda d: d["game"]["ranges"].__setitem__(0, [0.0] * 1325))):
    d = copy.deepcopy(base)
    change(d)
    check(f"schema: {label} refused", refused(d, arrays))

# non-finite numbers
for label, val in (("NaN", np.nan), ("inf", np.inf)):
    a = {i: x.copy() for i, x in arrays.items()}
    a[0][:, 0] = val
    check(f"{label} in a strategy refused", refused(copy.deepcopy(base), a))
    d = copy.deepcopy(base)
    d["game"]["ranges"][1] = {"KsKh": val}
    check(f"{label} range weight refused", refused(d, arrays))
    d = copy.deepcopy(base)
    w = [0.0] * 1326
    w[combo_id(card("Ks"), card("Kh"))] = val
    d["game"]["ranges"][1] = w
    check(f"{label} in a 1,326-weight range refused", refused(d, arrays))
for key in ("pot", "stack"):
    d = copy.deepcopy(base)
    d["game"][key] = float("nan")
    check(f"NaN {key} refused", refused(d, arrays))
d = copy.deepcopy(base)
d["tree"]["actions"][1] = "bet nan"
check("bet nan refused", refused(d, arrays))

# no possible deal, exactly and with inclusion-exclusion rounding noise
d = copy.deepcopy(base)
d["game"]["ranges"] = ["KsKh", "KsKh"]
check("no possible deal (both hold KsKh) refused", refused(d, {0: np.full((2, 1), .5), 1: np.ones((1, 1)), 2: np.full((2, 1), .5)}))
# 5 players whose combos can't be dealt together; the closed-form sums leave ~5e-16 here instead of 0
noise = {"format": "opencheck/1", "game": {"players": 5, "board": "Qh Jh 5c 8d 2h", "pot": 10.0, "stack": 20.0,
         "ranges": [{"Jd4s": .27, "Ts7s": .88, "7s4s": .71, "Qd7s": .73}, {"Ts9h": .93, "KcJd": .15, "QdTs": .9, "7h4s": .44},
                    {"Qd3c": .92, "Jd7h": .33, "Kc4s": .61, "QsTs": .45}, {"Jd3c": .8, "KcJd": .8, "Jd7s": .62, "Ts4s": .97},
                    {"KcTs": .67, "Kc3c": .66, "Jd7h": 1.02, "9h4s": .84}]},
         "tree": {"player": 0, "actions": ["check"], "children": [{"player": 1, "actions": ["check"], "children": [
             {"player": 2, "actions": ["check"], "children": [{"player": 3, "actions": ["check"], "children": [
                 {"player": 4, "actions": ["check"], "children": [E]}]}]}]}]}}
g = Game(noise, arrays={i: np.ones((1, 18)) for i in range(5)})
try:
    g.check()
    check("no possible deal among 5 players refused", False)
except FormatError:
    check("no possible deal among 5 players refused", True)

print("all ok" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
