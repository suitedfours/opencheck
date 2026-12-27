"""The question against the file. Every way to read a question wrong, both ways round: the honest file held against a
wrong question, and a file that is sound in itself but has another hand in it held against the honest question. Each has
to be refused with the wrong field named and no other, and each of those files passes when nobody asks. Then what is
the same hand written another way, which must not be refused.   python3 tests/test_question.py   or pytest"""
import contextlib
import copy
import io
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "examples")]
from opencheck import adapters, bench
from opencheck.__main__ import main
from opencheck.cards import parse_range
from opencheck.game import FormatError, Game
from opencheck.question import Question
from opencheck.tree import build

# three players on the turn, one of them all in for less than a player who folded had put in
CASH = {"format": "opencheck/1", "menu": [[[0.5], [0.25], 2], [[0.5, 1.0], [], 1]], "game": {
    "players": 3, "board": "Qh Jh 5c 8d", "pot": 17.5, "contrib": [5, 3, 5], "dead": [4, 0.5], "stacks": [30, 0, 30], "bb": 2,
    "rake": {"percent": 5, "cap": 3}, "ranges": ["AA,KK:0.5", "QQ,AhKh", "JJ,AcQc:0.25"]}}
# two on the river of a tournament, two more at the table, and hands that have to play a fixed strategy
PRIZE = {"format": "opencheck/1", "menu": [[[0.5, 1.0], [1.0], 2]], "game": {
    "players": 2, "board": "Qh Jh 5c 8d 2h", "pot": 9, "dead": 1, "stacks": [20, 26], "bb": 1,
    "icm": {"payouts": [50, 30, 20], "others": [41.5, 12]}, "ranges": ["AA,KK:0.5,AhKh", "QQ,JTs"]},
    "locks": [{"node": 0, "hands": [0, 1], "strategy": [0.25, 0.25, 0.25, 0.25]}]}


def change(asked, **game):
    """the question with other fields in its game block. None takes one out"""
    q = copy.deepcopy(asked)
    q["game"].update(game)
    q["game"] = {name: v for name, v in q["game"].items() if v is not None}
    return q


def solved(q, tree=None):
    """a solver's file for a question: it has the question's hand, and every hand plays every action equally often"""
    doc = {name: copy.deepcopy(v) for name, v in q.items() if name not in ("menu", "more_bets")}
    doc["tree"] = tree or build(doc["game"], q["menu"], least=True)
    g = Game({name: v for name, v in doc.items() if name != "locks"}, strategies=False)
    return doc, {n.id: np.broadcast_to(1.0 / len(n.acts), (52,) * n.depth + (len(n.acts), g.H)) for n in g.decisions()}


def game(q, tree=None):
    doc, arrays = solved(q, tree)
    return Game(doc, arrays=arrays)


def fields(lines):
    return sorted({x.split(":")[0].split("[")[0] for x in lines})


def cut(tree, line, action):
    """the tree without one action at one decision. line: the actions that lead there"""
    tree = copy.deepcopy(tree)
    n = tree
    for a in line:
        n = n["deal"] if a == "deal" else n["children"][n["actions"].index(a)]
    i = n["actions"].index(action)
    del n["actions"][i], n["children"][i]
    return tree


LOCK = PRIZE["locks"][0]
ONE = change(CASH, dead=[4.5])                    # one player folded: his 4.5 goes past the 3 of the one who is all in
WRONG = [
    ("a card", CASH, change(CASH, board="Qh Jh 5c 8s"), ["board"]),
    ("a street too few", CASH, dict(change(CASH, board="Qh Jh 5c"), menu=[CASH["menu"][0], *CASH["menu"]]), ["board"]),
    ("a player too many", PRIZE, dict(change(PRIZE, players=3, pot=13, stacks=[20, 26, 12], ranges=["AA", "QQ", "KK"], icm=None),
                                      locks=[]), ["icm", "locks", "players", "pot"]),
    ("the first player's stack", CASH, change(CASH, stacks=[28.5, 0, 30]), ["stacks"]),
    ("another player's stack", PRIZE, change(PRIZE, stacks=[20, 24.7]), ["stacks"]),
    ("dead chips", PRIZE, change(PRIZE, pot=10, dead=2), ["dead", "pot"]),
    ("what each player who folded put in", CASH, change(CASH, dead=[2.5, 2]), ["dead"]),
    ("the same as one number", CASH, change(CASH, dead=4.5), ["dead"]),
    ("one player's chips as a plain number", ONE, change(CASH, dead=4.5), ["dead"]),
    ("who put in what", CASH, change(CASH, contrib=[3, 5, 5], stacks=[0, 30, 30]), ["contrib", "stacks"]),
    ("who put in what, stacks right", CASH, change(CASH, contrib=[5, 4, 5], pot=18.5), ["contrib", "pot"]),
    ("the big blind", CASH, change(CASH, bb=1), ["bb"]),
    ("the rake", CASH, change(CASH, rake={"percent": 2.5, "cap": 3}), ["rake.percent"]),
    ("the most it takes", CASH, change(CASH, rake={"percent": 5, "cap": 1}), ["rake.cap"]),
    ("no most", CASH, change(CASH, rake={"percent": 5}), ["rake.cap"]),
    ("no rake", CASH, change(CASH, rake=None), ["rake.percent"]),
    ("somebody's starting hands", CASH, change(CASH, ranges=["AA,KK:0.5", "QQ,AhKh", "JJ:0.1,AcQc:0.25"]), ["ranges"]),
    ("two players' hands swapped", PRIZE, change(PRIZE, ranges=PRIZE["game"]["ranges"][::-1]), ["ranges"]),
    ("the prizes", PRIZE, change(PRIZE, icm={"payouts": [60, 30, 20], "others": [41.5, 12]}), ["icm.payouts"]),
    ("a prize too few", PRIZE, change(PRIZE, icm={"payouts": [50, 30], "others": [41.5, 12]}), ["icm.payouts"]),
    ("the other players' stacks", PRIZE, change(PRIZE, icm={"payouts": [50, 30, 20], "others": [41.5, 14.4]}), ["icm.others"]),
    ("a player missing at the table", PRIZE, change(PRIZE, icm={"payouts": [50, 30, 20], "others": [41.5]}), ["icm.others"]),
    ("no prizes", PRIZE, change(PRIZE, icm=None), ["icm"]),
    ("prizes in a cash game", CASH, change(CASH, rake=None, icm={"payouts": [2, 1]}), ["icm", "rake.percent"]),
    ("a bet size", CASH, dict(CASH, menu=[[[0.75], [0.25], 2], CASH["menu"][1]]), ["tree"]),
    ("a raise size", CASH, dict(CASH, menu=[[[0.5], [0.4], 2], CASH["menu"][1]]), ["tree"]),
    ("a raise too few", CASH, dict(CASH, menu=[[[0.5], [0.25], 1], CASH["menu"][1]]), ["tree"]),
    ("a size of the next street", CASH, dict(CASH, menu=[CASH["menu"][0], [[0.5], [], 1]]), ["tree"]),
    ("no locks", PRIZE, dict(PRIZE, locks=[]), ["locks"]),
    ("a lock on another hand", PRIZE, dict(PRIZE, locks=[dict(LOCK, hands=[0, 2])]), ["locks"]),
    ("a lock at another decision", PRIZE, dict(PRIZE, locks=[{"node": 1, "hands": [0, 1], "strategy": [0.25] * 4}]), ["locks"]),
]


def test_wrong_readings():
    honest = {id(q): (Question(q), game(q)) for q in (CASH, PRIZE, ONE)}
    for q, g in honest.values():
        assert q.differs(g) == [] and q.left_out == [], q.differs(g)
    sound = {}
    for name, asked, other, want in WRONG:
        question, file = honest[id(asked)]
        got = fields(Question(other).differs(file))
        assert got == want, f"{name}, asked wrong: {got}, not {want}"
        wrong = game(other)
        got = question.differs(wrong)
        assert fields(got) == want, f"{name}, solved wrong: {got}, not {want}"
        assert Question(other).differs(wrong) == [], f"{name}: its own question refuses it"
        if asked is PRIZE:                                        # nobody asks: the file is sound, and gets its number
            sound[name] = wrong.check()["max_pct_pot"]
    assert len(sound) > 10 and np.isfinite(list(sound.values())).all()
    print(f"wrong readings: {len(WRONG)} found both ways round with the field named, and the honest pairs pass")


def test_one_decision_deep_in_the_tree():
    q, tree = Question(CASH), build(CASH["game"], CASH["menu"], least=True)
    size = tree["actions"][1]                                     # half the pot on the turn, called, then the river
    line = [size, "call", "deal", "check"]
    river = tree
    for a in line:
        river = river["deal"] if a == "deal" else river["children"][river["actions"].index(a)]
    bet = river["actions"][1]
    short = cut(tree, line, bet)
    got = q.differs(game(CASH, short))
    assert len(got) == 1 and got[0] == f"tree: asked for {bet} at root/{size}/call/deal/check, the file doesn't have it", got
    less = {name: v for name, v in CASH.items() if name != "menu"}
    got = Question(dict(less, tree=short)).differs(game(CASH))    # one bet more than asked, at the same place
    assert len(got) == 1 and got[0] == f"tree: the file has {bet} at root/{size}/call/deal/check, nobody asked for it", got
    assert Question(dict(less, tree=short, more_bets=True)).differs(game(CASH)) == []
    assert fields(Question(dict(CASH, more_bets=True)).differs(game(CASH, short))) == ["tree"]
    print("one decision, on the river after a called bet: a missing size is found, and one too many unless more_bets")


def test_the_same_hand_written_another_way():
    file = game(CASH)
    one = parse_range("QQ,AhKh")
    thirds = dict(CASH, menu=[[[1 / 3], [0.25], 2], [[2 / 3], [], 1]])

    def rounded(n, places):
        """the way many solvers write a tree: the last size is all in, in a word, and the others are rounded"""
        if "deal" in n:
            return {"deal": rounded(n["deal"], places)}
        if "end" in n:
            return n
        words = [a if " " not in a else f"{a.split()[0]} {float(a.split()[1]):.{places}f}" for a in n["actions"]]
        words[-1] = "allin" if " " in words[-1] else words[-1]
        return {"player": n["player"], "actions": words, "children": [rounded(c, places) for c in n["children"]]}
    for name, same in (("the board in another order", change(CASH, board=["8d", "5c", "Jh", "Qh"])),
                       ("who folded in another order", change(CASH, dead=[0.5, 4])),
                       ("a range as weights", change(CASH, ranges=["AA,KK:0.5", one.tolist(), "JJ,AcQc:0.25"])),
                       ("half of every hand", change(CASH, ranges=["AA:0.5,KK:0.25", "QQ,AhKh", "JJ,AcQc:0.25"])),
                       ("a range in 32 bits", change(CASH, ranges=["AA,KK:0.5", (one * 0.7).astype("f4").tolist(), "JJ,AcQc:0.25"])),
                       ("hands the board blocks", change(CASH, ranges=["AA,KK:0.5,Qh2h", "QQ,AhKh", "JJ,AcQc:0.25"]))):
        got = Question(same).differs(file) + Question(CASH).differs(game(same))
        assert got == [], f"{name}: {got}"
    asked = build(thirds["game"], thirds["menu"], least=True)
    assert Question(thirds).differs(game(thirds, rounded(asked, 4))) == []
    assert fields(Question(thirds).differs(game(thirds, rounded(asked, 2)))) == ["tree"]
    half = game(change(CASH, ranges=["AA:0.5,KK:0.25", "QQ,AhKh", "JJ,AcQc:0.25"]))
    assert np.allclose(half.check()["gain_pct_pot"], file.check()["gain_pct_pot"], rtol=0, atol=1e-9)
    prize = game(PRIZE)
    for name, same in (("equal shares written out", change(PRIZE, contrib=[4, 4])),
                       ("a folded player's chips as a list", change(PRIZE, dead=[1.0])),
                       ("the others in another order", change(PRIZE, icm={"payouts": [50, 30, 20, 0], "others": [12, 41.5]})),
                       ("a rake of nothing", change(PRIZE, rake={"percent": 0, "cap": 3})),
                       ("one lock as two", dict(PRIZE, locks=[dict(LOCK, hands=[1]), dict(LOCK, hands=[0])]))):
        got = Question(same).differs(prize) + Question(PRIZE).differs(game(same))
        assert got == [], f"{name}: {got}"
    print("the same hand written another way: 12 times, never refused")


def test_all_in_leaves_nothing_behind():
    # all in for 60.6 with 6 in before leaves a rounding of 7e-15: nobody may act with that
    dust = {"players": 3, "board": "Qh Jh 5c 8d", "pot": 18, "contrib": [6, 6, 6], "stacks": [90, 60.6, 90], "ranges": ["AA", "KK", "QQ"]}
    assert game({"format": "opencheck/1", "game": dust, "menu": [[[0.5], [], 1], [[0.75], [], 1]]}).ndec > 50
    print("all in for 60.6 with 6 in before: nothing left to act with")


def test_a_menu_keeps_to_the_least_bet_and_raise():
    g = {"players": 2, "board": "Qh Jh 5c 8d 2h", "pot": 3, "stack": 60, "bb": 1}
    root = build(g, [[[0.25, 1], [0.3], 3]], least=True)
    assert root["actions"] == ["check", "bet 1.0", "bet 3.0", "bet 60.0"]              # a quarter of the pot isn't a bet yet
    facing = root["children"][2]
    assert facing["actions"] == ["fold", "call", "raise 6.0", "raise 60.0"]            # 3 + 30% of 9 is 5.7, 6 is the least
    assert facing["children"][2]["actions"] == ["fold", "call", "raise 10.5", "raise 60.0"]       # 6 + 30% of 15, over 9
    del g["bb"]
    assert build(g, [[[0.25, 1], [0.3], 3]], least=True)["actions"] == ["check", "bet 0.75", "bet 3.0", "bet 60.0"]
    # three checks, then the last player is all in for a quarter of a big blind: who checked may call, not raise
    short = build({"players": 4, "board": "Qh Jh 5c 8d 2h", "pot": 4, "stacks": [60, 60, 60, 0.25], "bb": 1}, [[[0.5], [0.3], 3]], least=True)
    for _ in range(3):
        short = short["children"][0]
    assert short["actions"] == ["check", "bet 0.25"] and short["children"][1]["actions"] == ["fold", "call"]
    frozen = bench.skeleton(next(s for s in bench.spots(os.path.join(ROOT, "bench/sets/ours-river-multiway.json")) if s["name"] == "hu-flush"))
    assert Question(frozen).differs(game(frozen, frozen["tree"])) == []               # a raise to 62 over 35: its tree stays
    less = {name: v for name, v in frozen.items() if name != "tree"}
    assert fields(Question(less).differs(game(frozen, frozen["tree"]))) == ["tree"]
    print("a menu: no bet under the big blind, no raise under the last one")


def test_preflop():
    end = {"end": True}
    board = {"deal": {"deal": {"deal": {"deal": {"deal": end}}}}}
    last = {"player": 0, "actions": ["fold", "call"], "children": [end, board]}
    tree = {"player": 0, "actions": ["fold", "raise 2.5", "allin"], "children": [
        end, {"player": 1, "actions": ["fold", "allin"], "children": [end, last]},
        {"player": 1, "actions": ["fold", "call"], "children": [end, board]}]}
    asked = {"format": "opencheck/1", "tree": tree, "game": {
        "players": 2, "board": "", "pot": 1.5, "contrib": [0.5, 1], "stacks": [9.5, 9], "ranges": ["AA,72o", "KK"]}}
    raised = dict(asked, tree=dict(tree, actions=["fold", "raise 3", "allin"]))
    assert Question(asked).differs(game(asked, tree)) == []
    assert Question(asked).differs(game(raised, raised["tree"])) == [
        "tree: asked for raise 2.5 at root, the file doesn't have it", "tree: the file has raise 3 at root, nobody asked for it"]
    assert fields(Question(asked).differs(game(change(asked, contrib=[0.4, 1.1], stacks=[9.6, 8.9]), tree))) == ["contrib", "stacks"]
    try:
        Question({"format": "opencheck/1", "game": asked["game"], "menu": CASH["menu"]})
    except FormatError as e:
        assert "menu" in str(e)
    else:
        raise AssertionError("a menu preflop")
    print("preflop: with the tree written out, and a menu is refused there")


def test_what_the_question_leaves_out():
    open_ = {"format": "opencheck/1", "game": {name: v for name, v in CASH["game"].items() if name != "ranges"}}
    q = Question(open_)
    assert q.left_out == ["ranges", "tree"] and q.differs(game(CASH)) == []
    assert fields(q.differs(game(change(CASH, board="Qh Jh 5c 8s")))) == ["board"]
    assert fields(Question(open_ | {"game": change(PRIZE, ranges=None)["game"]}).differs(game(PRIZE))) == ["locks"]
    print("ranges and bet sizes left out: said so, and the rest is still held")


def test_questions_that_are_none():
    less = {name: v for name, v in CASH.items() if name != "menu"}
    other = build(CASH["game"], [[[0.75], [0.4], 2], CASH["menu"][1]], least=True)
    for name, doc in (("a solver's file", dict(solved(CASH)[0], strategy={})),
                      ("a solver's name in it", dict(CASH, solver={"name": "x"})),
                      ("a name it doesn't know", dict(CASH, menus=[])),
                      ("one in the game block", change(CASH, ante=1)),
                      ("one in the rake", change(CASH, rake={"percent": 5, "max": 3})),
                      ("one in the prizes", change(PRIZE, icm={"payouts": [2, 1], "other": [3]})),
                      ("no pot", change(CASH, pot=None)),
                      ("no stacks", change(CASH, stacks=None)),
                      ("a pot that doesn't add up", change(CASH, pot=20)),
                      ("a menu for one street of two", dict(CASH, menu=CASH["menu"][:1])),
                      ("a tree that isn't its menu's", dict(CASH, tree=other)),
                      ("a tree against the rules", dict(less, tree={"end": True})),
                      ("locks without a tree", dict(less, locks=PRIZE["locks"])),
                      ("a lock on a decision that isn't there", dict(PRIZE, locks=[dict(LOCK, node=999)])),
                      ("a list", [])):
        try:
            Question(doc)
        except FormatError:
            continue
        raise AssertionError(f"{name}: accepted as a question")
    print("15 questions that are none, refused")


def test_from_the_command_line_and_over_a_set():
    def call(*args):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            try:
                main([*args, "--quiet"])
            except SystemExit as e:
                return said.getvalue(), str(e)
        return said.getvalue(), None

    with tempfile.TemporaryDirectory() as d:
        at = lambda name: os.path.join(d, name)      # noqa: E731
        doc, arrays = solved(PRIZE)
        doc["strategy"] = {str(i): a.tolist() for i, a in arrays.items()}
        for name, x in (("file", doc), ("asked", PRIZE), ("open", dict(change(PRIZE, ranges=None), locks=[])),
                        ("wrong", change(PRIZE, board="Qh Jh 5c 8d 3h"))):
            with open(at(name), "w") as f:
                json.dump(x, f)
        said, refused = call(at("file"), "--json", at("out"))
        assert refused is None and "no question given" in said and json.load(open(at("out")))["question"] is None
        said, refused = call(at("file"), "--question", at("asked"), "--json", at("out"))
        assert refused is None and f"the hand asked for in {at('asked')}" in said and "no question" not in said
        assert json.load(open(at("out")))["question"]["left_out"] == []
        said, refused = call(at("file"), "--question", at("wrong"))
        assert said == "" and "board: asked for Qh Jh 5c 8d 3h, the file has Qh Jh 5c 8d 2h" in refused
        said, refused = call(at("file"), "--question", at("open"))
        assert said == "" and "locks" in refused
        said, refused = call(at("file"), "--question", at("file"))
        assert said == "" and "a solver wrote it" in refused

    class Misreads:
        """solves the river it was asked for with another last card, and does it as well as any other"""
        name = "misreads"

        def solve(self, spot):
            game = dict(spot["game"], board="JhJc8dQc2d")
            doc = dict(spot, game=game)
            g = Game(doc, strategies=False)
            return doc, {n.id: np.ones((52,) * n.depth + (len(n.acts), g.H)) for n in g.decisions()}

    adapters.register(Misreads())
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bench.run(os.path.join(ROOT, "bench/sets/gtow-3w-jj8.json"), "misreads", {"jj8-river"})
    except FormatError as e:
        assert "board" in str(e)
    else:
        raise AssertionError("a solver that answered another hand got a number")
    print("command line and benchmark sets: the right hand passes, another one is refused before it gets a number")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
