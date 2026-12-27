"""Was this the hand that was asked for? A solver writes the file, so the hand in it is the solver's own word: one that
read the question wrong solves another hand, solves it well, and gets a small gain. Only the question can tell.

A question is an opencheck/1 document without a strategy, written by whoever asks and never by the solver. The spots
`python -m opencheck.bench SET SPOT OUT.json` writes for a solver to fill in are questions as they stand. It's read by
the same code as a file and has to follow the same rules, and a name it doesn't know is refused, since a typo would ask
for nothing. What the game block leaves out means what it means in a file: no rake, no prizes, equal shares in the pot.

Two things may be left out, the ranges and the betting tree. They're the file's own word then, and the report says so.
The tree can also be given as a menu (tree.py). With "more_bets": true the file may offer more bets and raises than the
question's tree has, never fewer.
"""
import json

import numpy as np

from .cards import COMBOS, card_str, cards, combo_str
from .game import EPS, FormatError, Game
from .schema import SCHEMA, errors
from .tree import build, same

CHIPS, WRITTEN = 1e-6, 1e-4          # what counts as the same: chips, and what files round (bet sizes, range weights)
SOLVED = ("strategy", "strategy_file", "strategy_shards", "strategy_sums", "core_tree", "off_menu_rule", "solver")
GAME, AMOUNT = SCHEMA["properties"]["game"], {"type": "number", "minimum": 0}
ASKED = {"type": "object", "required": ["format", "game"], "properties": {
    **{name: s for name, s in SCHEMA["properties"].items() if name not in SOLVED},
    "game": {**GAME, "required": ["players", "board", "pot"], "properties": {
        **GAME["properties"], "rake": {"type": "object", "properties": {"percent": AMOUNT, "cap": AMOUNT}}}},
    "menu": {"type": "array", "items": {"type": "array", "minItems": 3, "maxItems": 3}},
    "more_bets": {"type": "boolean"}}}


def load(path):
    with open(path) as f:
        return Question(json.load(f))


def unknown(x, s, path="question"):
    """the first name in x that schema s doesn't have, or None"""
    for name, v in x.items() if isinstance(x, dict) and "properties" in s else ():
        if name not in s["properties"]:
            return f"{path}: nothing here is called {name!r}"
        found = unknown(v, s["properties"][name], f"{path}.{name}")
        if found:
            return found
    return None


def text(x):
    return "[" + ", ".join(text(v) for v in x) + "]" if np.ndim(x) else f"{x:.10g}"


def cut(g):
    """has a player who folded put in more than somebody still in can lose? Then it matters who put in what (side_pots)"""
    return g.deads is not None and max(g.deads, default=0.0) > (g.contrib0 + g.stacks).min() + EPS


def options(n):
    """a decision's actions as (kind, the chips it puts in): a bet, a raise and an all-in are one kind"""
    words = [a.split()[0].lower() for a in n.acts]
    return [(w, 0.0) if w in ("fold", "check", "call") else ("bet", kid.total[n.player] - n.total[n.player])
            for w, kid in zip(words, n.kids)]


def locked(g, lines):
    """{(decision, combo, runout): probabilities}, both in the question's own order. lines: see Question._tree"""
    out = {}
    for lock in g.lock_list:
        node, place = lines.get(lock["node"], (("only in the file", lock["node"]), range(len(lock["strategy"]))))
        runs = [tuple(cards("".join(r))) for r in lock["runouts"]] if "runouts" in lock else ["every"]
        for h in lock["hands"]:
            for r in runs:
                out[node, int(g.hands[h]), r] = [0.0 if j is None else lock["strategy"][j] for j in place]
    return out


class Question(Game):
    def __init__(self, doc):
        problem = errors(doc, {"type": "object"}, "question")
        solved = [] if problem else [name for name in SOLVED if name in doc]
        if solved:
            problem = f"it has a {solved[0]!r}, so a solver wrote it: a question comes from whoever asked"
        problem = problem or errors(doc, ASKED, "question") or unknown(doc, ASKED)
        if problem:
            raise FormatError(problem)
        self._read_spot(doc["game"])
        self.more_bets = doc.get("more_bets", False)
        self.lock_list = doc.get("locks", [])
        self.r0full = self.root = None
        if "ranges" in doc["game"]:
            self._read_ranges(doc["game"]["ranges"])
        if "tree" in doc or "menu" in doc:
            self._read_tree(self._asked_tree(doc))
        if self.lock_list:
            if self.root is None or self.r0full is None:
                raise FormatError("locks need the tree and the ranges: they name decisions and hands by their place there")
            self._read_hands(doc)
            lines = {n.id: (n.id, range(len(n.acts))) for n in self.decisions()}
            try:
                self.asked_locks = locked(self, {lock["node"]: lines[lock["node"]] for lock in self.lock_list})
            except (KeyError, IndexError, TypeError, ValueError):
                raise FormatError("question.locks: node, hands, runouts and strategy, as in a file")
        self.left_out = [name for name, x in (("ranges", self.r0full), ("tree", self.root)) if x is None]

    def _asked_tree(self, doc):
        if "menu" not in doc:
            return doc["tree"]
        try:
            tree = build(doc["game"], doc["menu"], least=True)
            other = "tree" in doc and same(doc["tree"], tree) and same(doc["tree"], build(doc["game"], doc["menu"]))
        except (TypeError, ValueError) as e:
            raise FormatError(f"menu: {e}")
        if other:
            raise FormatError(f"its tree isn't the one its menu makes: {other}")
        return doc.get("tree", tree)

    def differs(self, g):
        """where g, the Game of a file, isn't the hand asked for: a line for each field, [] when it is that hand"""
        out = []

        def number(name, mine, theirs, scale=0.0):
            a, b = np.asarray(mine, float), np.asarray(theirs, float)
            if a.shape != b.shape or (np.abs(a - b) > CHIPS * np.maximum(np.abs(a), scale)).any():
                out.append(f"{name}: asked for {text(mine)}, the file has {text(theirs)}")

        number("players", self.k, g.k)
        number("pot", self.pot, g.pot)
        if self.k == g.k:
            number("contrib", self.contrib0, g.contrib0, self.pot)
            number("stacks", self.stacks, g.stacks, self.pot)
        split = cut(self) or cut(g)
        number("dead", *(sorted(x.deads) if split and x.deads is not None else x.dead for x in (self, g)), self.pot)
        comparable = not out and len(self.board) == len(g.board)       # other chips make every bet of the tree another one
        if sorted(self.board) != sorted(g.board):
            mine, theirs = (" ".join(card_str(c) for c in x.board) or "none" for x in (self, g))
            out.append(f"board: asked for {mine}, the file has {theirs}")
        number("bb", self.bb, g.bb)
        number("rake.percent", 100 * self.rake[0], 100 * g.rake[0])
        if self.rake[0] and g.rake[0]:
            number("rake.cap", self.rake[1], g.rake[1])
        if (self.icm is None) != (g.icm is None):
            out.append("icm: asked for no prizes, the file has some" if g.icm else "icm: asked for prizes, the file has none")
        elif self.icm:
            number("icm.payouts", *(np.trim_zeros(x.icm.payouts, "b") for x in (self, g)))
            number("icm.others", *(sorted(x.icm.others) for x in (self, g)))
        if self.r0full is not None and self.k == g.k:
            out += self._ranges(g)
        lines = {}
        if self.root is not None and comparable:
            out += self._tree(g, lines)
        return out + self._locks(g, lines)

    def _ranges(self, g):
        """each weight as a share of its range's biggest: half of every hand is the same range"""
        out, on = [], np.isin(COMBOS, [*self.board, *g.board]).any(1)
        for p in range(self.k):
            a, b = (np.where(on, 0.0, x.r0full[p]) for x in (self, g))
            a, b = a / (a.max() or 1.0), b / (b.max() or 1.0)
            d = np.abs(a - b)
            h, n = int(d.argmax()), int((d > WRITTEN).sum())
            if n:
                out.append(f"ranges[{p}]: asked for {combo_str(h)} at {text(a[h])}, the file has it at {text(b[h])}"
                           + (f" ({n - 1} more hands differ)" if n > 1 else ""))
        return out

    def _tree(self, g, lines):
        """both trees walked beside each other. Fills lines: {the file's decision: (the question's, the place there of
        each of its actions in the file)}"""
        missing, extra = [], []

        def walk(a, b, path):
            while a.kind == b.kind == "deal" and a.m == b.m:
                a, b = a.child, b.child
            if a.kind != b.kind or a.kind == "dec" and a.player != b.player:
                missing.append(f"the same play at {path}")
            if a.kind != "dec" or b.kind != "dec":
                return
            theirs, place = options(b), []
            for act, kid, (kind, chips) in zip(a.acts, a.kids, options(a)):
                near = [(abs(c - chips), j) for j, (w, c) in enumerate(theirs) if w == kind]
                off, j = min(near, default=(np.inf, None))
                if off > WRITTEN * max(self.pot, chips):
                    missing.append(f"{act} at {a.path}")
                    j = None
                else:
                    walk(kid, b.kids[j], f"{path}/{act}")
                place.append(j)
            extra.extend(f"{b.acts[j]} at {b.path}" for j, (w, _) in enumerate(theirs)
                         if j not in place and not (self.more_bets and w == "bet"))
            lines[b.id] = (a.id, place)

        walk(self.root, g.root, "root")
        more = lambda found: f" ({len(found) - 1} more like it)" if len(found) > 1 else ""      # noqa: E731
        return ([f"tree: asked for {missing[0]}, the file doesn't have it{more(missing)}"] if missing else []) + \
               ([f"tree: the file has {extra[0]}, nobody asked for it{more(extra)}"] if extra else [])

    def _locks(self, g, lines):
        """locked hands don't count towards the gain, so a lock nobody asked for makes the number better"""
        if bool(self.lock_list) != bool(g.lock_list):
            return [f"locks: asked for {len(self.lock_list) or 'none'}, the file has {len(g.lock_list) or 'none'}"]
        if not self.lock_list or not lines:
            return []
        theirs = locked(g, lines)
        if self.asked_locks.keys() == theirs.keys() and all(
                np.allclose(v, theirs[key], rtol=0, atol=CHIPS) for key, v in self.asked_locks.items()):
            return []
        return ["locks: the file has other ones than were asked for"]
