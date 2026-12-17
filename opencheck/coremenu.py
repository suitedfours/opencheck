"""A full bet menu graded from a solver's answer on a smaller one (its core menu) and a stated rule for the rest.

A document with "core_tree" (a tree in the same format as "tree") gives its strategies for the core tree's decision
nodes; "tree" is the game being graded. "off_menu_rule" names how the full tree's strategies follow from the core's.
Neither tree is built from a menu here: both come from the document and are checked against the rules of poker.

nearest-size-v1:
  1. Walk the full tree beside the core tree from the root. Each full decision node is paired with one core decision
     node, and is on-tree (every action so far is on the core tree) or off-tree.
  2. The same action: fold, check or call for itself; for a bet, raise or all-in, the core action with the same label
     (both all-in or neither), else the core node's all-in when the full action is an all-in (a short one too).
  3. Sizes: bets, raises and all-ins are one kind, sized (amount raised to - the bet faced) / (the pot after calling),
     each tree with its own pot. The nearest is the smallest |size difference|, ties to the smaller size. When the
     core node has no bet or raise at all, a full bet or raise maps to its check or call.
  4. At an on-tree node, a full action with the same core action takes its probability and its child is on-tree.
     Any other action gets probability 0; its child is off-tree, paired with the nearest core action's child.
  5. At an off-tree node, each full action maps to the same core action, else the nearest; its child stays off-tree.
     The node plays w[a] = sigma_core[map(a)] per hand, then w / sum(w), or every action equally if the sum is 0
     (two actions mapped to one core action each get its weight).
  6. Deals keep a child on-tree or off-tree as its parent; a call that puts a player all-in is a call.
     Every action of an on-tree core node must have the same action on its full node (the core menu is part of
     the full menu), else the document is invalid.
  7. Where the paired core line has ended, dealt cards the full line doesn't, or has another player to act (an
     all-in there, not here), the full node has no core node: it and every node below it check, or call when facing
     a bet.
"""
import numpy as np

RULES = ("nearest-size-v1",)
EPS = 1e-9


class MenuError(Exception):
    pass


def _kinds(g, n, start):
    """per action at n: (kind, size, all-in): kind is the label for fold, check and call, else "raise" (bets, raises
    and all-ins), with size (amount raised to - the bet faced) / (the pot after calling); start = chips each player
    had in at the street's start"""
    p = n.player
    street = [t - s for t, s in zip(n.total, start)]
    cur = max(street)
    pot = sum(n.total) + g.dead
    out = []
    for a, c in enumerate(n.kids):
        word = n.acts[a].split()[0].lower()
        if word in ("fold", "check", "call"):
            out.append((word, 0.0, False))
            continue
        to = street[p] + c.total[p] - n.total[p]
        allin = c.total[p] - g.contrib0[p] >= g.stacks[p] - EPS
        out.append(("raise", (to - cur) / (pot + cur - street[p]), allin))
    return out


def _map(full, core, fn, cn, fstart, cstart, on, path):
    """the action map of full node fn paired with core node cn: [(core action index or -1, paired core child, child
    on-tree)]"""
    if fn.player != cn.player:
        raise MenuError(f"{path}: player {fn.player} acts on the full tree, player {cn.player} on the core tree")
    fk, ck = _kinds(full, fn, fstart), _kinds(core, cn, cstart)
    out = []
    for a, (kind, size, allin) in enumerate(fk):
        same = next((j for j, lab in enumerate(cn.acts) if lab == fn.acts[a] and ck[j][2] == allin), None)
        if same is None:
            same = next((j for j, (kk, _, al) in enumerate(ck) if kk == kind and (kind != "raise" or (allin and al))),
                        None)
        if same is not None:
            out.append((same, same, on))
            continue
        cand = [j for j, (kk, _, _) in enumerate(ck) if kk == kind]
        if not cand:                                   # no bet or raise on the core node: check, or call
            cand = [j for j, (kk, _, _) in enumerate(ck) if kk in ("check", "call")]
        if not cand:
            raise MenuError(f"{path}: {fn.acts[a]!r} has no core action to stand for it")
        near = min(cand, key=lambda j: (abs(ck[j][1] - size), ck[j][1]))
        out.append((-1 if on else near, near, False))
    if on:
        missing = set(range(len(cn.kids))) - {m for m, _, _ in out if m >= 0}
        if missing:
            raise MenuError(f"{path}: the core plays {', '.join(repr(cn.acts[j]) for j in sorted(missing))}, which the "
                            "full menu doesn't have (the core menu must be part of the full menu)")
    return out


class Mapped:
    """stands in for a full node's [52] * depth + [A, H] strategy: indexing reads the paired core node's rows,
    normalized as walk.strategy_rows does, and lays them out on the full node's actions by the rule"""

    def __init__(self, core, amap, on, A):
        self.core, self.on, self.A = core, on, A
        self.amap = np.array(amap, dtype=np.int64)
        self.shape = tuple(core.shape[:-2]) + (A, core.shape[-1])

    def __getitem__(self, idx):
        c = np.maximum(np.asarray(self.core[idx], dtype=np.float64), 0.0)
        tot = c.sum(-2, keepdims=True)
        sig = np.where(tot > 0, c / np.where(tot > 0, tot, 1.0), 1.0 / c.shape[-2])
        w = np.take(sig, np.maximum(self.amap, 0), axis=-2) * (self.amap >= 0)[:, None]
        if self.on:
            return w
        s = w.sum(-2, keepdims=True)
        return np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / self.A)

    def __array__(self, dtype=None, copy=None):
        a = self[...]
        return a if dtype is None else a.astype(dtype)


class Passive:
    """a full node with no core node (its core line ended or dealt the rest of the board): check, else call"""

    def __init__(self, n, H):
        acts = [a.split()[0].lower() for a in n.acts]
        self.at = acts.index("check") if "check" in acts else acts.index("call")
        self.A, self.H = len(acts), H
        self.shape = (52,) * n.depth + (self.A, H)

    def __getitem__(self, idx):
        if idx is None:
            lead = (1,)
        elif idx is Ellipsis:
            lead = self.shape[:-2]
        else:
            lead = np.broadcast(*[np.asarray(x) for x in idx]).shape
        out = np.zeros(lead + (self.A, self.H))
        out[..., self.at, :] = 1.0
        return out

    def __array__(self, dtype=None, copy=None):
        return self[...]


def attach(full, core):
    """full.strat: a Mapped for every decision node of the full game, from the core game's strategies"""
    from .game import FormatError
    rule = full.doc_rule
    if rule not in RULES:
        raise FormatError(f"off_menu_rule {rule!r}: opencheck knows {', '.join(RULES)}")
    if full.k != core.k or list(full.board) != list(core.board) or list(full.hands) != list(core.hands):
        raise FormatError("core_tree: the core game must be the same game (players, board, hands)")
    full.strat, full.sum_dev = {}, core.sum_dev
    full.core = core                                    # walk4 reads the core's shards on the GPU and maps them

    def walk(fn, cn, fstart, cstart, on, path):
        if fn.kind == "end":
            return
        if cn is not None and (cn.kind != fn.kind or (fn.kind == "deal" and fn.m != cn.m)
                               or (fn.kind == "dec" and fn.player != cn.player)):
            cn = None                                  # the core line ended or dealt here: unmatched from here on
        if fn.kind == "deal":
            walk(fn.child, cn.child if cn else None, fn.total, cn.total if cn else None, on, path + "/deal")
            return
        if cn is None:
            full.strat[fn.id] = Passive(fn, full.H)
            for a, c in enumerate(fn.kids):
                walk(c, None, fstart, None, False, f"{path}/{fn.acts[a]}")
            return
        try:
            amap = _map(full, core, fn, cn, fstart, cstart, on, path)
        except MenuError as e:
            raise FormatError(str(e))
        full.strat[fn.id] = Mapped(core.strat[cn.id], [m for m, _, _ in amap], on, len(fn.kids))
        full.strat[fn.id].cid = cn.id
        for a, (_, near, child_on) in enumerate(amap):
            walk(fn.kids[a], cn.kids[near], fstart, cstart, child_on, f"{path}/{fn.acts[a]}")

    start = lambda g: (0.0,) * g.k if not g.board else g.root.total          # preflop: the blinds are street chips
    walk(full.root, core.root, start(full), start(core), True, "root")
