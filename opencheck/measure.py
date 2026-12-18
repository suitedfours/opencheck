"""Each player's best-response gain, where it comes from, and how far rounding can have moved it."""
import math

import numpy as np

from .cards import combo_str
from .runouts import Symmetry
from .walk import Walk

STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
U = 2.0 ** -53
TOP = 10


class NumericError(Exception):
    pass


def measure(game, best_response=False, jobs=1, progress=False):
    g = game
    # an exported best response covers every runout, not one per suit class
    from . import walk4
    if g.k in (2, 3, 4) and not best_response and g.icm is None and not g.locks and walk4.wanted():
        w = walk4.Walk4(g, g.symmetry)
    else:
        w = Walk(g, Symmetry.trivial(g.H) if best_response else g.symmetry, keep_best=best_response)
    if progress:
        from .walk import Progress
        w.progress = Progress()
    # with --gpu and jobs > 1 the processes fork before this process first touches the GPU (CUDA can't be used in
    # a child forked after the parent set it up), so the walk goes first there
    from . import four
    late = jobs > 1 and four.xp is not np
    if late:
        ev, br = w.run(jobs)
    weights = w.hand_weights()
    Z = math.fsum(g.r0[0] * weights[0])
    # Z comes out of inclusion-exclusion, so "no possible deal" shows up as rounding noise around 0: compare it with
    # the weight before card removal (the product of the range totals)
    totals = g.r0.sum(1)
    if not Z > 1e-12 * float(np.prod(totals)):
        from .game import FormatError
        raise FormatError("no deal where every player holds a hand from their range")
    if not late:
        ev, br = w.run(jobs)
    EV = np.array([math.fsum(g.r0[p] * ev[p]) for p in range(g.k)]) / Z
    BR = np.array([math.fsum(g.r0[p] * br[p]) for p in range(g.k)]) / Z
    gain = BR - EV
    ev_err = rounding_bound(g, totals, Z)
    err = 2 * ev_err                                     # a gain is the difference of two values
    # chips are zero-sum, prize equity across the spot's players isn't (the others' equity moves too)
    # with rake the house keeps some: the EVs sum to the dead money less the expected rake (0 up to the cap per hand)
    if g.icm is None and g.rake[0] > 0:
        if EV.sum() - g.dead > ev_err.sum():
            raise NumericError(f"EVs sum to {EV.sum():.17g}, above the dead money {g.dead:g} under rake")
    elif g.icm is None and abs(EV.sum() - g.dead) > ev_err.sum():
        raise NumericError(f"EVs sum to {EV.sum():.17g}, not the dead money {g.dead:g}, beyond the rounding bound")
    pct = lambda x: np.asarray(x) / g.pot * 100

    nodes = list(g.decisions())
    loss = w.loss / Z
    by_street = [{} for _ in range(g.k)]
    for n in nodes:
        street = STREETS.get(len(g.board) + n.depth, f"{len(g.board) + n.depth} cards")
        by_street[n.player][street] = by_street[n.player].get(street, 0.0) + loss[n.id]
    gap = float(np.abs(np.array([sum(d.values()) for d in by_street]) - gain).max())
    if gap > err.max():
        raise NumericError(f"node gains miss the total by {gap:.3g} chips, beyond the rounding bound")
    worst = sorted(nodes, key=lambda n: -loss[n.id])[:TOP]
    hand_loss = g.r0 * (br - ev) / Z
    per_deal = np.where(weights > 0, (br - ev) / np.where(weights > 0, weights, 1.0), 0.0)
    hands = []
    for p in range(g.k):
        live = np.nonzero(g.r0[p] > 0)[0]
        live = live[np.argsort(-hand_loss[p, live], kind="stable")]
        hands.append([{"hand": combo_str(g.hands[i]), "gain_chips": float(hand_loss[p, i]),
                       "gain_when_dealt": float(per_deal[p, i])} for i in live])

    r = dict(players=g.k, Z=Z, ev=EV.tolist(), br=BR.tolist(), gain_chips=gain.tolist(),
             gain_pct_pot=pct(gain).tolist(), gain_bb=(gain / g.bb).tolist(),
             max_pct_pot=float(pct(gain).max()), mean_pct_pot=float(pct(gain).mean()),
             error_bound_chips=err.tolist(), zero_sum_check=float(EV.sum()), strategy_sum_dev=None if g.sums else g.sum_dev,
             decision_nodes=g.ndec, hands=g.H,
             tree=dict(decision_nodes=g.ndec, terminals=g.nend, deals=g.ndeal, hands=g.H,
                       runouts=[max(w.rows[d].values()) for d in sorted(w.rows)], suit_symmetries=len(w.root.sym)),
             by_street=by_street, node_sum_gap=gap,
             worst_nodes=[dict(node=n.id, player=n.player, path=n.path, gain_chips=float(loss[n.id]),
                               gain_pct_pot=float(pct(loss[n.id]))) for n in worst],
             hand_gain=hands)
    if g.locks:
        r["locks"] = {"entries": g.lock_entries, "nodes": len(g.locks), "max_dev": g.lock_dev,
                      "note": "a locked player's gain covers its unlocked hands only"}
    if g.icm is None:
        r["payoffs"] = {"kind": "chips"}
    else:
        t = g.icm
        r["payoffs"] = {"kind": "icm", "payouts": t.payouts, "others": t.others, "start": t.start,
                        "chips_per_prize": t.lam, "ev_prize": t.to_prize(EV.tolist()),
                        "gain_prize": (gain / t.lam).tolist(),
                        "note": "ev, gains and % pot are prize equity times chips_per_prize, less the start's"}
        r["zero_sum_check"] = None
    if best_response:
        r["_best"] = best_arrays(g, w.best)
    return r


def rounding_bound(g, totals, Z):
    """A worst-case bound on the rounding error of each EV and best-response value, in chips (Higham, "Accuracy and
    Stability of Numerical Algorithms", 2002, ch. 3: a chain of n float64 operations on terms whose magnitudes sum
    to M is off by at most n u M / (1 - n u)). Every intermediate sum at a terminal is bounded by the largest pot
    times the product of the others' range totals, times the number of inclusion-exclusion terms; strategies and
    chance only scale it down."""
    k, H = g.k, g.H
    f = 2 * (k - 2)
    # 3 players: 16 for the product of two class sums of four parts each, 2 for each per-card dot product, pair
    # total, sum over the hero's cards and the hand itself (8), 8 for the neighbours' own A B and 6 for the
    # neighbour slots, doubled for the differences inside the class tables
    terms = 4 if k == 2 else 64 if k == 3 else 6 + 2 * f + f * f
    scale = g.pot_max
    if g.icm is not None:
        # every payoff is at most the largest |ICM value| (chip units); 2k + 1 strength slots per explicit deal, each
        # an inclusion-exclusion over the f + 2 enumerated cards and their pairs
        scale = max([g.pot_max] + [abs(x) for _, u in g.icm._memo.values() for x in u])
        terms = 3 * 4 if k == 2 else (2 * k + 1) * (2 + 2 * (k - 1) + (2 * (k - 1)) ** 2)
    support = sorted((g.r0 > 0).sum(1))
    tuples = int(np.prod(support[-(k - 3):])) if k > 3 else 0
    longest = max((path_ops(g.root)), 1)
    n = 2 * H + 52 * g.ndeal + longest + tuples + 64
    gamma = n * U / (1 - n * U)
    return np.array([gamma * terms * scale * float(np.prod(totals)) / Z] * k)


def path_ops(n):
    """the most additions on one root-to-leaf path: one per action at each decision"""
    if n.kind == "deal":
        return path_ops(n.child)
    if n.kind == "end":
        return 0
    return len(n.kids) + max(path_ops(c) for c in n.kids)


def best_arrays(g, best):
    """node id -> best action per [52]*d + [H] (-1 where no runout goes)"""
    out = {}
    for n in g.decisions():
        a = np.full((52,) * n.depth + (g.H,), -1, dtype=np.int8)
        for dealt, arg in best[n.id]:
            a[tuple(dealt.T)] = arg
        out[n.id] = a
    return out
