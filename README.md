# opencheck

Measures how exploitable a poker solver's strategy is.

Give it a solved spot: the board, each player's range, the betting tree and the strategy. For each player, it
holds everyone else to that strategy, finds the best counter-strategy over every card still to come and every
line, and tells you how much that counter-strategy would win. If no player can gain anything by switching, the
strategy is an equilibrium of that betting tree. Gains are measured inside the tree you give it, so compare
solvers on the same tree.

Suited Fours makes a poker trainer app. We wrote opencheck to check our own solvers, so it shares no code with
them or with any other solver. The hand evaluator, tree walk and showdown math are written here from the rules
of poker, in float64.

## Run it

You need Python 3 and numpy.

```sh
git clone https://github.com/suitedfours/opencheck
cd opencheck
pip install numpy
python3 -m opencheck examples/uniform-jj8-river.json
```

The example is a 3-way river where every hand takes every action equally often, so every player has a lot to
gain:

```
jj8-river, every hand plays every action equally often: 3 players, board JhJc8dQc2h, pot 8, 108 decision nodes, 353 hands, 0.88 s
  player           EV   gain chips      % pot         bb
       0    -6.552681    26.221643  327.77053  26.221643
       1     1.179963    27.808265  347.60331  27.808265
       2     5.872718    26.287204  328.59005  26.287204
  max 347.60331% of pot, mean 334.65463%; EVs sum to 0.5 (dead money 0.5); strategy rows off by up to 1.0e-06 before normalizing
```

- **EV**: the player's average result in chips playing the file's strategy.
- **gain**: how much more the best counter-strategy wins, in chips, as a % of the pot when the spot starts, and
  in big blinds. A big gain for one player means the other players' strategies are the ones that can be
  exploited.
- **max**: the largest gain over players. Quote this one.
- **mean**: the average gain over players. GTO Wizard calls this "Nash distance".

Add `--json out.json` to save the result.

The tests check the hand evaluator against every 5-card hand, the showdown math against brute-force deals, the
suit shortcuts against walking every runout, and that bad files are refused:

```sh
python3 tests/test_evaluator.py
python3 tests/test_showdown.py
python3 tests/test_rules.py
python3 tests/test_symmetry.py
```

## What it handles

- 2 to 6 players.
- Spots that start at the beginning of the flop, turn or river. No preflop.
- Dead money, like blinds from players who folded. No rake.
- No side pots. Players who reach a showdown must have the same chips in, which always holds when stacks are
  equal. A file that would need a side pot is refused.
- With 3 or more players, it lists hand combinations explicitly and refuses a spot that needs more than 30
  million at one showdown. Wide 6-way ranges hit this limit.

How long it takes, single-threaded:

| spot | time |
|---|---|
| heads-up river | under a second |
| heads-up flop, small bet menu (68 decision nodes) | 10 to 17 s |
| 3- and 4-player rivers | 7 to 92 s |
| 6-player river, 68 to 82 hands, check or all-in | 6 to 7 min |

When the ranges and the strategy don't change if you swap suits that the board doesn't tell apart, runouts that
are the same up to those swaps are walked once. Monotone flops gain the most. The checker tests this entry by
entry and only uses the swaps that hold exactly.

## The file format

One JSON document:

```json
{
  "format": "opencheck/1",
  "name": "any label",
  "game": {
    "players": 3,
    "board": "Qh Jh 5c 8d 2h",
    "pot": 15.0,
    "contrib": [5, 5, 5],
    "dead": 0.0,
    "stack": 60.0,
    "bb": 1.0,
    "ranges": ["AA,KK:0.5,AKs", {"AsKd": 0.25, "QQ": 1}, "QQ,JJ,AQs"]
  },
  "hands": [17, 40, 41],
  "tree": {"player": 0, "actions": ["check", "bet 7.5"], "children": [{"...": "..."}, {"...": "..."}]},
  "strategy": {"0": [[0.7, 0.2, 0.9], [0.3, 0.8, 0.1]]},
  "solver": {"name": "...", "claimed_gain_pct_pot": [0.0126, 0.0076, 0.0078]}
}
```

- **board**: 3, 4 or 5 cards, written rank then suit (`As`, `Td`; suits `c d h s`).
- **pot**: chips in the middle when the spot starts. **contrib**: what each player has put in so far (default:
  an equal share). **dead**: chips from players no longer in the hand.
- **stack**, or **stacks** with one per player: chips behind.
- **ranges**: one per player, in acting order. Player 0 acts first on every street. Each range is a string like
  `AA,KK:0.5,AKs,AsKd:0.25`, a dict of hands and classes, or a list of 1,326 weights. Shorthand like `TT+`,
  `22-55`, `ATs+` and `A2s-A5s` works, and anything it can't read is refused. In the 1,326 list, combo i is the
  i-th pair of cards (a, b) with a < b, where card = rank * 4 + suit, rank 0 is a deuce and suits go c, d, h, s.
- **hands**: combo ids, the column order of every strategy array. Default: every combo some range holds that
  isn't blocked by the board, in id order.
- **tree**: three kinds of node.
  - `{"player": p, "actions": [...], "children": [...]}`. Actions are `fold`, `check`, `call`, `bet X`,
    `raise X` or `allin`, where X is the player's total chips in on this street after the action.
  - `{"deal": child}`: the next board card. The subtree is the same for every card.
  - `{"end": true}`: a fold or a showdown. The checker works out which and pays it.
- **strategy**: one entry per decision node, numbered in preorder (a deal's child counted once). Each is an
  `[actions][hands]` array of probabilities. A node after k dealt cards is shaped `[52]*k + [actions, hands]`,
  indexed by the dealt cards. Big strategies can go in `strategy_file`: an `.npz` next to the JSON holding the
  same arrays as `s<node>`. Rows are normalized, and a hand whose row sums to 0 plays every action equally.
- **solver** (optional): the solver's own numbers (`claimed_gain_pct_pot` per player, `claimed_mean_pct_pot` or
  `claimed_br`), printed next to the checker's.

The checker rebuilds the chips from the action strings and refuses a tree with impossible betting, like a check
facing a bet, a bet bigger than the stack, a player acting out of turn or a showdown before the river. It also
refuses player numbers that don't exist, NaN or infinite values, and spots where no deal is possible. Strategy
rows that don't add up to 1 are rescaled, and the output says by how much.

## Check a Suited Fours spot

Every solved spot Suited Fours publishes has a page on suitedfours.com that links its solution file. Download it
and run:

```sh
python3 -m opencheck <spot>.json
```

The gains should match the table on the page. To cite a number, give the page's URL and the opencheck commit you
ran it with.

## Check another solver

`adapters/texassolver.py` runs [TexasSolver](https://github.com/bupticybee/TexasSolver)'s console build on a
heads-up river and converts its output:

```sh
python3 adapters/texassolver.py SPOT.json OUT.json --iters 1000 --bin console_solver --res resources/
```

For any other solver, write its strategy in the format above. The tree can come from the solver's own output
(the checker validates it) or from one of the benchmark spots below.

## Benchmark spots

`bench/sets/` has 1,091 frozen spots, each with its game, ranges and bet sizes. The `gtow-*` sets follow the
setups GTO Wizard describes in its benchmark posts. It doesn't publish exact boards, ranges or bet sizes, so each
file says what it copies and what we picked. Ranges come from the Suited Fours app's 6-max 100 bb preflop charts.

```sh
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json                       # list the spots and tree sizes
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json jj8-river spot.json   # write one spot for a solver to fill in
```

## Does the checker agree with solvers?

We ran it on output from four solvers that report their own exploitability and compared the numbers. Largest
difference, in % of the pot (per player, except TexasSolver, which reports only the mean):

| solver | players | difference |
|---|---|---|
| Suited Fours web river solver (float64) | 2 to 4 | 5e-15 |
| Suited Fours heads-up flop solver (float64) | 2 | 2e-14 |
| Suited Fours GPU river solver (float32, prints 4 decimals) | 6 | 4e-5 |
| TexasSolver v0.2.0 (float32) | 2 | 1e-5 |

The float32 gaps come from the solvers' rounding. Each run is in `results/raw/`, and `python3 results/summary.py`
prints them all.

## License

MIT
