# opencheck

Measures how exploitable a poker solver's strategy is.

Give it a solved spot: the board, each player's range, the betting tree and the strategy. For each player, it
holds everyone else to that strategy, finds the best counter-strategy over every card still to come and every
line, and tells you how much that counter-strategy would win. If no player can gain anything by switching, the
strategy is an equilibrium of that betting tree. Gains are measured inside the tree you give it, so compare
solvers on the same tree.

A small gain proves that a hand was solved well. Without [the question](#was-it-the-right-hand), opencheck can't know
whether it was the right hand.

We make the Suited Fours app and its poker solver. We wrote opencheck to check our own solvers, so it shares no
code with them or with any other solver. The hand evaluator, tree walk and showdown math are written here from the
rules of poker, in float64.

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
jj8-river, every hand plays every action equally often: 3 players, board JhJc8dQc2h, pot 8, 108 decision nodes, 353 hands, 0.27 s
  no question given: that this is the right hand is the file's own word (--question)
  player           EV   gain chips      % pot         bb       +-
       0    -6.552681    26.221643  327.77053  26.221643    5e-09
       1     1.179963    27.808265  347.60331  27.808265    5e-09
       2     5.872718    26.287204  328.59005  26.287204    5e-09
  max 347.60331% of pot, mean 334.65463%; EVs sum to 0.5 (dead money 0.5); strategy rows off by up to 1.0e-06 before normalizing
  worst nodes: root/bet 97.5 (player 1) 142.1177%; root (player 0) 137.3076%; root/bet 97.5/call (player 2) 79.6068%
  worst hands: player 0 4c3c, 2s2c, 2d2c; player 1 8s8c, 8h8c, 8s8h; player 2 8s8c, 8h8c, 8s8h
```

- **EV**: the player's average result in chips playing the file's strategy.
- **gain**: how much more the best counter-strategy wins, in chips, as a % of the pot when the spot starts, and
  in big blinds. A big gain for one player means the other players' strategies are the ones that can be
  exploited.
- **+-**: the most rounding can have moved the gain, in chips. It's a worst-case bound; the real error is
  usually far smaller.
- **max**: the largest gain over players. Quote this one.
- **mean**: the average gain over players.
- **worst nodes**: the decisions where the counter-strategy gains the most over the file's own play, as % of the
  pot. Each player's gains over all their nodes add up to their gain. Spots with more than one street also get
  a table by street.
- **worst hands**: the hands each player's gain comes from most.

More options:

- `--question question.json` refuses a file with another hand in it. See the next section.
- `--json out.json` saves everything: the numbers above, the gain at every node, by street and per hand, the
  tree size, runouts walked, run time, peak memory, the opencheck version and the input file's SHA-256.
- Several files of the same spot, for example one solver at 100, 200 and 400 iterations, or two solvers:
  `python3 -m opencheck a.json b.json c.json --csv curve.csv` prints one row per file. Files of different spots
  are refused.
- `--best-response br.npz` saves each player's counter-strategy: `s<node>` holds the best action per runout and
  hand, -1 where no runout goes.
- `--exact` also works the answer out in exact fractions and prints the difference. It's for small spots only.

The tests check the hand evaluator against every 5-card hand, the showdown math and a preflop all-in against brute
force, the float64 result against exact fractions, the suit shortcuts against walking every runout, and that bad
files are refused. `tests/test_question.py` gets every field wrong once, in the question and in the file. `tests/brute.py` is a second best-response calculator that shares nothing with the package (its
own hand ranking, chip counting, side pots and chance weights, in exact fractions); `tests/test_brute.py` runs both
on random small spots with 2 to 6 players, random betting trees, all-ins, side pots and suit-symmetric boards:

```sh
for t in tests/test_*.py; do python3 $t; done
```

## Was it the right hand?

opencheck reads the hand from the file, and the solver wrote the file. A solver that gets one card or one stack wrong
solves another hand, solves it well, and its gain is small. The question catches that:

```sh
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json jj8-river question.json     # a question from the benchmark sets
python3 -m opencheck examples/uniform-jj8-river.json --question question.json
```

A question is a file without a strategy, written by whoever asked and never by the solver. When the file has another
hand in it, there's no number, and every field that differs is named:

```
answer.json: not the hand asked for in question.json
  board: asked for Jh Jc 8d Qc 2h, the file has Jh Jc 8d Qc 2d
```

This one asks for a heads-up river:

```json
{
  "format": "opencheck/1",
  "game": {"players": 2, "board": "Qh Jh 5c 8d 2h", "pot": 9, "stack": 20, "ranges": ["AA,KK:0.5", "QQ,JTs"]},
  "menu": [[[0.5, 1], [1], 2]]
}
```

- **menu** has one `[bets, raises, n]` for each street left. Bets are fractions of the pot, raises are fractions of the
  pot after calling, and all-in is always there. A raise smaller than the last bet or raise becomes that big, and a bet
  smaller than the big blind becomes a big blind if the question gives `bb`. After n bets and raises on a street, the
  only raise left is all-in. You can write out the **tree** instead, and preflop you have to.
- Every decision of the tree is compared. A size that's missing is refused, and so is one nobody asked for, unless the
  question says `"more_bets": true`.
- You can leave out the ranges or the bet sizes. The report then says that they're the file's own word. Anything else
  you leave out means what it means in a file: no rake, no prizes, no locks, equal shares in the pot.
- Bet sizes and range weights only have to agree to about four decimals, because many solvers round them.

## What it handles

- 2 to 6 players.
- Spots that start preflop or at the beginning of the flop, turn or river.
- Dead money, like blinds from players who folded.
- A rake: a percentage of the pot, with a cap if there is one, once a flop is out. See `rake` below.
- Node locks: hands that have to play a fixed strategy. See `locks` below.
- Side pots: players who are all-in for different amounts.
- Tournament payoffs (ICM), with up to 12 players at the table. See `icm` below.
- With 3 or more players, it lists hand combinations explicitly and refuses a spot that needs more than 30
  million at one showdown. Wide 6-way ranges hit this limit.

How long it takes, single-threaded:

| spot | time |
|---|---|
| heads-up river | under a second |
| heads-up flop, small bet menu (68 decision nodes) | 10 to 17 s |
| 3- and 4-player rivers | 7 to 92 s |
| 6-player river, 68 to 82 hands, check or all-in | 6 to 7 min |
| heads-up preflop push or fold, 550 hands | 83 s |

With `--gpu` (needs CuPy), 2- to 4-player spots are walked a street at a time on the GPU, every runout of a street
at once. On one L40S, a heads-up flop with 950 hands and 372 decision nodes (7.2 GB of strategy shards) takes
9.5 s, and a 3-way 3-bet flop with 876 decision nodes takes 6.4 to 8.8 s.

The fast 4-player code doesn't fit every GPU. It needs up to 74 KB of shared memory for a thread block and 29 bytes
more for each hand. A T4 has 64 KB, an L4 or an RTX 4090 has 99. Where it doesn't fit, opencheck says so and takes a
slower way on the same GPU, with the same numbers. That way, a 4-player turn with 205 hands and 536 decision nodes
takes 12 s on a T4.

With `--gpu`, 5- and 6-player streets are worked out from every deal at once, as float64 matrix
products. On one A100, the 6-player river above with a 2/3-pot bet too (2,917 terminals) takes 3.4 s. The same
68 hands on the turn take 47 s with check or all-in on both streets and 219 s with a 2/3-pot bet on the turn.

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

`opencheck/schema/opencheck-1.json` is the JSON Schema for it, and the checker validates every file against it.

- **board**: none (`""`) for a preflop spot, or 3, 4 or 5 cards, written rank then suit (`As`, `Td`; suits
  `c d h s`).
- **pot**: chips in the middle when the spot starts. **contrib**: what each player has put in so far (default:
  an equal share). Preflop, that's the blinds. **dead**: chips from players no longer in the hand.
  One number goes into the main pot whole. When one of them put in more than a player who is all in, write a list
  with what each of them put in, and the side pots are cut from it.
- **stack**, or **stacks** with one per player: chips behind.
- **rake** (optional, in `game`): `{"percent": 5, "cap": 3}` takes 5% of the pot, at most 3 chips a hand. Without
  a cap, or with 0, there's no maximum. Nothing is taken before a flop is out, or from chips nobody called.
- **ranges**: one per player, in acting order. Player 0 acts first on every street; in a spot that starts
  preflop, player 0 acts first preflop and the small blind (player 1 heads-up, player k-2 with k players) acts
  first after that. Each range is a string like `AA,KK:0.5,AKs,AsKd:0.25`, a dict of hands and classes, or a list
  of 1,326 weights. Shorthand like `TT+`, `22-55`, `ATs+` and `A2s-A5s` works, and anything it can't read is
  refused. In the 1,326 list, combo i is the i-th pair of cards (a, b) with a < b, where card = rank * 4 + suit,
  rank 0 is a deuce and suits go c, d, h, s.
- **hands**: combo ids, the column order of every strategy array. Default: every combo some range holds that
  isn't blocked by the board, in id order.
- **tree**: three kinds of node.
  - `{"player": p, "actions": [...], "children": [...]}`. Actions are `fold`, `check`, `call`, `bet X`,
    `raise X` or `allin`, where X is the player's total chips in on this street after the action.
  - `{"deal": child}`: the next board card. The subtree is the same for every card. Deals in a row with no
    decision between, like a flop, put their cards out together.
  - `{"end": true}`: a fold or a showdown. The checker works out which and pays it, side pots included.
- **strategy**: one entry per decision node, numbered in preorder (a deal's child counted once). Each is an
  `[actions][hands]` array of probabilities. A node after k dealt cards is shaped `[52]*k + [actions, hands]`,
  indexed by the dealt cards; cards dealt together are indexed in increasing order. Big strategies can go in
  `strategy_file`: an `.npz` next to the JSON holding the same arrays as `s<node>`. Rows are normalized, and a
  hand whose row sums to 0 plays every action equally.
- **strategy_shards** (instead of strategy or strategy_file, for strategies too big for memory): a folder next to
  the JSON with `root.npz` (`s<node>` for the nodes before the first deal) and one `<card>.npz` per first dealt
  card, like `Kh.npz`, holding every later node's array with that card's axis taken off (`[actions, hands]` right
  after it, `[52, actions, hands]` a street later). float32 or float64. To omit a card, supply a file for a
  card it maps to by a suit swap that preserves the board, the hand list and every player's exact weight for
  every hand. Otherwise the checker rejects the missing file. Files are read as the walk reaches them,
  so `--jobs` workers each hold one card's strategies. Write float32 uncompressed (`np.savez`): `--gpu` copies
  those straight to the GPU.
- **core_tree** and **off_menu_rule** (optional, together): grade a full bet menu from a solver's answer on a
  smaller one. `tree` is the full game; `core_tree` is the smaller tree in the same format, and the strategies
  are for its decision nodes. `off_menu_rule` says how the full tree plays: `"nearest-size-v1"` is the only rule so
  far. An action the core tree also has keeps its probability. Any other action gets 0, and the line after it
  plays like the core line after the nearest bet size, sized as a fraction of the pot (ties to the smaller size).
  Where that core line has ended or dealt out the board, the full line checks, or calls a bet. The full rule is in
  `opencheck/coremenu.py`.
- **strategy_sums** (optional, `true`): the rows are a solver's strategy sums, not normalized. They're normalized
  here the same way, and the report has no row-sum deviation.
- **locks** (optional): hands that have to play a fixed strategy, like
  `[{"node": 0, "hands": [0, 1], "strategy": [0.5, 0.5]}]`. `node` is a decision node's number, `hands` are
  positions in the `hands` list, and `strategy` has one probability per action. A lock holds on every runout unless
  `runouts` lists the cards dealt since the board, like `[["Kh"], ["2c"]]`. The file's strategy has to play its own
  locks, or the checker refuses it. A player's best response keeps that player's locked hands on the lock, so the
  gain only covers the rest.
- **icm** (optional): `{"payouts": [50, 30, 20], "others": [41.5, 12]}` makes it a tournament spot. Payouts
  are the prizes for 1st, 2nd and so on. Others are the chips of everyone at the table who isn't in this spot.
  When a hand ends, each player's chips become their expected prize: 1st place goes to each player with
  probability equal to their share of the chips, 2nd place the same way among the rest, and so on
  (Malmuth-Harville). A player left with no chips finishes below everyone who still has some. If two players go
  broke in the same hand, the one who started it with more chips finishes higher, and equal starts split those
  places. Results stay in chips at the table's average price: a result is worth (chips at the table / prizes)
  times the change in the player's expected prize. With a single prize that is exactly the chips won, so gains
  and % of pot mean what they do in a cash game. The output also gives each player's EV and gain in prize money.
  `tests/test_icm.py` checks this against `tests/brute.py`, which lists every finishing order in exact fractions.
- **solver** (optional): the solver's own numbers (`claimed_gain_pct_pot` per player, `claimed_mean_pct_pot` or
  `claimed_br`), printed next to the checker's.

The checker rebuilds the chips from the action strings and refuses a tree with impossible betting, like a check
facing a bet, a bet bigger than the stack, a player acting out of turn or a showdown before the river. It also
refuses player numbers that don't exist, NaN or infinite values, and spots where no deal is possible. Strategy
rows that don't add up to 1 are rescaled, and the output says by how much.

## Check another solver

An adapter turns a solver's output into the format above. It's any Python object with a `name` and
`load(path) -> (document, strategy arrays or None)`, plus `solve(spot) -> (document, arrays)` if it can solve a
spot. Read a file through one with `--from`:

```sh
python3 -m opencheck out.json --from mysolver
python3 -m opencheck out.json --from path/to/adapter.py:MySolver
```

A solver can ship its adapter in its own package and register it under the `opencheck.adapters` entry point
group. `examples/uniform_adapter.py` is the smallest one: a "solver" that plays every action equally often.

`adapters/texassolver.py` runs [TexasSolver](https://github.com/bupticybee/TexasSolver)'s console build on a
heads-up river and converts its output:

```sh
python3 adapters/texassolver.py SPOT.json OUT.json --iters 1000 --bin console_solver --res resources/
```

## Benchmark spots

`bench/sets/` has 1,091 frozen spots, each with its game, ranges and bet sizes. The `gtow-*` sets follow the
setups GTO Wizard describes in its benchmark posts. It doesn't publish exact boards, ranges or bet sizes, so each
file says what it copies and what we picked. Ranges come from the Suited Fours app's 6-max 100 bb preflop charts.

```sh
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json                       # list the spots and tree sizes
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json jj8-river spot.json   # write one spot for a solver to fill in
python3 -m opencheck.bench bench/sets/gtow-3w-jj8.json --solver examples/uniform_adapter.py:Uniform --csv out.csv
```

The last one solves every spot in the set with an adapter, checks each, and writes one table.

GTO Wizard quotes flop numbers with only the flop strategy held fixed and the turn and river re-solved. That
takes a solver, so opencheck doesn't do it: its gains always hold every street to the file's strategy.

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
