# Contributing

We take contributions, review them hard, and may turn any of them down, good ones included, if they don't fit.
Open an issue first for anything bigger than a small fix.

A pull request needs:

- One focused change.
- Tests for it. `for t in tests/test_*.py; do python3 "$t" || exit 1; done` must pass.
- Proof that gains don't move: check the same strategy files before and after your change and show the largest
  difference, which must stay under 1e-12 of the pot. With no files of your own, run
  `python3 -m opencheck.bench bench/sets/<set>.json --solver examples/uniform_adapter.py:Uniform --json out.json`
  on the sets your change touches.
- No new dependencies unless we've agreed to one in an issue. The checker depends on numpy only.
- The style of the code around it: short functions, plain names, comments only where the reason isn't obvious.
