# Security

Report a vulnerability privately to hello@suitedfours.com, or through GitHub's private vulnerability reporting
on this repository. Please don't open a public issue for it.

In scope:

- A crafted spot file that crashes the checker instead of being refused with a message.
- A file that makes the checker use far more memory or time than its tree, ranges and strategy arrays call for.
- Code execution through loading a file. Strategy files are read with `np.load(..., allow_pickle=False)`, so an
  `.npz` holding pickled objects should fail to load.
- A file that makes the checker print a wrong gain without refusing it.

Out of scope: adapters run code by design (`--from file.py:Class`, installed entry points, `bench --solver`), so
only load ones you trust.

We'll reply within 5 working days, tell you what we found, and credit you in the fix unless you'd rather we
didn't.
