"""A GPU that's too small for the 4-player kernel, or gives up: plain words, no traceback. Needs no GPU: what the slower
way computes on a real one is in test_gpu.py.   python3 tests/test_small_gpu.py   or pytest"""
import contextlib
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opencheck import __main__ as cli, four, fourk


def test_which_gpu_fits_what():
    kept = dict(fourk._K)
    try:
        for kb, river, flop in ((64, 0, 0), (99, 1133, 948), (163, 1326, 1326)):       # T4, 4090, A100: the most hands
            fourk._K.clear()
            fourk._K["room"] = kb * 1024
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                for C, most in ((47, river), (49, flop)):
                    assert [H for H in range(1, 1327) if fourk.fits(C, H)] == list(range(1, most + 1)), (kb, C)
            lines = said.getvalue().splitlines()
            assert len(lines) == (kb < 163) and all(f"{kb} KB" in x and "the same numbers" in x for x in lines), lines
    finally:
        fourk._K.clear()
        fourk._K.update(kept)
    print("4 players: a T4 never fits, a 4090 up to 948 hands on a flop, an A100 always. Said once")


def test_a_gpu_that_gives_up():
    full = type("OutOfMemoryError", (MemoryError,), {"__module__": "cupy.cuda.memory"})
    ours = type("Bug", (Exception,), {})
    run, use, path = cli.run, four.use_gpu, os.path.join(ROOT, "examples", "uniform-jj8-river.json")

    def stops(kind):
        def f(*_):
            raise kind("out of memory allocating 9 bytes")
        return f
    try:
        four.use_gpu = lambda: None
        cli.run = stops(full)
        try:
            cli.main([path, "--gpu"])
        except SystemExit as e:
            assert "the GPU stopped (OutOfMemoryError: out of memory" in str(e) and "Without --gpu" in str(e)
        else:
            raise AssertionError("went on without its GPU")
        for kind, args in ((ours, [path, "--gpu"]), (full, [path])):       # a fault of ours keeps its traceback
            cli.run = stops(kind)
            try:
                cli.main(args)
            except kind:
                continue
            raise AssertionError(f"{kind.__name__} was hidden")
    finally:
        cli.run, four.use_gpu = run, use
    print("a GPU that gives up: one line that says so, and faults of ours aren't hidden behind it")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
