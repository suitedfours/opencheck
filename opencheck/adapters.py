"""Solver adapters: turn a solver's output into an opencheck/1 document.

An adapter is any object with a `name` and
    load(path) -> (doc, arrays)      read one solver output; arrays is {node id: strategy array} or None
and, to be run over a benchmark set (`python -m opencheck.bench SET --solver NAME`), optionally
    solve(spot) -> (doc, arrays)     solve a spot given as an opencheck/1 document without a strategy

A solver can ship its adapter in its own package and expose it under the "opencheck.adapters" entry point
group; `--from NAME` then finds it. `--from path/to/file.py:Class` loads one from a file, and `register` adds
one in-process.
"""
import importlib.util
import json
import os
from importlib.metadata import entry_points
from typing import Optional, Protocol

import numpy as np


class Adapter(Protocol):
    name: str

    def load(self, path: str) -> tuple[dict, Optional[dict]]: ...


class Native:
    """opencheck/1 JSON as written, with the .npz strategy_file next to it if the document names one"""
    name = "opencheck"

    def load(self, path):
        with open(path) as f:
            doc = json.load(f)
        if "strategy_file" not in doc:
            return doc, None
        with np.load(os.path.join(os.path.dirname(os.path.abspath(path)), doc["strategy_file"]), allow_pickle=False) as z:
            return doc, {int(key[1:]): z[key] for key in z.files if key.startswith("s")}


_registered = {Native.name: Native()}


def register(adapter):
    _registered[adapter.name] = adapter


def get(name):
    if name in _registered:
        return _registered[name]
    if ".py:" in name:
        path, attr = name.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        obj = getattr(module, attr)
        return obj() if isinstance(obj, type) else obj
    for ep in entry_points(group="opencheck.adapters"):
        if ep.name == name:
            obj = ep.load()
            return obj() if isinstance(obj, type) else obj
    known = sorted(set(_registered) | {ep.name for ep in entry_points(group="opencheck.adapters")})
    raise KeyError(f"no adapter named {name!r}; installed: {', '.join(known)}")
