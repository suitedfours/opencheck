"""Checks a document against opencheck-1.json. A small reader for the parts of JSON Schema that file uses (type,
const, minimum and maximum, item counts, properties, required, oneOf, local $ref), so there is no dependency."""
import json
import os

import numpy as np

with open(os.path.join(os.path.dirname(__file__), "opencheck-1.json")) as f:
    SCHEMA = json.load(f)

TYPES = {"object": dict, "array": (list, tuple, np.ndarray), "string": str, "number": (int, float, np.integer, np.floating),
         "integer": (int, np.integer), "boolean": bool}
NUMBER = TYPES["number"]


def errors(x, s=SCHEMA, path="document"):
    """the first reason x doesn't match schema s, or None"""
    if "$ref" in s:
        s = SCHEMA["definitions"][s["$ref"].rsplit("/", 1)[1]]
    if "oneOf" in s:
        found = [errors(x, alt, path) for alt in s["oneOf"]]
        if sum(e is None for e in found) == 1:
            return None
        return min(found, key=lambda e: e is None or len(e)) if None not in found else f"{path}: matches more than one form"
    if "type" in s:
        kinds = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(isinstance(x, TYPES[t]) and not (isinstance(x, bool) and t != "boolean") for t in kinds):
            return f"{path}: should be {' or '.join(kinds)}, not {type(x).__name__}"
    if "const" in s and x != s["const"]:
        return f"{path}: should be {s['const']!r}"
    if isinstance(x, NUMBER) and not isinstance(x, bool):
        if "minimum" in s and x < s["minimum"] or "exclusiveMinimum" in s and x <= s["exclusiveMinimum"]:
            return f"{path}: {x} is too small"
        if "maximum" in s and x > s["maximum"]:
            return f"{path}: {x} is too large"
    if isinstance(x, TYPES["array"]):
        if len(x) < s.get("minItems", 0) or len(x) > s.get("maxItems", len(x)):
            return f"{path}: {len(x)} items"
        if "items" in s:
            for i, v in enumerate(x):
                e = errors(v, s["items"], f"{path}[{i}]")
                if e:
                    return e
    if isinstance(x, dict):
        for key in s.get("required", []):
            if key not in x:
                return f"{path}: missing {key!r}"
        for key, v in x.items():
            sub = s.get("properties", {}).get(key, s.get("additionalProperties"))
            e = errors(v, sub, f"{path}.{key}") if isinstance(sub, dict) else None
            if e:
                return e
    return None
