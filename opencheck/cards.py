"""Cards and combos.

A card is an int 0..51: rank * 4 + suit, rank 0 = deuce .. 12 = ace, suit 0..3 = c, d, h, s.
A combo is an unordered pair of distinct cards. There are 1,326; combo i is the i-th pair (a, b), a < b, in
lexicographic order, so combo 0 is 2c2d and combo 1325 is AhAs.
"""
import re

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
COMBOS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)   # [1326, 2]
NCOMBO = len(COMBOS)
_ID = {(int(a), int(b)): i for i, (a, b) in enumerate(COMBOS)}
COMBO_MASK = (np.uint64(1) << COMBOS[:, 0].astype(np.uint64)) | (np.uint64(1) << COMBOS[:, 1].astype(np.uint64))


class HandList:
    """the combos a spot's strategies have columns for, with the index tables the showdown sums use"""

    def __init__(self, hands):
        self.ids = np.asarray(hands, dtype=np.int64)
        self.n = n = len(self.ids)
        self.hc = COMBOS[self.ids]
        self.mask = COMBO_MASK[self.ids]
        self.one_a = np.zeros((n, 52))                     # hand -> its lower card, one-hot
        self.one_a[np.arange(n), self.hc[:, 0]] = 1
        self.one_b = np.zeros((n, 52))
        self.one_b[np.arange(n), self.hc[:, 1]] = 1
        self.cards = self.one_a + self.one_b
        self.at = np.full(52 * 52, n)                      # card pair x * 52 + y -> hand index, n if not listed
        self.at[self.hc[:, 0] * 52 + self.hc[:, 1]] = np.arange(n)
        self.at[self.hc[:, 1] * 52 + self.hc[:, 0]] = np.arange(n)
        self._nb = None
        self.row_bytes = 0                                 # extra bytes per runout the showdown caches (3 players)

    def neighbours(self):
        """for each hand h = {e1, e2}, the other listed hands z that hold e1 or e2, flattened in order of h: owner
        (h), z, c (z's other card), pt (index of the hand of h's other card and c, n if not listed), and the
        start of each owner's run"""
        if self._nb is None:
            n, hc = self.n, self.hc
            at = self.at.reshape(52, 52)
            by_card = [np.nonzero((hc[:, 0] == e) | (hc[:, 1] == e))[0] for e in range(52)]
            parts = []
            for h in range(n):
                for j in (0, 1):
                    e, other = hc[h, j], hc[h, 1 - j]
                    z = by_card[e][by_card[e] != h]
                    c = np.where(hc[z, 1] == e, hc[z, 0], hc[z, 1])
                    parts.append((np.full(len(z), h), z, c, at[other, c]))
            owner, z, c, pt = (np.concatenate([p[i] for p in parts]).astype(np.int64) for i in range(4))
            starts = np.flatnonzero(np.diff(owner, prepend=-1))
            self._nb = dict(owner=owner, z=z, c=c, pt=pt, starts=starts, heads=owner[starts])
        return self._nb


def card(text):
    """'As' -> 51"""
    text = text.strip()
    if len(text) != 2 or text[0].upper() not in RANKS or text[1].lower() not in SUITS:
        raise ValueError(f"not a card: {text!r}")
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def card_str(c):
    return RANKS[c // 4] + SUITS[c % 4]


def cards(text):
    """'As 7h 3d' or 'As7h3d' or ['As', '7h'] -> [51, 22, 5]"""
    if isinstance(text, (list, tuple)):
        return [x if isinstance(x, (int, np.integer)) else card(x) for x in text]
    s = text.replace(" ", "").replace(",", "")
    return [card(s[i:i + 2]) for i in range(0, len(s), 2)]


def combo_id(a, b):
    a, b = int(a), int(b)
    if a == b:
        raise ValueError("a combo needs two different cards")
    return _ID[(min(a, b), max(a, b))]


def combo_str(i):
    a, b = COMBOS[i]
    return card_str(int(b)) + card_str(int(a))


def parse_combo(text):
    c = cards(text)
    if len(c) != 2:
        raise ValueError(f"not a combo: {text!r}")
    return combo_id(*c)


def expand_class(name):
    """'AKs' / 'AKo' / 'AK' / 'QQ' -> combo ids. Anything else is an error."""
    name = name.strip()
    if len(name) not in (2, 3) or name[0].upper() not in RANKS or name[1].upper() not in RANKS:
        raise ValueError(f"not a hand class: {name!r}")
    r1, r2 = RANKS.index(name[0].upper()), RANKS.index(name[1].upper())
    kind = name[2:].lower()
    if kind not in ("", "s", "o") or (r1 == r2 and kind):
        raise ValueError(f"not a hand class: {name!r}")
    out = []
    for s1 in range(4):
        for s2 in range(4):
            a, b = r1 * 4 + s1, r2 * 4 + s2
            if a == b:
                continue
            if r1 == r2 and s1 >= s2:
                continue
            if kind == "s" and s1 != s2:
                continue
            if kind == "o" and s1 == s2:
                continue
            out.append(combo_id(a, b))
    return sorted(set(out))


_CLASS = re.compile(r"^([2-9TJQKA])([2-9TJQKA])([so]?)$", re.I)


def _cls(text):
    m = _CLASS.match(text.strip())
    if not m:
        raise ValueError(f"not a hand class: {text!r}")
    hi, lo = RANKS.index(m.group(1).upper()), RANKS.index(m.group(2).upper())
    kind = m.group(3).lower()
    if hi < lo:
        hi, lo = lo, hi
    if hi == lo and kind:
        raise ValueError(f"not a hand class: {text!r}")
    return hi, lo, kind


def _name(hi, lo, kind):
    return RANKS[hi] + RANKS[lo] + kind


def expand_token(tok):
    """One range token -> combo ids. 'AsKd', 'AKs', 'QQ', and the usual shorthand: 'TT+' (TT and better pairs),
    '22-55', 'ATs+' (ATs, AJs, AQs, AKs), 'A2s-A5s', 'KTo+', 'AT+'. Raises on anything else."""
    tok = tok.strip()
    if len(tok) == 4 and tok[1].lower() in SUITS and tok[3].lower() in SUITS:
        return [parse_combo(tok)]
    if tok.endswith("+"):
        hi, lo, kind = _cls(tok[:-1])
        if hi == lo:
            names = [_name(r, r, "") for r in range(lo, 13)]
        else:
            names = [_name(hi, r, kind) for r in range(lo, hi)]
    elif "-" in tok:
        a, b = tok.split("-", 1)
        h1, l1, k1 = _cls(a)
        h2, l2, k2 = _cls(b)
        if h1 == l1 and h2 == l2:
            names = [_name(r, r, "") for r in range(min(l1, l2), max(l1, l2) + 1)]
        elif h1 == h2 and k1 == k2 and h1 != l1 and h2 != l2:
            names = [_name(h1, r, k1) for r in range(min(l1, l2), max(l1, l2) + 1)]
        else:
            raise ValueError(f"not a range: {tok!r} (both ends need the same top card and suitedness, or both pairs)")
    else:
        hi, lo, kind = _cls(tok)
        names = [_name(hi, lo, kind)]
    out = set()
    for n in names:
        out.update(expand_class(n))
    return sorted(out)


def _weighted(part):
    """'AKs' -> ('AKs', 1.0), 'AKs:0.5' -> ('AKs', 0.5)"""
    bits = part.split(":")
    if len(bits) > 2:
        raise ValueError(f"not a range token: {part!r}")
    return bits[0], float(bits[1]) if len(bits) == 2 else 1.0


def parse_range(spec):
    """A range as a length-1326 float64 array of weights, 0 or more.

    spec: a list of 1,326 numbers; or a dict {combo or class: weight} ('AsKs': 1, 'AKo': 0.5, 'QQ': 1);
    or a string like 'AA,KK:0.5,AKs,AsKd:0.25,TT+,A2s-A5s' (PioSolver / TexasSolver style)."""
    w = np.zeros(NCOMBO)
    if isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == NCOMBO:
        w = np.asarray(spec, dtype=np.float64).copy()
    else:
        items = spec.items() if isinstance(spec, dict) else [_weighted(p) for p in spec.split(",") if p.strip()]
        for key, val in items:
            for i in expand_token(key):
                w[i] = float(val)
    if not np.isfinite(w).all():
        raise ValueError("range weight is not a finite number")
    if (w < 0).any():
        raise ValueError("negative range weight")
    return w
