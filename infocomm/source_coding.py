"""Text source coding: symbol statistics, Shannon coding and Huffman coding.

All codebooks are dictionaries ``symbol -> codeword`` where a codeword is a
string of '0'/'1' characters.  The Huffman builder works with any hashable
symbols, so it is reused by the JPEG entropy coder.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from fractions import Fraction


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def symbol_counts(text: str) -> dict[str, int]:
    """Count every character, sorted by decreasing frequency (ties by symbol)."""
    counts = Counter(text)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def probabilities(counts: dict) -> dict:
    total = sum(counts.values())
    return {s: c / total for s, c in counts.items()}


def entropy(counts: dict) -> float:
    """H(X) = -sum p log2 p   (bits / symbol)."""
    total = sum(counts.values())
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c)


def average_length(counts: dict, code: dict) -> float:
    """L = sum p_i * l_i   (bits / symbol)."""
    total = sum(counts.values())
    return sum(c * len(code[s]) for s, c in counts.items()) / total


# ----------------------------------------------------------------------------
# Shannon coding
# ----------------------------------------------------------------------------
def shannon_fano_code(counts: dict) -> dict:
    """Shannon-Fano code (top-down splitting).

    1. Order the symbols in descending order of probability.
    2. Divide them into two subgroups whose total probabilities are as close
       as possible.
    3. Assign bit 0 to the top subgroup and bit 1 to the bottom subgroup.
    4. Repeat steps 2-3 inside every subgroup that has more than one symbol.
    5. Read each codeword top-down from the resulting tree.
    """
    items = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    if not items:
        return {}
    if len(items) == 1:  # degenerate source: one symbol still needs one bit
        return {items[0][0]: "0"}

    code = {sym: "" for sym, _ in items}

    def split(group):
        if len(group) < 2:
            return
        total = sum(c for _, c in group)
        # choose the cut that makes the two subgroups' probabilities closest
        best_cut, best_diff, top = 1, None, 0
        for cut in range(1, len(group)):
            top += group[cut - 1][1]
            diff = abs(total - 2 * top)  # |bottom - top|
            if best_diff is None or diff < best_diff:
                best_cut, best_diff = cut, diff
        upper, lower = group[:best_cut], group[best_cut:]
        for sym, _ in upper:
            code[sym] += "0"
        for sym, _ in lower:
            code[sym] += "1"
        split(upper)
        split(lower)

    split(items)
    return code


# kept for compatibility with the rest of the project
shannon_code = shannon_fano_code


# ----------------------------------------------------------------------------
# Huffman coding
# ----------------------------------------------------------------------------
def huffman_code(counts: dict) -> dict:
    """Optimal binary Huffman code built with a min-heap.

    Each heap entry is (weight, tie_breaker, {symbol: partial_code}).  The two
    least probable nodes are merged repeatedly, prefixing '0' / '1'.
    """
    if not counts:
        return {}
    if len(counts) == 1:
        return {next(iter(counts)): "0"}

    heap = [(c, i, {s: ""}) for i, (s, c) in enumerate(counts.items())]
    heapq.heapify(heap)
    tie = len(heap)
    while len(heap) > 1:
        w0, _, left = heapq.heappop(heap)
        w1, _, right = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in left.items()}
        merged.update({s: "1" + c for s, c in right.items()})
        heapq.heappush(heap, (w0 + w1, tie, merged))
        tie += 1
    return heap[0][2]


# ----------------------------------------------------------------------------
# Encoding / decoding
# ----------------------------------------------------------------------------
def encode(symbols, code: dict) -> str:
    return "".join(code[s] for s in symbols)


class PrefixDecoder:
    """Decodes a bit string with a prefix code.

    It never crashes on corrupted input: a bit pattern that cannot start any
    codeword produces the ``invalid`` symbol and decoding resynchronises on the
    next bit.  This is what makes "decoding directly on the noisy signal"
    possible.
    """

    def __init__(self, code: dict, invalid=None):
        self.lookup = {cw: s for s, cw in code.items()}
        self.prefixes = {cw[:i] for cw in code.values() for i in range(len(cw) + 1)}
        self.invalid = invalid

    def read(self, bits: str, pos: int):
        """Read one symbol starting at ``pos``. Returns (symbol, new_pos) or None at end."""
        start = pos
        n = len(bits)
        while pos < n:
            pos += 1
            chunk = bits[start:pos]
            if chunk in self.lookup:
                return self.lookup[chunk], pos
            if chunk not in self.prefixes:
                return self.invalid, pos
        return None  # ran out of bits in the middle of a codeword

    def decode(self, bits: str, max_symbols: int | None = None) -> list:
        out, pos = [], 0
        while max_symbols is None or len(out) < max_symbols:
            res = self.read(bits, pos)
            if res is None:
                break
            sym, pos = res
            out.append(sym)
        return out


def decode_text(bits: str, code: dict, n_symbols: int | None = None) -> str:
    return "".join(PrefixDecoder(code, invalid="�").decode(bits, n_symbols))


# ----------------------------------------------------------------------------
# Summary table helper
# ----------------------------------------------------------------------------
def code_report(text: str) -> dict:
    """Everything needed for the 'source coding' part of the dashboard."""
    counts = symbol_counts(text)
    probs = probabilities(counts)
    shannon = shannon_code(counts)
    huffman = huffman_code(counts)
    H = entropy(counts)
    L_sh = average_length(counts, shannon)
    L_hu = average_length(counts, huffman)
    fixed = max(1, math.ceil(math.log2(len(counts)))) if len(counts) > 1 else 1
    return {
        "counts": counts,
        "probs": probs,
        "shannon": shannon,
        "huffman": huffman,
        "entropy": H,
        "L_shannon": L_sh,
        "L_huffman": L_hu,
        "eff_shannon": H / L_sh if L_sh else 1.0,
        "eff_huffman": H / L_hu if L_hu else 1.0,
        "fixed_length": fixed,
    }
