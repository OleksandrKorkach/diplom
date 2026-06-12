"""Winnowing fingerprinting over normalized token sequences.

Algorithm from Schleimer, Wilkerson, Aiken "Winnowing: Local Algorithms
for Document Fingerprinting" (2003), used in Moss.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from app.signals.cohort.tokenize_code import Token


@dataclass(frozen=True)
class Fingerprint:
    """One winnowing fingerprint, with provenance for evidence rendering."""

    hash_value: int
    token_start_index: int   # index into the original Token list
    token_end_index: int     # exclusive
    start: int               # character offset (start of first token in the k-gram)
    end: int                 # character offset (end of last token in the k-gram)


_BASE = 257
_MOD = (1 << 61) - 1


def _kgram_hashes(token_kinds: list[str], k: int) -> list[int]:
    """Rolling hash over k-grams of token kinds."""
    n = len(token_kinds)
    if n < k:
        return []
    base_pow = pow(_BASE, k - 1, _MOD)
    hashes: list[int] = []
    h = 0
    for i in range(k):
        h = (h * _BASE + (hash(token_kinds[i]) & 0xFFFFFFFF)) % _MOD
    hashes.append(h)
    for i in range(1, n - k + 1):
        out_tok = hash(token_kinds[i - 1]) & 0xFFFFFFFF
        in_tok = hash(token_kinds[i + k - 1]) & 0xFFFFFFFF
        h = ((h - out_tok * base_pow) * _BASE + in_tok) % _MOD
        hashes.append(h)
    return hashes


def fingerprints(tokens: list[Token], k: int = 5, w: int = 4) -> list[Fingerprint]:
    """Produce winnowed fingerprints: k-gram size k, window size w."""
    if len(tokens) < k:
        return []
    kinds = [t.kind for t in tokens]
    hashes = _kgram_hashes(kinds, k)
    n = len(hashes)
    out: list[Fingerprint] = []
    last_selected = -1

    for i in range(n - w + 1):
        window = hashes[i : i + w]
        # rightmost minimum in each window
        min_val = window[0]
        min_idx = 0
        for j in range(1, w):
            if window[j] <= min_val:
                min_val = window[j]
                min_idx = j
        absolute_idx = i + min_idx
        if absolute_idx == last_selected:
            continue
        last_selected = absolute_idx
        token_start = absolute_idx
        token_end = absolute_idx + k
        out.append(
            Fingerprint(
                hash_value=min_val,
                token_start_index=token_start,
                token_end_index=token_end,
                start=tokens[token_start].start,
                end=tokens[token_end - 1].end,
            )
        )
    return out


@dataclass(frozen=True)
class FingerprintMatch:
    other_id: str
    score: float                 # shared / min(|fp_a|, |fp_b|)
    shared_hashes: int
    spans: list[tuple[tuple[int, int], tuple[int, int]]]  # ((start_a, end_a), (start_b, end_b))


def compare_submissions(
    submissions: list[tuple[str, list[Fingerprint]]],
    min_score: float = 0.20,
    max_spans_per_pair: int = 6,
) -> list[tuple[str, str, FingerprintMatch]]:
    """Pairwise fingerprint overlap; returns (id_a, id_b, match) above min_score."""
    by_hash: dict[int, list[tuple[str, Fingerprint]]] = defaultdict(list)
    fp_count: dict[str, int] = {}
    for sub_id, fps in submissions:
        fp_count[sub_id] = len(fps)
        for fp in fps:
            by_hash[fp.hash_value].append((sub_id, fp))

    # collect shared hashes per ordered pair
    pair_shares: dict[tuple[str, str], list[tuple[Fingerprint, Fingerprint]]] = defaultdict(list)
    for _, owners in by_hash.items():
        if len(owners) < 2:
            continue
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                sa, fa = owners[i]
                sb, fb = owners[j]
                if sa == sb:
                    continue
                key = tuple(sorted((sa, sb)))
                if key[0] == sa:
                    pair_shares[key].append((fa, fb))
                else:
                    pair_shares[key].append((fb, fa))

    out: list[tuple[str, str, FingerprintMatch]] = []
    for (id_a, id_b), shares in pair_shares.items():
        # Jaccard index over fingerprint sets
        shared = len(shares)
        union = fp_count[id_a] + fp_count[id_b] - shared
        score = shared / union if union else 0.0
        if score < min_score:
            continue
        # longest spans first
        shares.sort(key=lambda p: (p[0].end - p[0].start), reverse=True)
        spans: list[tuple[tuple[int, int], tuple[int, int]]] = [
            ((fa.start, fa.end), (fb.start, fb.end))
            for fa, fb in shares[:max_spans_per_pair]
        ]
        out.append(
            (
                id_a,
                id_b,
                FingerprintMatch(
                    other_id=id_b,
                    score=score,
                    shared_hashes=len(shares),
                    spans=spans,
                ),
            )
        )
    return out
