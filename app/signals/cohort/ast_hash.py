"""AST subtree hashing: structural similarity channel that survives
statement reordering and function extraction."""
from __future__ import annotations

import ast
import hashlib
from collections import defaultdict
from dataclasses import dataclass


# subtrees smaller than this are noise (trivial Name/Load/Store nodes)
MIN_SUBTREE_SIZE = 6


@dataclass(frozen=True)
class SubtreeHash:
    hash_value: str
    node_type: str
    size: int                    # number of nodes in the subtree
    lineno: int                  # source line where the subtree starts (1-based)
    end_lineno: int | None       # source line where it ends


def _ast_signature(node: ast.AST) -> tuple:
    """Structural signature with identifiers and literals abstracted away."""
    if isinstance(node, ast.Name):
        return ("Name", "IDENT")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return ("Constant", "NUM")
        if isinstance(node.value, str):
            return ("Constant", "STR")
        if isinstance(node.value, bytes):
            return ("Constant", "BYTES")
        return ("Constant", type(node.value).__name__)
    if isinstance(node, ast.arg):
        return ("arg",)
    parts: list = [type(node).__name__]
    for field_name in node._fields:
        value = getattr(node, field_name, None)
        if isinstance(value, ast.AST):
            parts.append(_ast_signature(value))
        elif isinstance(value, list):
            parts.append(tuple(_ast_signature(v) if isinstance(v, ast.AST) else None for v in value))
        elif isinstance(value, str) and field_name in {"name", "id", "attr", "module", "asname", "arg"}:
            parts.append(("IDENT",))
        elif isinstance(value, (int, float, complex)) and field_name == "value":
            parts.append(("NUM",))
        else:
            parts.append(value)
    return tuple(parts)


def _count_nodes(node: ast.AST) -> int:
    return 1 + sum(_count_nodes(c) for c in ast.iter_child_nodes(node))


def subtree_hashes(source: str) -> list[SubtreeHash]:
    """One SubtreeHash per non-trivial subtree; [] if the source doesn't parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    out: list[SubtreeHash] = []
    for node in ast.walk(tree):
        size = _count_nodes(node)
        if size < MIN_SUBTREE_SIZE:
            continue
        sig = _ast_signature(node)
        h = hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:16]
        out.append(
            SubtreeHash(
                hash_value=h,
                node_type=type(node).__name__,
                size=size,
                lineno=getattr(node, "lineno", 0) or 0,
                end_lineno=getattr(node, "end_lineno", None),
            )
        )
    return out


@dataclass(frozen=True)
class AstMatch:
    other_id: str
    score: float
    shared_subtrees: int
    largest_subtree: int


def compare_subtrees(
    submissions: list[tuple[str, list[SubtreeHash]]],
    min_score: float = 0.15,
) -> list[tuple[str, str, AstMatch]]:
    # multiset intersection, so repeated patterns aren't double-counted
    counts: dict[str, int] = {sid: len(hs) for sid, hs in submissions}
    hash_multiset: dict[str, dict[str, int]] = {sid: {} for sid, _ in submissions}
    largest_seen: dict[str, dict[str, int]] = {sid: {} for sid, _ in submissions}
    for sid, hashes in submissions:
        for h in hashes:
            hash_multiset[sid][h.hash_value] = hash_multiset[sid].get(h.hash_value, 0) + 1
            prev = largest_seen[sid].get(h.hash_value, 0)
            if h.size > prev:
                largest_seen[sid][h.hash_value] = h.size

    # All hashes that appear in at least two submissions.
    all_hashes: set[str] = set()
    for ms in hash_multiset.values():
        all_hashes.update(ms.keys())

    sub_ids = [sid for sid, _ in submissions]
    shared_count: dict[tuple[str, str], int] = {}
    largest_subtree: dict[tuple[str, str], int] = {}
    for h in all_hashes:
        owners = [sid for sid in sub_ids if h in hash_multiset[sid]]
        if len(owners) < 2:
            continue
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                a, b = owners[i], owners[j]
                key = tuple(sorted((a, b)))
                contribution = min(hash_multiset[a][h], hash_multiset[b][h])
                shared_count[key] = shared_count.get(key, 0) + contribution
                size = max(largest_seen[a][h], largest_seen[b][h])
                if size > largest_subtree.get(key, 0):
                    largest_subtree[key] = size

    out: list[tuple[str, str, AstMatch]] = []
    for (id_a, id_b), n_shared in shared_count.items():
        # Jaccard index
        union = counts[id_a] + counts[id_b] - n_shared
        score = n_shared / union if union else 0.0
        if score < min_score:
            continue
        out.append(
            (
                id_a,
                id_b,
                AstMatch(
                    other_id=id_b,
                    score=score,
                    shared_subtrees=n_shared,
                    largest_subtree=largest_subtree[(id_a, id_b)],
                ),
            )
        )
    return out
