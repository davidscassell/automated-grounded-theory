#!/usr/bin/env python3
"""Deterministic relation-review stub for an exp-axial-w1 dry run.

The choice follows the relation-review prompt and does not depend on a seed
or a call counter. Tier 1 stays ``proposed``. Tier 2 is ``accepted`` only when
both endpoints are anchored, and ``rejected`` otherwise. Tier 0 is rejected.
Tier 3 and above stay ``proposed``; this stub never sets ``verified``. A
boolean, a missing tier, or a value ``int()`` cannot parse stays proposed.
A numeric string or a float is converted with ``int()``, so ``"2"`` and
``2.7`` are tier 2. Every decision has a rationale. This does not call a
model, and it does not rewrite ``proposed``.

The offline gate stub uses the same ``relation_review_decision`` function.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping

from automated_grounded_theory.exp_axial_w1 import relation_review_decision


def review_relationship(row: Mapping[str, Any]) -> dict[str, str]:
    """One reviewer decision. ``proposed`` is returned as proposed."""
    disposition, rationale = relation_review_decision(row)
    return {
        "relationship_id": str(row.get("relationship_id") or ""),
        "disposition": disposition,
        "rationale": rationale,
    }


def review_relationships(rows: list[Any]) -> list[dict[str, str]]:
    return [review_relationship(row) for row in rows if isinstance(row, Mapping)]


def main(argv: list[str] | None = None) -> int:
    del argv
    payload = json.load(sys.stdin)
    rows = payload.get("relationships") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise SystemExit("Expected a list of relationships, or an object with relationships.")
    json.dump({"relationships": review_relationships(rows)}, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
