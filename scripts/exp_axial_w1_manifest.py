#!/usr/bin/env python3
"""Write a versioned exp-axial-w1 candidate manifest pinned to this checkout.

The fingerprint scheme matches a startup fingerprint: JSON with
``ensure_ascii=False``, ``sort_keys=True``, ``separators=(",", ":")``,
``default=str``, then sha256. The commit is ``git rev-parse HEAD`` of this
package repository, not the process working directory.

Do not commit a study export, and do not commit Muse ids. ``--source`` adds
an export manifest from a local file. Leave that output uncommitted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from automated_grounded_theory.decision_review import CITATION_GROUNDING_RULE
from automated_grounded_theory.exp_axial_w1 import (
    EXPERIMENT_ID,
    EXPERIMENT_MODEL_NAME,
    EXPERIMENT_REQUEST_TIMEOUT,
    FROZEN_TOKEN_PRICES,
    LEXICAL_ELIGIBILITY_RULE,
    _all_prompts,
    _git_commit,
    _sha,
    build_experiment_model,
    configured_timeout,
    experiment_model_config,
    startup_fingerprint,
    transport_sdk_retries,
)
from automated_grounded_theory.backends import describe_model
from automated_grounded_theory.records import POLICY_VERSION
from automated_grounded_theory.relationship_tiers import PATTERN_MIN_CASES

CANDIDATE_MANIFEST_VERSION = 1


def build_manifest(
    source_path: Path | None,
    *,
    commit: str | None,
    model: str = EXPERIMENT_MODEL_NAME,
    timeout: float = EXPERIMENT_REQUEST_TIMEOUT,
) -> dict:
    pinned = _git_commit() if commit is None else str(commit)
    client = build_experiment_model(model, timeout=float(timeout))
    recorded_timeout = configured_timeout(client, float(timeout))
    model_config = _sha(experiment_model_config(client, timeout=recorded_timeout))
    manifest = {
        "candidate_manifest_version": CANDIDATE_MANIFEST_VERSION,
        "experiment": EXPERIMENT_ID,
        "commit": pinned,
        "fingerprint_scheme": {
            "encoding": "utf-8",
            "json": {
                "ensure_ascii": False,
                "sort_keys": True,
                "separators": [",", ":"],
                "default": "str",
            },
            "digest": "sha256",
        },
        "policy_version": POLICY_VERSION,
        "pattern_min_cases": PATTERN_MIN_CASES,
        "lexical_rule": LEXICAL_ELIGIBILITY_RULE,
        "prompts": _sha(_all_prompts()),
        "eligibility_rules": _sha({
            "pattern_min_cases": PATTERN_MIN_CASES,
            "one_document_one_respondent": False,
            "policy_version": POLICY_VERSION,
            "experiment": EXPERIMENT_ID,
            "lexical_rule": LEXICAL_ELIGIBILITY_RULE,
            "citation_grounding_rule": CITATION_GROUNDING_RULE,
        }),
        "prices": {
            "input_usd_per_million": FROZEN_TOKEN_PRICES["input_usd_per_million"],
            "output_usd_per_million": FROZEN_TOKEN_PRICES["output_usd_per_million"],
        },
        "model": model,
        "model_name": describe_model(client),
        "sdk_max_retries": transport_sdk_retries(client),
        "timeout": recorded_timeout,
        "export_manifest": None,
        "model_config": model_config,
        "temperature": 0.0,
        "seed": 4401,
        "note": (
            "Pinned to the package repository HEAD. model_config uses the configured model, "
            "sdk_max_retries 0, and the request timeout, the same object the runtime hashes. "
            "Do not commit a study export or Muse ids. Pass --source only for a local uncommitted manifest."
        ),
    }
    if source_path is not None:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("--source must be a JSON object.")
        current = startup_fingerprint(payload, client, commit=pinned, timeout=recorded_timeout)
        manifest["export_manifest"] = current["export_manifest"]
        manifest["model_config"] = current["model_config"]
        manifest["source_name"] = source_path.name
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the manifest here. The default is stdout.")
    parser.add_argument("--source", type=Path, help="Optional local export JSON. Do not commit it or the manifest.")
    parser.add_argument("--commit", help="Override the pinned commit. The default is git rev-parse HEAD.")
    parser.add_argument("--model", default=EXPERIMENT_MODEL_NAME, help="Configured model name. The default is grok-4.20-0309-non-reasoning.")
    parser.add_argument("--timeout", type=float, default=EXPERIMENT_REQUEST_TIMEOUT, help="Request timeout set on the client and recorded in model_config.")
    args = parser.parse_args(argv)
    manifest = build_manifest(args.source, commit=args.commit, model=args.model, timeout=args.timeout)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
