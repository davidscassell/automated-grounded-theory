#!/usr/bin/env python3
"""Write a versioned exp-axial-w1 candidate manifest pinned to this checkout.

The fingerprint scheme matches a startup fingerprint: JSON with
``ensure_ascii=False``, ``sort_keys=True``, ``separators=(",", ":")``,
``default=str``, then sha256. The commit is ``git rev-parse HEAD`` of this
package repository, not the process working directory.

Do not commit a study export, and do not commit Muse ids. ``--source`` adds
an export manifest from a local file. ``--seed`` defaults to 4401 and is part
of ``model_config``. ``--examined-history`` records the canonical sha256 of a
local examined-pair file and does not change ``model_config``. Leave that
output uncommitted.

``--complete`` writes a structured freeze that pins draw mode, the pair-list
digest, and the examined-history digest. ``--colab`` records the streamed
Colab identity: alias ``coding-model``, weights
``Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf``, llama.cpp ``b12189``,
streaming, a 900-second idle timeout, a 1,800-second total timeout, and the
seed. ``--colab`` writes a complete freeze and needs ``--pair-list`` and
``--examined-history``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from automated_grounded_theory.decision_review import CITATION_GROUNDING_RULE
from automated_grounded_theory.axial import AxialError
from automated_grounded_theory.exp_axial_w1 import (
    CANDIDATE_MANIFEST_VERSION_COMPLETE,
    CANDIDATE_MANIFEST_VERSION_LEGACY,
    COLAB_IDLE_TIMEOUT,
    COLAB_MODEL_ALIAS,
    COLAB_MODEL_IDENTITY,
    COLAB_STREAM_TOTAL_TIMEOUT,
    DEFAULT_SEED,
    DRAW_MODE_EXPLICIT,
    DRAW_MODE_SEEDED,
    EXPERIMENT_ID,
    EXPERIMENT_MODEL_NAME,
    EXPERIMENT_REQUEST_TIMEOUT,
    FREEZE_KIND_COMPLETE,
    FROZEN_TOKEN_PRICES,
    LEXICAL_ELIGIBILITY_RULE,
    _all_prompts,
    _git_commit,
    _sha,
    apply_experiment_sampling,
    build_experiment_model,
    configured_timeout,
    experiment_model_config,
    load_examined_history,
    parse_explicit_pair_list,
    reduce_scope,
    startup_fingerprint,
    transport_sdk_retries,
)
from automated_grounded_theory.backends import describe_model
from automated_grounded_theory.records import POLICY_VERSION
from automated_grounded_theory.relationship_tiers import PATTERN_MIN_CASES

CANDIDATE_MANIFEST_VERSION = CANDIDATE_MANIFEST_VERSION_LEGACY


def _complete_fingerprints(
    *,
    commit: str,
    export_manifest: str | None,
    model_config: str,
    prompts: str,
    eligibility_rules: str,
    draw_mode: str,
    pair_list_sha256: str | None,
    examined_history_sha256: str,
) -> dict:
    return {
        "commit": commit,
        "export_manifest": export_manifest,
        "model_config": model_config,
        "prompts": prompts,
        "eligibility_rules": eligibility_rules,
        "draw_mode": draw_mode,
        "pair_list_sha256": pair_list_sha256,
        "examined_history_sha256": examined_history_sha256,
    }


def build_manifest(
    source_path: Path | None,
    *,
    commit: str | None,
    model: str = EXPERIMENT_MODEL_NAME,
    timeout: float = EXPERIMENT_REQUEST_TIMEOUT,
    pair_list_path: Path | None = None,
    history_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    stream: bool = False,
    stream_total_timeout_seconds: float | None = None,
    client: str = "xai",
    identity: dict | None = None,
    complete: bool = False,
    colab: bool = False,
) -> dict:
    if colab:
        complete = True
        stream = True
        client = "openai"
        model = COLAB_MODEL_ALIAS
        timeout = float(COLAB_IDLE_TIMEOUT if timeout == EXPERIMENT_REQUEST_TIMEOUT else timeout)
        if stream_total_timeout_seconds is None:
            stream_total_timeout_seconds = COLAB_STREAM_TOTAL_TIMEOUT
        identity = dict(COLAB_MODEL_IDENTITY if identity is None else identity)
    if complete and history_path is None:
        raise SystemExit("--complete needs --examined-history so the freeze can pin that file.")
    pinned = _git_commit() if commit is None else str(commit)
    client_obj = build_experiment_model(
        model,
        timeout=float(timeout),
        stream=bool(stream),
        stream_total_timeout_seconds=stream_total_timeout_seconds,
        client=client,
        identity=identity,
    )
    recorded_timeout = configured_timeout(client_obj, float(timeout))
    apply_experiment_sampling(client_obj, seed=int(seed))
    model_config = _sha(experiment_model_config(client_obj, timeout=recorded_timeout, seed=int(seed)))
    version = CANDIDATE_MANIFEST_VERSION_COMPLETE if complete else CANDIDATE_MANIFEST_VERSION_LEGACY
    manifest = {
        "candidate_manifest_version": version,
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
        "model_name": describe_model(client_obj),
        "client": client,
        "sdk_max_retries": transport_sdk_retries(client_obj),
        "timeout": recorded_timeout,
        "stream": bool(stream),
        "export_manifest": None,
        "model_config": model_config,
        "temperature": 0.0,
        "seed": int(seed),
        "note": (
            "Pinned to the package repository HEAD. model_config uses the configured model, "
            "sdk_max_retries 0, the request timeout, the seed, and streaming when --stream is set. "
            "--seed defaults to 4401. --examined-history records examined_history_sha256 and does not "
            "change model_config. --complete writes candidate_manifest_version 2 and pins draw mode, "
            "the pair-list digest, and the examined-history digest. --colab records the streamed Colab "
            "identity and implies --complete. Do not commit a study export or Muse ids. "
            "Pass --source only for a local uncommitted manifest."
        ),
    }
    if stream:
        recorded_total = experiment_model_config(client_obj, timeout=recorded_timeout, seed=int(seed)).get(
            "stream_total_timeout_seconds"
        )
        manifest["stream_total_timeout_seconds"] = recorded_total
        manifest["stream_options"] = {"include_usage": True}
    if identity:
        manifest["model_identity"] = dict(identity)
    if source_path is not None:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("--source must be a JSON object.")
        current = startup_fingerprint(
            payload,
            client_obj,
            commit=pinned,
            timeout=recorded_timeout,
            seed=int(seed),
        )
        manifest["export_manifest"] = current["export_manifest"]
        manifest["model_config"] = current["model_config"]
        manifest["source_name"] = source_path.name
    draw_mode = DRAW_MODE_SEEDED
    pair_digest = None
    if pair_list_path is not None:
        scope = reduce_scope()["reduced_scope"]
        try:
            parsed = parse_explicit_pair_list(
                pair_list_path,
                same_count=int(scope["same_respondent"]),
                lexical_count=int(scope["lexical_cross_case"]),
            )
        except AxialError as exc:
            raise SystemExit(str(exc)) from exc
        draw_mode = DRAW_MODE_EXPLICIT
        pair_digest = parsed["pair_list_sha256"]
        manifest["draw_mode"] = DRAW_MODE_EXPLICIT
        manifest["pair_list_sha256"] = pair_digest
        manifest["pair_list_name"] = pair_list_path.name
    history_digest = None
    if history_path is not None:
        try:
            loaded = load_examined_history(history_path)
        except AxialError as exc:
            raise SystemExit(str(exc)) from exc
        history_digest = loaded["sha256"]
        manifest["examined_history_sha256"] = history_digest
        manifest["examined_history_name"] = history_path.name
    if complete:
        if history_digest is None:
            raise SystemExit("--complete needs --examined-history so the freeze can pin that file.")
        manifest["freeze_kind"] = FREEZE_KIND_COMPLETE
        if pair_list_path is None:
            manifest["draw_mode"] = DRAW_MODE_SEEDED
            manifest["pair_list_sha256"] = None
        manifest["fingerprints"] = _complete_fingerprints(
            commit=pinned,
            export_manifest=manifest["export_manifest"],
            model_config=manifest["model_config"],
            prompts=manifest["prompts"],
            eligibility_rules=manifest["eligibility_rules"],
            draw_mode=draw_mode,
            pair_list_sha256=pair_digest,
            examined_history_sha256=history_digest,
        )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the manifest here. The default is stdout.")
    parser.add_argument("--source", type=Path, help="Optional local export JSON. Do not commit it or the manifest.")
    parser.add_argument("--commit", help="Override the pinned commit. The default is git rev-parse HEAD.")
    parser.add_argument("--model", default=None, help="Configured model name. The default is grok-4.20-0309-non-reasoning, or coding-model with --colab.")
    parser.add_argument("--timeout", type=float, default=None, help="Request timeout set on the client and recorded in model_config. Default 300, or 900 with --colab.")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Draw seed recorded on the manifest and in model_config. The default is 4401.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Record a streamed client. The model-config hash then includes stream, stream_options, and the total timeout.",
    )
    parser.add_argument(
        "--stream-total-timeout",
        type=float,
        default=None,
        help="Elapsed ceiling for one streamed call. Required to be greater than --timeout. --colab defaults to 1800.",
    )
    parser.add_argument(
        "--client",
        choices=("xai", "openai"),
        default=None,
        help="Client used to hash model_config. Default xai. --colab uses openai.",
    )
    parser.add_argument("--weights", help="Weights file recorded in model_identity, for example the Colab GGUF name.")
    parser.add_argument("--runtime", help="Runtime recorded in model_identity, for example llama.cpp.")
    parser.add_argument("--runtime-version", help="Runtime version recorded in model_identity, for example b12189.")
    parser.add_argument("--model-alias", help="Alias recorded in model_identity, for example coding-model.")
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Write a structured freeze that pins draw mode, pair-list digest, and examined-history digest.",
    )
    parser.add_argument(
        "--colab",
        action="store_true",
        help=(
            "Record the streamed Colab setup: coding-model, Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf, "
            "llama.cpp b12189, streaming, idle timeout 900, total timeout 1800. Implies --complete."
        ),
    )
    parser.add_argument(
        "--examined-history",
        type=Path,
        help=(
            "Optional local examined-pair history. Records examined_history_sha256, "
            "the sha256 of the canonical JSON object. Does not change prompts, "
            "eligibility_rules, model_config, or policy_version. Omit it and the field is absent."
        ),
    )
    parser.add_argument(
        "--pair-list",
        type=Path,
        help=(
            "Optional local explicit pair list. Records draw_mode explicit_pair_list and "
            "the sha256 of the canonical list. Does not change prompts, eligibility_rules, "
            "model_config, or policy_version. Omit it for a seeded-draw manifest."
        ),
    )
    args = parser.parse_args(argv)
    colab = bool(args.colab)
    timeout = args.timeout
    if timeout is None:
        timeout = COLAB_IDLE_TIMEOUT if colab else EXPERIMENT_REQUEST_TIMEOUT
    model = args.model
    if model is None:
        model = COLAB_MODEL_ALIAS if colab else EXPERIMENT_MODEL_NAME
    client = args.client
    if client is None:
        client = "openai" if colab else "xai"
    identity = None
    if args.weights or args.runtime or args.runtime_version or args.model_alias or colab:
        identity = {
            "weights": args.weights or (COLAB_MODEL_IDENTITY["weights"] if colab else ""),
            "runtime": args.runtime or (COLAB_MODEL_IDENTITY["runtime"] if colab else ""),
            "runtime_version": args.runtime_version or (COLAB_MODEL_IDENTITY["runtime_version"] if colab else ""),
            "alias": args.model_alias or (COLAB_MODEL_IDENTITY["alias"] if colab else model),
        }
    stream = bool(args.stream or colab)
    total = args.stream_total_timeout
    if total is None and colab:
        total = COLAB_STREAM_TOTAL_TIMEOUT
    manifest = build_manifest(
        args.source,
        commit=args.commit,
        model=model,
        timeout=timeout,
        pair_list_path=args.pair_list,
        history_path=args.examined_history,
        seed=args.seed,
        stream=stream,
        stream_total_timeout_seconds=total,
        client=client,
        identity=identity,
        complete=bool(args.complete or colab),
        colab=colab,
    )
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
