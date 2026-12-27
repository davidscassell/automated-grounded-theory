#!/usr/bin/env python3
"""Write a complete exp-axial-w1 freeze pinned to this checkout.

The fingerprint scheme matches a startup fingerprint: JSON with
``ensure_ascii=False``, ``sort_keys=True``, ``separators=(",", ":")``,
``default=str``, then sha256. The commit is ``git rev-parse HEAD`` of this
package repository, not the process working directory.

A newly written manifest is a complete structured freeze. It needs
``--source`` and ``--examined-history``. ``--pair-list`` is optional: omit it
for a seeded draw. ``--seed`` defaults to 4401 and is part of ``model_config``.
Do not commit a study export, the history file, or Muse ids.

``--colab`` records the streamed Colab setup: alias ``coding-model``, declared
identity for ``Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf`` and llama.cpp
``b12189``, streaming, idle timeout 900, total timeout 1800, ``max_tokens``
2048, and the launcher overlay (``endpoint``, ``price_mode``,
``real_spend_usd``). ``--endpoint-base-url`` is required and is stored as
``scheme://host/path``. This script does not hard-code a host. The declared
identity is not a probe of the server's weights.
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
    COLAB_EXTRA_BODY,
    COLAB_IDLE_TIMEOUT,
    COLAB_MAX_TOKENS,
    COLAB_MODEL_ALIAS,
    COLAB_MODEL_IDENTITY,
    COLAB_PRICE_MODE,
    COLAB_REAL_SPEND_USD,
    COLAB_SERVER_LABEL,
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
    RUNTIME_PROFILE_COLAB,
    _all_prompts,
    _git_commit,
    _sha,
    apply_experiment_sampling,
    build_experiment_model,
    configured_timeout,
    experiment_model_config,
    load_examined_history,
    normalize_colab_runtime_overlay,
    parse_explicit_pair_list,
    reduce_scope,
    startup_fingerprint,
    transport_sdk_retries,
)
from automated_grounded_theory.backends import describe_model
from automated_grounded_theory.records import POLICY_VERSION
from automated_grounded_theory.relationship_tiers import PATTERN_MIN_CASES

CANDIDATE_MANIFEST_VERSION = CANDIDATE_MANIFEST_VERSION_COMPLETE


def _complete_fingerprints(
    *,
    commit: str,
    export_manifest: str,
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
    complete: bool = True,
    colab: bool = False,
    max_tokens: int | None = None,
    colab_overlay: dict | None = None,
) -> dict:
    if colab:
        complete = True
        stream = True
        client = "openai"
        model = COLAB_MODEL_ALIAS
        if max_tokens is None:
            max_tokens = COLAB_MAX_TOKENS
        identity = dict(COLAB_MODEL_IDENTITY if identity is None else identity)
        if colab_overlay is None:
            raise SystemExit("--colab needs --endpoint-base-url. This script does not hard-code a host.")
    if source_path is None:
        raise SystemExit("A complete freeze needs --source so export_manifest is pinned.")
    if history_path is None:
        raise SystemExit("A complete freeze needs --examined-history so that file is pinned.")
    if colab and not identity:
        raise SystemExit("--colab needs a declared model identity.")
    pinned = _git_commit() if commit is None else str(commit)
    overlay = normalize_colab_runtime_overlay(colab_overlay) if colab_overlay is not None else None
    client_obj = build_experiment_model(
        model,
        timeout=float(timeout),
        stream=bool(stream),
        stream_total_timeout_seconds=stream_total_timeout_seconds,
        client=client,
        identity=identity,
        max_tokens=max_tokens,
        colab_overlay=overlay,
    )
    recorded_timeout = configured_timeout(client_obj, float(timeout))
    apply_experiment_sampling(client_obj, seed=int(seed))
    model_config = _sha(experiment_model_config(client_obj, timeout=recorded_timeout, seed=int(seed)))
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
    try:
        loaded = load_examined_history(history_path)
    except AxialError as exc:
        raise SystemExit(str(exc)) from exc
    history_digest = loaded["sha256"]
    draw_mode = DRAW_MODE_SEEDED
    pair_digest = None
    pair_name = None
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
        pair_name = pair_list_path.name
    manifest = {
        "candidate_manifest_version": CANDIDATE_MANIFEST_VERSION_COMPLETE,
        "freeze_kind": FREEZE_KIND_COMPLETE,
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
        "prompts": current["prompts"],
        "eligibility_rules": current["eligibility_rules"],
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
        "export_manifest": current["export_manifest"],
        "model_config": current["model_config"],
        "temperature": 0.0,
        "seed": int(seed),
        "source_name": source_path.name,
        "examined_history_sha256": history_digest,
        "examined_history_name": history_path.name,
        "draw_mode": draw_mode,
        "pair_list_sha256": pair_digest,
        "note": (
            "Complete structured freeze pinned to the package repository HEAD. "
            "model_config uses the configured model, sdk_max_retries 0, the request timeout, "
            "the seed, streaming when recorded, and the Colab overlay when --colab is set. "
            "--seed defaults to 4401. Declared model identity is not a probe of server weights. "
            "Do not commit a study export, the history file, or Muse ids."
        ),
    }
    if stream:
        recorded_total = experiment_model_config(client_obj, timeout=recorded_timeout, seed=int(seed)).get(
            "stream_total_timeout_seconds"
        )
        manifest["stream_total_timeout_seconds"] = recorded_total
        manifest["stream_options"] = {"include_usage": True}
    if max_tokens is not None:
        manifest["max_tokens"] = int(max_tokens)
    if identity:
        manifest["model_identity"] = dict(identity)
        manifest["model_identity_note"] = (
            "Declared by the caller. This is not a verification of the weights the server loaded."
        )
    if overlay is not None:
        manifest["runtime_profile"] = RUNTIME_PROFILE_COLAB
        manifest["colab_runtime"] = overlay
        manifest["price_mode"] = overlay["price_mode"]
        manifest["real_spend_usd"] = overlay["real_spend_usd"]
    if pair_name is not None:
        manifest["pair_list_name"] = pair_name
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
    del complete
    return manifest


def _refuse_conflict(flag: str, given, expected) -> None:
    if given is None:
        return
    if given != expected:
        raise SystemExit(
            f"--colab records {flag} {expected!r}. Explicit {flag} {given!r} conflicts and is refused."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the manifest here. The default is stdout.")
    parser.add_argument("--source", type=Path, help="Local export JSON. Required. Do not commit it or the manifest.")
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
    parser.add_argument("--max-tokens", type=int, default=None, help="Completion cap recorded on the client. --colab defaults to 2048.")
    parser.add_argument("--weights", help="Declared weights file recorded in model_identity.")
    parser.add_argument("--runtime", help="Declared runtime recorded in model_identity, for example llama.cpp.")
    parser.add_argument("--runtime-version", help="Declared runtime version recorded in model_identity, for example b12189.")
    parser.add_argument("--model-alias", help="Declared alias recorded in model_identity, for example coding-model.")
    parser.add_argument(
        "--endpoint-base-url",
        help="Caller-supplied Colab endpoint, stored as scheme://host/path. Required with --colab. Not hard-coded.",
    )
    parser.add_argument(
        "--extra-header-name",
        action="append",
        default=[],
        help="Header name recorded on the Colab endpoint overlay. Repeatable. Values are not stored.",
    )
    parser.add_argument(
        "--price-mode",
        choices=("notional", "zero"),
        default=None,
        help="Colab price mode. --colab defaults to notional.",
    )
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Write a complete structured freeze. Newly written manifests are complete even without this flag.",
    )
    parser.add_argument(
        "--colab",
        action="store_true",
        help=(
            "Record the streamed Colab setup: coding-model, declared GGUF identity, "
            "llama.cpp b12189, streaming, idle timeout 900, total timeout 1800, max_tokens 2048. "
            "Needs --source, --examined-history, and --endpoint-base-url. --pair-list is optional."
        ),
    )
    parser.add_argument(
        "--examined-history",
        type=Path,
        help="Local examined-pair history. Required. Records examined_history_sha256.",
    )
    parser.add_argument(
        "--pair-list",
        type=Path,
        help=(
            "Optional local explicit pair list. Records draw_mode explicit_pair_list and "
            "the sha256 of the canonical list. Omit it for a seeded-draw freeze."
        ),
    )
    args = parser.parse_args(argv)
    colab = bool(args.colab)
    if colab:
        _refuse_conflict("--timeout", args.timeout, COLAB_IDLE_TIMEOUT)
        _refuse_conflict("--model", args.model, COLAB_MODEL_ALIAS)
        _refuse_conflict("--client", args.client, "openai")
        _refuse_conflict("--stream-total-timeout", args.stream_total_timeout, COLAB_STREAM_TOTAL_TIMEOUT)
        _refuse_conflict("--max-tokens", args.max_tokens, COLAB_MAX_TOKENS)
        if args.stream is False and "--stream" in (argv or sys.argv[1:]):
            pass
    timeout = args.timeout
    if timeout is None:
        timeout = COLAB_IDLE_TIMEOUT if colab else EXPERIMENT_REQUEST_TIMEOUT
    model = args.model
    if model is None:
        model = COLAB_MODEL_ALIAS if colab else EXPERIMENT_MODEL_NAME
    client = args.client
    if client is None:
        client = "openai" if colab else "xai"
    max_tokens = args.max_tokens
    if max_tokens is None and colab:
        max_tokens = COLAB_MAX_TOKENS
    identity = None
    if args.weights or args.runtime or args.runtime_version or args.model_alias or colab:
        identity = {
            "weights": args.weights or (COLAB_MODEL_IDENTITY["weights"] if colab else ""),
            "runtime": args.runtime or (COLAB_MODEL_IDENTITY["runtime"] if colab else ""),
            "runtime_version": args.runtime_version or (COLAB_MODEL_IDENTITY["runtime_version"] if colab else ""),
            "alias": args.model_alias or (COLAB_MODEL_IDENTITY["alias"] if colab else model),
        }
        if colab:
            for key, flag, expected in (
                ("weights", "--weights", COLAB_MODEL_IDENTITY["weights"]),
                ("runtime", "--runtime", COLAB_MODEL_IDENTITY["runtime"]),
                ("runtime_version", "--runtime-version", COLAB_MODEL_IDENTITY["runtime_version"]),
                ("alias", "--model-alias", COLAB_MODEL_IDENTITY["alias"]),
            ):
                given = {"weights": args.weights, "runtime": args.runtime, "runtime_version": args.runtime_version, "alias": args.model_alias}[key]
                _refuse_conflict(flag, given, expected)
    stream = bool(args.stream or colab)
    total = args.stream_total_timeout
    if total is None and colab:
        total = COLAB_STREAM_TOTAL_TIMEOUT
    overlay = None
    if colab or args.endpoint_base_url:
        if not args.endpoint_base_url:
            raise SystemExit("--colab needs --endpoint-base-url. This script does not hard-code a host.")
        overlay = {
            "endpoint": {
                "base_url": args.endpoint_base_url,
                "extra_header_names": list(args.extra_header_name or []),
                "extra_body": dict(COLAB_EXTRA_BODY),
                "server": COLAB_SERVER_LABEL,
            },
            "price_mode": args.price_mode or COLAB_PRICE_MODE,
            "real_spend_usd": COLAB_REAL_SPEND_USD,
        }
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
        complete=True,
        colab=colab,
        max_tokens=max_tokens,
        colab_overlay=overlay,
    )
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
