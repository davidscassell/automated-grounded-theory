# Experiment exp-axial-w1

Status: opt-in. Package `policy_version` is `0.9.45`. The default axial planner, the default call ceilings (8 calls and 24,000 tokens), focused rereading, `pattern_min_cases` (2), and `one_document_one_respondent` (off) are unchanged. No LLM judge is added. This experiment does not call a model by itself. The caller passes the model. A test uses a fake.

`exp_axial_w1` is the entry point. `axial_code` does not select this draw unless that entry point passes `experiment`.

## Draw

The draw uses the same category universe as axial pair planning. When a finished focused selection limits later stages to raised codes, both classes are drawn from those codes only. The codebook may be the list `load_focused_export` returns. A list is not treated as empty. `pair_universe` is `n * (n - 1) / 2` for that n. The sample is `random.Random(seed)` over each class. The default seed is 4401. The executed round is a direct seeded draw of the scope that fits the caps. It is not a prefix of the 16+8 sample. If either class has fewer pairs that meet its rule, the run stops and names the shortfall. It does not take pairs from the other class.

## History and reuse

The examined-pair file is a local path the caller passes. The package does not write that file and it is not part of the repository. Prior outcomes in that file are an exclusion list. A stored proposal is applied only when its request fingerprint and its policy fingerprint both match. The request fingerprint covers the evidence payload, the model, and the passage set. The policy fingerprint covers the model and every prompt, including review. A match keeps every relationship on the stored proposal. A mismatch is recorded on the reuse ledger and the pair is sent. Prior spend is `historical_expenditure`. It is not added to this run. `new_spend.calls` counts calls sent, not pairs.

## Allowances

Proposals, quote-copy retries, counterexamples, relation review, and saturation review each have their own allowance. Calls are not moved between them. Retries are a shared pool of 6, not one retry per proposal. The package limiter uses `provider_max_attempts` 1. The OpenAI/xAI client inside the chat model has `max_retries` forced to 0, and that value is read back from the transport client. The same client timeout is set to 300 seconds, the frozen value. The run refuses to start when the transport retry count is not 0. Quote-copy retries draw from the retry allowance and do not consume a proposal slot. A selected pair that was never sent is `budget_blocked`, not `parse_failed`. Schema repairs have their own allowance and are not counted against proposals. When that allowance is exhausted the repair is not sent and the pair is `failed` with reason `schema_repair_allowance_exhausted`. Any provider or transport failure, including HTTP 400, 500, 502, 503, and 429, a timeout, and a connection error, settles the reserved attempt as `failed` with spend `unknown/possible`, keeps the reservation as possible spend, leaves provider usage null, persists the ledger, and returns `incomplete`. The reason names the status code or the error type. No retry is added. The kill guard counts that possible spend. A resume restores the attempt. A proposal-stage stop continues the remaining proposals and then builds a new relation-review plan. A relation-review stop sends the unreviewed rows. The run is not `completed` while rows are unreviewed. After a resume finishes, `stop` is the final state and `provider_error_history` keeps the error. The model fingerprint includes temperature 0 and seed 4401, the values the requests send. A caller temperature other than 0 is replaced and recorded as `temperature_override`. A proposal that failed with a provider error is not sent again; it stays `failed` / `provider_error_<code>`. The other pairs continue. A counterexample-stage error keeps the relation reviews already stored and sends only the counterexamples that were not sent, inside the allowance. `metrics.overall.unknown_possible_dollars` is only the unknown part. `new_spend.possible_dollars` is total exposure, settled spend included. A run that stops on the kill guard or the hard cap is `incomplete` with that reason. A structured reply the provider rejects inside the call (invalid JSON, a blank statement, or a length cutoff) is a parse failure: the attempt is settled with provider usage when the response has it, otherwise as possible spend, and schema repair runs inside the repair allowance. Quote-copy retries and schema repairs go through the accounted pool, one reservation each, before the call is sent. For this experiment the coding ceiling is 36 calls and 216,000 input tokens. It bounds proposals, retries, and counterexamples. Relation review is not under that ceiling. Its allowance is one call per row. The package defaults stay 8 and 24,000. Worst case is one proposal per pair, 6 retries, one counterexample per row, one relation-review call per row, and 1 saturation-review call. A counterexample that does not fit the coding ceiling is `required_but_blocked`. The run does not finish with a row left unreviewed. The 8+4 workload is 36 coding calls and 216,000 coding input tokens, including 6 schema repairs, inside that ceiling. The 49-call and 294,000-input-token total for 8+4 includes those repairs, relation review, and saturation, so it is larger than the coding-only ceiling on purpose. The worst case is $0.483707, under the $0.55 kill guard. Core selection is not part of that total.

## Lexical eligibility

The rule is `lexical_cross_case_v1`. A lexical pair is eligible when it is absent from the examined-pair history and `classify_pair_evidence` places it in `lexical_cross_case`: a passage whose respondent is not an endpoint case contains at least two distinctive stems of each endpoint. `pattern_min_cases` does not admit or exclude that class. It still decides whether a finished relationship is downstream-eligible. If fewer than 8 pairs meet the rule, the run stops and reports the shortfall. It does not take pairs from the same-respondent class to fill the gap.

## Preflight

Prices are the frozen model config: $1.25 per million input tokens and $2.50 per million output tokens. Each call's input is the 6,000-token request cap. Each call's output is that stage's max output, the character heuristic of one response whose quotes, statements, and rationales are at the 800-character cap. Output dollars are part of the total.

The 16+8 worst case does not fit. Coding calls that can be sent are 36 (24 proposals, 6 retries, and 6 of the 24 required counterexamples). The other 18 counterexamples are `required_but_blocked`. Relation review is 24 calls. With saturation, that is 61 sent calls, 366,000 input tokens, 55,567 output tokens, and $0.596417. That is under the $0.60 hard cap and over the counterexample fit, so the draw still shrinks.

The hard cap is $0.60. The kill guard is $0.55. Both apply before every billable attempt, including a schema repair. The reservation is that stage's ceiling: the 6,000-token input cap, or the request estimate when that is larger, plus the stage's maximum output. A reservation is not expenditure. Settled usage above the ceiling is `reservation_overshoot` and is included in later guard checks. An estimate is not provider usage. Known input and output tokens are settled after the call. A timeout counts as that reservation's possible spend and leaves measured dollars null. Usage the provider did not report stays null. The attempt ledger records the attempt id, stage, payload fingerprint, status, estimated input, output allowance, provider usage, reservation, and settlement. The draw shrinks by 4 pairs until the worst case fits. The scope that fits is 8 same-respondent pairs and 4 lexical pairs: 12 proposals, 6 retries, 12 counterexamples, 6 schema repairs, 12 relation reviews, and 1 saturation review. That is 49 calls, 294,000 input tokens, 46,483 output tokens, and $0.483707. That is under the $0.55 kill guard. The preflight adds `kill_guard` when a workload would not be. No counterexample is `required_but_blocked`. There is no core line. The 16+8 draw is over the kill guard as well as the counterexample fit.

A run with nothing to send returns `preflight_blocked` or `no_work`, with the reason and zero calls. It does not return `completed`. A restart restores spending and unresolved reservations from the ledger and does not reset the stage allowances. A resumed result is not charged as a new attempt.

## Core

Core selection is disabled for this experiment. The report records `status` `not_requested` and `reason` `evaluated separately`. There is no core call, no core reservation, and no core preflight line. A difference in relationship content does not start core selection.

## Pair coverage

Every selected pair has one terminal status and a reason: `attempted`, `successfully_examined`, `empty_response` (`nothing_to_propose`), `failed` (`parse_failed`, `parse_failed_after_schema_repair`, `schema_repair_allowance_exhausted`, or `provider_error_<code>`), or `budget_blocked` (the guard reason). A pair skipped because the run stopped on a provider error is `provider_stopped` with that error as the reason, not `budget_blocked`. `new_pairs_examined` counts `successfully_examined` only. A pair that returned no relationship used to be omitted from that count, which is why a 12-pair round could be reported as 11 examined. The missing pair now keeps its own status.

## Saturation

The planned saturation review is executed, or the report says it was `not_applicable` or `blocked` and gives the reason. A missing saturation record is not a completed review.

## Metrics

Each figure is null when it was not computed. The report breaks these out for same-respondent pairs, lexical pairs, and the round:

- new pairs actually examined (`successfully_examined`)
- grounded assertions: an anchored, validated quote that meets the evidence-tier rules, judged without the reviewer's decision and separately from `downstream_eligible`
- reviewer accepted, reviewer rejected, and `downstream_eligible` counts, kept apart. `relation_review.left_proposed` counts rows the reviewer left `proposed`, overall and per class. That count is not part of accepted or rejected. The dry-run stub leaves tier 1 proposed, accepts tier 2 only when both endpoints are anchored, and rejects any other tier 2 row. Tier 0 is rejected. Tier 3 and above stay proposed, and the stub never sets verified. A boolean tier is not a tier. The choice does not depend on a seed. `proposed` is not rewritten.
- supporting cases, and additional supporting cases that quote both endpoints and are not the cited case. Identity is the respondent, otherwise the document, taken from the cited passage itself. A case that shares that identity is excluded even when none of its passages is the cited one
- eligibility failures by specific reason (`tier_below_min_cases`, `disputed`, `not_accepted`, `no_anchored_quote`, and other named blocks). `accepted` and `ineligible` are not failure reasons
- counterexample calls, returned assessments, and relevant assessments; relevance is null only when no assessment was returned
- input tokens, output tokens, and dollars from the attempt ledger, by class, with calls that have no single class in `unattributed`. Per-class figures plus unattributed equal the overall ledger totals. Elapsed seconds stay on the overall row.

## Candidate manifest

`python scripts/exp_axial_w1_manifest.py --out /tmp/exp-axial-w1-candidate.json` writes a versioned candidate manifest pinned to `git rev-parse HEAD` in this package repository. `model_config` is the same object the run hashes: the configured model (`--model`, default `grok-4.20-0309-non-reasoning`), `sdk_max_retries` 0, and `--timeout` (default 300). `--source` can add an export manifest from a local file. Do not commit that file, the study export, or Muse ids. The offline gate fixture stays `tests/fixtures/exp_axial_w1_freeze.json`. Merging does not refresh it.

## Startup

The run refuses to start when the commit, the export manifest, the model config, the prompts, or the eligibility rules differ from the frozen fingerprints. The manifest uses the axial evidence hash, so a list codebook is read as codes rather than as an empty mapping. Prompts include proposal, counterexample, memo, storyline, and review. The commit is `git rev-parse HEAD` in this package's repository, not the process working directory.
