# Design notes

Package `policy_version` is `0.9.47`. This index says which notes describe the package now and which notes are the record of an earlier version. A historical note can disagree with the code. The code, the README, and the current notes below win. A count of every item reviewed, including 355 of 355, and a passing synthetic fixture establish processing coverage only. They do not establish that a selection is valid.

Axial coding, selective coding, and theoretical sampling are experimental. No study adjudication file is included. The discovery example is synthetic. Live evaluation runs through v31, on package 0.9.9, did not measure analytic accuracy.

## Current

| Note | What it describes now |
| --- | --- |
| [../README.md](../README.md) | The pipeline, the defaults, the evidence tiers, quiet rounds, timeouts, and gate scoring. |
| [methodology.md](methodology.md) | How the open-coding default maps onto the sources already named there. |
| [design.md](design.md) | The open-coding engineering design, plus a version log through `0.9.47`. The early sections are the 0.6 run. |
| [design-relationship-tiers.md](design-relationship-tiers.md) | Evidence tiers. `pattern_min_cases` is 2. Tier labels are `category_evidence`, `hypothesis`, `pattern_supported`, `attribution`, and `verified`. |
| [design-negative-cases-092.md](design-negative-cases-092.md) | Negative-case search at respondent level, and a core that needs tier 2. Later search corrections are in the 0.9.3 review note. |
| [design-gate-evaluation.md](design-gate-evaluation.md) | `export_gate_relationships`, `load_adjudications`, and `score_gate_adjudications`, including `downstream_precision` and `downstream_withheld_supported_recall`. |
| [design-discovery-evaluation.md](design-discovery-evaluation.md) | `load_discovery_file`, `freeze_discovery_set`, and `score_discovery`. Recall, precision, distortion, and gate false negatives for a frozen human discovery file. |
| [design-sampling-0900.md](design-sampling-0900.md) | The sampling graph. Later sections through 0.9.18 are part of the current behavior. 0.9.23 does not change that graph. |
| [focused-evaluation.md](focused-evaluation.md) | The offline focused comparison and its live-cost estimate. It does not call an API. |
| [design-review-fixes-0940.md](design-review-fixes-0940.md) | Selection response hashes name flipped codes. Axial planning warns when pair coverage is low. Counterexample evidence is shortened to the request cap or its calls return to proposals. Multi-document pairs are planned first. A copied statement is retried once. Raised-code document reach, reread-queue coverage, and a reconciling relationship funnel are recorded. Core selection is unchanged. |
| [design-review-fixes-0943.md](design-review-fixes-0943.md) | Every multi-document pair is examined or budget-blocked before a single-document pair or a counterexample. A reviewer-rejected row is not a counterexample target. Usage lists every stage, including core, and is partial when a call is missing. Retries are counted. A restated quote stays invalid. Quote-scope flags keep a cause. Review history records its stage. |
| [design-review-fixes-0944.md](design-review-fixes-0944.md) | Stage usage separates proposal, retry, counterexample, relation review, saturation review, and core selection. A coding subtotal is not counted twice. A core on one eligible relationship is provisional. Returned paradigm roles are kept. Empty acceptance reasons stay empty. Unused allowances are reported and do not imply spare capacity. Pair assertions stay separate. The core final assessment consumes the call allowance. Quote anchoring stays an offline check. |
| [design-review-fixes-0947.md](design-review-fixes-0947.md) | A quote that does not sit in the cited passage is not downstream eligible. The block is `quotes_not_in_cited_passage`. Tier 2 and reviewer acceptance do not clear it. Selective scoring does not count the row as graph support. |
| [exp-axial-w1.md](exp-axial-w1.md) | Opt-in experiment. The requested draw is 16 unexamined same-respondent single-document pairs and 8 unexamined lexical pairs. The scope that fits the kill guard is 8+4: 49 worst-case calls and $0.483707 notional with no completion cap, or $0.535518 when relation review reserves a 2048-token completion cap. A finished round is `completed` on the report and the checkpoint. Unsearched counterexample candidates are stop `counterexample_budget`. A coding ceiling is `budget_limited`. A dollar guard is `incomplete`. The 16+8 draw is flagged by the kill guard. Separate stage allowances, a 36-call and 216,000-token coding ceiling for that run only, a $0.60 preflight, and core recorded as not requested. Defaults stay unchanged. |

## Historical

These notes stay so a reader can see what a version changed. They are not the current contract. `design-review-fixes-*` through 0.9.42 are in this list. `design-review-fixes-0946.md` records the comparison command. `design-review-fixes-0947.md` is the current review note, listed above. `design-review-fixes-0944.md` and `design-review-fixes-0943.md` stay above as well: their accounting and examination order are still the package behavior.

| Note | Version it records |
| --- | --- |
| [design-later-stages.md](design-later-stages.md) | Literature design written against 0.6.16. The opening paragraph says what 0.9.13 implemented. |
| [design-axial-0800.md](design-axial-0800.md) | Axial and selective slice through 0.8.7, with pointers forward. |
| [design-review-fixes-093.md](design-review-fixes-093.md) | 0.9.3 |
| [design-review-fixes-094.md](design-review-fixes-094.md) | 0.9.4 |
| [design-review-fixes-095.md](design-review-fixes-095.md) | 0.9.5 |
| [design-review-fixes-096.md](design-review-fixes-096.md) | 0.9.6 |
| [design-review-fixes-097.md](design-review-fixes-097.md) | 0.9.7 |
| [design-review-fixes-098.md](design-review-fixes-098.md) | 0.9.8 |
| [design-review-fixes-099.md](design-review-fixes-099.md) | 0.9.9 |
| [design-review-fixes-0910.md](design-review-fixes-0910.md) | 0.9.10 |
| [design-review-fixes-0911.md](design-review-fixes-0911.md) | 0.9.11 |
| [design-review-fixes-0912.md](design-review-fixes-0912.md) | 0.9.12 |
| [design-review-fixes-0913.md](design-review-fixes-0913.md) | 0.9.13. Its downstream-rate sentence is the formula that version shipped. 0.9.14 replaces that denominator. |
| [design-review-fixes-0914.md](design-review-fixes-0914.md) | 0.9.14. The coverage split and `min_documents` check still stand. |
| [design-review-fixes-0915.md](design-review-fixes-0915.md) | 0.9.15. The statement contract, eligibility rule, and reread report still stand. 0.9.16 changes the editable-install check, mixed batches, and the sampling step limit. |
| [design-review-fixes-0916.md](design-review-fixes-0916.md) | 0.9.16. The editable-install check, reviewer role, and timeout wording still stand. 0.9.17 changes oversized rereads, mixed-batch salvage, expenditure coverage, and the validation basis. |
| [design-review-fixes-0917.md](design-review-fixes-0917.md) | 0.9.17. The oversized-reread visit, mixed-batch salvage, and validation basis still stand. 0.9.18 counts a timed-out reread or reread repair as unknown usage. |
| [design-review-fixes-0918.md](design-review-fixes-0918.md) | 0.9.18. Timed-out rereads stay in expenditure coverage. 0.9.19 separates participant attribution from analyst memos and fingerprints axial evidence. |
| [design-review-fixes-0919.md](design-review-fixes-0919.md) | 0.9.19. Participant attribution stays on a quote, and axial resume fingerprints definitions, segments, and case identity. 0.9.20 checks the relationship the quote states, splits claim components, and fingerprints selective inputs. |
| [design-review-fixes-0920.md](design-review-fixes-0920.md) | 0.9.20. Quote validation, claim components, the selective fingerprint, and axial exploration stay as shipped. 0.9.21 adds a frozen discovery evaluation beside gate scoring. |
| [design-review-fixes-0921.md](design-review-fixes-0921.md) | 0.9.21. The frozen discovery evaluation stays beside gate scoring. 0.9.22 separates completed axial examinations from unsent pairs and tightens discovery scoring. |
| [design-review-fixes-0922.md](design-review-fixes-0922.md) | 0.9.22. Completed axial examinations, the closed quote pattern, and discovery-eval-2 stay as shipped. 0.9.23 keeps proposal reviews off structural recall and binds claim reviews to the statement. |
| [design-review-fixes-0923.md](design-review-fixes-0923.md) | 0.9.23. Discovery matching, claim binding, and the attribution fail-closed rule stay as shipped. 0.9.24 chunks decision-review requests that do not fit the per-request budget. |
| [design-review-fixes-0924.md](design-review-fixes-0924.md) | 0.9.24. Decision-review requests are chunked to the per-request budget. 0.9.25 withholds an incomplete selection or core choice instead of applying the partial set. |
| [design-review-fixes-0925.md](design-review-fixes-0925.md) | 0.9.25. An incomplete selection or core choice is withheld. 0.9.26 reverses the shared-quote drop: an identical span is an inspect flag, not a disqualification. |
| [design-review-fixes-0926.md](design-review-fixes-0926.md) | 0.9.26. Shared spans count, frequency qualifiers are qualified, and an oversized selection item can be recovered. 0.9.27 exports the raised ids and stops a selection that cannot fit the call allowance. |
| [design-review-fixes-0927.md](design-review-fixes-0927.md) | 0.9.27. Focused exports carry the raised ids. Unreviewed endpoints stay exploratory. One primary cause partitioned the withheld rows. `if` governs the link. The reviewer decision is recorded. A selection that cannot fit the call allowance stops before the first request. 0.9.28 separates ineligible rows from accepted downstream results, limits a complete selection to raised codes, and gives each decision step its own call ceiling. |
| [design-review-fixes-0928.md](design-review-fixes-0928.md) | 0.9.28. Ineligible rows stay out of the accepted-downstream count. Each decision step has its own call ceiling. 0.9.29 keeps every row's evidence on a duplicate merge, limits discourse asides to an exact hedge list, and budgets cross-chunk consolidation. |
| [design-review-fixes-0929.md](design-review-fixes-0929.md) | 0.9.29. Duplicate merges keep every row's evidence. Discourse asides were an exact closed list. Consolidation was attempted, skipped, or completed. 0.9.30 keeps only unambiguous hedges, leaves a failed consolidation open, and reserves consolidation separately from later steps. |
| [design-review-fixes-0930.md](design-review-fixes-0930.md) | 0.9.30. Unambiguous hedges, a failed consolidation left open, and a separate consolidation reserve. 0.9.31 keeps condition scope on the relationship and requires every consolidation candidate to be accounted for. |
| [design-review-fixes-0931.md](design-review-fixes-0931.md) | 0.9.31. Condition scope stays on the relationship, and consolidation accounts for every candidate. 0.9.32 gives each decision step its own token allowance, counts respondents, and estimates the reread after selection. |
| [design-review-fixes-0932.md](design-review-fixes-0932.md) | 0.9.32. Each decision step has its own token allowance, supporting cases are respondents, and the reread is estimated after selection. 0.9.33 packs reread requests, compares every core candidate in one request, keeps a recorded condition on the presented statement, labels the per-step allowances, and names the case-identity source. |
| [design-review-fixes-0933.md](design-review-fixes-0933.md) | 0.9.33. Reread requests are packed to the 6000 cap. Core selection compared every eligible candidate in one request or withheld the set. A recorded condition stayed on the presented statement. 0.9.34 replaces that core withhold with a deterministic tournament. |
| [design-review-fixes-0934.md](design-review-fixes-0934.md) | 0.9.34. Core selection is a deterministic tournament. A full-clause condition is kept, and a bare pronoun is incomplete. Unreviewed and incomplete rows are not eligible. 0.9.35 keeps only a validated final decision as the core, and an observed conditional pattern stays eligible. |
| [design-review-fixes-0935.md](design-review-fixes-0935.md) | 0.9.35. A validated final decision set the core, and an opening abstention ended the tournament. 0.9.36 continues the other matches after an opening abstention. Examining 12 of 55 candidates means selection stopped early. It does not mean that no core exists. |
| [design-review-fixes-0936.md](design-review-fixes-0936.md) | 0.9.36. An opening abstention ends that match, and the other matches continue. A sole survivor still needs a final assessment. The outcome is `core_selected`, `no_core_supported`, or `selection_unresolved`. 0.9.37 gives core selection its own allowance, prices the bracket before the first match, and reuses validated matches on resume. |
| [design-review-fixes-0937.md](design-review-fixes-0937.md) | 0.9.37. Core selection has its own allowance, the bracket is priced before the first match, and a validated match is reused on resume. 0.9.38 clears an inherited stop that the current bracket no longer produces, and it does not count a failed call as a compared seat. |
| [design-review-fixes-0938.md](design-review-fixes-0938.md) | 0.9.38. An inherited core stop is derived again, and an unfingerprinted match keeps its chunk. 0.9.39 counts only loaded matches as reused and closes core usage at the end of the run. |
| [design-review-fixes-0939.md](design-review-fixes-0939.md) | 0.9.39. Loaded matches keep a provenance label, and core usage closes at the end of the run. 0.9.40 records upstream evidence: flipped selection codes and their analytic consequences, plausible versus unexamined pair denominators, an exploration share of 0.25, counterexample requests whose adequacy stays unassessed, and a relationship funnel that keeps reviewer rejection apart from case coverage. |
| [design-review-fixes-0940.md](design-review-fixes-0940.md) | 0.9.40. Upstream evidence, pair denominators, and the first relationship funnel. 0.9.41 fits retries inside the call allowance, reserves counterexample tokens, gives every multi-document pair a status, and fails funnel reconciliation when the ids disagree. |
| [design-review-fixes-0941.md](design-review-fixes-0941.md) | 0.9.41. Retries and counterexample tokens stay inside the existing allowances. 0.9.42 slims the counterexample request, consolidates identical assertions before review, and reconciles raw proposal ids. |
| [design-review-fixes-0942.md](design-review-fixes-0942.md) | 0.9.42. The counterexample request is the claim, definitions, passage context, and provenance. Identical assertions are consolidated before review. 0.9.43 examines every multi-document pair before a single-document pair or a counterexample, and it keeps usage, retries, and quote-scope causes in the export. |
| [design-review-fixes-0946.md](design-review-fixes-0946.md) | 0.9.46. The headline relevance count requires `valid_test`. 0.9.47 blocks a quote that does not sit in the cited passage. |

`design-review-fixes-0942.md` records the 0.9.42 request shape. `design-review-fixes-0943.md` records the 0.9.43 examination order. `design-review-fixes-0944.md` records the 0.9.44 accounting. `design-review-fixes-0946.md` records the 0.9.46 comparison command. `design-review-fixes-0947.md` is the current review note.

## Defaults the tests check

These match the function defaults. `pattern_min_cases` is 2. `max_axial_review_calls` is 8. `max_axial_review_tokens` is 24000. `axial_token_budget` is 6000. `sampling_token_budget` is 6000. `max_sampling_review_tokens` is 24000. `max_sampling_review_calls` is 4. `quiet_rounds` is 2.
