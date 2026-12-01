# Brief acceptance: structure, loop policy and variants

All checks are mechanical. They read only the brief and the frozen source ledger and print counts and ids, never source text.

## Two separate flags

- `narrative_complete` is the model's own claim: opening beat labelled hook, closing beat labelled payoff, loop in the final beat. Its meaning does not change. A noisy 4B label can make it false on a sound grouping (run 20 did).
- `structural_boundary_valid` is model-free and can fail. It is true when these hard criteria pass: `coverage_complete`, `kept_units_in_exactly_one_beat`, `chronological_order`, `boundary_beats_distinct` (first and last beat do not overlap), `boundary_content_present` (neither holds only heading-like units), `boundary_source_anchored` (earliest kept unit is in the first beat, latest in the last). Use `brief_acceptance.structural_boundary_valid(results)`.

Advisory only, never part of the flag: `boundary_length_balanced` (first and last beat each hold 0.25 to 3.0 times the median beat unit count). The thresholds are design choices, not calibrated on more than run 20.

Positional hook/payoff is never an acceptance criterion: it is true whenever there are two beats, so it proves nothing.

## Loop ending policy

`check_brief(brief, ledger, loop_policy="advisory")`. `advisory` (default) records `loop_ending_is_open` without rejecting. `required` makes it a hard criterion, for an editorial profile that wants a question ending. The policy never rewrites source units, invents a question or changes `narrative_complete`. Books that end on a statement are legitimate, so advisory is the default.

## Late question candidate

`variant_comparison.late_question_candidate` returns the latest unit ending in `?` or the Arabic question mark inside the final third of the ordered kept units, or `None`. It is a text-shape hint, not a claim about the strongest cliffhanger. It feeds the `loop_last_question` A/B variant only.

## A/B variants

`scripts/compare_variants.py CHECKPOINT [--json]` replays stored audit decisions through the host grouping and prints per-variant structure metrics: `host_default`, `structure_open_close`, `loop_last_question`. `run-records/run-020-structure-baseline.json` holds run 20's names, counts and flags and is asserted in CI. Prose checks (term grounding) need a real model run and are not part of the offline replay.

## Reconcile prose grounding and failure records

The real-model reconcile step runs in chunks of `RECONCILE_CHUNK_SIZE` beats. Each beat's prose is checked on the host (`prose_grounding.ungrounded_by_beat`): numbers, capitalised terms and quoted terms in the prose must appear in that beat's own source units. A chunk gets up to `RECONCILE_CHUNK_ATTEMPTS` attempts, with code-authored feedback that lists only the offending words. If the last attempt still fails, the stage stops closed.

The chapter argument is shared context, but a small model copies its terms into beats whose units never mention them. Each chunk prompt therefore carries only the argument sentences whose named terms its own units contain (`prose_grounding.chunk_argument`). The merged output still records the full argument. Run 23 showed the problem: for the four chunks, 3, 11, 6 and 12 argument terms were foreign to the chunk before filtering, 0 after.

A failed producer now writes `stop_reason` (the fixed validator message, never model or source text) or `error_type` into `failed-N.json`, so a failed private run can be diagnosed from its checkpoint.

### Tracked limits of the grounding check

- Terms are matched by substring, so 42 is accepted against 1420 and York against Yorkshire. A whole-token matcher was tried and dropped: each tightening broke another real case (H2O, 42 kg versus 42kg, 37 versus 37.78 in a real beat). Marked by `test_known_limit_substring_matching_accepts_a_number_inside_a_longer_one`.
- The term extractor skips a sentence-initial capitalised word, so an unsupported leading name is not caught by the projection or the final check. A rule for it emptied 2 of 4 chunk arguments on real data.
- Per-beat argument projection (keep a sentence only when every beat in the chunk supports its terms) was tried in run 25 and the reconcile step failed (stop reason: chunk exhausted all attempts). Only chunks 1 and 3 had a changed prompt (argument 1073 to 432 and 648 to 432 characters); chunks 2 and 4 had the same prompt as run 24, which passed. The cause is not proven because the chunk replies were not stored. The chapter keeps the whole-chunk projection that passed run 24; `chunk_argument` still accepts a list of per-beat texts for a later test.
- A failed reconcile chunk now records its number and error type in the stop reason, and the raw
  replies its earlier attempts rejected in `chunk-replies-N.json` (N is the reconcile stage
  attempt) inside the private stage directory only. They are kept whatever ended the chunk:
  invalid reply, missing EOS, provider error, token-receipt failure or owner-check failure. The
  reply that itself failed a receipt or provider check is not one of them, so the file holds the
  earlier rejected replies, not necessarily every response. The rows come from the chunk loop's own
  list, held by the stage, never from the exception object, so nothing a failing producer raises can
  forge or size them. The file is bounded to one row per chunk attempt, each raw value within
  MAX_RAW_BYTES, it is written only for the reconcile stage, and a failure to write it never
  replaces the original error.

