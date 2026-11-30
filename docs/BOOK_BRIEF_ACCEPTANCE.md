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
