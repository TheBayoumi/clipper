# Fix plan

The order the review agreed, and where each item stands. Stage 1-3 were
requalified against the reconstructed tree at a812ba56; Stage 4 closed at
16fe76b8 with 2 of 2 findings accepted.

Stages 5 to 7 and the closeout come from the reviewed fix order of December 12:
Stage 5 editorial lifecycle terminality (FP-54 -> FP-22, FP-36), Stage 6 artifact
and media binding (12 items), Stage 7 the review gate and push path (FP-14 ->
FP-13 -> FP-12 -> FP-09), then the closeout. That order is the one to follow, not
the finding numbers.

**Stage 4 CLEAR: 0 P1, 0 P2.** FP-44 follows FP-43 numerically, but finding
numbering and implementation order are separate; it is not Stage 4.3, and nothing
here authorises starting it.

### What that CLEAR does and does not mean

The review's own limits, quoted as it stated them, because a CLEAR quoted later
without its caveats is how a limitation becomes a claim:

- "I have not independently inspected or executed commits 16fe76b8 and 7d37e265.
  Acceptance rests on the cumulative behavioural review and reported mutation
  results."
- "The latest test run excludes book shards, so it must not be described as
  full-repository verification."
- "The reconstructed-tree provenance limitation also remains unchanged."

The first of those has since been answered: the book shards have now run (see
below). The other two stand.

| Stage | Item | State |
| --- | --- | --- |
| 1-3 | Contracts as reviewed | Requalified at a812ba56 (0 P1, 0 P2) |
| 4.1 | FP-28 authority attribution | Accepted and closed: pre-root lines refused; authority requires the root call id |
| 4.2 | FP-43 | Closed at 16fe76b8, accepted by the review; Stage 4 CLEAR |
| 4.3 | No recorded entry | FP-43 was the final Stage 4 entry; the review confirms there is no 4.3 |
| 5 | FP-54 -> FP-22; then FP-36 | Not started. Editorial lifecycle terminality, 3 items |

## FP-43's three layers

The reviewer separated the finding into three. All three are now closed.

| Layer | What it must show | State |
| --- | --- | --- |
| Provider error details | remote termination confirmed, repartition permitted | Closed: structured fields, not message text |
| Consumer decision | repartition selected or refused | Closed: `token_aware_repartition` returning None is a refusal; the plan is a selection |
| Persisted execution evidence | the decision is inspectable after the exception and invocation have finished | Closed at 16fe76b8: `DagStore.record_partition_decision` writes both outcomes through `_write_json`; a write that fails raises |

The constraint was explicit: reuse an existing lifecycle or run-evidence
mechanism, do not add a telemetry subsystem. The reviewer chose the run's
evidence path, and the dag store already owns that path for this run: the planner
holds a `DagStore`, and `_write_json` is the atomic writer every other artifact
goes through.

So `DagStore.record_partition_decision(record)` writes
`<root>/partition-decisions/<stage>/<decision id>.json` and nothing else. It
decides nothing: the planner decides, the record says what was decided, and the
writer only persists. Both outcomes are recorded - `selected` with the capacity
details, the replacement ranges and the telemetry; `refused` with the capacity
details and the source span. A write that fails raises, so an unwritable record
fails the plan rather than being a silent success.

## How each item is closed

A finding is closed when three things exist: the behaviour, a test that fails
when the behaviour is removed, and the mutation that proves it - with the test it
fails named in `docs/RECOVERY.md`. A test that has not been seen to fail for the
right reason is not evidence.

Two guards protect the tree itself: `tools/check_no_shadowed_definitions.py`
fails on a scope that binds one name twice, and
`tools/check_repository_integrity.py` fails when a path the manifest expects is
missing or a path appears that the manifest does not name. Both run inside the
suite.

## The rules a proving test has to meet

Read these before writing the proof for the next finding. They came from two of
FP-43's tests being unable to fail, and the review asked for them to be recorded
rather than turned into another guard.

The review asked for these to be recorded after two of FP-43's tests turned out
to be unable to fail: one mocked the enforcement mechanism it was meant to test,
the other could satisfy its negative assertion on a failure unrelated to the
invariant. A test that passes is not evidence until it has been seen to fail
because the invariant was violated, and not merely because something raised.

- Never mock the enforcement mechanism under test. Inject the failure one level
  below it, at the narrowest boundary that still exercises the real code.
- Establish valid surrounding inputs and a positive control, so a failure cannot
  come from malformed evidence.
- Demonstrate that removing the intended protection kills the named regression,
  and that the mutation applied at all.
- A run whose output was cut short is not a pass. Confirm the run reached its own
  summary or produced its report file before reading it as green.

## The book gate

The book tests are 129 files plus `tests/test_book_modal_cpu_launcher.py`. They
need the `niche-models` extra installed (`torch`, `transformers`, `accelerate`,
`soundfile`, `kokoro`); without it they fail on import, which is what a missing
environment looks like, not a code defect.

Run on the reconstructed tree at 0d38177e with those installed:
3939 tests passed, 0 failed, 10 skipped, plus the known pre-existing failure in
`tests/test_book_modal_cpu_launcher.py::test_real_child_cli_proves_source_pin_before_remote_compaction`,
which reproduces at the Stage 0 tip.
