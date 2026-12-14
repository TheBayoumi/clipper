# Fix plan

The order the review agreed, and where each item stands. Stage 1-3 were
requalified against the reconstructed tree at a812ba56; Stage 4 continues from
4.1.

| Stage | Item | State |
| --- | --- | --- |
| 1-3 | Contracts as reviewed | Requalified at a812ba56 (0 P1, 0 P2) |
| 4.1 | FP-28 authority attribution | Accepted and closed: pre-root lines refused; authority requires the root call id |
| 4.2 | FP-43 | All three layers closed at 16fe76b8; awaiting the reviewer's verdict |
| 4.3 | Remaining Stage 4 findings | In the order the review sets |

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
