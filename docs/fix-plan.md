# Fix plan

The order the review agreed, and where each item stands. Stage 1-3 were
requalified against the reconstructed tree at a812ba56; Stage 4 continues from
4.1.

| Stage | Item | State |
| --- | --- | --- |
| 1-3 | Contracts as reviewed | Requalified at a812ba56 (0 P1, 0 P2) |
| 4.1 | FP-28 authority attribution | Accepted and closed: pre-root lines refused; authority requires the root call id |
| 4.2 | FP-43 | Two of three layers closed; the persisted decision is open |
| 4.3 | Remaining Stage 4 findings | In the order the review sets |

## FP-43's three layers

The reviewer separated the finding into three, and only the first two are closed.

| Layer | What it must show | State |
| --- | --- | --- |
| Provider error details | remote termination confirmed, repartition permitted | Closed: structured fields, not message text |
| Consumer decision | repartition selected or refused | Closed: `token_aware_repartition` returning None is a refusal; the plan is a selection |
| Persisted execution evidence | the decision is inspectable after the exception and invocation have finished | Open |

The open half is the persistence, and the constraint is explicit: reuse an
existing lifecycle or run-evidence mechanism, do not add a telemetry subsystem.
The planner currently prints `repartition.telemetry(stage=...)` and keeps no
record of its own, so the decision is not inspectable afterwards except in a log.

The reviewer chose the mechanism: the run's evidence path. `scripts/modal_pipeline.py`
already writes run evidence through `_atomic_write_json`, and the planner is
called from inside that cycle, so the decision record belongs there rather than in
a store of its own. FP-43 stays PARTIAL (1 P1) until the decision is persisted
there and a consumer-level test proves it survives the exception.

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
