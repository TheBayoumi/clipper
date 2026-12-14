# Fix plan

The order the review agreed, and where each item stands. Stage 1-3 were
requalified against the reconstructed tree at a812ba56; Stage 4 continues from
4.1.

| Stage | Item | State |
| --- | --- | --- |
| 1-3 | Contracts as reviewed | Requalified at a812ba56 (0 P1, 0 P2) |
| 4.1 | FP-28 authority attribution | Accepted and closed: pre-root lines refused; authority requires the root call id |
| 4.2 | FP-43 | Not started |
| 4.3 | Remaining Stage 4 findings | In the order the review sets |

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
