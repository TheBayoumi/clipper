# Recovery state, kept in the repository

Written because the workspace container was lost twice and the recovery plan
lived only in a chat. Nothing here replaces the review record in the review
thread; it records how the branch is being rebuilt and what is still unproven.

## What was lost

The workspace container was replaced on 2026-12-14 at about 21:42. The working
tree, its local commits, the virtual environment and the downloads directory went
with it. Origin carries `review/unified-tts-cleanup` at `11a58cbf` only; every
commit made after that was local and is gone. Nothing was ever pushed from the
lost tree.

## What is being rebuilt

The transcript of this agent in the observation database holds every command and
many tool outputs, so the branch is reconstructed from it rather than from the
reviewer's rulings. The reliable source for a file body is the last whole-file
dump in the transcript, followed by only the edits that came after that dump.
Replaying edit scripts alone is not enough: a file created before the transcript
window has no creation command inside it, and appending to it produces a
truncated file that still compiles. `tests/test_budgets.py` is the known case.

## Anchors the reconstruction must match

- `mypy` clean on 110 source files.
- `ruff format --check` reporting 458 files already formatted.
- The whole suite green except the known baseline failure
  `tests/test_book_modal_cpu_launcher.py::test_real_child_proves_source_pin_before_remote_compaction`,
  which fails at the Stage 0 tip `11a58cbf` before any of this work.
- Every module under `src/clipper` and every test module imports and resolves; a
  truncated file that still compiles is the dangerous case.

## Invariants that must be proved, not assumed

FP-33 (only SDK terminal errors confirm a cancellation), FP-42 (both polling
loops charge in flight and stop at a ceiling), FP-34 (the aggregate combines both
layers and is checked before the verdict), FP-50 (an incomplete usage record is
refused, and the total is checked after summation), FP-11 (the declared ceilings
are enforced on the totals), FP-46 (the workflow's own validator enforces them),
FP-28 (a pipeline line the spy cannot attribute to the root call is refused).

## Durability

A git bundle of the branch goes to the owner-only Drive checkpoint folder after
every accepted batch, and the folder id is recorded here once Drive is
reconnected. Until then the bundle is handed to the main agent, which keeps it.
