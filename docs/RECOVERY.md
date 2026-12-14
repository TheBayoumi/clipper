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

## Repair log

Each line: path, why it was missing or broken, where the content came from, and
how completeness was judged.

- `tests/test_wan_keyframe_contract.py`, `test_wan_shot_contract.py`,
  `test_wan_book_frame_qa.py`, `test_wan_i2v_contract.py`: collection failed on a
  missing PIL. Installed pillow and pymupdf into `.venv312`; these four now
  collect. Environment gap, not a replay gap.
- `src/clipper/identity_records.py`: absent from the reconstruction. Taken from
  the Dec 14 12:31 creation command in the transcript (8,287 bytes, docstring
  "The versioned record contract between the authoriser and the pipeline").
  Complete because every name `tests/test_approval.py` imports from it exists:
  `FailureRecord`, `RecordError`.
- `src/clipper/identity_store.py`: absent. Taken from the Dec 12 17:15 creation
  command (4,365 bytes, docstring "D-01: single-use identifiers backed by atomic,
  shared Git ref creation"). Complete because `Consumption`, `Mint`, `Purpose`,
  `mint`, `consume` and `IdentityError` all resolve on import.
- `src/clipper/budgets.py`: absent. Taken from the Dec 13 17:53 whole-file dump
  (4,078 bytes after removing the following file's output). This is the Dec 13
  version, so it is missing the later ceiling work; its tests fail until the
  Dec 14 edits are re-applied. Recorded as incomplete, not recovered.
- `tests/test_budgets.py`: truncated (began mid-file, no `import pytest`). Base
  taken from the Dec 12 17:13 creation command (2,671 bytes, 6 tests), with the
  two Dec 14 appends re-applied. Collects; five tests fail until `budgets.py` is
  brought forward.
