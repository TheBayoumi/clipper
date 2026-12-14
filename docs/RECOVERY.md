# Recovery state, kept in the repository

Written because the workspace container was lost twice and the recovery plan
lived only in a chat. Nothing here replaces the review record in the review
thread; it records how the branch is being rebuilt and what is still unproven.

## Two rules for replaying a file, learned the hard way

1. Skip git-history commands inside the transcript stream for that file. A
   `git checkout <file>` in the middle of the stream silently reverts the edits
   that came before it, and the replay then looks like it ran and produced
   nothing.
2. Verify every insertion by parsing the result, not by the script's own
   "added" message. For YAML, load it and list the keys; for Python, parse it and
   check for duplicate top-level names. An edit that prints success and changes
   nothing is the normal case, not the exception.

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
- `src/clipper/budgets.py`: the Dec 14 edit script re-applied on top of the Dec 13
  base from the transcript (the `Ceilings.__post_init__` validation and the
  single `_limit`). `tests/test_budgets.py` then passes 47 tests, which is the
  FP-11 and FP-50 completeness test for this file.
- `lm-format-enforcer`: installed on the first attempt; collection is now clean.

## Measured against the anchors at this point

- Collection: 0 errors.
- mypy: 109 source files checked, 30 errors in 5 files. The anchor is 110 files,
  so one source file is still missing.
- `ruff format --check`: 429 already formatted, 24 would be reformatted. The
  anchor is 458, so roughly 29 files are missing or not yet in final form.
- Whole suite: failures concentrated in ten files, largest
  `tests/test_dag_authoritative_publication.py` (136), then
  `tests/test_approval.py` (36), `tests/test_inline_recorder.py` (26),
  `tests/test_modal_execution_spy.py` (16), `tests/test_github_identity_refs.py`
  (11). These are the files still at an older version than the final tree.
- `tests/test_dag_authoritative_publication.py`: 136 failures to 0. Two causes,
  both splice damage rather than a behaviour disagreement. Its import line had
  lost `ANY`, and three assertions still expected `deployment_identity` in a
  result whose own helper pops it and asserts it separately, so the file was two
  versions mixed. Source side: `_deployment_identity_record` referenced a local
  of another function, and the pipeline result carried the identity key twice.
  Both repaired in `8fa578b5`.
- `tests/test_approval.py`: the helper called `current_approval` without the
  `invalidated` ledger that the reviewed source requires, so the helper now takes
  it with an empty default. 36 failures to 5.
- Not the answer, recorded so it is not tried again: replaying a larger set of
  state-building commands (382 instead of 152, ruff calls stripped) produced a
  worse tree (107 mypy files, 36 errors, 27 collection errors) than the one it
  replaced. Resetting back to the best commit is what kept that experiment free.
- `src/clipper/identity_records.py`: its approval-id grammar required
  `<pr>-<comment>` while the authoriser's own revoke grammar, `approval.py` and
  the tests all use the bare comment id, so the grammar was narrowed back to the
  published id. Judged by the two agreeing sources plus the tests, not by taste.
- `src/clipper/approval.py`: still spliced (19 mypy errors, duplicate
  definitions), and 2 tests fail. A blind pass that deleted the earlier duplicate
  of every reported name made it worse by removing the wrong copies, and was
  reverted with `git checkout`. Recorded because the lesson is the one this
  recovery keeps teaching: spliced files are rebuilt from the transcript's edits
  in order, never patched by pattern.
- `src/clipper/github_identity_refs.py`: replayed its 103 edits in order, then the
  three bounded-response cases were reconstructed rather than replayed, because
  the module had no oversize or truncated-body handling at all and the edits that
  added it no-opped against this base. The behaviour was taken from the tests the
  reviewer kept: an oversize body is refused as "oversized", a body shorter than
  the length it declared is refused as "incomplete", and an IncompleteRead is
  unverifiable. 61 tests pass. Marked reconstructed, not recovered.
- mypy went 25 to 27 during the spy work. The two extra errors are in
  `src/clipper/approval.py`, which is the spliced file still carrying duplicate
  definitions; they are not new defects, they are the same file counted after the
  spy's own errors cleared from the total.

## Third failure mode: a splice that drops an import

`contextlib.suppress` was present in `modal_execution.py` while `import contextlib`
had been spliced out, so the cancellation barrier died with NameError and the
failure read as a logic fault in the ceiling check. When a traceback names a
module or symbol that "should" be imported, check the import block before reading
the logic.
- `src/clipper/approval.py`, behaviour: two refusals were too eager and were
  corrected against the reviewed invariants the test names carry. A comment whose
  author cannot be established is ignored rather than refusing the whole
  evaluation, and a body that is not a command cannot block a later one. Both were
  blocking strangers' records from stopping the owner's approval, which is the
  hazard the tests are named for. 9 failures to 8; the rest are in the test file's
  own expectations and will be settled by rebuilding it from its edit stream.
- `tests/test_modal_execution.py`, aggregate test: its expectation was updated to
  match the reviewed source. FP-42's accepted wording is that the ceiling "stops
  as it crosses one", and the Stage 3 report the reviewer closed describes the
  refusal at the crossing with the total named. The test expected the refusal on
  the next charge, which is the earlier deferral design, so the test changed, not
  the source. This is the one place tonight where a test was changed to fit a
  source, and it is recorded as such.

## Mutation discipline

A test that passes is not evidence until it has been seen to fail for the right
reason, and a mutation that does not apply is indistinguishable from a mutation
that does nothing. So: mutate, confirm the edit landed by printing the matched
text, run the test, and restore from a copy. Never restore with `git checkout`.

## Invariant evidence at 5e273d72

- FP-33, proved in both places the rule is written. The execution module's
  classification, weakened so any error name counts as terminal, fails
  test_cancel_remote_call_rejects_timeout_and_transport_uncertainty and
  test_cancellation_confirmation_unknown_error_is_not_terminal by name. The
  vision provider carries its own copy of the same rule, which no test reached:
  returning True there left the whole suite green. It now has
  test_the_vision_provider_confirms_cancellation_only_for_sdk_terminal_errors,
  which fails when the copy returns True. The reviewer reaffirmed the same boundary on
  2026-12-14: a bounded cancellation attempt is not proof that the remote call
  ended, so an unproven termination stops the acquisition and starts no later
  egress. The negative regression for it is in test_modal_execution.py.
- FP-11, proved on both sides. Moving `read_ceilings` after `consume` in
  production_request.py fails test_an_unenforceable_ceiling_does_not_spend_the_nonce
  by name; emptying the `exceeded_by` result in budgets.py fails all three cases
  of test_production_totals_count_all_rows_and_enforce_each_ceiling. The first
  half could only be proved after the module was restored - until then the
  artefact stating the invariant and its test were both absent, and nothing
  failed.
- FP-50, proved on both halves, each in its own shape. Removing the "production
  run has no usage accounting" refusal fails
  test_usage_evidence_cannot_silently_disappear_when_required by name. The
  aggregate half is defended twice - the fsum overflow check and the per-row
  finiteness check - so removing either alone still fails closed through the
  other; removing both fails three tests including
  test_overflow_of_valid_rows_fails_closed, which is what proves the test is
  load-bearing. An earlier attempt at this proof replaced the raise and left the
  binding unbound, failing by UnboundLocalError: a mutation that breaks the code
  rather than the check proves nothing, which is why the second attempt weakens
  the arithmetic instead.
- FP-28, proved, and the authority decision is made twice. Reverting the spy's
  attribution branch so that any pipeline line belongs to the execution fails
  test_spy_scopes_pipeline_and_model_events_to_one_execution and
  test_spy_refuses_a_pipeline_line_from_another_call_of_the_same_execution by
  name. The inline `authoritative` gate states the same rule a second time, and
  removing its root-call condition fails nothing: every line it would admit has
  already been filtered by `_belongs_to_execution`. That is defence in depth,
  not a second proof, and it is recorded as such rather than claimed as one.
  test_a_pipeline_line_without_the_root_call_id_cannot_start_an_editorial_call
  pins the behaviour end to end without being able to say which of the two
  guards enforces it.
- FP-42, proved against the restored inventory: disabling the in-flight check in
  `_UsageLedger.charge` fails
  test_a_ceiling_passed_mid_execution_stops_the_call_through_the_barrier and
  test_the_aggregate_covers_both_dimensions_and_both_accounting_sources by name.
- FP-34, proved behaviourally, which is what the reviewer required. The runner's
  completion path is now `_complete_remote_run`, so a test can drive it with a
  valid answer and an over-budget ledger and assert the refusal happens before
  `_materialize_remote_run` is called. Deleting the check fails it, and so does
  swallowing the refusal - the second mutation is the one a structural test
  cannot kill. The proof had to move one level up. The aggregate function
  was already covered by unit tests, so deleting the runner's call to it failed
  nothing at all; the runner also called it twice, byte-identical, which hid the
  gap. The call is now single and a structural test asserts it runs before
  `_materialize_remote_run`; deleting it fails that test by name.
- FP-46, proved against the restored inventory: disabling the workflow's GPU
  ceiling comparison fails test_production_workflow_enforces_current_model_and_budget_evidence
  and test_the_workflow_validator_itself_enforces_the_ceiling by name. An earlier
  note said three failures; the count is two, and the names are what matter.
- The in-flight ceiling check in `charge` had been spliced twice, byte-identical;
  one copy was removed. That duplicate is why an earlier mutation of "the" check
  changed nothing: it mutated one copy while the other still enforced.

## approval.py, restructured and labelled reconstructed

The reviewed bytes were never posted to the review thread (the threads carry
prose, not patches), so this file is reconstructed from the reviewer's ruling
rather than recovered. The ruling, quoted: "Restore the per-case refusal reasons
and differentiated blocking behaviour, not the single generic reason."

The evaluation now carries four separate outcomes instead of one `blocked` flag:
the current approval or none; the durable invalidations; a sticky
`evidence_failure` flag; and a per-case `rejection_reason`. The five cases fall
out of that shape:

- edited approval, or a same-second edit proved by metadata: "the owner has no
  current approval for this commit", no evidence failure, superseded invalidated;
- edit history that cannot be read: the same reason with `evidence_failure` set,
  so the recorder still collects;
- same-second command ambiguity: "share a timestamp", ambiguous approvals
  invalidated, and a later valid approval can recover;
- malformed command newer than an approval: the generic reason, and it blocks;
- malformed command older than any approval, or a revoke-shaped body that does
  not parse: ignored, because nothing claims the state it would change.

Two test fixtures were repaired alongside: the missing `evaluate` helper, and a
malformed-command fixture that was thirty minutes old against an approval an hour
old, which made the "older" command the newer one and contradicted the test's own
name. 36 approval tests pass and mypy is clean on the file.

## Duplicated definitions in the replayed files

The splice replay left duplicated definitions behind, not only in source. Two
shapes, both now removed and both worth knowing because each hides a test:

- Source: `_UsageLedger.charge` carried the in-flight ceiling check twice,
  byte-identical. A mutation of one copy left the other enforcing, so the first
  FP-42 experiment looked inert. `plan` in invalidation_recorder and the liveness
  check in the same file had the same shape, and the `Snapshot` dataclass repeated
  its `discovered_commits` annotation four times.
- Tests: `tests/test_invalidation_recorder.py` defined 18 test names more than
  once, some four times. Python keeps the last definition, so the earlier ones
  never ran and nothing reported them. Every duplicated name now appears once.

The rule for choosing which copy to keep: the last definition, because that is
the one that has been running. The one exception is
`test_an_unreadable_approval_does_not_read_as_an_absent_revoke`, where the last
copy still used an edited comment as its fixture. That contradicts
`test_a_known_edited_approval_records_nothing`, which pins the distinction the
review asked for: a known edit is a definite fact, so nothing is recorded; an
approval whose edit history cannot be established is unverifiable, and the pass
must refuse. The kept copy uses the unknown-history fixture.

`observed_invalidations` was lost entirely when approval.py was rebuilt: the
recorder calls it and the module no longer defined it. It is back, sharing one
`_walk` with `evaluate_approval` so the two cannot drift, and it reports
`unverifiable` from the same evidence-failure flag authorisation uses, rather
than from a second flag of its own.

## Shadowed definitions: tests that never ran

A file spliced twice keeps both copies. Python binds the last one and nothing
reports the shadowing, so the earlier copy never runs. In a test file that is a
test that silently stops existing, and it is invisible: the suite is green, the
name appears once in the report, and the invariant the deleted copy was written
to pin is gone.

`tools/check_no_shadowed_definitions.py` parses every module under `src` and
`tests` and fails if one scope binds the same name twice. It runs before every
gate. Inside a function only definitions count, because a plain rebinding is
normal Python; at module level a repeated binding counts too, because that is the
splice. Run against the recovered tree it found 20 shadowed definitions in 365
modules: nine test names in `test_github_identity_refs.py` (up to four copies
each), three in `test_modal_execution_spy.py`, two in `test_inline_recorder.py`,
two helpers in `test_invalidation_recorder.py`, `_ContextLimit` in
`test_books_argument_batching.py`, and three module-level definitions in source
(`identity_records.reservation_ref`, `modal_execution._authenticated_deployment_identities`,
`modal_execution._load_ceilings`).

Which copy to keep: the last, because the last is the one that has been running,
so removing the earlier ones cannot change behaviour. The one exception is a case
where the last copy contradicts a newer test that pins a distinction the review
asked for; there the review wins and the log says so.

## The integrity manifest

The reviewer approved this after the batch: a version-controlled manifest of
expected paths, checked before the expensive tests. It exists because two silent
failures happened in one night - a spliced file kept duplicate definitions whose
earlier copies never ran, and two branch files were absent while the suite stayed
green, since nothing imports a file that is not there.

`tools/integrity-manifest.txt` names every source, test, script and workflow path.
`tools/check_repository_integrity.py` fails when an expected path is missing and
when a path appears that the manifest does not name, and `tests/test_repository_integrity.py`
runs it plus the shadow check inside the suite, so both fail CI wherever the tests
run.

The manifest is never regenerated from the tree being validated: that would
legitimise an accidental deletion. `--write` is run by hand and the change is
reviewed in the same commit as the addition, removal or rename that caused it.
Proof: hiding `src/clipper/production_request.py` fails
`test_every_expected_path_is_present`; restoring it passes.

## Requalification

Stage 1-3 requalified by the reviewer at a812ba56: 0 P1, 0 P2, recovery backlog
empty. Its stated limitation, recorded here rather than softened: the
requalification rests on the cumulative review, the reported test results, the
mutation evidence and the restored inventory, and establishes acceptance against
the reviewed behavioural contracts, not byte-for-byte equivalence to the lost
tree.

FP-34 closed behaviourally, which is what it took: four tests and five killed
mutations - the call deleted, the refusal swallowed, the runner materializing on
its own path, the completion function never materializing, and the duplicate call
removed.

Stage 4.1 FP-28's pre-root gap is closed: before the root call id is known there
is no authority to attribute anything to, so a pre-root pipeline line is refused
rather than attributed. Nothing in the suite depended on the old behaviour, which
is itself the finding - the window existed and no test looked at it.
test_a_pipeline_line_before_the_root_call_is_known_is_not_attributed fails when
the old branch is restored.

## FP-43: the repartition decision reads fields, not words

The defect: `_is_vision_capacity_error` classified by substring match on
`f"{type(exc).__name__}: {exc}".lower()`, so a bare `RuntimeError("vision
generation exceeded the bounded client deadline")` was treated as a capacity
signal and the run repartitioned, although nothing in it says the remote call
ended. The reviewer's scope: use structured recovery information for
cancellation-related deadline errors, and do not rewrite the classifier.

The deadline markers left the text list. A deadline error is repartitionable only
when it carries the fields the provider sets after it has confirmed termination:
`error_type` `VisionGenerationDeadlineError`, `reason` `generation_runtime_deadline`,
`cancellation_confirmed` true, `recovery_action` `REPARTITION`. The other capacity
markers keep text matching, because an out-of-memory or an oversized payload is
self-describing.

The three mutations the review's matrix asked to be killed, and what kills them:
- allowing an unconfirmed cancellation to start replacement inference: fails
  test_modal_vision_deadline_fails_closed_when_cancel_fails,
  ..._when_terminal_confirmation_times_out and ..._on_confirmation_transport_error.
- removing the persistence of the partition decision from the provider's error:
  fails test_modal_vision_deadline_cancels_remote_call_and_surfaces_repartition.
- disabling legitimate repartition entirely: fails
  test_vision_deadline_is_repartitionable_capacity_signal.

One existing test was under-specified and changed with the rule: it built a
deadline error with only `reason` set and expected repartition, a shape the
provider never emits.

### The decision is persisted, not just printed

The plan printed its repartition telemetry and kept no record, so after the
invocation the only trace of the decision was a log line. `DagStore` now has
`record_partition_decision`, which writes the decision through the same atomic
`_write_json` as every other run artifact, under
`partition-decisions/<stage>/<decision id>.json`. The store persists; the planner
decides. A record that cannot be written raises, so it fails the plan.

The tests, and the mutations that kill them:
- dropping the `selected` record fails
  test_a_repartition_decision_is_persisted_and_survives_the_call.
- dropping the `refused` record fails
  test_a_refused_repartition_is_persisted_before_the_error_leaves.
- making the store swallow the write error fails
  test_a_decision_that_cannot_be_persisted_stops_the_plan.

Both behavioural tests go through `planner.plan()` and read the record back off
disk after it returns, so they prove the runner's call and not only the callee's
behaviour.

## Stage 4: FP-43 closed, the stage still open

FP-43 closed at 16fe76b8 on the reconstructed tree. The review accepted all three
layers and the three persistence mutations, and asked for the testing rules above
to be recorded because two of the proofs could not have failed.

**That verdict is not a Stage 4 CLEAR.** Stage 4 has five items - FP-28, FP-43,
FP-30, FP-27, FP-26 - and two are closed. The review's message of 14 December
said FP-43 was the final Stage 4 entry and that there was no 4.3; the recovered
fix order in the transcript contradicts it, and the reviewer's recovery was
incomplete rather than its judgement wrong. FP-30, FP-27 and FP-26 are open, and
Stage 5 starts after them.

## FP-27: a publication that failed is a degraded state, not a printed line

`_publish_comment` caught every exception from the GitHub comment POST or PATCH
and printed one line, so a watchdog whose evidence never reached the pull request
still reported PASS and exited 0. That is the catch-broadly-and-proceed shape
again, and the review's proving test is "a failed publication is an explicit
degraded state the watchdog records".

The publication now records `publication_errors` (operation, error type, message),
the watchdog row reads DEGRADED when any exist and carries the count, `summary()`
carries `degraded` and the errors, and `run()` returns 3 instead of 0. Abort still
wins with 2. The record is written to the summary file after the final publication
attempt, so a failure at the last attempt is still in the file the caller reads.

The mutations and the tests they kill:
- dropping the record and printing again: fails
  test_a_failed_publication_is_a_degraded_state_the_spy_records and
  test_the_degraded_state_reaches_the_status_row_and_the_exit_code.
- keeping the record but leaving it out of `summary()`: fails three tests.
- keeping the record but leaving the status row at PASS: fails
  test_the_degraded_state_reaches_the_status_row_and_the_exit_code.
- keeping the record but returning 0: fails the same test.

The finding asked for three more things, all of them now built:
- **Missing credentials.** `_github_request` returned None when the token or the
  repository was unset, so a watchdog with a pull request to report to published
  nothing and said nothing. That is now a recorded `MissingCredentials`
  degradation.
- **Reporting must not hold up the safety path.** The spy published synchronously
  before the log followers started and inside the record lock, so a stalled
  GitHub request delayed abort signalling. Publication now runs on its own thread
  that the safety path only signals; the run joins it with a five second bound and
  records a `TimeoutError` degradation if it is still blocked.
- **The watchdog consumes and reports it.** The watchdog writes the spy summary,
  so it now marks the run DEGRADED when the spy could not publish, in the
  evidence file and in the value `run()` returns, not only in the spy's own
  fields. Production success with unpublished evidence is not a clean pass.

The mutations and the tests they kill:
- no credentials check: fails test_missing_credentials_are_a_recorded_degradation.
- publication back on the startup path: fails
  test_a_stalled_publication_does_not_hold_up_the_safety_path.
- the watchdog ignoring the degraded flag: fails
  test_watchdog_surfaces_a_degraded_publication.

One related path is deliberately unchanged and should be reviewed separately:
`_resolve_comment` reads the existing comments and a failure there raises out of
`run()` rather than being recorded. That is resolution, not publication, and it
fails loudly rather than quietly, so it is outside FP-27's scope.

## FP-30: a terminal seen before its start cannot satisfy the barrier

`production_cycle_terminal` was recorded the moment it arrived and the barrier
passed on it, with no requirement that the cycle it terminates had been observed
starting. A terminal that arrives before any other line of its execution is a
cycle that never started.

The spy now marks the execution started on any line that belongs to it and is not
the terminal itself, and a terminal that arrives first is a violation: it is not
recorded as the terminal, the barrier cannot pass, and the run aborts with
"production terminal seen before its start". `summary()` carries
`pipeline_cycle_started`.

One existing test changed with the rule, and this is the shape the review has
accepted before: `test_spy_refuses_a_pipeline_line_from_another_call_of_the_same_execution`
(FP-28) fed a bare root-call terminal as the only line of its execution, which
FP-30 now makes a violation. It keeps testing attribution and now gives the
execution one authoritative line first.

The mutations and the tests they kill:
- dropping the ordering rule: fails
  test_a_terminal_seen_before_its_start_does_not_let_the_barrier_pass.
- keeping the violation but recording the terminal anyway: fails the same test and
  the barrier assertion in it.

test_a_terminal_after_its_start_still_satisfies_the_barrier is the positive
control, so the rule cannot pass by refusing every terminal.

## FP-26: the remote answer is evidence, not authority

`render_speaking` built its manifest and then ran `evidence.update(response, ...)`,
so the Modal answer could rewrite the schema, the model identity, the review
status and `publish_eligible`, and could inject fields of its own.
`render_keyframes` did the same thing to the keyframe manifest, which is why this
item is blast-complete.

The manifest is now built from validated local inputs: the schema, the model
identity, `creative_review` PENDING, `publish_eligible` false, and the source,
narration and prompt digests plus the seed, all computed here. Remote evidence is
allowlisted per mode and copied only for the fields the verifier compares, after
which the locally computed digest is written so a remote value can never stand in
for it. Provenance is compared against the pinned constants and a mismatch is a
refusal, not an adoption.

The mutations and the tests they kill:
- speaking copies the whole response again: fails eight cases of
  test_a_remote_response_cannot_overwrite_a_locally_established_field.
- keyframes copies the whole response again: fails
  test_a_keyframe_response_cannot_overwrite_local_evidence.
- the local digests drop out of the speaking manifest: fails five tests,
  including test_a_passing_response_writes_every_field_its_consumers_read, which
  runs the real `verified_wan_output` over the manifest.

test_a_response_claiming_another_model_is_refused is the provenance case: a lie
about the model is refused rather than recorded.

### The response's own digest

The review's remaining FP-26 requirement: the digest of the remote answer must be
computed here, from the bytes that arrived, and recorded in a field distinct from
the locally established identity, never taken from the answer.

`response_digest(payload, response)` hashes the received bytes together with the
answer's own fields, and both paths record it as `response_sha256`. The local
digests stay what they were: source, narration and prompt are computed from the
local inputs, and the media digest is recomputed from the bytes this process
wrote.

The mutation and the test that kills it: taking `response_sha256` from the answer
when it supplies one fails
test_the_response_digest_is_computed_here_and_not_taken_from_the_answer and
test_the_keyframe_response_digest_is_computed_here.

Consumer compatibility is asserted the way the consumers read the manifest, not
by checking that fields exist: the speaking test runs the real
`verified_wan_output` over the written manifest, and the keyframe test asserts
every field of the request the consumer supplies survives unchanged, with the
media digest replaced by the locally computed one.

### FP-30, the cross-stream half

The review's counterexample: the pipeline terminal arrives, no vision generation is
visible, the barrier passes, and a vision start then arrives from the model log
stream. The root-cycle ordering is valid in that sequence and the vision
producer's terminality is still unestablished.

Two things are built:
- a vision generation that starts after the pipeline terminal is tracked instead
  of ignored, so it keeps the barrier closed until its own terminal arrives;
- every stream's state is recorded (`open`, `completed`, `aborted`) in the
  summary, so stream completion is evidence the barrier can read rather than
  something only the follower knows.

The mutation and the test: restoring the old `if self._terminal_event is None`
guard fails
test_a_vision_generation_that_starts_after_the_pipeline_terminal_reopens_the_barrier.

Still open, and it needs a decision rather than more code: the review requires the
barrier to wait on stream termination per producer. The watchdog calls the barrier
while its followers are still following, so a barrier that requires every stream to
have ended would time out on a healthy run. The evidence exists now; what is
missing is the rule for when a stream counts as complete without waiting for
`modal app logs --follow` to exit.

## FP-30, the approved design: reconcile against a sealed producer inventory

The review rejected the EOF design and ruled for explicit producer-set closure: a
run-scoped, authoritative inventory of producer invocations, registered by the
dispatch path, closed when no further invocation can be created, carried in the
run's own result, and reconciled by the spy before the barrier can pass.

- `src/clipper/producer_inventory.py` holds the inventory. `register` records one
  invocation before its work is submitted and refuses once admission is closed;
  `close_admission` seals it; `sealed` returns None when no closure was recorded
  and a closed inventory with an empty list when the run genuinely had no
  producers, because absent and empty are different answers; `verify` checks an
  inventory that arrived from another process, including its digest.
- `ModalVisionProvider.inspect` registers the spawned call's own identity, which
  is the log-visible function-call id the spy reconciles against.
- `scripts/modal_pipeline.py` closes admission the moment `run_pipeline` returns,
  which is when no further invocation can be created, and both of its results
  carry the sealed inventory.
- `scripts/modal_hilp_watchdog.py` verifies the inventory from the root result and
  hands it to the spy. A result without usable closure evidence is refused.
- The spy reconciles: the barrier passes only when the terminal is seen, the
  sealed set equals the observed starts and the observed terminals, nothing is
  active, and nothing aborted. An invocation outside the sealed set is a
  violation. A vision generation that starts after the pipeline terminal is
  tracked, so the late-start case keeps the barrier closed.

The mutations and what they kill:
- reconciliation removed: two tests.
- absent inventory read as empty: two tests.
- starts after closure ignored: one test.
- the watchdog skipping verification: one test.
- an invocation permitted without its terminal: no test kills this on its own,
  because the active-generation condition already refuses that state. The clause
  is kept as a second invariant and this limit is recorded rather than claimed as
  covered.

The delayed-start regression is
test_a_vision_generation_that_starts_after_the_pipeline_terminal_reopens_the_barrier:
closed with the inventory naming V2 and no start yet, closed again once the start
arrives, open only after its terminal.

## FP-54: terminality and reconciliation are separate facts

The defect: `scripts/validate_editorial_lifecycle.py` credited the original
invocation as closed from a recoverable application result plus a replacement
producer's start. The replacement's success says nothing about the original, and
the production gate consumed that verdict.

The review ruled route (a) after a collision I could not settle from the tree:
the validator refused a record set where the original had both an authoritative
terminal and a reconciliation ("editorial invocation was both producer-terminal
and restart-reconciled"), because reconciliation was written to be a substitute
for a terminal. Under FP-54 it is a bridge, not a substitute, and the two may
coexist.

What changed:
- the mutual-exclusion rule is gone; the reconciliation block still validates the
  relationship - identities, task, execution id, replacement lifecycle;
- closure is terminality by invocation identity: every start needs its own
  terminal, and a terminal without a start is refused. Reconciliation contributes
  nothing to closure;
- the spy no longer removes a reconciled invocation from unresolved producer
  state, so the barrier stays closed until the original's own terminal arrives;
- a delayed terminal for a reconciled original is matched rather than rejected,
  because the original's lifecycle state is retained;
- a reconciled-but-unterminated original does not abort the pipeline terminal; it
  keeps the barrier closed, which is what the review asked for.

The mutations and the tests they kill:
- reconciliation closing the original again in the validator: fails
  test_lifecycle_gate_refuses_a_reconciliation_with_no_terminal_for_the_original.
- reconciliation removing the original from unresolved state in the spy: fails
  three tests, including
  test_the_barrier_does_not_pass_while_a_reconciled_original_is_unresolved.
- a reconciled original aborting the terminal again: fails the same barrier test.

Tests corrected with the rule, named as behavioural corrections rather than
fixture maintenance:
- test_lifecycle_gate_accepts_exact_hilp129_recoverable_restart_closure asserted
  starts == terminals + reconciled, the arithmetic FP-54 calls wrong;
- test_lifecycle_gate_accepts_output_retry_regeneration_restart_closure asserted
  the same shape with OUTPUT_RETRY;
- test_lifecycle_gate_rejects_terminal_and_reconciliation_for_same_invocation
  asserted the mutual exclusion, and is now
  test_lifecycle_gate_accepts_a_terminal_alongside_a_reconciliation;
- test_spy_reconciles_hilp129_orphan_only_after_recoverable_result_and_replacement
  expected reconciliation alone to close the original.

The HILP-129 limitation stands as the review stated it: if the original's terminal
is permanently lost, that execution now fails closed rather than passing on
replacement success.

## FP-22: the replacement chain is a graph, not a set of pairs

The finding: cycle detection alone does not establish authoritative closure. The
validator only ever checked one reconciliation at a time, so a chain that named
itself and a chain that never reached a terminated lifecycle both passed.

`validate_editorial_call_closure` now builds the replacement graph and requires:
it is acyclic ("editorial reconciliation chain names itself"), it does not branch
(one lifecycle cannot be replaced by two different ones), and every endpoint - a
replacement that is never itself replaced - has an authoritative terminal.

The mutations and what they kill:
- cycle detection removed: fails
  test_lifecycle_gate_refuses_a_reconciliation_chain_that_names_itself.
- the endpoint-terminal requirement removed: no test kills it on its own, because
  FP-54's closure rule already refuses a start with no terminal, and the endpoint
  of an unterminated chain is exactly that. The check is kept as a second
  invariant and the limit is recorded rather than claimed.

test_lifecycle_gate_accepts_a_forward_ordered_chain_that_terminates is the
positive control, so the chain rules cannot pass by refusing every chain.

### FP-22's cycle and branch confirmations

The review asked which cycle lengths the tests exercise and whether a lifecycle
can be replaced twice. All four are now covered:
- self-reference is refused by the pairwise check (a reconciliation may not name
  its own lifecycle as its replacement);
- a reciprocal cycle A -> B -> A is refused by the graph walk;
- a longer cycle A -> B -> C -> A is refused by the same walk
  (test_lifecycle_gate_refuses_a_longer_reconciliation_cycle);
- a second replacement for one lifecycle is refused, but by the pairwise identity
  check rather than the branch check, because producer lifecycles are unique per
  start: a reconciliation naming another invocation's lifecycle fails
  "lifecycle does not match its producer start" first. The branch check behind it
  is defensive and not independently reachable through this validator
  (test_lifecycle_gate_refuses_a_second_replacement_for_one_lifecycle records
  that).

Endpoint identity binding is asserted by
test_lifecycle_gate_refuses_a_lifecycle_that_resolves_to_no_invocation: a
replacement lifecycle that names no observed start is refused, so the endpoint
check cannot be satisfied by a lifecycle identifier that FP-54's start/terminal
validation never saw.

## FP-36: the generation deadline applies to every late return

The finding: `scripts/modal_open_models.py` permitted late returns for
non-repartitionable requests while it already rejected repartitionable ones. Both
deadline checks were gated on repartitionability:

    if plan.get("capacity_repartitionable") is True and cache_attempt_seconds >= EDITORIAL_GENERATION_DEADLINE_SECONDS:

once at the normal return path and once in the exception path. Repartitionability
decides how a capacity rejection is recovered, not whether a result that arrived
after the boundary may be used.

Both gates are gone. The structured rejection is unchanged: the deadline error
spreads `**plan`, so a consumer still sees `capacity_repartitionable` and no false
REPARTITION claim appears.

The harness drives the real path: `_editorial_infer` is called with a fake
structured model that sleeps past a shortened deadline, so the code under test is
the generation path itself rather than a reimplementation of the check. Two
tests cover the return path and one covers the exception path, and the mutations
prove the harness reaches the code:
- restoring the gate at the return path fails
  test_a_late_return_on_a_non_repartitionable_request_is_rejected;
- restoring the gate at the exception path fails
  test_a_late_failure_on_a_non_repartitionable_request_is_a_deadline_rejection.
The repartitionable test is the positive control: the existing rejection path still
records its structured detail.

## FP-16: the audio inspection reads the data chunk

`inspect_audio` in `scripts/book_audio_timeline.py` accepted a duration derived
from the WAV header without reading the PCM data, so a file whose header declared
thirty to sixty seconds and whose data chunk held a fraction of that was accepted
by the shared inspection path that synthesis, alignment and timeline sealing all
use.

The inspection now reads the declared number of frames and refuses a file whose
data chunk is shorter, naming the declared frames, the declared byte count and
what it actually read. The mutation that removes the comparison fails
test_a_truncated_wav_is_refused_by_the_shared_inspection_path;
test_a_complete_wav_of_the_declared_length_passes is the positive control.

## FP-25: the plan's audio digest anchors the shot, not the file on disk

`prepare_concat` in `scripts/wan_full_book_episode.py` verified each shot against
the hash of the narration file that was present, so a substituted WAV passed as
long as the render evidence was substituted with it - the check compared two
things that had both been replaced.

The plan's own `audio_sha256` is now the anchor: the narration on disk must match
the digest the plan recorded, and that digest is what the render evidence is
verified against. Both artefacts are held to the plan, on the clean-master and
captioned paths, which share this function.

The mutations and the tests:
- removing the plan-digest comparison fails
  test_a_substituted_narration_is_refused_even_with_matching_render_evidence,
  which substitutes the WAV *and* rewrites the manifest so only the plan can
  still catch it;
- the second test substitutes the render while the narration matches, and is
  refused by the render verification.

One fixture corrected with the rule, named as a behavioural correction:
test_scene_zero_rejects_old_audio_video_even_if_old_mp4_hash_is_valid built plans
without `audio_sha256`, which the real plan builder always writes. Its second
phase now binds the plan to the current audio as well as the manifest, because
updating the manifest alone is no longer the only thing between a stale shot and
the creative-review gate.


## Stage 6 batch one: FP-16 extension, FP-18 plan binding, FP-37 parity

The first Stage 6 post went to thread D at 1fbb3b5b and came back Stage 6 OPEN,
1 of 12 items closed: FP-25 accepted, FP-16, FP-18 and FP-37 partial with narrow
follow-ups and no architectural change requested.

FP-16, blast-radius extension (reviewer's ruling: not a new numbered finding).
The seal treated a WAV header's declared frame count as proof those samples
existed. `verified_master_pcm()` now reads the master once, refuses a payload
shorter than the declared count, measures the same read with the fixed
`inspect_audio()` and refuses a master whose digest no longer matches the audio
lock, then returns the very bytes the seal slices. Upstream alignment measuring
the file does not cover this: the master can be truncated between the two reads.
Regression: a WAV with an intact header over a payload that lost 100000 bytes is
refused; a complete master still passes.

FP-18, plan binding. The reviewer ruled the render matrix binds to the validated
plan, retaining the brief digest, with no widening of the candidate schema. So
`bind_plan()` adds the brief's contract-time identity and the plan's own
`render_inputs` to the validated plan and recomputes the plan fingerprint; the
prompt is built from the plan's shots, not from the mutable brief. The seal
verifies the plan's brief identity and the plan's own fingerprint before any
work, and builds the matrix from `render_inputs`. The assembler refuses a matrix
that names a different plan, omits the plan identity, carries a job whose prompt
or frame is not the plan's own, or whose brief identity differs.

FP-37, parity. The reviewer accepts two implementations provided the contract
between them is pinned by tests. `test_a_genuine_request_from_prepare_passes_worker_validation`
feeds a real `prepare()` request to the worker, and four mutations were each
killed: producer field set, producer serialisation, worker field set, worker
serialisation. Prompt, seed and reference mutations with a retained key are
refused, and both entry points refuse before a volume reload or a model import.

## Stage 6 batch three: FP-19, FP-21, FP-44

FP-19. audit_rig now refuses a skin that repeats a joint index (a count of joints
is a count of distinct joints), refuses a negative skin or mesh index before it
reaches Python's negative indexing, refuses a negative accessor reference, and
checks each accessor against the contract its attribute implies (POSITION VEC3,
JOINTS_0 unsigned, WEIGHTS_0 float). Weighting every joint is still not required.

FP-21. One interface: the CLI the workflow already calls. `render` now writes
`render-manifest.json` with the PDF digest, DPI, crop fraction and, for every
image it produced, the page, file, crop flag, dimensions and digest. `run`
refuses to score without that manifest, refuses a manifest from another PDF or
another DPI, and scores only the image whose digest the manifest records for that
page. A stale PNG sitting at the expected filename is no longer scored.

FP-44. The label now comes from the download itself: `--write-info-json` makes
yt-dlp record the info it downloaded with, and `_downloaded_identity()` reads it
and refuses a download whose identity differs from the extraction that selected
the format. Both the default and the 403 recovery paths go through it.
Redundant invariant, kept and recorded: `_validated_source_identity()` already
pins video id, channel id and canonical URL, so the comparison against the
pre-download extraction cannot fire on a field that validation would let through.
It is kept as defence in depth; the mutation that matters is removing the read of
the download's own info, and that kills both rejection tests.

## Stage 6 batch three follow-ups: FP-19 bounds, FP-21 caller-held digest

FP-19. Bounds are now validated explicitly for skin, mesh and accessor references
instead of relying on a caught IndexError, which is what let a negative index
through Python's negative indexing. Five new tests cover the upper bound of each
collection, a non-VEC4 joint attribute and an unsigned-only joint component type;
all five mutations are killed. The unweighted-joint case stays permitted.

FP-21. The render prints the manifest digest and the workflow hands it to both
scoring passes, so scoring never derives its expectation from the manifest it is
validating; a substituted image with a regenerated, internally consistent
manifest is refused. Crop fraction and page mapping are validated rather than
merely recorded: a cropped image whose height does not match the declared
fraction is refused, and every opener page must be mapped.
Redundant guard, recorded: the crop-fraction range check cannot be isolated by a
test, because the height check refuses the same manifests. It is kept as a guard
and deliberately not claimed as proven.
