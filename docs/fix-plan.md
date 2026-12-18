# Fix plan

The historical status rows below reflect their individual review dates. Stage 7
implementation is in the branch. Independent acceptance and production evidence
remain separate. Use [the chapter runbook](BOOK_PIPELINE_CONFIG.md) for the
current private execution and replay path.

The order the review agreed, and where each item stands. Stage 1-3 were
requalified against the reconstructed tree at a812ba56. Stage 4 has five items;
two of them, FP-28 and FP-43, are closed.

The order below is the reviewed fix order of December 12, recovered from the
transcript, not the finding numbers. Each row carries the test the plan says
proves it, written before the fix. FP-44 follows FP-43 numerically and is not
in it.

| Stage | Item | State |
| --- | --- | --- |
| 1-3 | Contracts as reviewed | Requalified at a812ba56 (0 P1, 0 P2) |
| 4.1 | FP-28 authority attribution | Closed: pre-root lines refused; authority requires the root call id |
| 4.2 | FP-43 vision cancellation, repartition, decision evidence | Closed at 16fe76b8, accepted by the review |
| 4.3 | FP-27 | Closed and accepted |
| 4.4 | FP-30 | Closed and accepted: the barrier reconciles against a sealed producer inventory carried by the root result |
| 4.5 | FP-26 | Closed and accepted: local inputs build the manifest, remote evidence is allowlisted, the response digest is computed here |
| 5.1 | FP-54 | Closed and accepted |
| 5.2 | FP-22 | Closed and accepted: acyclic, unbranched, endpoint bound to a validated invocation |
| 5.3 | FP-36 | Closed and accepted: the deadline rejects every late return, on both paths |
| 6.1 | FP-16 | Closed: the shared audio inspection reads the data chunk and holds the file to its declared length |
| 6.2 | FP-25 | Closed: the plan's audio digest anchors the narration and the render evidence |
| 6.3-6.12 | FP-18, FP-37, FP-21, FP-44, FP-19, FP-51, FP-38, FP-39, FP-40+41, FP-20 | Closed with the stage: see the correction below |
| 7 | FP-14 -> FP-13 -> FP-12 -> FP-09 (review gate and push path) | Implemented, independent acceptance pending |
| Closeout | Whole-stage review, push, CI green, backup | Not started |

**Stage 5 CLEAR at 5d99e82c: 0 P1, 0 P2, all three items closed and accepted.**
FP-54 (closure is terminality by identity; reconciliation validates the
relationship and never closes the original), FP-22 (the replacement chain is
acyclic, unbranched, and its endpoint is bound to a validated invocation) and
FP-36 (the generation deadline rejects every late return, on both the return and
exception paths).

**Stage 4 CLEAR at 685d090e: 0 P1, 0 P2, all five items closed and accepted.**
FP-28, FP-43, FP-27, FP-30 and FP-26 are closed against their own contracts, not
against the plan's summaries of them - which is what the two partial verdicts in
this stage were about.

The earlier record in this file said Stage 4 was not clear after two of five
items. That was correct at the time and is superseded here; the history below is
kept so the correction is visible rather than overwritten. The review's message
of 14 December said FP-43 was the final Stage 4 entry; that recovery was
incomplete, and the recovered fix order in the transcript contradicts it:
Stage 4 is FP-28 -> FP-43 -> FP-27 -> FP-30 -> FP-26. FP-27, FP-30 and FP-26 are
open, and Stage 5 starts only after them. FP-30 needs 4.1 and 4.2 first; both are
closed, so the order is free to run as written.

A CLEAR that covers two of five items is not evidence that the stage is done.
Anyone quoting the FP-43 verdict later should read it as: FP-43 closed, and Stage 4
open at that point.

### What the FP-43 verdict does and does not mean

The review's own limits on that verdict, quoted as it stated them, because a
verdict quoted later without its caveats is how a limitation becomes a claim:

- "I have not independently inspected or executed commits 16fe76b8 and 7d37e265.
  Acceptance rests on the cumulative behavioural review and reported mutation
  results."
- "The latest test run excludes book shards, so it must not be described as
  full-repository verification."
- "The reconstructed-tree provenance limitation also remains unchanged."

The first of those has since been answered: the book shards have now run (see
below). The other two stand. Separately from these caveats, the verdict's scope
was FP-43 and not Stage 4: it closed one item of five.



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

## Redundant invariants: a category, and how to handle one

A redundant invariant is a check whose unsafe state is already refused by another
check that reaches it first. It is not the same thing as the duplication that
produced five defects in this repository, where one rule was written in two places
and one copy was unreachable in the sense of never running. Here both checks run
and both protect a reachable unsafe state; one of them simply cannot be the check
that fires.

How to handle one:
- keep it, because the two invariants protect the state for different reasons and a
  future change to one should not silently remove the protection;
- document the overlap where the invariant lives, and name it in the review batch
  with the mutation that survives and why;
- do not manufacture an internal-state corruption test whose only purpose is to
  kill that mutation. A test that reaches into private state to prove a redundant
  check fires is a test that will break for reasons unrelated to the invariant.

Three cases so far, all ruled the same way by the review: FP-30's terminal-set
equality, FP-22's endpoint terminal requirement, and FP-22's branch check, which
is unreachable because producer lifecycles are unique per start so the pairwise
identity check always fires first.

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
- A run whose output was cut short is not a pass. Nor is a run that reached
  green by leaving work out: report an exclusion as the specific test deselected,
  never as a whole file skipped, so the number always means what it says.
- A parity test between two implementations of one rule must fail when either
  side's field set, ordering or serialisation moves, not only when the two
  digest values happen to differ. A parity test that passes because both sides
  changed together proves nothing.
- A passing test is not evidence until you have seen it fail for the right reason
  and confirmed the harness reaches the code under test. A harness that quietly
  bypasses the code passes every test and proves nothing; the check is to mutate
  the fix and watch the named test fail. Confirm the run reached its own
  summary or produced its report file before reading it as green.
- A claim in a submission is a claim about what ran. Nothing goes into a
  submission that was not run, and no test is described as existing because it
  was intended. On 15 December a resubmission claimed two regression tests when
  only one had been written; the reviewer counted four tests in the file and
  found the missing one. Claiming a test exists is worse than not writing it,
  because it makes the record lie as well as the code.
- A gate that is weaker than CI is not a gate, it is a rehearsal. The local
  pre-push gate runs what CI runs, in the order CI runs it, or it does not count
  as having checked anything. On 15 December the local loop ran `ruff format`
  and never `ruff check` over the whole repository, so the tree looked clean
  until CI read it at 212c405b and both legs failed at `ruff check .`. The local
  gate is now `tools/local_gate.sh`; if CI gains a step, the script gains it in
  the same commit.

## The local gate

`tools/local_gate.sh` runs the `quality` job's steps in the job's order against
the working tree, fail-fast: revision under test, `ruff check .`,
`ruff format --check .`, `mypy`, the shadowed-definition check, the integrity
manifest check, the tokenizer-only probe (opt-in, it needs the network), the
node three.js resolution and `scripts/book_3d_measure_check.mjs`, the collect
count, the full suite with junit and coverage, the 95 package coverage floor and
the 60.84 GPU-driving script coverage floor.

Two steps sit differently on purpose. CI enforces the shadow and integrity
checks inside the full suite, through `tests/test_repository_integrity.py`; the
script runs them as their own steps first so a broken tree fails in seconds
instead of after the suite. They are an early read of the same checks, not extra
checks. Everything else is the same command in the same order.

What the local gate cannot cover, so a green local run is not a promise about
CI: the 3.11 matrix leg (the venv is 3.12 only), the clean-room install of
`.[dev]` plus the pinned `torch==2.6.0+cpu` on a fresh runner, the tokenizer
probe unless it is asked for, and the exact-checkout revision assertion, which
has no remote ref to compare against here.

The book gate below stays separate. It needs the `niche-models` extra and runs
for minutes, and CI does not run it either.

First run of the gate, on 4f113242, tree clean:

- Steps 1 to 9 green in 7 seconds: `ruff check .` clean over 470 files,
  `ruff format --check .` clean, `mypy` clean over 111 source files, no
  shadowed definitions in 378 modules, 3 integrity tests passed, node three.js
  and the render measurement green (genuine 0.5 against static 0, 334 sampled).
- The GPU-driving script coverage floor is green: 60 tests passed, 64% total
  against the 60.84 floor.
- The package suite was not run to completion locally. A full serial run takes
  longer than the two-minute command box this work runs in; the first quarter of
  the files reached 91% with no failure before the box cut it off. A cut-off run
  is not a pass, so the suite verdict for this tree is CI's, on the same commit.

One real finding came out of that first run, and it is the same class of error
as the lint gap. `tests/test_book_modal_cpu_launcher.py` spawns a child with a
bare `python`. Here `python` resolved to a compat shim outside the venv, so the
child died on a missing import and the test failed; on a CI runner `python` is
the setup-python interpreter with the dev extra installed, so the same test
passes. The gate now puts the venv first on `PATH`, which makes a bare `python`
mean what it means on the runner. A local gate that reports a failure CI cannot
see is as wrong as one that misses a failure CI can see.

## The book gate

The book tests are 129 files plus `tests/test_book_modal_cpu_launcher.py`. They
need the `niche-models` extra installed (`torch`, `transformers`, `accelerate`,
`soundfile`, `kokoro`); without it they fail on import, which is what a missing
environment looks like, not a code defect.

Run on the reconstructed tree at 0d38177e with those installed:
3939 tests passed, 0 failed, 10 skipped, plus the known pre-existing failure in
`tests/test_book_modal_cpu_launcher.py::test_real_child_cli_proves_source_pin_before_remote_compaction`,
which reproduces at the Stage 0 tip.

## Checkpoint destination

Owner-only Google Drive folder **Clipper private output checkpoints**,
id `1K1Jbn9r48xMRcb-zd_8D1XeomMLBdQnV`, on the default Workspace account
(mahmoud.bayoumi.mb@gmail.com). Both the folder and the uploaded bundles carry a
single owner permission and are not shared.

Standing step: after every accepted batch, upload the current git bundle there
with a timestamped name, `clipper-<tip>-<UTC timestamp>.bundle`, then list the
folder back and confirm the file and its byte size. A backup nobody has read
back is the same category as a gate nobody measured.

First upload: `clipper-069db34f-20261215T004327Z.bundle`, 6977083 bytes,
verified present with the same size after upload.

## Stage 6 closure and the first checkpoint push

Stage 6 CLEAR on the reviewer's verdict, recorded at 45ba27df: 12 of 12 work
items closed. The reviewer's landing restriction stands: the authorisation
workflow is the only file permitted in a push to main, and no push or live
production run is authorised by that review.

Push scope: `review/unified-tts-cleanup` only, on the owner's word of Dec 15.
Remote tip before the push: `11a58cbf8f743dece7f65906900997e046f20121`, the
Stage 0 checkpoint from Dec 12. The local branch is a fast-forward descendant of
it (153 commits), so the push needs no force and touches no other branch.

What the repository's own gate does with this push: `.github/workflows/ci.yml`
runs on push to `review/**` and validates after the push lands; nothing in the
repository can refuse the push itself, because the push gate was scrapped on
Dec 12 and nothing has replaced it. So this push is authorised by the owner and
by the Stage 6 verdict, not by an in-repo gate, and CI's result is the check that
follows it.

Push attempt, same day: `git push origin HEAD:review/unified-tts-cleanup` from this
environment failed with `fatal: could not read Username for 'https://github.com':
No such device or address`. There is no credential helper configured, `gh auth
status` reports no logged-in host, and no token is present in the environment.
Read access works because the repository is public; write access does not exist
here. No token was sought and no permission was widened. Remote tip after the
attempt: unchanged at `11a58cbf8f743dece7f65906900997e046f20121`.

Push outcome. The push was authorised by the owner's word of Dec 15 and by the
Stage 6 verdict, and it succeeded: `11a58cbf..e95ae78b` to
`review/unified-tts-cleanup`. Remote tip after the push, read back with
`git ls-remote`: `e95ae78b42baa068029c98e9e539f1cf5b3cc748`, equal to the local
head at the time of the push. No other branch was touched; `main` remains at
`40ea94649c09da95f9a5d45724383c75a6c894c6`.

Authentication used the saved vault item "GitHub token instinct_harness 7d"
through a credential helper that read the vault's private file inside the push
command. The token was never printed, echoed or written to a message, and the
vault file was deleted immediately after the push and its absence confirmed.

CI on the pushed checkpoints, read from the GitHub API against the exact SHA.

`212c405b`: run 49433497285, conclusion **failure**, both matrix legs (`quality
(3.11)` and `quality (3.12)`) failing at the `Run ruff check .` step. The failure
was real and was mine: seven lint findings, four of them in files this work
touched and three that had been in the tree unreported because the local loop
never ran `ruff check` over the whole repository, only `ruff format`. `mypy` was
also red on one finding in `verified_review_bytes`, where `review_obj` was typed
`object` and `.get` was called on it after the isinstance guard had been split.

Fixed forward rather than rewritten: `7434b258` fixes the lint and type findings
and touches no behaviour, with the affected tests re-run green afterwards
(`test_inline_recorder`, `test_modal_execution`, `test_ocr_opener_benchmark`,
`test_character_rig_contract`, `test_wan_keyframe_contract`,
`test_book_review_identity`, `test_books_chapter_host`). The pushed tip `212c405b`
was left in place, because the reviewer's rule attaches a verdict to an exact SHA
and a rewritten tip invalidates it.

`7434b258`: run 49433902890 was still in progress when this was written. Its
result belongs here as soon as it lands, against that SHA and no other.

## CI on the pushed checkpoints

Read from the GitHub API against each exact SHA, not from expectation. Times are
UTC, read at 01:22Z on 15 December.

| SHA | run | state | reading |
| --- | --- | --- | --- |
| e95ae78b | 49433491948 | failure | "Book OCR opener benchmark" workflow, 4 of 4 jobs, at the fetch step. Not the quality job. Pre-existing, see below. |
| 212c405b | 49433497285 | failure | `quality` 3.11 and 3.12, both at `Run ruff check .`. The lint gap the local gate now closes. |
| 7434b258 | 49433902890 | in progress | fix-forward for the ruff findings and the mypy error in the FP-39 review-bytes path. |
| 8d7eadda | 49435325981 | in progress | the CI record commit. |
| 76995af1 | 49436880879 | queued | the local-gate commit and this record. |

The OCR workflow failure is not this branch's work and not this branch's fault.
`scripts/ocr_opener_benchmark.py:190` reads `manifest["candidates"]`, and the
manifest it defaults to, `niches/book-source-candidates-v1.json`, has top-level
keys `schema`, `status` and `books`. There is no `candidates` key, so the fetch
step dies with `KeyError: 'candidates'` before it ever reaches the SHA-256
comparison the step is named for. The script never mentions `books` anywhere.
The same workflow failed the same way on b1d78597 on 7 December, a week before
this branch's first push, which is what makes it pre-existing rather than a
regression here. It is recorded as an open finding, not fixed in this commit:
the fix is a schema decision about which key owns the candidate list, and that
is not a decision to make inside a gate commit.

## The reviewer set is two, and there are no exceptions

The gate's code holds two reviewers, hardcoded: open-code-review and ChatGPT web.
His words, 15 December 2026, message phonemsg-01M9W3ZMZ8S6HMNSR4EM6XJZZW: "So
update the hardcoded rule for 2 reviewer instead of 3, and no exceptions."

That is the rule now, not a per-batch narrowing and not a parameter. Codex is out
of the required set. Nothing in this gate has an exception clause: there is no
bootstrap exemption, no owner-acceptance line to fill in later, and no path that
lets a commit move on fewer verdicts than the set requires.

Two reviewers is a smaller set, not a weaker gate. Both verdicts are still
required, on the exact pushed SHA, in both phases; the no-overtaking rule is
unchanged. The freeze and the destination scope check were cut from the enforced
gate on 15 December 2026 and are kept for the next stage - see
docs/stage7-review-gate.md, "The cut of 15 December 2026".

Three commits reached review/unified-tts-cleanup before this gate existed:
76995af1, 1470d256 and 7a0ecea1, all on 15 December before the gate came into
force. They predate the gate. Nothing is being accepted for them and no verdict is
written for them: a rule cannot be broken by something that came before it, and
writing a verdict nobody gave would be the one thing worse than the gap.

## The container reset, and why every local commit now gets a bundle

The workspace box was reset between runs at about 04:39 Cairo on 15 December and
the unpushed Stage 7 batch was lost: ten commits, five modules, their tests, the
hook and the doc records. The remote never moved past 7a0ecea1, so nothing about
the loss is visible on GitHub, and the Drive checkpoints held bundles older than
the batch, so they did not cover it either.

The batch was rebuilt from the transcript and is now committed as 18e5ef9,
4181626 and 1ed98f0, with the SHAs deliberately different from the lost ones.
Any verdict written against a rebuilt SHA is a verdict on a commit that exists
now; the lost SHAs are gone and no record should ever be compared against them.

The standing rule from here: every commit that exists only locally gets a Drive
bundle in the same run it is made, not one bundle at the end of a batch. A bundle
after acceptance is a trophy; a bundle before review is the backup. The
checkpoints so far, all in the Clipper private output checkpoints folder:

- clipper-18e5ef9-20261215T0439Z.bundle, id 1U7ouMdU23Nq_qmApnqDVRzwICEbdR9BK
- clipper-4181626-20261215T0441Z.bundle, id 1LmWCrt6zc6fWZFx_FrVWrUXGhVWufjn3
- clipper-1ed98f0-20261215T0441Z.bundle, id 1UwVSVHGP1AJk84r0CjU51f3MwWxxZtZF

## CI on the pushed SHAs, and the install fix that the lost batch got wrong

Every pushed SHA from 7434b258 to 7a0ecea1 failed at `Run the test suite` on both
legs, with the same 13 failures, 6218 passed, 4 skipped, 5 xfailed in about
11m45s, and 22 `No module named 'modal'` entries. The two causes were the
quality job installing less than the tests import, and a committed `node_modules`
symlink that CI's npm install replaces, breaking the clean-checkout test.

The fix in the lost batch was `pip install -e ".[dev,modal]"`, and building the
environment proved it unsatisfiable: the `modal` extra pins
`huggingface-hub>=1.24,<2` while `dev`'s `transformers==4.57.3` pins
`huggingface-hub<1.0`. That install would have failed before a single test ran.

It belongs next to rule seven, as its cousin: an extra's name is not evidence of
what it installs. The lost fix read as correct - the tests need modal, so install
the modal extra - and it was unsatisfiable, and the only reason anyone knows that
is that the environment was built instead of the name trusted. A gate that runs
the command is worth more than a reading of what the command should do.
The job now installs `.[dev]` and then `modal==1.5.5` on its own, and the
`node_modules` symlink is gone so npm owns that directory.

There has been no green CI on this branch since 11a58cbf. A branch that has never
had a green run is not one whose suites have been verified by anything but us.

## The required set is one reviewer now, at his later instruction

Superseding the section above, 15 December 2026, relayed by main at
11:10:12+02:00: "the ChatGPT plan quota is finished, so go back to ChatGPT web
only. Stop all ocr attempts."

The required set for this push is ChatGPT web alone. The reason is the second
reviewer's quota being spent on his plan, not its findings being acceptable: it
never read the commit it is missing from, so nothing of its was accepted, waived
or dismissed here. Revisit when he says the plan's window has reset; he has not
given the date. Adding a reviewer back is one line, REQUIRED_REVIEWERS in
scripts/review_verdicts.py, and REVIEWER_SET_DECISION beside it carries the
words, the reason and the revisit condition, asserted by
test_the_required_set_is_one_reviewer_by_the_owners_instruction.

Any sentence in these documents that says a commit was cleared by both reviewers is
superseded by this section: where only ChatGPT web is required, one reviewer cleared
it, and saying two would claim a verdict that does not exist.

## What the gate suite being green does not cover

The gate's own suites (tests/test_push_gate.py, tests/test_review_verdicts.py,
tests/test_repository_integrity.py) run in about fifteen seconds and are green at
every commit here. The whole tests/ tree, 263 test files, does not fit inside a
single run: a per-file pass reached 28 of them before the run budget ran out, so
every commit on this branch carries an unverified remainder rather than a green
repository.

The two files that did fail in that partial pass, tests/test_book_modal_cpu_launcher.py
(test_real_child_cli_proves_source_pin_before_remote_compaction) and
tests/test_book_public_rehearsal.py, were run at 73e7deb, at c766dc1 and at the
last accepted Stage 6 tip 45ba27df: the first fails identically at all three, so it
predates this work, and the second passes at all three (its earlier failure was not
reproducible and is recorded as such, not as fixed).

## Two live defects at HEAD, reproduced

The whole-tree review of the bounded set at a100326 (scripts/push_gate.py,
scripts/review_verdicts.py, scripts/store_schema.py, tools/hooks/pre-push, the
five gate test files and this repository's design document) came back NOT CLEAR
on seven findings, H01 to H07. Two of them are not claims: I built the case for
each and watched the gate. The rest (H03 raw values escaping in diagnostics, H04
transports canonicalising to one identity, H05 the store-only exemption's
breadth, H06 a refusal reported after the write succeeded, H07 tests that do not
pin what they name) are recorded as the reviewer's findings, unreproduced here.

### H02, reproduced: a destination alias reuses an obsolete clearance

The case: a fixture repository at A with B and C on the review branch, a real
bare destination repository, and the same repository named two ways - by its
absolute path, then by its file URL. The gate derives two different identities,
which is the defect:

- path identity `cdcd49aa951d5c1b804242b8297a8543d9704ba7aa8bed0ef96f9ec61057d857`
- file identity `5cd4e27da956b6832bc8de26a4b16117c4299472c3cd0494847d1aa287535ae2`

Both are digests of that fixture's path and URL, not stable values.

The sequence, with verdicts recorded so that no refusal below could be a
missing-verdict refusal:

1. Push B with remote tip A, destination as the path. Refused: "the checkpoint
   before this one ... no CLEAR post_push verdict recorded after
   2026-12-15T14:21:04.451679+00:00 for A". A was observed under the path identity.
2. Record A's post-push CLEAR. Retry the same push. Allowed: "P2 checkpoint".
3. Push C with remote tip B, destination as the file URL. Refused, the same
   checkpoint reason, now for B and under the second identity.
4. Record B's post-push CLEAR. The remote now returns to A.
5. Push B with remote tip A again, destination as the path. **Allowed**, exit 0,
   "P2 checkpoint", empty stderr.

Step 5 is the defect. A's post-push clearance predates the remote moving to B and
back, and the gate accepted it, because the move happened in the other identity's
history and the path identity's generation for A never saw it. The store ends
holding two open generations for one physical ref, one per identity, each with
its own receipt.

### H01, reproduced: a refused push closes a generation and opens its replacement

Two refused pushes against the same destination, with no verdicts recorded:

1. First refusal, remote tip A: exit 1, and the store is created with generation
   1, open, one receipt for A.
2. Second refusal, remote tip B: exit 1 again, and the store now shows generation
   1 with `closed: true` and generation 2 open with a receipt for B.

So the authorisation state moved on a refusal, and specifically by the
close-and-replace operation that the generation model uses to say "the tip
moved, review it again".

### What a fix would have to do, in prose

**H02, identity.** The identity has to be computed from what git resolves the
destination to, not from how it was spelled. The transports and spellings that
have to land on one identity for one repository, named explicitly so a later
reader knows what was considered and what was not:

- an absolute filesystem path, and the same path with `file://`
- `ssh://host/path`, and the scp-style `host:path` git accepts for the same
  destination
- `https://host/path`
- a named remote (`origin`), which resolves through the remote's URL to one of
  the above

The path-versus-`file://` pair is the one we reproduced, and it is only that: a
representative, not the whole set. Fixing only that pair leaves the defect intact
for the others.

**Migration, and why this one has nothing to migrate.** My first read of this was
that a digest-only store makes re-keying impossible and therefore forces a schema
change or a choice between two kinds of loss. That is wrong for this store, and
the reason belongs in the record: nothing on this branch has been pushed, the
store is a day old, and it exists only in this working environment. It is not
authoritative anywhere, so the identity rule can simply be corrected and every
live ref re-observed. No migration, no alias table, no reversible form of the
destination kept for its own sake. The one requirement is that the change does
not silently drop the open generations a store already holds: it re-observes and
writes fresh ones, and the old ones stay readable as history rather than being
deleted. If a store ever does become authoritative, this reasoning stops
applying and the digest-only problem returns in full.

**H01, append-only on refusal.** A refusal may append what git reported, but must
not close a generation or open a replacement. That changes what a generation
means: a generation is currently "a period in which the ref's tip was constant",
and the gate infers a tip change from two observations. Append-only turns the
observations into a receipt log, and the checkpoint question becomes "is there a
CLEAR post_push verdict after the latest receipt for this tip" rather than "after
this generation's observed_at".

The receipt log is a cleaner model than the one it replaces, and that is worth
saying plainly rather than presenting this as a patch to the generation model.
"When was this tip last seen, and has it been cleared since then" is the question
the gate is actually asking; "which generation is current" is a derived thing
that exists only because the store chose to represent observations as periods.
Under the receipt log, the answer comes from the receipts directly, and a refusal
that appends cannot move the checkpoint, because appending is not closing. That
is also why the test churn is one file and not the suite: four tests assert the
survival of what git reported and are untouched by the change in representation,
and one test asserts the representation itself. The four tests that currently require a refused
push to write - test_a_retry_after_a_refusal_keeps_the_checkpoint_observation,
test_a_frozen_ref_still_records_what_git_reported,
test_an_observation_survives_a_refusal_raised_while_deciding and
test_a_shallow_refusal_still_records_what_git_reported - all survive unchanged,
because each asserts that what git reported survives a refusal, not that a
generation closed. What does need rewriting is
test_a_returning_tip_opens_a_new_generation_and_needs_fresh_reviews, which
encodes the close-and-replace model directly: under a receipt log the returning
tip is a new receipt, and the test has to assert the fresh-review requirement
from the receipt timestamps instead of from generation ordinals.

Neither fix is written here. Both wait on his answer to the two questions: whether
a refusal may change authorisation state or only append what it saw, and whether
destination identity must unify the transports git treats as one repository.

### H03 to H07, reproduced or not

Each of these was run against real fixtures the same way as H02 and H01. Two
reproduced, one reproduced in part, one did not reproduce, and the last
reproduced as a gap in the suite rather than as a defect in the gate.

**H04, reproduced as a table.** This is the same class as H02, enumerated: every
spelling below names one repository, and the table says whether the gate gives
the pair one identity. Digests are from one fixture run.

| spelling A | spelling B | one identity? |
| --- | --- | --- |
| absolute path `d356e3c2b404425a…` | its `file://` URL `a714e5d100e41cb8…` | no |
| absolute path | the same path with a trailing slash | yes |
| relative `../dest.git` | the absolute path | yes |
| named remote `origin` `cedbc7a60286fca3…` | the URL that remote points at `d356e3c2b404425a…` | no |
| named remote `origin` | the `file://` URL of the same repository `a714e5d100e41cb8…` | no |
| `https://host/repo.git` `21f2604bc720084b…` | `ssh://host/repo.git` `76f3f9d59334bfd4…` | no |
| `ssh://host/repo.git` | the scp-style `host:repo.git` `e18022db03723a68…` | no |
| `https://host/repo.git` | `https://host/repo` `5e6d0a6e51bddafa…` | no |
| `https://user:pw@host/repo.git` `94d92dba783c0f93…` | `https://host/repo.git` | no, and deliberately so: userinfo is identity by design |
| a path | the same path upper-cased `3bc40bcce4efb3ae…` | no, which is correct on a case-sensitive filesystem |

Two lines in that table need their mechanism stated, because the table alone
overstates one and understates the other.

The named remote is read as a path, not resolved as a remote: `origin` contains no
colon, so it fails the short-form test and falls through to the path form, where it
resolves against the repository as `<repo>/origin`. That is a digest of a path that
does not exist. The gate does not consult git's configuration to learn what
`origin` points at, and in practice git invokes the hook with the remote's URL as
its second argument rather than the name, so this row is a property of
`destination_identifier` called with a name rather than something a normal push
reaches. It is recorded because it shows the gate has no notion of a remote name at
all: any future path that passes one will silently get a path identity.

The transports are the sharper half. `https://host/repo.git`, `ssh://host/repo.git`
and `host:repo.git` are three spellings of one repository and the gate gives them
three identities, which is H02's defect reachable without any `file://` alias.

**H03, not reproduced.** Three attempts, and no raw value reached the output:
a destination carrying `https://user:<password>@host/repo.git` (refused on the
checkpoint, output carried no password); a malformed record whose ref contained a
password-shaped token (refused, no token printed); and a short sha carrying the
same token (refused, "sha digest 310280ad1cb4"). What I ran is narrower than the
claim - the reviewer's H03 was about the diagnostic constructor in general, and I
did not exercise a path where git's own stderr is forwarded - but on the three
paths I did build, the digest rule held.

**H05, reproduced.** A commit changing exactly one path, `docs/review-verdicts.json`,
was accepted as `P1 1 store commit(s)` and the push was allowed, and the store it
carried held a CLEAR row for an unrelated commit (`bbbb…`, source "unrelated row,
no review of it") which survived the gate untouched. So the exemption checks that
the committed store clears the parent, and does not constrain what else that store
says. A store-only commit can add or remove verdicts for any commit, as long as it
also clears its parent.

**H06, reproduced in part.** The refusal-after-write half is real and is the same
finding as H01: the gate exits 1 with the store already changed. The duplicate-row
half is not reachable through the gate, because the gate never writes verdict rows
- `record()` is used only by the store CLI, and it validates before it saves. So
the severity of H06 sits in the gate path, where it duplicates H01, not in a
duplicate verdict row.

**H07, reproduced as a suite gap, then corrected.** I mutated `_digest` to return
the raw value instead of a digest, which breaks the rule that the gate never prints
what it rejected. All five gate suites stayed green - 140 passed - with the only
failure being the integrity-manifest test, which failed because the file changed
without a manifest update, not because any test noticed the leak.

The reviewer then pointed out why that proved less than I claimed: `_digest` had no
callers. The destination refusal computes its digest inline, a few lines away, and
the mutation I ran was on dead code. So the honest statement is that the suite did
not catch a mutation in an uncalled helper - a real gap, but not the gap I
described. The rule that matters is the inline one, and once the reviewer's new
tests were in place I mutated that inline digest to print the raw value and the
hook test failed on the assertion that the credential is absent from the output.
Both mutations now fail, so the rule is pinned where it is actually used.

Two tests were added by the reviewer for this: a hook-level test that puts a
password-shaped token inside a destination and asserts it never reaches stdout or
stderr while the refusal still happens, and a unit test on the helper itself.

## Two designs that touch the same part of the store

Both come out of the same afternoon and they are written together because they
change the same file, not because they depend on each other. Whether they can land
separately is answered at the end.

### A. The checkpoint anchor becomes commit-addressed

What the code does now. `decide()` asks two questions and only one of them is about
destinations. P1, "were the commits being pushed reviewed", is already keyed by sha:
`require_clear_in(data, reviewed)` over the exact commits in the range. P2, the
checkpoint, looks its timestamp up through three keys at once -
`receipt_time(data, destination, record.remote_ref, remote_sha)` - and then requires
a CLEAR for the checkpoint commit recorded after that instant. The verdict is
commit-keyed; the anchor is not. That asymmetry is the whole of H02: the excursion
to another identity hid the fact that the checkpoint had moved and come back.

**Schema delta.** One new top-level key:

```
"tips": { "<40-hex commit>": "<ISO instant>" }
```

"Last time this commit was reported as a ref's tip, anywhere." The rule, as amended
below, is: the entry is written with the instant of the current report when the
report changes the current tip of a ref, or when the map has no entry for a non-null
tip the report repeats; it is *not* rewritten when a report repeats a tip the map
already holds. The last part is what keeps
`test_a_retry_after_a_refusal_keeps_the_checkpoint_observation` true: a refused push
that is retried must not reset the clock on the checkpoint it just observed. The
return to a previously seen tip does change the current tip, so it does update the
entry, and that is what closes H02.

**The migration clause, and why it exists.** A store written before A has generations
and no `tips` key. Its current generation's tip is what the destination holds, and on
this branch nothing has pushed, so the first push after A reports exactly that tip -
a repeat - and under the rule above without the second clause nothing would be
written. The next push would report it again, and the next. The map would never be
populated, every push would refuse with "no observation of it", and no clearance
could help, because the refusal is that the gate never saw the tip. That is a
deadlock, and it is not hypothetical: it is the state this branch is in.

The clause writes the entry on that repeat, **with the instant of the report**, never
with the generation's historical timestamp. That distinction is the whole of it. A
backdated anchor would let a clearance recorded before the migration still count
after it, which is the route the reviewer found by executing the scaffold; an anchor
carrying the report's instant rejects it. In both cases the entry is never older than
the report that wrote it, so the error is always toward asking for a review rather
than accepting one: a fresher anchor can cost a review round, and cannot grant a
clearance.

**P2 after the change.** `observed_at = data["tips"].get(remote_sha)`. The
destination and the ref drop out of the security path entirely. Generations stay
exactly as they are and keep being written; nothing security-relevant reads them.

**Refusal messages.** The two that exist keep their shape, with the anchor now
coming from the tips map:
- no entry: "push refused: <sha> is the tip <ref> replaces, and this gate has no
  observation of it; a post-push review cannot be ordered against a push nobody saw"
- stale clearance: "push refused: the checkpoint before this one. <sha> has no CLEAR
  post_push verdict recorded after <instant> from <n> required reviewer(s)", with the
  per-reviewer lines it already prints.

**Tests that encode the old behaviour.**
- `test_a_retry_after_a_refusal_keeps_the_checkpoint_observation`: survives, and it
  is now the test that pins the "a repeated report does not rewrite the entry" rule.
  It needs no edit, but it changes meaning from an implementation detail to a
  stated property.
- `test_a_checkpoint_cleared_only_before_its_observation_is_refused`: survives
  unchanged; the anchor is still a time.
- `test_a_new_destination_key_does_not_reuse_old_observations`: this one is about
  destination keys, and after this change a new destination key cannot reuse an old
  observation because destination keys no longer grant anything. It should be
  rewritten to assert the new property - a clearance recorded before the last report
  of the checkpoint does not count, whatever destination reported it.
- `test_a_returning_tip_opens_a_new_generation_and_needs_fresh_reviews`: survives,
  and should gain an assertion on the tips entry, because the fresh-review
  requirement now comes from there rather than from the generation ordinal.

**New tests.**
1. The H02 sequence, run as one test: observe A, clear it, observe B, clear it,
   return to A, then advance from A. It must be refused. Under two identities it
   must still be refused, because identity no longer participates.
2. A branch-conflation test, pinning the conservative behaviour deliberately: the
   same commit as the tip of two different refs, cleared once, then reported again
   as the tip of the second ref, requires a fresher clearance for both.
3. A test that fails if the protection is removed: drop the tips update on a return
   to a previously seen tip, and test 1 must fail. That is the mutation to state in
   the commit message, and it is the test that makes the change worth having.
4. The migration deadlock: a pre-A store whose current tip is reported again, under
   the rule without the second clause, must stay refused forever; with the clause it
   must recover.
5. The reviewer's counterexample: a pre-A store carrying a valid post-push CLEAR
   recorded after its generation, then the migration report. With the anchor backdated
   to the generation's timestamp the old CLEAR must be accepted - the route - and with
   the anchor carrying the report's instant it must be refused, a fresh CLEAR must
   then be enough, and a later repeat must not reset it.

**The scaffold, and what it found.** Before any patch existed, the design was executed
against a stub of the P2 path outside the repository, with thirteen tests written to
the list above. Three things came out of that, in order:
- The first run failed the migration case: the rule as first written has no second
  clause, and a pre-A store is deadlocked by it. Fixed by the clause above.
- The clause as first stated wrote the generation's own timestamp into the entry. The
  reviewer executed the stub against that and produced the counterexample in new test
  5: a clearance recorded before the migration still authorised the first push after
  it. Fixed by requiring the report's instant.
- With both corrections the thirteen tests pass, the stated mutation fails exactly one
  test (the H02 one, on the assertion that a stale clearance must be refused), and the
  backdated variant fails the counterexample test.

**The lesson, which is the reason this section exists.** Both times, the design was
internally consistent, and a careful reader - the reviewer included - would have
implemented it faithfully. Both times, reading it back found nothing. A rule that
describes what code should accept or refuse is checked by the same mind that wrote
it, so it is checked for consistency rather than for behaviour, and consistency is
exactly what a rule with a wrong case still has. Executing it against a stub found the
wrong case in one run, twice in one evening - this and B's legitimate-case bug below.
That is now a rule for this document rather than an anecdote: any design here that
says what code should accept or refuse gets a throwaway implementation and a handful
of cases run against it before it is believed, and the design is corrected from what
the run shows, not from what the prose sounds like.

**Acceptance criteria for A's commit, written down so they are not quietly dropped.**
- The H02 exploit probe that exists today, which asserts refusal under two identities,
  stops being meaningful once the revert restores two identities for one repository.
  It is rewritten in A's commit to assert the refusal for the right reason - the
  checkpoint moved and came back - rather than kept as it is.
- The tips entry is not rewritten by a repeated report of the same tip.
- A store with no `tips` key is refused or re-observed deliberately, not crashed on,
  and the migration entry carries the instant of the report rather than the
  generation's timestamp.
- The mutation in test 3 is run and its failure is quoted in the commit message, and
  the backdated variant in test 5 is run and its acceptance quoted with it.
- The reviewer's design verdict on the amendment is recorded: NOT CLEAR as first
  scaffolded, CLEAR with the fresh-timestamp amendment, subject to implementation
  verification.

**What a generation means after A, in one sentence, so no future reader mistakes
bookkeeping for permission.** After A a generation is a record of what the gate
observed about one ref at one destination and when - diagnostics and evidence of what
was seen - and it authorises nothing: no clearance is satisfied by a generation, and a
reader who finds a generation current has learned what the gate saw, not what it will
allow.

**What this costs.** A commit that is the tip of two branches now needs the fresher
clearance for both, which is conservative and, on a single-branch workflow, close to
free. A store written under the old rule has no `tips` key; the first push that
reports its current tip populates the entry and is refused for the clearance, so the
cost is one review round - not one refused push, which is what this section said
before the scaffold was run, and which is only true if the store's current tip and
the destination's differ. The generations it already holds stay readable.

### B. A store-only commit may record its parent's clearance and nothing else

What the code does now. `classify_commit()` treats a commit as exempt when it
changes exactly one path, `docs/review-verdicts.json`, and the store it carries
contains a CLEAR for its parent. It does not look at anything else the store says.
Reproduced: a store-only commit carrying a CLEAR for an unrelated commit, with the
source "unrelated row, no review of it", was accepted as "P1 1 store commit(s)" and
the push was allowed.

**The rule.** A store-only commit may change exactly the rows its own parent's
clearance justifies: rows added for the parent, by a required reviewer. Any other
addition, removal or rewrite in that commit is a refusal.

**Schema delta.** None. The check is a comparison of two decoded stores - the
parent's blob and the commit's blob - and needs no new field.

**What the comparison allows, precisely.**
- `verdicts[parent][reviewer]` may gain rows, and a reviewer key may appear for the
  parent where the parent had none - that is the ordinary first-verdict case, and it
  is not an exception to the rule but the rule's main use.
- Existing rows for the parent may only be appended to. Rewriting or removing one is
  a refusal, and so is an empty reviewer entry.
- The parent's entry must name the parent.
- Every other key of `verdicts` must be identical.
- `observations` must be identical.
- Anything else the store holds must be identical.

**Refusal messages.** One per kind of change, naming the commit and a digest of the
offending key rather than the key:
- "push refused: <sha> changes only the verdict store, and that store also adds a
  verdict for a commit other than its parent (<digest>)"
- "... also removes a verdict for (<digest>)"
- "... also rewrites the observation history"

**The legitimate case, which is the one that must keep working.** The ordinary way a
verdict gets into the store: a reviewer clears a commit, `record()` appends a row, and
that change is committed alone. That commit's parent is the commit the row names, so
it is allowed. If a store-only commit ever needs to record verdicts for two commits
at once, the design says split it into two commits, and that is a deliberate
restriction rather than an oversight.

**Tests that encode the old behaviour.** The five store-commit tests that exist -
`test_a_store_commit_whose_store_does_not_clear_its_parent_is_refused`,
`..._with_a_duplicate_key_does_not_qualify`, `..._whose_entry_disagrees_with_its_key_does_not_qualify`,
`..._that_is_a_symlink_does_not_qualify`, `..._that_is_not_utf8_text_is_refused` - all
survive, because they test the committed store's shape and its parent clearance, and
neither of those changes. What none of them tests is that the *rest* of the store is
untouched, which is the gap.

**New tests.**
1. The reproduced case as a test: a store-only commit that adds a CLEAR for an
   unrelated commit must be refused, and the message must name it.
2. A store-only commit that removes an unrelated NOT CLEAR row must be refused.
3. A store-only commit that rewrites the observation history must be refused.
4. The legitimate case as a test: a store-only commit that only adds the parent's
   CLEAR is exempt, so the fix cannot be satisfied by refusing everything.
5. A test that fails if the protection is removed: delete the comparison and test 1
   must fail.

**What this costs.** Nothing in the normal flow: one verdict, one commit. What it
stops is a store-only commit carrying verdicts for commits nobody reviewed, which is
the fail-closed rule applied to the one commit shape that could otherwise write its
own authorisation evidence.

**Why this was probed and not reasoned.** The rule above was written first, in prose,
and it was wrong. Not in a corner: in the case that happens every single day, the
first verdict recorded for a commit. I had read the rule back to myself, found it
consistent, and would have shipped it confident. Ten lines of throwaway code outside
the repository found it in one run.

That is the argument, and it is not "tests are good". It is narrower: prose rules are
checked by the same mind that wrote them, so they are checked for consistency rather
than for behaviour, and consistency is exactly what a rule with a wrong case still has.
The probe cost less than the paragraph explaining it. Any rule in this document that
describes what code should accept or refuse is worth that treatment before it is
believed, and the next person reading this will be as confident as I was.
**Probe result, and the correction it forced.** I wrote the comparison as a throwaway
script outside the repository and ran seven cases through it: the legitimate
single-verdict commit; a CLEAR for an unrelated commit riding along; an unrelated NOT
CLEAR removed; a rewritten observation history; a parent row plus an unrelated row;
two rows for the parent by the same reviewer; and a parent entry naming a different
commit.

The first run refused the legitimate case. My rule as written said
`verdicts[parent][reviewer]` may gain rows, and the implementation read that as "the
reviewer key must already exist", so the ordinary first verdict - where the parent has
no entry at all - was refused. That is exactly the gap reasoning does not find: the
rule was right in prose and wrong in the only case that happens every day. With a
reviewer key allowed to appear for the parent, and the parent's entry required to name
the parent, all seven cases behave as designed. Both clarifications are now in the rule
above rather than only in the probe.

### C. The store can record the reviewers he named, and a verdict says where it came from

This one is not an exploit. It is a gap between the rule and the build: he wrote that
nothing pushes without three named verdicts, and the store cannot record two of them.

**What the code does now.** The gate requires a CLEAR from each name in
`REQUIRED_REVIEWERS`, a hardcoded tuple that today holds one name, `chatgpt_web`. It
never counts distinct reviewer keys. The keys a row may carry are the two in
`REVIEWERS`: `chatgpt_web` and `open_code_review`. Any other key is refused twice
over - the CLI's `--reviewer` accepts only those, and the store's schema validates
every reviewer key against the same list - so a Codex verdict cannot be written, and
would not decode if it were.

The history is worth recording because it settles what kind of defect this is. The
first build of this store, after the container reset, carried all three keys -
`chatgpt_web`, `codex`, `open_code_review` - and required all three by iterating the
dict. `7d3dd30`, the commit that made the reviewer set two at his instruction, deleted
the `codex` key while keeping the other two. `403b11b` later made the required set one
name and did not restore it. So every verdict recorded since the set was cut is a
`chatgpt_web` verdict by construction, and nothing noticed, because with one reviewer
required the absence was invisible.

**Provenance is not a record either.** The `model` field is optional and holds
whatever the caller passed. In the store as it stands: 23 rows carry `"High"` in the
model field with effort `"high"`, 15 rows carry no model, one carries `"GPT-6.2"`. An
effort typed into a model field is not evidence of who reviewed anything. And the
thread cannot supply it either: on 2026-12-15 the page carried no per-message model,
the conversation endpoint returned 404, and the composer's mode had been switched
between reading and sending. We could not say which model answered.

**The principle, stated before the schema because the schema follows from it.** A
verdict records what can be proved and marks the rest unknown. What we can prove: the
thread, the message, the reply and its digest, the mode and model label captured at
the moment of sending, and the time. What we cannot prove: which model inside that
thread produced the text, when the label and the message disagree or the capture is
missing. A field that must be filled gets guessed; a field that can say `unknown` gets
the truth. So `unknown` is a legal value in every provenance field, and choosing it is
part of recording a verdict rather than a failure to.

**Schema delta.** Two additive changes, and a bump with a migration:
- The store's schema goes from 2 to 3, because a row's shape changes and a reader must
  be able to tell which shape it is holding.
- The migration fills `provenance` on every existing row with the all-unknown record and
  marks it `legacy`, which is the honest description: the field was filled by migration,
  not by a reviewer. Without it C refuses every row in the store as it stands - all 39
  of them carry no provenance - and the gate refuses every push, which is the same
  failure shape as A's deadlock and was found the same way, by running the real store
  through the validator.
- A row added to a schema-3 store without provenance is still refused: the migration is
  a one-time allowance for history, not a hole for new rows.
- `REVIEWERS` regains `"codex": "Codex"`, so the third name can be stored.
- Each verdict row gains a required `provenance` object with seven fields, each a
  string that is either a value of the right shape or the word `unknown`:
  `mode` (`codex`, `chatgpt` or `unknown`), `model`, `effort`, `thread`,
  `reply_digest` (`sha256:` and 64 hex, or `unknown`), `captured_at`, and `capture`
  (the saved screenshot's path or digest, or `unknown`).

**What stays policy, and must.** `REQUIRED_REVIEWERS` is untouched. Restoring a key is
schema; what a push must be cleared by is his decision record, and today it is one
name. A change that made the required set every known key would refuse a store that
satisfies his rule today, and with the other two reviewers out of quota nothing could
be pushed at all. That is the mutation below.

**Refusals.**
- "push refused: the verdict at <sha>/<reviewer> records no provenance; a verdict that
  cannot say where it came from is not a clearance"
- "push refused: the provenance at <sha>/<reviewer> does not say <field>; every field is
  a value or the word unknown, chosen rather than omitted"
- "push refused: the provenance at <sha>/<reviewer> gives the mode as <value>, which is
  not one of codex, chatgpt, unknown"
- "push refused: the verdict at <sha>/<reviewer> records <value> in the model field, and
  that is an effort, not a model; record it as the effort and mark the model unknown"
- "push refused: the gate requires a verdict from <name> and knows no such reviewer, so
  no push could ever be cleared; add the key before the requirement"

The last one replaces an accident. Today the required set being a subset of the known
keys is held by a test on two constants; a name added to the requirement without a key
would `KeyError` on the label lookup inside the refusal builder rather than refuse.

**Existing tests, and what happens to them.**
- `test_the_required_set_is_one_reviewer_by_the_owners_instruction`: survives, and
  gains the assertion that the known set is the three names.
- `test_a_reviewer_the_policy_does_not_require_cannot_clear_the_gate`: survives, and
  becomes the pin for the schema-policy boundary - a codex CLEAR is now storable and
  still does not clear a push.
- `test_a_row_with_no_source_or_no_phase_is_refused`,
  `test_a_field_the_schema_does_not_declare_is_refused`,
  `test_a_declared_field_with_the_wrong_shape_is_refused`: survive; `provenance` is a
  declared field now, so it joins the shape cases.
- Every test that builds a row through `record()`: unchanged in intent, and unchanged
  in body only because `record()` gains a required `provenance` argument that the
  `_clear()` helper supplies once. A required argument rather than a default is the
  point - a default would let a caller record a verdict without ever deciding what it
  can prove.

**New tests.** Fifteen, in a stub outside the repository, all run.
1. A `codex` verdict can be recorded. (The rule becomes expressible.)
2. Restoring the keys does not change what a push needs: a store with codex and
   open-code-review clearances and no ChatGPT one is still refused, naming ChatGPT.
3. The required set is still one name, and the known set is three.
4. A required name with no key is refused with a message, not crashed on.
5. A row with no provenance is refused.
6. An effort in the model field is refused.
7. `unknown` is legal in every field and still clears - so honesty is not a refusal.
8. A provenance missing one field is refused.
9. A mode outside the three is refused.
10. A verdict still needs its verdict and its phase: C adds requirements and relaxes
    nothing.
11. Mutation: remove the effort check and test 6 fails.
12. Mutation: remove the provenance requirement and tests 5, 6, 8 and 9 fail.
13. Mutation: require every known key and a store that satisfies his rule today is
    refused.
14. A store written before C is migrated rather than refused: a schema-2 row with no
    provenance validates after migration, carries the all-unknown record and is marked
    legacy, and its clearance still counts.
15. A row added after C without provenance is still refused, so the migration does not
    become a hole for new rows.

**The mutation results, quoted.**
```
clean:                        15 passed
no effort check:              FAILED test_an_effort_in_the_model_field_is_refused
                              1 failed, 12 passed
no provenance requirement:    FAILED test_a_row_with_no_provenance_is_refused
                              FAILED test_an_effort_in_the_model_field_is_refused
                              FAILED test_a_provenance_that_omits_a_field_is_refused
                              FAILED test_a_mode_that_is_not_one_of_the_three_is_refused
                              FAILED test_a_store_written_before_c_is_migrated_rather_than_refused
                              FAILED test_a_row_added_after_c_without_provenance_is_still_refused
                              6 failed, 9 passed
require every known key:      FAILED test_the_requirement_after_the_keys_is_still_one_name
                              FAILED test_unknown_is_a_legal_provenance_and_still_clears
                              2 failed, 11 passed
```
The provenance mutation takes four tests rather than one, and that is honest rather
than sloppy: removing the requirement removes every check that reads the object. The
effort check is the surgical one.

**The evidence standard, which needs no approval and starts now.** Every submission to
a reviewer is captured at send time - the composer's mode and model label visible in
the screenshot - and saved beside the reply, with the reply's digest. That is evidence
gathering, not a gate change, and it is the only part of C that does not wait for his
word. It also closes the specific hole this section opened: on 2026-12-15 we could not
say which model produced a verdict, and a capture taken before sending would have
answered it.

**Is it stricter?** Yes, or identical, at every point. Two more keys means two more
names a row may carry and no fewer checks; a required provenance object with seven
required fields is strictly more than an optional model and effort; `unknown` widens
what an honest row may say without widening what counts as proof; and the requirement
itself is untouched. Nothing here makes a verdict easier to record than it is today.

**What it costs.** One more argument at every call site that records a verdict, and a
screenshot per submission. In exchange the gate can express the rule it was built to
enforce, and a later reader can tell a recorded verdict from a claimed one.

### D. The anchor refreshes on every report, and a retry is identified by the push

A as approved still lets a return pass when the excursion was reported under a
different spelling of the same repository: the anchor is commit-addressed, but whether
it refreshes is decided per destination and ref. Two amendments were tried against a
stub and both failed. The first keyed the refresh by destination, which closes nothing
across separated spellings. The second keyed it by ref alone, which closes that case
and opens a worse one: an unrelated repository reporting the same ref name can suppress
a refresh, turning a refusal into an acceptance, and a deletion reported by another
identity leaves the pre-deletion anchor standing. Both were executed, not argued.

**The rule.** `tips[commit]` is written on *every* report of that commit as any ref's
tip, with the instant of that report. No repeat exception, no migration case, no
destination, no ref. Nothing decides whether a refresh happens, so nothing can suppress
one.

**What keeps the retry property, since the anchor now moves on every report.** A retry
is identified by the push, not by the report stream. The gate already knows the triple
it is deciding on - `local_sha`, `remote_sha`, `remote_ref` - so it records the anchor
each refusal used:

```
"attempts": {
  "<local sha>|<remote sha>|<ref>": {
    "anchor": "<ISO instant>",
    "refused_at": "<ISO instant>",
    "refusal": "<short digest of the refusal text>"
  }
}
```

At decision time P2 uses `min(tips[remote_sha], attempts[triple].anchor)` - the older of
the fresh observation and the anchor the refused attempt used. An identical retried
push therefore reuses the anchor its own refusal used, so the reviews obtained between
the two attempts still count, and the clock does not move. A push that differs in any
of the three fields is a different push and gets the fresh anchor.

**Written only by the gate, at a refusal, and evicted.** A record is written when the
gate refuses a push, and deleted when a push with that triple succeeds. It expires 24
hours after `refused_at`, and the store keeps at most 32 records, dropping the oldest
first. Expiry is checked on every read as well as evicted on every write: a record that
outlives its window must stop counting even if nothing has written to the store since.
The first stub written for this section enforced expiry only on write, and a test
caught it - the record was still used a day later. After expiry the retry needs a fresh
clearance: the cost is one review round after a gap of more than a day, and that is the
price of not letting a refusal record live indefinitely.

**Deletions and ref creation.** A deletion is a push with `remote_sha` of forty zeros
and its record is written the same way; a created ref has no checkpoint and P2 does not
run for it.

**What this changes and what it does not.** It adds one top-level key to the store, so
it is a gate change and needs the owner's word; it does not reopen anything already
decided - identity stays out of the security path, the required reviewer set is
untouched, and the refusal texts keep their shape. It is strictly more state than A and
strictly less leniency than a ref-keyed map, because the record is per push and lives in
the repository's own store rather than being shared across repositories.

**Evidence.** Eleven tests, run against a stub outside the repository: 11 passed. Two
mutations, each failing the tests that pin it - ignoring the attempt record fails the
retry test and the forget-on-success test (2 failed); refreshing only on a change, which
is A as approved, fails six, including the excursion, the unrelated-repository case, the
deletion case and the retry-without-a-record case.

**Ways this could still be wrong, listed so the reviewer has somewhere to aim.**
1. The record is a clearance-granting artifact written by the gate itself. It only ever
   relaxes P2, never P1, and it expires - but it is the one place where the gate writes
   something that can make a later decision easier, and that deserves an adversarial
   read.
2. A refusal for a reason other than the checkpoint (P1, P3, P4) still writes a record.
   That is intended, because the retry case is exactly "the reviews arrived, push the
   same thing again" - but it means a record exists whose anchor was never the thing
   that refused the push.
3. The expiry window is a judgement: 24 hours costs a review round to a retry that
   comes back later, and a shorter window costs more of them.
4. The triple includes `remote_ref`, so retrying the same commits under a different ref
   name needs a fresh clearance. Conservative, and worth stating so nobody is surprised.
5. If a clone's store is copied to another clone, its records travel with it. The
   records are scoped by commit and ref, so the exposure is a stale anchor, bounded by
   expiry.
6. `min()` is the lenient direction by construction. If `tips[remote_sha]` were ever
   missing while a record exists, P2 would use the record's anchor alone; the no-entry
   refusal for a commit never seen must still fire, so the record can only ever speak
   for a commit the gate has observed.

### If he chooses to carry A as it stands instead: what the hole actually lets through

Plainly, and without gate vocabulary. P1 is untouched by this hole: every commit being
pushed still needs a clearance from a required reviewer, so no unreviewed commit rides
in on it. What the hole skips is the *fresher post-push clearance of the checkpoint*:
after the branch has moved to another commit and come back, a push continuing from the
old tip is allowed on the clearance granted before the excursion, when it should have
needed one granted after.

Who could use it: anyone who can push to the repository, which by the owner's own
decision is himself and this agent - both inside the trusted boundary. Using it
deliberately means pushing the branch to another commit and back under a second
spelling of the same repository, then pushing the new work under the first spelling. The
gain is one skipped review round on the checkpoint; the loss is that the checkpoint's
clearance no longer means "reviewed after the branch last moved".

Can it happen by accident: yes, and that is the honest answer. It needs only two
spellings of one repository - an `https` remote and an `ssh` one, a local path and a
URL, a mirror - and a branch that moved and came back, which a rebase, a revert or a
force-push does. Nothing about that is exotic in this workflow, which is why I would not
describe the hole as requiring an attacker.

### Are they separable?

Yes, and the order is A, then B, then C, with D as a second amendment to A if he
chooses it over carrying A's hole as a recorded finding. A changes what P2 reads and adds `tips`; B
changes what `classify_commit()` accepts and adds a comparison between two decoded
stores; C changes the reviewer key set and what a verdict row must carry. None needs
another's field, and each can be reviewed, mutated and tested on its own. A goes first
because it closes a demonstrated exploit; B closes a hole that needs a store-only
commit and is fail-closed hardening rather than an exploit anyone has walked through;
C is not a hole in the same sense at all - it is the store being unable to record the
rule he wrote - and it is the one that has to land before stage 7 can honestly be
called done, because until it does the gate cannot express three verdicts.

None of the three is written as code here, and none has been put to the owner. A patch
waits for his word on H01 and H05, and for the reviewer to write it. C's evidence
standard - the capture at send time - is the one part in force already, because it
gathers evidence rather than changing the gate.

## The partial revert, as the reviewer would build it

The full revert came back NOT CLEAR (A99-F01 to A99-F04), so both ends are
blocked: unification is an unevidenced assumption, and reverting loses proven
local equivalence along with hardening that had nothing to do with the
assumption. Put to the reviewer as three questions, it answered for a narrower
shape and said it would accept it as the design direction, while stating that
this is a design judgement and not code clearance. The full reply is saved
outside the repository; the substance is below.

**1. Local identity is the Git-resolved repository, not the filesystem path.**
The filesystem alone is not enough, and neither is Git alone: it is both. The
identity keys on the canonical absolute path of the effective Git directory that
Git resolves for the destination - `$GIT_DIR`, resolved with Git's own
repository-resolution rules, including gitfiles and `--resolve-git-dir` - and it
must resolve the destination itself rather than discovering an enclosing
repository by walking up parent directories. Where resolution is ambiguous the
gate refuses; it never falls back to hashing the unresolved spelling.

Pairs that must collapse: an absolute repository path and its `file://` URL; an
absolute path and an equivalent relative one; the same path with a trailing
slash; a path and a symlink to it; a working tree root and its own `.git`
directory; a working tree with a gitfile and the directory that gitfile names; a
linked worktree root and its own administrative directory; a named remote and the
effective push destination Git supplies for it.

Pairs that must stay apart: a main working tree and a separate linked worktree;
two independent bare repositories; a repository and an independent clone with
identical commits; a path and a `repo.git` that resolves to a different
repository; and every remote non-equivalence case - scheme against scheme, the
ssh form against the scp form, `.git` against no `.git`, authenticated against
unauthenticated, two accounts on one host, two ports on one host.

Its judgement on `$GIT_COMMON_DIR` is the one that decides the worktree
question: linked worktrees share most refs and objects but keep their own HEAD
and some refs, so sharing storage is not proof of equivalent destinations. It
verified the accept-and-reject cases above against real Git 2.47.3 repositories
with dry-run pushes, and noted that Git can resolve a missing spelling to an
existing `repo.git`, which is why blindly adding or stripping `.git` is not a
resolution algorithm.

Limitation to state rather than paper over: a canonical Git directory path
establishes identity at resolution time, not permanent repository identity. A
repository replaced at the same path inherits that path's identity.

**2. A new namespace, destination-v3, with historical identities retired.** The
partial revert changes the equivalence rules again, so reusing `destination-v2`
would put two different identity algorithms in one version. The version
participates in the hashed payload alongside a discriminator separating local
from remote identities, and the namespace is identifiable in the stored record
rather than existing only inside the hash preimage.

Historical generations stay readable and auditable, can never satisfy a current
destination-scoped requirement, and are never translated into current digests.
Unknown namespaces or malformed records are an explicit refusal. Current
observations are made under v3, and any destination-scoped clearance is obtained
against the new observation under the existing checkpoint rules. One invariant it
added that I had not thought of: a namespace change must not reset enforcement
history, so an established repository must not become eligible for a first-push
exception because its old identities were retired. For this environment, where
the store is a day old and nothing has been pushed, fresh observation is
inexpensive; for an established store the same rules apply and the cost is
reviews, with no compatibility bypass.

**3. All three pieces of hardening survive, because none of them depended on the
assumption.**
- Stricter destination validation: keep. Validation decides whether an input is
  safe and unambiguous to process; canonicalisation decides whether two valid
  inputs are the same destination. They are separate jobs, and validation must
  not become normalisation - credentials, transport, path spelling and other
  identity-bearing parts are not discarded by it.
- Surrogate-safe hashing: keep. This is an input-representation concern, not an
  equivalence one: POSIX paths can carry bytes Python represents as surrogates,
  and strict UTF-8 raises on them. The encoding policy is fixed as part of the v3
  contract, deterministic and lossless, never replacement or ignore.
- The broader exception boundary: keep, and keep it narrow in place. Expected
  failures become sanitised refusals; unexpected ones reach an outer boundary that
  emits a fixed internal-error refusal and a non-zero exit, never the raw message,
  representation, traceback or subprocess stderr. It does not catch BaseException
  indiscriminately and does not perform compensating store writes. And, its
  sharpest line: a broader boundary does not replace transactional safety - an
  exception caught after an unauthorised store mutation is still a defect.

**What this costs.** A bounded local Git probe and filesystem resolution per
destination, a store validation for the identity version, more regression tests,
deliberately separate observations for linked worktrees, and a fresh observation
(and therefore a review) per destination after the change. No network request and
no remote authentication is involved.

## Order: A first, identity second, and why

The reviewer's answer contains the reason. It said a canonical Git directory path is
identity at resolution time, not permanent repository identity, so a repository
replaced at the same path inherits that path's identity. That is a limitation we
cannot design away while identity carries safety. Once A lands and the checkpoint
question is answered by the commit, identity stops carrying safety, and the
limitation becomes a note in this document rather than a hole in the gate.

So the order is: A first, reviewed and cleared; then the identity work as bookkeeping
under it - destination-v3 still, because old records must not match new ones; local
resolution still, because it is provable; remote unification dropped, because it never
was. Done in that order the identity change is no longer security-critical and does
not need to survive the same standard of proof. Done the other way, the best review
rounds go on a component that A is about to make decorative.

Stage 7's four items are the ones least willing to be left unproven, and they need the
gate coherent first, which is another way of saying the same thing.

## Environment notes from the milestone work

**torch, CPU only.** The milestone's first step needed `import torch` in a mocked test.
The default resolution wanted torch 2.15.0 with the CUDA stack - nccl, nvshmem, triton
and the nvidia wheels, several gigabytes - to satisfy an import that never touches a
GPU. The CPU backend gives torch 2.15.0+cpu and its small dependencies; the venv went
to 1.4G and `tests/test_books_selected_scope.py` went from 58 passed, 1 failed on
"No module named 'torch'" to 59 passed.

**The real-model run does not fit this environment.** `scripts/book_local_cpu_smoke.py`
is a synthetic smoke test. It cannot establish real chapter acceptance. Its
preflight requires 6 GiB of available RAM and
10 GiB of disk before it will load the pinned Qwen3-1.7B weights. This environment has
1 GiB of RAM and 2 vCPUs, so the run would refuse at its own gate rather than fail
obscurely - which is the right behaviour and worth knowing before anyone tries.
`dry-run` works here and reports `no_inference: true`.

The integrated real-model step therefore needs a host with at least 6 GiB free - the
Modal CPU route or a Codespace, both of which cost money or provisioning, so neither
starts without the owner's word. What can be proven in this environment is everything
up to the model call, and that is what the local suite covers.

## Hosts for the chapter-1 script-only run, neither started

**Codespaces, which is the free option.** The repository has no `.devcontainer`, so a
Codespace would come up on GitHub's default Linux image and the environment would be
built from the project's own metadata: `requires-python = ">=3.11,<3.14"`, then
`uv pip install -e ".[dev]"`, then the CPU torch and the extras the smoke imports.
Nothing in the smoke path needs a GPU.

Free quota, from GitHub's billing documentation rather than memory: a GitHub Free
personal account gets 120 core-hours and 15 GB-months of storage per month. That is
60 hours on a 2-core machine or 30 hours on a 4-core machine, per month, before
anything is billed.

The RAM question decides the machine type, and it is not settled here. The smoke's
preflight requires 6 GiB free. The 2-core machine type is documented at 8 GB RAM and
32 GB storage - documented, not verified in this run, because I could not re-fetch
GitHub's machine-type table. 8 GB clears 6 GiB with about 2 GB of headroom, and the
pinned Qwen3-1.7B weights alone are roughly 3.4 GB, so the headroom is thin. Two
honest options: use the 4-core machine, which is 16 GB and costs 30 hours of the same
free quota instead of 60, or start on 2-core and watch memory before trusting it. I
would take the 4-core and spend the hours, because a run that dies at 90% costs more
than the hours it saves.

Not run, and not to be run without the owner's word: `gh codespace create --repo
TheBayoumi/clipper --branch review/unified-tts-cleanup --machine <type>`, then the
extras, then `python scripts/book_local_cpu_smoke.py run` inside. One caution for
whoever does run it: the Codespace carries its own GitHub token, and the push gate
applies to whatever it does. The run must not push anything - it is a script-only
test, and the evidence belongs in the workspace or the owner's checkpoint
destination, not in a commit.

**Modal, the paid backup, with the rates rather than a guess.** From modal.com/pricing:
CPU at $0.0000131 per core-second, memory at $0.00000222 per GiB-second. A 4-core,
8 GiB run for twenty minutes is about 4 x 1200 x 0.0000131 + 8 x 1200 x 0.00000222,
which is roughly eight cents; an hour is about a quarter. The expensive part of Modal
is its GPUs, and this run does not want one. So the backup is cheap enough that the
choice between hosts should be made on which one is quicker to stand up and easier to
audit, not on price.

## The stage 6 table is stale, and the arithmetic moves with it

Before starting FP-18 I checked whether its work exists, and it does. `bind_plan()`,
`verified_master_pcm()`, `_downloaded_identity()` and `audit_rig` are all present at
HEAD, and `tests/test_book_episode_two_prepare.py` runs 17 tests green, including the
six that name the plan binding. RECOVERY.md describes FP-18, FP-37, FP-19, FP-21 and
FP-44 as worked, with reviewer rulings and named regressions.

**Corrected, and the answer is in this document already.** The table row above was
wrong, and the proof is not my reading of the tests - it is the Stage 6 closure section
further down, which records "Stage 6 CLEAR on the reviewer's verdict, recorded at
45ba27df: 12 of 12 work items closed". 45ba27df is a real commit on this branch
(FP-38, 15 December) and an ancestor of HEAD, and the ten items the table called "not
started" all have their own commits: FP-19 (c34696a, 58d3587, cad62f1), FP-20
(ce6fe02, 3fe1579, 069db34), FP-21 (48ea31b, d810e54, 1daabd5), FP-38 and FP-39
(3fe1579, 052395f), FP-40+41 (4edc1c1), FP-44 (830c3c3), FP-51 (72b26b4, cad62f1),
plus FP-18 and FP-37 in d883145.

So the state of the plan, from the record rather than from the stale row:

| Stage | Items | State | Evidence |
| --- | --- | --- | --- |
| 1-3 | contracts | requalified | a812ba56, 0 P1 and 0 P2 |
| 4 | 5 | closed and accepted | per-item verdicts in this document |
| 5 | 3 | closed and accepted | Stage 5 CLEAR at 5d99e82c |
| 6 | 12 | closed and accepted | Stage 6 CLEAR at 45ba27df, 12 of 12 |
| 7 | 4 (FP-14, FP-13, FP-12, FP-09) | in progress | this work: the gate and the push path |
| closeout | whole-stage review, push, CI, backup | not started | - |

What that does to the number I gave: 24 numbered items, 20 of them closed and accepted,
and four remaining plus closeout - not fourteen. The deadline arithmetic is much
better than I reported an hour ago, and the risk is no longer spread over fourteen
items: it is concentrated entirely in stage 7, which is the work in flight and the only
part that has been consuming days. The honest statement is therefore: the plan is
nearly done on item count, and whether 2 January holds depends on stage 7 finishing,
not on the volume of work left.
