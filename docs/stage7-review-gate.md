# Stage 7: the review gate and the push path

Written before any Stage 7 code, as the account the reviewer and the owner read
first. Every requirement below comes from the owner's own instructions, with the
source named, and every requirement is mapped to what exists in this repository
at the time of writing and what does not.

## What the owner requires

**Three pre-push reviewers, hardcoded.** ChatGPT web on the newest model at
maximum effort, Codex, and github.com/alibaba/open-code-review. Recorded in
`knowledge/preferences/clipper-engineering.md` from the Dec 4 and Dec 7 messages:
"Update git and it has to be added as a requirement before the push like codex
and chatgpt", "Make it hardcoded rule". Reviews run on `review/unified-tts-cleanup`,
not on a feature branch.

**Review, push, then review the pushed commit.** From the Dec 11 message: the
first review authorises the push; the second attaches to the exact pushed SHA;
nothing merges and nothing continues until the second clears. This applies to the
gate's own first push as well.

**Fail closed, and name the missing reviewer.** If any of the three has no verdict
for the exact SHA, the gate refuses and says which reviewer is missing. A gate
that passes because a reviewer was absent is the defect the owner objected to on
Dec 7 when open-code-review had never actually run.

**Freeze while the overall reviews run.** For a freeze review the branch tip does
not move: open-code-review reads the full cleanup branch, split by feature, while
the normal per-push gate stays as it is ("Dont change the normal gate, for this
open code review one treat as overall as we need to freeze").

**Main is not in scope.** Pushes to `main` stay limited to the workflow file, and
the three-verdict rule stands for anything that touches main. Stage checkpoints go
to `review/unified-tts-cleanup` only.

## Why the earlier gate code was scrapped, and what that constrains

The record, in the owner's own words and times, because the first version of
this account got the reason wrong.

On 11 December at 14:16 he set the rule: "We need it to be both, first we review
then push and another review happens kn the pushed code." That rule is what
Stage 7 implements and it was never withdrawn.

On 12 December at 12:32 a summary reached him of where the gate stood: two
review rounds, both NOT CLEAR, eight new findings on round two, and enforcement
needing branch protection, which needs an enterprise account. At 12:34 he sent a
voice note: "What the fuck? Now we are reviewing the gate? Aren't we supposed to
review the the tip of the branch and the thing that we already froze to to to do
that? And I feel you you are deviating by a mile about the the intended goal."
At 12:40 he wrote "So we can scrap the changes". At 17:28 he wrote "Push stage
zero".

So what he rejected was spending review rounds on the gate instead of on the
branch tip. He scrapped the code and the reviewing of it, not the requirement.

That fixes the shape of what gets built here, not only the words in this file:
minimum surface, refusals only, nothing that itself needs a review round, and
nothing that blocks the branch from moving. Each of the five shapes below stays
as small as it can be while still failing closed and naming the missing reviewer.

## What exists at 45ba27df

- A single remote, `origin` = https://github.com/TheBayoumi/clipper, and one
  working branch, `review/unified-tts-cleanup`.
- Stage 6's code, reviewed item by item through ChatGPT web on every batch, with
  each verdict recorded in the review thread.
- The repository's own checks: the full pytest suite, ruff, mypy, the book gate,
  and the integrity manifest test that refuses a new path without a manifest
  update.

## What does not exist

- No push gate in the repository. The `push_gate.py` and `push-gate.yml` code was
  scrapped at the owner's word on Dec 12 after two rounds came back NOT CLEAR, and
  nothing has replaced it. There is no code that inspects reviewer verdicts before
  a push, and nothing that names a missing reviewer. What was scrapped was the
  code, not the rule: see the next section.
- No recorded verdict store keyed by SHA. Today a verdict lives in a chat thread,
  which is exactly the gap the owner identified when he confirmed that no review
  verdict pointed at a commit that still existed.
- No enforcement of the freeze rule. It is a discipline, not a check.
- No mechanism that limits a push to `main` to the workflow file.

## The shape the gate has to take

1. A verdict record keyed by the exact commit SHA, naming each of the three
   reviewers, the verdict, and where it came from.
2. A pre-push check that refuses when any of the three is absent for the SHA being
   pushed, and prints the missing reviewer by name.
3. A post-push check that attaches the second review to the pushed SHA and refuses
   to continue until it clears.
4. A freeze switch that refuses any push while an overall review is open, and a
   separate path that lets open-code-review read the whole branch rather than the
   last range.
5. A scope check that permits a `main` push only for the workflow file.

Each of these is a refusal that says what is missing. None of them needs branch
protection, which the owner ruled out because it requires an enterprise account.

## Order of work

Stage 6 closed on the reviewer's verdict and its checkpoint is pushed to
`review/unified-tts-cleanup`. Stage 7 begins with the verdict record and the
pre-push check, in that order. The gate is not put in front of the reviewer as a
subject in its own right: one pass at the end, as part of Stage 7's batch.

## How the gate reaches its first activation

The gate is fail-closed, so it cannot authorise its own first push: the code that
would refuse an unreviewed push is inside the push that installs it. That is a
property of the design, and the answer is not an exception clause.

There is no bootstrap exemption and no acceptance line to fill in later. A commit
either has the verdicts the set requires, on its exact SHA, or it does not move.
Commits that landed before the gate existed predate it; that is recorded as a
date, not as permission.

The way the first activation happens is therefore the ordinary one: the reviewers
read the batch, the verdicts are recorded against the pushed SHA, and the gate is
switched on with its own first push already carrying them. If a reviewer is
unavailable, the branch waits. A wait is recoverable; a verdict nobody gave is
not.

## The cut of 15 December 2026: what this push's gate is

The owner's decision, taken after open-code-review's third pass returned 23
findings against the same code the previous two passes had read (15, then 16,
then 23). Three passes that do not converge are not a gate getting tighter; they
are a gate whose surface is still being built. His rule for the day was that a
round beyond the two P1s means the cut, so the cut is what happened.

What the push carries, and all it carries:

- `scripts/review_verdicts.py` - the verdict record: two reviewers, the exact
  40-character SHA, both phases.
- `scripts/pre_push_check.py` and `tools/hooks/pre-push` - the check that reads
  git's own ref lines and refuses a commit with no CLEAR verdict, a deletion of
  main, and a push that would overtake an uncleared checkpoint.

What is kept and is **not** enforced by that gate:

- `scripts/review_freeze.py` - an open freeze does not stop a push. The gate no
  longer takes `--freeze`, and `pre_push_check.py` does not import the module.
- `scripts/push_scope_check.py` - a push to main is not path-checked by the gate.
  `pre_push_check.py` does not import the module.

Both files, their CLIs and their tests stay in the tree. Neither is deleted,
neither is silently absent, and neither is coverage: their module docstrings say
so at the top, `tests/test_pre_push_check.py`, `tests/test_pre_push_hook.py` and
`tests/test_review_freeze.py` assert the gap rather than the old refusal, and this
section is the record. They are the next stage's work, after the branch is
moving.

Deleting main is still refused, by `pre_push_check.py` itself. The main scope
rule and the freeze are the two things this push does not guard.

The findings the third pass raised outside these two modules are not fixed in
this round either. The four that were fixed first are the ones with consequences
outside the repository: a push URL carrying a token printed into a log, a store
entry keyed by one commit and claiming another, timestamps compared as strings
(so a missing one became "None" and sorted freshest), and full-SHA validation in
the store. The rest are recorded here as open and are the next round's work.

## Implemented: the single-path gate, 15 December 2026

The gate described above was replaced. The owner's decision of 15 December was
that all five controls stay and are enforced from one path, and the design for
that is `docs/gate-design-2026-12-15-r5.md`, accepted at `ff9fb25`.

What exists now, and all that exists:

- `tools/hooks/pre-push` calls `scripts/push_gate.py` with git's own arguments.
- `scripts/push_gate.py` is the only enforcement point. It reads the ref records
  from stdin, takes the destination from git's `$2`, and decides P1 (every commit
  the push introduces carries both exact-SHA pre-push verdicts), P2 (the prior
  tip's current observation carries both post-push verdicts after it), P3 (a
  frozen ref does not move), P4 (main is fast-forward only, no merges, every
  introduced commit path-checked) and P5 (no raw destination in a message or the
  store).
- `scripts/review_verdicts.py` is the store: one lock, one transaction, three
  sections, complete validation, explicit migration.
- `scripts/pre_push_check.py`, `scripts/post_push_check.py`,
  `scripts/review_freeze.py` and `scripts/push_scope_check.py` are deleted. Their
  behaviour lives inside the one path; there is no second entry point, and no
  command that can approve a push outside a push.

The section above, "The cut of 15 December 2026", records the state between the
cut and this implementation. It is history, not the current gate.

## Mutation evidence for the five promises, 15 December 2026

Section 8a of the design requires that each promise's test be watched failing
against a deliberately broken gate. Each line below is a mutation applied to
`scripts/push_gate.py`, the test that was then run, and the failure it produced.
After each one the file was restored from a copy and the restore verified by
sha256 (`g.orig` / `g.sum`).

| Promise | Mutation applied | Test | Result |
| --- | --- | --- | --- |
| P1 | the `require_clear_in` call removed from the advance path | `test_an_unreviewed_commit_in_the_range_is_refused_then_allowed` | failed |
| P2 | the `require_clear_after_in` checkpoint call removed | `test_a_checkpoint_cleared_only_before_its_observation_is_refused` | failed |
| P3 | the `require_not_frozen` call removed | `test_a_frozen_ref_is_refused_and_another_ref_is_not` | failed |
| P4 | the per-commit path comparison replaced with an empty loop | `test_another_path_on_main_is_refused_and_named` | failed |
| P5 | git's stderr put back into the range refusal | `test_git_diagnostics_are_never_forwarded` | failed |

A promise whose test could not be made to fail would be reported as unenforced
rather than counted. None of the five had that problem.

## Ancestry: one probe, one refusal, 15 December 2026

P1 decides "every commit the push introduces". That sentence is only as good as
the range it enumerates, and there are five ways a repository can hand the gate a
range that is not the range that moves: a shallow clone, a partial clone with a
promisor remote, replacement refs, grafts, and a git command that fails when
asked. A successful `rev-list` is not evidence against any of them - a shallow
clone answers zero while enumerating only what it has.

They are not five checks. `prove_ancestry` in `scripts/push_gate.py` asks once,
before any range is enumerated, and every way of not knowing lands on the same
refusal: the ancestry cannot be proved here, and the gate does not guess. The
promisor question is answered from configuration (`extensions.partialClone`,
`remote.*.promisor`, `remote.*.partialCloneFilter`), so a promisor remote is
refused rather than contacted - the design's no-network promise holds even for a
repository that would fetch.

The duplicate that this replaced: `introduced_commits` carried its own shallow
check. Two probes for one question is how the second one drifts, and the first
one had already been reached. It is gone; `introduced_commits` now documents that
the question is settled upstream, and it is only reachable after the probe.

| Way of not knowing | Mutation applied to the probe | Test | Result |
| --- | --- | --- | --- |
| shallow clone | the shallow refusal removed | `test_a_shallow_clone_is_refused` | failed (`cannot enumerate the range`) |
| partial clone | the promisor-config refusal removed | `test_a_partial_clone_is_refused_before_anything_is_fetched` | failed (fell through to the checkpoint refusal) |
| grafts | the grafts refusal removed | `test_grafts_are_refused` | failed (fell through to the checkpoint refusal) |
| replacement refs | the replacement-ref refusal removed | `test_replacement_refs_are_refused` | failed (fell through to the checkpoint refusal) |
| a git that will not answer | `is_ancestor`'s refusal replaced by `return False` | `test_a_failed_merge_probe_refuses_rather_than_guessing` | failed (`DID NOT RAISE Refusal`) |
| a git that will not report shallowness | that refusal removed | `test_a_git_that_will_not_report_shallowness_refuses` | failed (reported "this is a shallow clone" instead) |

Each line above was applied to the file, the named test was run, and the file was
restored from a copy with the restore verified by sha256. The four "fell through"
lines are the honest result: with its own probe removed, the gate does not become
permissive, it refuses later and for a different reason, and the test catches that
because it asserts the ancestry refusal rather than refusal in general.

## Destination identity: one table, 15 December 2026

I16, I13 and I20 are one class, not three: a destination written one way not
being recognised as the destination written another. Section 4 of the design is
now one table in `scripts/push_gate.py`. Each string git hands the hook as `$2`
takes exactly one row, and the row decides the kind and the descriptor that are
hashed:

| Form | Recognised as | Descriptor |
| an alias with an `insteadOf` mapping | rewritten first, then classified | the expansion |
| `scheme://…` | `url` | scheme and host lowercased, userinfo, port, path, query and fragment kept |
| `user@host:path` | `ssh` | as given |
| `host:path` (no user) | `ssh` | as given |
| absolute path | `path` | resolved, realpath |
| relative path | `path` | resolved against the repository's top level, realpath |
| anything else (an empty string) | `other` | as given |

Two fixes in the table rather than at the call sites: `host:repo.git` is now a
remote instead of falling through to the filesystem, which is how it used to
collide with `./host:repo.git`; and a URL keeps its fragment, because git's file
transport reads `#` as part of the path, so `file:///srv/repo#one.git` and
`file:///srv/repo#two.git` are two repositories and used to be one identity.

Nothing in the table trims. A trailing space stays in the descriptor, so it stays
in the identity, and two destinations that differ only by one are two
destinations. That is the whole of the trailing-space answer: the table never
silently edits a string it was given.

A destination the table cannot read is refused with a fixed message that says
nothing about it - a URL that `urlsplit` rejects can quote the whole netloc,
userinfo included - and the hook now catches that refusal instead of letting the
exception reach stderr as a traceback.

| Mutation applied | Test | Result |
| the short form requires a user again | `test_a_short_form_without_a_user_is_not_a_local_path` | failed |
| the fragment dropped again | `test_a_fragment_is_part_of_a_file_url_identity` | failed |
| the string trimmed before classification | `test_a_destination_is_never_trimmed` | failed |
| the query dropped | `test_a_port_and_a_query_stay_in_the_identity` | failed |
| `insteadOf` no longer applied | `test_an_alias_and_its_expansion_are_one_destination` | failed |
| the parse refusal replaced by the bare `urlsplit` | `test_an_unreadable_destination_is_refused_without_being_printed` | failed |
| the path resolved against the process, not the repository | `test_a_relative_path_from_two_repositories_is_two_destinations` | failed |
| the hook's catch removed | `test_the_hook_refuses_an_unreadable_destination_without_a_traceback` | failed |

Each was applied to the file, the named test run, and the file restored from a
copy with the restore verified by sha256.

## I01, I05 and the hook's three defects, 15 December 2026

**I01, the recording CLI forwarded git's diagnostics.** The gate path was fixed
first; `_commits_in_range` in `scripts/review_verdicts.py` was not, and it built
its refusal from `result.stderr`. A `record_range` that fails now says which range
it could not enumerate and nothing else: git's diagnostics can quote a path, a URL
or a remote, and this message is printed.

**I05, the other reported tips never reached the enforcement path.** A created ref
introduces only what the destination's other reported tips cannot reach, and
`decide()` was calling `introduced_commits` without them, so creating a branch
beside an update demanded verdicts for the update's whole history. The tips now
come from the same records, a tip equal to this one included - the destination
already holds it, so it subtracts - and a tip this repository does not have is
left out rather than passed on, which leaves more commits to check, the safe
direction. The unit test alone would not have caught this: the wiring is what was
missing, so the test is a two-record hook run.

**The worktree directory ending in a space.** Recorded here as its own finding,
not as part of destination identity, which never trimmed anything. The hook asked
git for the top level and stripped the answer, so a directory named `repo ` became
`repo` and every later git command ran in a sibling that may not exist. Only the
terminating newline is removed now, and a top level git will not name is a refusal
rather than a `None`.

**A remote label beginning with a dash.** The hook passed `--remote-label "$1"`,
and argparse reads a value that begins with a dash as an option, so a remote named
`-backup` was rejected before any ref was checked. Both values are bound with `=`.

**The empty destination.** Section 4's table has no row for nothing, and nothing
is what an empty `$2` is: it refuses. Every other string is classified as a URL,
an SSH short form or a path and hashed, including forms the table does not name,
because identical strings are one identity and different strings are two, so an
opaque form cannot merge two repositories. The condition that makes accepting
them safe is that the destination is never handed to a program and never printed,
and it is pinned: one test runs the whole hook with `subprocess.run` recorded and
asserts that no command it ran received any part of the destination string.

| Mutation applied | Test | Result |
| git's stderr put back into the range refusal | `test_a_range_git_cannot_enumerate_does_not_quote_git` | failed |
| the other reported tips not passed to `introduced_commits` | `test_a_created_ref_beside_an_update_checks_only_what_it_introduces` | failed |
| a tip equal to this one filtered out of the subtraction | `test_creating_a_ref_subtracts_the_other_reported_tips` | failed |
| `strip()` restored on git's answer | `test_a_worktree_directory_ending_in_a_space_is_not_trimmed` | failed |
| the hook's arguments space-separated again | `test_a_remote_label_that_starts_with_a_dash_is_data` | failed |
| an accepting row put back for the empty string | `test_an_empty_destination_is_refused` | failed |
| the destination passed to a git command | `test_no_git_command_ever_receives_the_destination` | failed |

Each was applied to the file, the named test run, and the file restored from a
copy with the restore verified by sha256.

## Review rounds and their findings, 15 December 2026

The design took five rounds to accept: 10 findings, then 4, then 3, then 1, then
0. Each round closed a class, which is why it converged.

The implementation has taken ten rounds - six from the ChatGPT web review and four
from open-code-review after the cut, plus three before it:

| Round | Reviewer | Commit | Findings |
| before the cut, pass 1 | open-code-review | 5f55715 | 15 |
| before the cut, pass 2 | open-code-review | 5f55715 | 16 |
| before the cut, pass 3 | open-code-review | 5f55715 | 23 |
| implementation 1 | ChatGPT web | 19c5292 | 11 (I01-I11) |
| implementation 2 | ChatGPT web | 88d859d | 6 closed, 5 partial, 1 new P1 |
| implementation 3 | ChatGPT web | b84c157 | 6 closed, 5 partial, 1 open P1 |
| implementation 4 | open-code-review | b84c157 | 23 (11 high) |
| implementation 5 | ChatGPT web | cb3fd30 | 2 P1, 7 P2 |
| implementation 6 | open-code-review | cb3fd30 | 13 (7 high) |
| implementation 7 | ChatGPT web | 004d127 | 2 P1, 7 P2 |
| implementation 8 | open-code-review | 004d127 | 4 (all high) |
| implementation 9 | ChatGPT web | c71b37a | 2 P1, 7 P2 (one P1 recurring) |
| implementation 10 | open-code-review | c71b37a | 4 (1 high, 2 medium, 1 low) |

The design converged because each round closed a class. The implementation has
been closing instances, and every round since the cut has found a fresh instance
of three classes:

1. a value escaping into a diagnostic - found in six separate rounds, at six
   separate call sites, and still found once more by the review's own
   counterexample after a hand-written structural test was added;
2. a component of a destination identity normalised without asking whether it is
   case- or presence-bearing - the fragment, the empty fragment, the pathless
   query, the IPv6 zone, the insteadOf second rewrite, the bare promisor key;
3. a refusal that returns before the record it was supposed to keep - I02, then
   the ancestry path, then the malformed-ref path.

The last four commits close each of those by construction rather than at a call
site: git is the ref authority, the observation pass is the hook's first step, and
one builder decides how a message shows a value.

## Mutation evidence, the rounds after cb3fd30

Each line was applied to the file, the named test run, and the file restored from
a copy with the restore verified by sha256. The bytecode cache is cleared before
both the mutated and the restored run: a restore that leaves stale bytecode made
two tests fail against a correct source on 15 December, which is recorded here
because it is the reason that step exists.

| Commit | Mutation | Test |
| 02bce42 | alias expansion applied to the hook's argument again | test_a_two_step_alias_chain_cannot_merge_two_destinations |
| 02bce42 | empty fragment and query stripped | test_an_empty_fragment_still_separates_two_file_urls |
| 02bce42 | a failed clone-settings probe tolerated | test_a_failed_clone_settings_probe_refuses |
| 02bce42 | a graft path git will not name tolerated | test_a_graft_path_git_will_not_name_refuses |
| 02bce42 | the observation pass moved after ancestry | test_a_shallow_refusal_still_records_what_git_reported |
| 76f37ac | the root schema not applied in load | test_a_store_with_an_undeclared_top_level_key_is_refused |
| 76f37ac | a missing section filled in | test_an_existing_store_missing_a_section_is_refused |
| 76f37ac | keys printed verbatim | test_a_diagnostic_never_prints_the_value_it_rejected |
| 004d127 | IPv6 brackets not handled | test_a_bracketed_ipv6_destination_is_read |
| 004d127 | promisor=false read as enabled | test_a_promisor_setting_that_is_off_does_not_block_a_push |
| 004d127 | refs/ requirement dropped | test_an_observation_needs_a_full_ref |
| 004d127 | blank freeze reason accepted | test_a_blank_freeze_reason_is_refused |
| 004d127 | the script path bootstrap removed | test_the_store_runs_as_a_script |
| c71b37a | bare promisor key read as off | test_a_bare_promisor_key_is_an_enabled_promisor |
| c71b37a | pathless URL authority kept whole | test_a_pathless_url_keeps_its_query_case |
| c71b37a | IPv6 zone lowercased | test_an_ipv6_zone_identifier_keeps_its_case |
| c71b37a | migration discarding unrecognised entries | test_a_migration_refuses_an_entry_it_does_not_recognise |
| c71b37a | ref validated after observing | test_an_invalid_ref_leaves_the_store_unchanged |
| c71b37a | a value printed again | test_no_message_prints_a_value |
| 409ba1c | explicit empty promisor read as enabled | test_an_explicitly_empty_promisor_is_off |
| 409ba1c | refs/ prefix and NUL not refused | test_a_ref_needs_the_refs_prefix_and_no_nul |


## Current checkpoint binding

Local repository paths and their absolute file URIs share a destination
identity. Network schemes, usernames, ports, paths and suffixes remain distinct.
A post-push review can authorize only the current observation of that destination,
ref and tip. A different tip or intervening destination for the same ref requires
fresh clearance. A genuine retry can reuse a matching clearance for four hours.
The same rules apply to deletion. Older unbound verdicts remain audit history.

When several refs share the SHA, use both `--checkpoint-destination` (the opaque
destination SHA-256) and `--checkpoint-ref` (the full ref) with the post-push
record command. An ambiguous unscoped entry cannot clear a checkpoint.
These checks introduce no persistent review exemption.
