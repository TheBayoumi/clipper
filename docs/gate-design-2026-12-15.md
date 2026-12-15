# The push gate: one path, five promises

Design for the single-path gate. Written 15 December 2026 at the owner's
instruction: all five controls enforced, no cut, and no further patching before
this design has been reviewed.

This document is a design, not code. Nothing here is implemented yet. The line
counts are estimates and are marked as such; the file counts and the current line
counts are measured from the tree at `da70ab9`.

---

## 1. Why this design exists

Five open-code-review passes over the same two enforcement modules returned 15,
23, 17 and 18 findings. Two ChatGPT rounds each named new blocking defects, one of
them caused by fixing the previous round's set. The findings were not noise: they
were real, and they clustered in one place. Every one of them was about the
*machinery around* the decision - who may write an observation, which path
computes the identity, whether a timestamp is trusted, whether a URL is resolved
once or twice - and none of them was about the decision itself, which is short:

> A commit may move when two named reviewers have cleared that exact commit, and a
> push may not advance past a commit whose own post-push review has not landed.

The gate grew a second entry point, then a third, and each pair of entry points
had to agree about identity. They did not, and could not be kept in agreement by
inspection. This design removes the disagreement by removing the second path.

---

## 2. The shape: one enforcement point

There is exactly one executable that decides whether a push may proceed:
`tools/hooks/pre-push`, which git runs, which calls `scripts/push_gate.py` with
git's own arguments. Nothing else in the tree can approve, refuse, or record a
push.

- **The hook is the only enforcement point.** No standalone `--sha` check, no
  `--prior-sha`, no "continue" command, no CLI that can be talked into a decision.
- **The hook takes everything from git.** Git supplies the ref lines on stdin and
  the destination as its two arguments. The gate never asks a remote anything: it
  makes no network call, resolves no URL, and reads no ref from the remote. What
  git already read is the input.
- **The hook is the only writer of the observation.** The moment a commit is seen
  landing at a destination is written by the hook and by nothing else.
- **The verdict store is the only record.** One JSON file, one schema, validated
  on every read. Reviewers' verdicts are written by a person; they are the only
  thing a person writes.
- **The freeze and the main path scope are checks inside that one path.** They are
  not modules with their own entry points. Freeze *state* is edited by a
  subcommand that cannot approve anything; scope has no interface at all beyond
  the decision it feeds.

### What the gate receives

| Input | Source | Use |
| --- | --- | --- |
| `<local ref> <local sha> <remote ref> <remote sha>`, one line per ref | git, stdin | the refs and commits this push moves |
| `$1`, the remote as git names it | git, argv | a label for messages; if it looks like a URL, it is replaced by "the push destination" |
| `$2`, the destination URL | git, argv | identity only, as a SHA-256 digest; never printed, never stored in the clear, never contacted |

There is no other input. In particular there is no argument that names a commit,
because an argument that names a commit is how an observation gets manufactured.

### What the gate writes

Two things, both from git's own fields:

1. **An observation**, once per landing: the destination digest, the remote ref,
   the commit, the tip the destination held before this push, and the moment git
   reported it. Written before the decision, so a refusal still leaves the record
   of what was seen; but only ever from git's fields.
2. **Nothing else.** The gate does not write verdicts, does not edit the freeze,
   and does not create a second store.

---

## 3. The five promises, and what each can and cannot prove

Each promise is stated twice: once as the claim the gate makes, and once as the
weaker claim it can actually support. Where the two differ, the gate's own
documentation, its success line, and this document carry the weaker one.

### P1. An unreviewed commit does not move

**Claim.** A commit moves only when both named reviewers have recorded `CLEAR`
against its full 40-character SHA, in the pre-push phase.

**What it proves.** A row exists, for that exact SHA, from each of the two named
reviewers, with a valid phase and a parseable timestamp, and the latest such row
by instant is `CLEAR`.

**What it cannot prove.** That the reviewer read these bytes; that the reviewer is
who the row says; that the row was not hand-edited into the file. The store is a
tracked file and its integrity rests on git review, not on cryptography.

**Honest weaker claim.** "No commit moves without a recorded verdict from both
named reviewers on that exact commit." The attribution is a string a person can
audit; it is not a signature.

### P2. A push cannot advance past a commit whose post-push review has not landed

**Claim.** The commit the destination held before this push has cleared its own
post-push review, and that clearance is later than the moment it was seen landing.

**What it proves.** For the ref being advanced: an observation exists for the
commit the destination held (from git's `<remote sha>`), and both reviewers have a
`post_push` `CLEAR` recorded strictly after that observation's instant.

**What it cannot prove.** That the post-push review read the pushed tree rather
than the local one; that it happened before the next push in wall-clock terms
beyond the timestamps; that a reviewer did not simply re-record.

**Honest weaker claim.** "The immediate predecessor of this push carries a
post-push clearance recorded after git reported it landing there." Nothing is
claimed about any earlier commit.

**The rollback case.** An observation is keyed by destination, ref, commit *and
the tip the destination held before it*. A push that returns a ref to an earlier
commit is a new landing, gets a new observation, and therefore needs new
verdicts. Keying by commit alone would let a pre-rollback clearance count again.

### P3. A frozen ref does not move

**Claim.** While a freeze covers a ref, no push moves it, including a deletion.

**What it proves.** A freeze row is open and its scope covers this ref, checked
before anything else, per ref.

**What it cannot prove.** That someone with push rights and the hook disabled will
not push. The gate is a hook; a hook is a promise made by the machine that pushes.

**Honest weaker claim.** "This gate refuses to move a frozen ref." It is not an
access control and does not claim to be one.

### P4. A push to main carries only the authorisation workflow

**Claim.** A push to `refs/heads/main` changes only
`.github/workflows/production-authorisation.yml`.

**What it proves.** The tree difference between the destination's prior tip and
the pushed commit, computed with replacement refs disabled, relative paths
disabled, rename detection off and a `--` separator, contains no other path.

**What it cannot prove.** That a force-push does not rewrite history: the hook
sees the ref line and the two SHAs, not the commits being discarded.

**Honest weaker claim.** "This push adds or changes no path on main other than the
workflow." History rewriting is out of scope and said to be out of scope.

### P5. No credential reaches a message or the store

**Claim.** The gate never prints and never stores a destination URL.

**What it proves.** The destination is used only as a SHA-256 digest; messages
name the remote as git labelled it, or say "the push destination"; git's stderr is
never forwarded; the store has no field that holds a URL.

**What it cannot prove.** That a path name, a branch name, or a reviewer's `source`
string is free of secrets. Those are human input and the gate does not launder
them.

**Honest weaker claim.** "The gate's own output and its own fields contain no
destination URL." Anything a person types is theirs.

---

## 4. The defect classes of 15 December, and where each is answered

Each class is answered structurally - by removing the thing that made it possible
- not by adding a check that detects it.

| # | Defect class | Where it is answered |
| --- | --- | --- |
| 1 | An observation manufactured from unverified input | There is no input that can name a commit. The observation is written only from git's stdin and argv, by the only writer, in the only path. `--prior-sha` does not exist; the standalone check does not exist. |
| 2 | Two paths disagreeing about identity | There is one path. The identity is computed in one function from git's fields, and the second entry point is deleted, not kept in agreement. |
| 3 | An observation keyed by SHA alone | The key is destination digest + remote ref + commit + prior tip. One landing is one row, and a landing at another destination or another ref is another row. |
| 4 | Freshness decided by array order, or by an unvalidated timestamp | The latest verdict is the latest by parsed aware instant. A missing, unparseable or offset-less timestamp is a refusal at load. A verdict stamped after the comparison instant does not count. A tie between `CLEAR` and `NOT CLEAR` at the same instant resolves to `NOT CLEAR`. |
| 5 | Duplicate keys in a merged store | The store is parsed with a pairs hook that refuses a duplicate key at any level, rather than silently keeping the last. |
| 6 | A credential reaching a message or a tracked file | The destination is a digest in the key and in the row; messages use git's label or "the push destination"; git's stderr is never forwarded. P5 above. |
| 7 | `insteadOf` applied twice, or not at all | The gate never resolves, rewrites or contacts a URL. Git's `$2` is an opaque identity. The class disappears with the network call. |
| 8 | Ref names matched by tail | Every ref comparison is exact string equality against the full ref. Output is split on LF only, so a ref containing U+2028 is one ref. |
| 9 | Branch deletion and recreation wiping a checkpoint | Deleting a ref is refused until the tip being deleted carries its post-push clearance; and a created ref (all-zero prior tip) at a commit already observed at that ref also requires it. The deletion cannot shed what the recreation would need. |
| 10 | The scope diff honouring replacement objects or relative paths | The diff runs with `--no-replace-objects`, `--no-relative`, `--no-renames`, `--ignore-submodules=none`, `-z`, and `--` before the revisions. |
| 11 | A success line claiming more than it proves | One success line, generated from the checks that actually ran, per ref, with counts; each check names only its P-section claim above. |

---

## 5. The store

One file, `docs/review-verdicts.json`, tracked, with a schema version.

- **Reads.** Validated completely on every load: schema version, key format, the
  entry agreeing with its key, every row's phase, verdict, source and timestamp,
  and no duplicate keys. Any violation is a refusal, never a partial read.
- **Writes.** Atomic: a temporary file in the same directory, then a rename, so a
  failed write cannot truncate the record it was extending.
- **Rows.** A verdict row is: reviewer, phase, verdict, source, recorded_at, and
  optionally model and effort. An observation row is: destination digest, ref,
  commit, prior tip, observed_at. Two sections, two shapes, both validated.
- **What a person writes.** Verdict rows, through `record`. Nothing else.

---

## 6. Files

### Files that disappear

Four, all folded into the single path:

- `scripts/pre_push_check.py` (277 lines)
- `scripts/post_push_check.py` (302 lines)
- `scripts/review_freeze.py` (164 lines) - its state editing becomes `push_gate.py freeze open|close|status`
- `scripts/push_scope_check.py` (110 lines)

Five test files collapse into two:
`tests/test_pre_push_check.py` (266), `tests/test_post_push_check.py` (306),
`tests/test_pre_push_hook.py` (258), `tests/test_gate_regressions.py` (176),
`tests/test_review_freeze.py` (100) and `tests/test_push_scope_check.py` (124)
become `tests/test_push_gate.py` (the decisions, one test per promise, each seen to
fail when its promise is broken) and `tests/test_review_verdicts.py` (the store).

### Files that remain

| File | Role | Estimated lines |
| --- | --- | --- |
| `scripts/push_gate.py` | the one path: parse git's input, per-ref decision, observation write, freeze, scope | 380 |
| `scripts/review_verdicts.py` | the record: load, validate, record, latest, clear-after | 260 |
| `tools/hooks/pre-push` | passes git's arguments to the gate | 12 |

**Expected total: about 650 lines in 3 files** (estimate). Measured today: 1,208
lines in 6 files, of which 934 in 4 are enforced. The enforced surface roughly
halves, and the number of paths that must agree about identity goes from two to
one.

**Expected tests: about 700 lines in 2 files** (estimate), from 1,543 in 7.

---

## 7. What is not in this design

- **No network.** The gate never contacts a remote. If git's report is wrong, the
  gate is wrong with it, and that is stated rather than papered over.
- **No standalone checker.** There is no command that answers "may this commit
  move?" outside a push. That is the point.
- **No second store, no second identity function, no fallback path.**
- **No enforcement of anything the hook cannot see:** history rewriting, a
  disabled hook, or the truth of a reviewer's `source` string.

---

## 8. How it will be reviewed and tested

- Each of P1 to P5 gets a test that breaks its promise in the code and is watched
  to fail, then restored and watched to pass. A promise whose test cannot be made
  to fail is a promise that is not enforced, and will be reported as such rather
  than counted.
- Each of the eleven defect classes gets a regression: the class's own
  counterexample, in the shape this morning produced it.
- The success line is checked against the list of checks that ran, so a check that
  did not run cannot be claimed.
- The design itself is reviewed by both reviewers before any code exists. If they
  reject it, the design is revised, not the code.
