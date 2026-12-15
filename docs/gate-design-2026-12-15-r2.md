# The push gate: one path, five promises - revision 2

Revision 2 of the design of 15 December 2026. Revision 1 was rejected by ChatGPT
web as a design (verdict verbatim in the appendix). The architecture was accepted;
the observation model was not. This revision changes the observation lifecycle, P1,
P4, the store's transaction model and trust boundary, and adds the cost of a large
range and the timing of ocr's verdict. Nothing else changed.

Sections that changed from revision 1 are marked **[changed in r2]**; the appendix
quotes the verdict this revision answers, point by point.

Nothing here is implemented. Line counts are estimates and marked as such.

---

## 0. What changed from revision 1, and why

**D01, as given:** "A pre-push observation is not a landing receipt. A pre-push
hook observes the destination before a push; it does not observe the successful
completion of that push."

That is correct, and revision 1 was wrong to write an observation at pre-push time
and then treat its timestamp as the moment a commit landed. Three consequences
followed, and each is answered below:

1. **The observation is split into an attempt and a receipt.** The hook records
   what it saw before the push (an attempt) and records a receipt only when a
   later git report shows the destination already holding that commit. A receipt
   is the only thing a post-push verdict may be compared against.
2. **P1 becomes a range, not a tip.** A push introduces every commit between the
   destination's tip and the new one. Clearing the tip is not clearing the push.
3. **P4 becomes fast-forward only.** A scope diff against a base that is not an
   ancestor compares two unrelated trees, which is not what "this push carries
   only the workflow" means. A non-fast-forward push to main is refused outright.

Two further things are settled here because they were open: **what a large range
costs** (section 3, P1) and **when ocr's verdict on this stage arrives** (section
7). Both are stated as limits rather than smoothed over.

---

## 1. The shape: one enforcement point

There is exactly one executable that decides whether a push may proceed:
`tools/hooks/pre-push`, which git runs, which calls `scripts/push_gate.py` with
git's own arguments. Nothing else in the tree can approve, refuse, or record a
push.

- **The hook is the only enforcement point.** No standalone `--sha` check, no
  `--prior-sha`, no "continue" command, no CLI that can be talked into a decision.
- **The hook takes everything from git.** Git supplies the ref lines on stdin and
  the destination as its two arguments. The gate never asks a remote anything: no
  network call, no URL resolution, no ref read from the remote.
- **The hook is the only writer of the observation.** Both halves of it: the
  attempt and the receipt.
- **The verdict store is the only record.** One JSON file, one schema, validated
  on every read. Verdicts are written by a person; they are the only thing a
  person writes.
- **The freeze and the main path scope are checks inside that one path.**

### What the gate receives

| Input | Source | Use |
| --- | --- | --- |
| `<local ref> <local sha> <remote ref> <remote sha>`, one line per ref | git, stdin | the refs, the commits, and the destination's own report of its tip |
| `$1`, the remote as git names it | git, argv | a label for messages; if it looks like a URL it is replaced by "the push destination" |
| `$2`, the destination URL | git, argv | identity only, as a SHA-256 digest; never printed, never stored in the clear, never contacted |

No other input exists. In particular no argument names a commit, because an
argument that names a commit is how an observation gets manufactured.

### What the gate writes

Two kinds of row, both from git's own fields, both in the store's observation
section, both written by the hook and nothing else:

- **An attempt**: destination digest, remote ref, the commit being pushed, the
  tip the destination held, and the moment. Written before the decision. It
  records that a push was tried. It is never evidence that anything landed.
- **A receipt**: the same identity, plus `landed_at`, written only when a *later*
  hook run reads a ref line whose `<remote sha>` is that commit. Git is then
  reporting that the destination already holds it.

---

## 2. The observation lifecycle, precisely **[changed in r2]**

This is the part revision 1 got wrong, so it is written out as a sequence.

**Run 1.** The destination reports tip `A`. The push moves `refs/heads/x` to `B`.
The gate writes an attempt `(dest, refs/heads/x, B, prior tip A, t1)` and decides
using `A`'s receipt (see P2). It does not write a receipt for `B`: it cannot know
whether the push succeeded.

**Run 2, if it happens.** The destination reports tip `B`. The gate sees a ref
line whose `<remote sha>` is `B`, matches it against the attempt for `B` at this
destination and ref, and writes a receipt for `B` with `landed_at = t2`. A
post-push verdict for `B` counts only if it was recorded after `t2`.

**What this means, said plainly.** A push that is never followed by another hook
run at that ref has no receipt, so its post-push review cannot be proved and the
next push to that ref is refused. That is the honest cost of never contacting the
remote, and it is stated as a limit rather than hidden: the gate knows a commit
landed only when git next tells it so.

**Repeated landings.** A receipt is keyed by destination, ref, commit and the tip
the destination held before it. `A`, then `B`, then `A` again produces a second
receipt for `A` with its own `landed_at`, so a pre-rollback clearance cannot count
after the rollback.

**No receipt is ever invented.** There is no code path that writes a receipt from
anything but a ref line git supplied, and no argument can supply a ref line.

---

## 3. The five promises, and what each can and cannot prove

Each promise is stated as the claim, then as what the gate can actually support.
Where they differ, the gate's documentation and its success line carry the weaker
one.

### P1. An unreviewed commit does not move **[changed in r2: range, not tip]**

**Claim.** Every commit a push introduces carries `CLEAR` from both named
reviewers, in the pre-push phase, against its full 40-character SHA.

**What it proves.** For an update of an existing ref: for every commit in
`git rev-list <remote sha>..<local sha>`, a row exists for that exact SHA from each
reviewer, with a valid phase, a parseable aware timestamp, and a latest-by-instant
verdict of `CLEAR`. For the creation of a ref: for every commit reachable from the
new tip that is not reachable from any tip the destination reported in the same
push. For a deletion: nothing to clear, but see P2 and the deletion rule.

**What it cannot prove.** That a reviewer read these bytes; that a reviewer is who
the row says; that a row was not hand-edited into the file. The store is a tracked
file and its integrity rests on git review, not on cryptography. For a created ref
whose whole history is new, the range is the whole history, and that is a
statement about this push, not about how those commits came to exist.

**Honest weaker claim.** "No commit this push introduces moves without a recorded
verdict from both named reviewers on that exact commit."

**What a large range costs, and why it is not softened.** A push that introduces
forty commits needs forty CLEAR rows from each reviewer, because the promise is
about commits and there is no rule that makes thirty-nine of them unnecessary
without becoming a rule about ranges. A range verdict - one CLEAR against the pair
`base..tip` - was considered and rejected: its base has to be pinned, a rebase
invalidates it silently, and overlapping ranges make coverage something a reader
has to reconstruct. That is exactly the kind of inference this morning kept
producing findings about.

What the design does instead is remove the tedium without weakening the record:
`record --range <base>..<tip>` writes one row per commit in the range, all with
the same source and the same timestamp, in one action by the person who read the
range. The gate still requires a row for every commit; the rows still name the
reviewer and the source; and the refusal for a missing one names the commits, so a
forty-commit push produces a refusal that lists what is missing rather than a
number. The burden is in reading the range, which is the work, not in typing forty
times.

### P2. A push cannot advance past a commit whose post-push review has not landed **[changed in r2: receipt, not attempt]**

**Claim.** The commit the destination held before this push has a receipt, and
both reviewers recorded `post_push` `CLEAR` after that receipt's `landed_at`.

**What it proves.** For the ref being advanced: a receipt exists for the prior tip
at this destination and ref, and both reviewers' latest `post_push` rows are
`CLEAR` and later than its `landed_at`.

**What it cannot prove.** That the post-push review read the pushed tree rather
than the local one; that the reviewer did not simply re-record; that a landing
occurred when no later hook run observed it.

**Honest weaker claim.** "The immediate predecessor of this push carries a
post-push clearance recorded after git next reported it at the destination."

**Deletion.** Deleting a ref is refused until the tip being deleted carries its
post-push clearance. That closes delete-and-recreate: the deletion cannot shed
what the recreation would then need. A created ref (all-zero prior tip) whose
commit already has a receipt at that ref also requires the post-push clearance.

### P3. A frozen ref does not move

**Claim.** While a freeze covers a ref, no push moves it, including a deletion.

**What it proves.** A freeze row is open and its scope covers this ref, checked
before anything else, per ref. A freeze whose scope is not a non-blank string is
invalid and refuses everything.

**What it cannot prove.** That someone with push rights and the hook disabled will
not push. A hook is a promise made by the machine that pushes.

**Honest weaker claim.** "This gate refuses to move a frozen ref."

### P4. A push to main carries only the authorisation workflow **[changed in r2: fast-forward only]**

**Claim.** A push to `refs/heads/main` is a fast-forward that changes only
`.github/workflows/production-authorisation.yml`.

**What it proves.** The prior tip is an ancestor of the pushed commit, and the
tree difference between them, computed with replacement refs disabled, relative
paths disabled, rename detection off, submodules visible, NUL-delimited, and with
`--` before the revisions, contains no other path.

**What it cannot prove.** Anything about a non-fast-forward push, because it is
refused rather than diffed. Nothing about history rewriting in general.

**Honest weaker claim.** "A fast-forward push to main adds or changes no path
other than the workflow; anything else to main is refused."

### P5. No credential reaches a message or the store

**Claim.** The gate never prints and never stores a destination URL, and its
output is limited to refs, commits, counts and the names of checks that ran.

**What it proves.** The destination is used only as a SHA-256 digest. Messages use
git's label for the remote, or "the push destination" when that label looks like a
URL. Git's stderr is never forwarded. The store has no field that can hold a URL.
The success line is generated from the checks that actually ran, per ref.

**What it cannot prove.** That a branch name, a path name or a reviewer's `source`
string is free of secrets. Those are human input.

**Honest weaker claim.** "The gate's own output and its own fields contain no
destination URL, and its success line names only checks that ran."

---

## 4. The defect classes of 15 December, and where each is answered

Answered structurally - by removing what made the class possible - not by adding a
check that detects it.

| # | Defect class | Where it is answered |
| --- | --- | --- |
| 1 | An observation manufactured from unverified input | No input names a commit. Both observation rows come from git's stdin and argv, written by the only writer, in the only path. `--prior-sha` and the standalone check do not exist. |
| 2 | Two paths disagreeing about identity | One path; the identity is one function over git's fields; the second entry point is deleted. |
| 3 | An observation keyed by SHA alone | The key is destination digest + remote ref + commit + prior tip, for attempts and receipts alike. |
| 4 | Freshness by array order or an unvalidated timestamp | Latest verdict by parsed aware instant; missing, unparseable or offset-less timestamps refuse at load; a verdict after the comparison instant does not count; a tie between `CLEAR` and `NOT CLEAR` at the same instant resolves to `NOT CLEAR`. |
| 5 | Duplicate keys in a merged store | The store is parsed with a pairs hook that refuses a duplicate key at any level. |
| 6 | A credential reaching a message or a tracked file | Destination is a digest in key and row; messages use git's label or "the push destination"; git's stderr is never forwarded; the success line names checks only. P5. |
| 7 | `insteadOf` applied twice, or not at all | The gate never resolves, rewrites or contacts a URL. Git's `$2` is an opaque identity. |
| 8 | Ref names matched by tail | Exact string equality on the full ref; output split on LF only, so a ref containing U+2028 is one ref. |
| 9 | Branch deletion and recreation wiping a checkpoint | Deletion requires the deleted tip's post-push clearance; a created ref at a commit already receipted at that ref requires it too. |
| 10 | The scope diff honouring replacement objects or relative paths | `--no-replace-objects`, `--no-relative`, `--no-renames`, `--ignore-submodules=none`, `-z`, `--` before the revisions, and fast-forward only. |
| 11 | A success line claiming more than it proves | One line per ref, generated from the checks that ran, each naming its P-section claim. A check that did not run cannot appear. |

---

## 5. The store: transaction model and trust boundary **[changed in r2: added]**

One file, `docs/review-verdicts.json`, tracked, with a schema version.

- **Reads.** Validated completely on every load: schema version; every commit key
  is a full 40-character SHA; every entry agrees with its key; every row's phase,
  verdict and source; every timestamp parseable and aware; no duplicate keys at any
  level. Any violation is a refusal, never a partial read.
- **Writes.** Exactly one writer in normal operation - the hook, for observations.
  Verdict rows are written by `record`, by a person. Every write is atomic: a
  temporary file in the same directory, then a rename, so a failed write cannot
  truncate the record it was extending. A write that cannot complete is a refusal.
- **Two sections, two shapes.** `verdicts` (per commit, per reviewer, per phase) and
  `observations` (attempts and receipts). Both validated; neither inferred from the
  other.
- **Trust boundary, stated.** The gate trusts git's report of the destination and
  the content of the store. It does not trust the network, does not resolve URLs,
  and does not authenticate a reviewer. The store is a file in a repository: its
  integrity is whatever the repository's review gives it, and the design says so
  rather than implying a signature that does not exist. If the owner wants
  authenticity rather than record, that is a different design with keys in it, and
  it should be chosen deliberately rather than assumed.

---

## 6. Files

### Files that disappear

- `scripts/pre_push_check.py` (277 lines)
- `scripts/post_push_check.py` (302 lines)
- `scripts/review_freeze.py` (164) - state editing becomes `push_gate.py freeze open|close|status`
- `scripts/push_scope_check.py` (110)

Six test files (1,330 lines) collapse into `tests/test_push_gate.py` and
`tests/test_review_verdicts.py`.

### Files that remain

| File | Role | Estimated lines |
| --- | --- | --- |
| `scripts/push_gate.py` | the one path: parse git's input, range, per-ref decision, attempt and receipt writes, freeze, scope | 430 |
| `scripts/review_verdicts.py` | the record: load, validate, record, latest, clear-after | 280 |
| `tools/hooks/pre-push` | passes git's arguments to the gate | 12 |

**Expected total: about 720 lines in 3 files** (estimate; revision 1 said 650 and
the range requirement and the receipt lifecycle add roughly 70). Measured today:
1,208 lines in 6 files, 934 of them enforced. Expected tests: about 800 lines in 2
files (estimate), from 1,543 in 7.

---

## 7. What is not in this design

- **No network.** The gate never contacts a remote. A landing is known only when
  git next reports it, and a push never followed by another hook run at that ref
  has no receipt. That is a limit, not a gap to be closed later by a fetch loop.
- **No standalone checker.** There is no command that answers "may this commit
  move?" outside a push.
- **No authenticity.** The store records verdicts; it does not sign them.
- **No history-rewrite policing.** A non-fast-forward push to main is refused; on
  other refs it is allowed and the range rule applies to what it introduces.
- **No ocr verdict on this design.** open-code-review's rules exclude markdown, so
  it cannot read a design document: a scan of this file reports "1 file(s)
  discovered, reviewing 0" and stops. ChatGPT reviews the design; ocr reviews the
  implemented code once the design is settled. Its verdict on this stage therefore
  arrives later than ChatGPT's, and a later reader must not take that later
  approval as ocr having approved a design it never saw. The design was not
  disguised as code to get past the filter.

---

## 8. How it will be reviewed and tested

- Each of P1 to P5 gets a test that breaks its promise in the code and is watched
  to fail, then restored and watched to pass. A promise whose test cannot be made
  to fail is reported as unenforced rather than counted.
- Each of the eleven defect classes gets its own counterexample.
- The lifecycle gets its own tests: an attempt is not a receipt; a receipt is
  written only from a later report; a rollback produces a new receipt.
- The success line is checked against the list of checks that ran.
- The design is reviewed before any code exists. If it is rejected again, the
  design is revised, not the code.

---

## Appendix: the verdict this revision answers

ChatGPT web, against revision 1 at `2f3e504`, verbatim:

> "Design verdict: REJECT ... The single-path architecture is the correct
> direction. Consolidating enforcement, eliminating independent identity
> calculations, removing network calls and centralizing store validation are all
> sound decisions. However, the design does not yet establish that all five
> promises can be kept. The central unresolved problem is that a pre-push hook
> observes the destination before a push; it does not observe the successful
> completion of that push. That distinction affects the entire observation model."

Promise dispositions: P1 partially accepted ("Ref-tip clearance is not clearance
of every introduced commit"); P2 rejected ("Observation lifecycle and repeated
landings are unresolved"); P3 partially accepted; P4 rejected; P5 partially
accepted ("Digest storage is sound, but destination identity and output boundaries
need clarification"). Blocking finding: "D01 - P1 - A pre-push observation is not
a landing receipt." Closing instruction: "Retain the single-path architecture.
Before implementation, make the observation lifecycle, destination identity, store
transaction model and trust boundary precise."

This revision addresses each of those four: section 2 is the lifecycle, section 1
is the destination identity, section 5 is the transaction model and the trust
boundary, and P1 and P4 are rewritten.
