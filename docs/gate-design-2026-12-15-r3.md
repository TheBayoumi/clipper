# The push gate: one path, five promises - revision 3

Revision 3 of the design of 15 December 2026. Revision 2 was rejected by ChatGPT
web (verdict verbatim in the appendix) with the architecture, the attempt/receipt
separation, batch recording of individual verdicts and fast-forward-only main all
accepted. This revision does not redesign those. It answers the ten findings it
listed, writes the observation lifecycle as an explicit state machine, and writes
the store as a serialized transaction.

Sections changed from revision 2 are marked **[changed in r3]**.

Nothing here is implemented. Line counts are a budget, not an acceptance criterion.

---

## 1. The shape: one enforcement point

One executable decides whether a push may proceed: `tools/hooks/pre-push`, which
git runs, which calls `scripts/push_gate.py` with git's own arguments. Nothing else
in the tree can approve, refuse or record a push.

- **The hook is the only enforcement point.** No standalone `--sha` check, no
  `--prior-sha`, no "continue" command.
- **The hook takes everything from git.** Ref lines on stdin; the remote and its
  destination as its two arguments. The gate never contacts a remote.
- **The hook is the only writer of observations.** Both halves: the attempt and
  the generation record that carries receipts.
- **The verdict store is the only record**, and every writer takes the same lock
  (section 5).
- **The freeze and the main path scope are checks inside that one path.**

### Trust boundary **[changed in r3: D03, D10]**

Inside the boundary, and trusted: the local operator, the invocation of the hook
by git, the working tree, the store file, and the filesystem underneath them.

Outside the boundary, and not trusted: everything else. The gate makes no network
call, resolves no URL and reads no remote ref.

The honest consequence, which revision 2 got wrong by claiming that no receipt
could ever be invented: the executable reads stdin, so a person or process that
can run it can supply a ref line that git did not write. Removing the standalone
commands removes the second *decision path*; it does not authenticate the
remaining interface. The gate's claim is therefore:

> Observations are derived exclusively from pre-push records, which the gate
> assumes git supplied. A person who can run the executable can supply a record,
> and a person who can write the store can write a verdict. Both are inside the
> trust boundary: the local machine and its operator.

Repository review does not authenticate the working-tree store. Nothing here is
signed, and the design does not imply that it is.

### What the gate receives

| Input | Source | Use |
| --- | --- | --- |
| `<local ref> <local sha> <remote ref> <remote sha>`, one line per ref | git, stdin | refs, commits, and the destination's own report of its tip |
| `$1`, the remote as git names it | git, argv | a label for messages; never used as identity |
| `$2`, the destination | git, argv | identity only (section 4), never printed, never stored raw, never contacted |

### Input grammar **[changed in r3: D08]**

- Records are split on LF only, never on `str.splitlines()`: git permits U+2028 in
  ref names.
- Each record has exactly four fields separated by single ASCII spaces. An empty
  field is malformed even when the field count is four (the F04 protection).
- `local ref` and `remote ref` must be non-empty and start with `refs/`.
- Both SHAs must be 40 lowercase hex characters, or the all-zero marker in
  `local sha` for a deletion. `remote sha` may be all-zero for a creation.
- Two records naming the same `remote ref` in one invocation are refused: one push
  cannot both move and delete a ref, and which one won would be a guess.
- A malformed record refuses the whole push. There is no skip.

---

## 2. The observation lifecycle: a state machine **[changed in r3: D01, D02]**

State is held per (destination identity, remote ref). There is exactly one
**current generation** for each such pair.

A generation is: an ordinal, the tip git last reported for that ref (or null when
the ref is reported absent), and the instant of that report. A generation carries
**receipts**: one per commit that has been reported as that ref's tip while the
generation was current.

### Transitions, per ref line, on every hook run

| Event | Transition |
| --- | --- |
| No generation exists for this destination and ref | Open generation 1 with the reported tip and the current instant. This is bootstrap, and it needs no exemption: the gate observes the *current* tip, not a push attempt. |
| Reported tip equals the current generation's tip | Keep the generation and **keep its timestamp**. Nothing is reset. |
| Reported tip differs from the current generation's tip | Close the current generation and open the next ordinal with the new tip and a new instant. Receipts of a closed generation never become current again. |
| Ref reported absent (a deletion line) | Close the current generation with a null tip. |
| A previously observed tip returns | It differs from the current tip, so it opens a **new** generation and needs **fresh** post-push verdicts. |

### Receipts

- A receipt is created for commit `C` at a generation when git reports `C` as that
  ref's tip. **A push proposal never creates a receipt**; only a report does.
- A receipt's instant is `observed_at`, not `landed_at`: the hook knows when it
  observed the commit, not when the commit landed. Where the two differ is outside
  what this gate can see.
- A post-push verdict for `C` counts only if it was recorded after the
  `observed_at` of the **current** generation's receipt for `C`.
- A receipt is created whether or not a matching attempt exists. Attempts are
  history; they are not evidence, and no code path requires one.
- Several attempts between two reports are irrelevant: the receipt depends on the
  reported tip alone. This is what makes a refused push followed by a retry work -
  the destination still holds the same tip, so the generation and its timestamp
  are preserved and the reviews just obtained are not invalidated.

### What the state machine cannot see

A transition that happens entirely between two git reports - the ref moving to
another commit and back, with the same tip reported at both ends - leaves no
trace. The gate will treat the two reports as the same generation. This is a limit
of never contacting the remote, and it is stated rather than papered over.

### What a reader of the store can and cannot infer

The chain of generations per ref proves that the hook recorded those tips, in that
order, at those instants. It does not prove that the intermediate landings
happened as recorded, and it does not prove that nothing happened between two
records. It is a record of observations, not a ledger of events.

---

## 3. The five promises, in their defensible form **[changed in r3]**

The formulations below are the ones the reviewer accepted as supportable by a
local pre-push hook. The gate's own documentation and success line use these
words.

**P1.** Every commit in the required locally enumerated range, including the
proposed tip, has both exact-SHA pre-push `CLEAR` verdicts.

**P2.** The prior tip's current observed generation has both post-push `CLEAR`
verdicts recorded after its observation.

**P3.** The gate refuses a ref that is frozen at the decision instant.

**P4.** Main updates are fast-forward only, and the defined path comparison
contains no unauthorised addition, modification or deletion.

**P5.** The gate does not emit or persist raw destination arguments and does not
forward git diagnostics.

### P1: the range **[changed in r3: D07]**

- **Update of an existing ref:** every commit in
  `git --no-replace-objects rev-list <remote sha>..<local sha>`, plus the proposed
  tip itself even when that range is empty (a rollback introduces nothing but still
  moves the ref).
- **Creation of a ref:** every commit reachable from the new tip that is not
  reachable from any tip the destination reported in the same invocation. When no
  such tip is available, the whole history reachable from the tip. This is
  conservative on purpose: git's hook input does not enumerate every ref the
  destination already has.
- **Deletion:** no commits to clear, but the deleted tip must have cleared its
  post-push review (P2).
- **Unavailable objects:** if `rev-list` fails, the push is refused. There is no
  "could not enumerate, so proceed".
- **Batch recording:** `record --range <base>..<tip>` resolves the range once,
  shows the exact commit set, and writes one verdict row per commit in one
  transaction under the store lock. The gate never reconstructs a range to decide
  whether a commit is cleared; it reads per-commit rows. The command records the
  reviewer's assertion that they read that set. It cannot prove they did.

### P2 and deletion

Deleting a ref is refused until the tip being deleted has a current-generation
receipt and both post-push `CLEAR` verdicts after it. A created ref whose commit
already has a receipt at that ref requires the same. Delete-and-recreate therefore
cannot shed a checkpoint.

### P3: freeze

Refuses a ref that is frozen at the decision instant. A freeze that opens after
the hook exits and before git finishes transmitting the push is not covered, and
the design says so: the gate decides, it does not hold a lock on the remote.

### P4: main, fast-forward only **[changed in r3: D04]**

The comparison is a single `git` invocation with the arguments in this order -
revisions first, then `--`, because arguments after `--` are pathspecs and not
revisions:

```
git --no-replace-objects diff --name-only --no-relative --no-renames \
    --ignore-submodules=none -z <remote sha> <local sha> --
```

The ancestry check disables replacement objects too (`git --no-replace-objects
merge-base --is-ancestor <remote sha> <local sha>`).

| Operation on `refs/heads/main` | Decision |
| --- | --- |
| Fast-forward, permitted path only | allow, subject to the other controls |
| Fast-forward, any other path added, modified or deleted | refuse |
| Non-fast-forward | refuse |
| Deletion | refuse |
| Creation with no comparison base | refuse |
| Ancestry or tree objects unavailable | refuse |

A fast-forward range can change an unrelated file in one commit and restore it in
another; the final tree difference would not show it. **The main restriction is
therefore applied to every introduced commit, not only to the final tree**: each
commit in the range is diffed against its own parent, and any path outside the
permitted one refuses the push. That is the stronger of the two guarantees and the
one the owner's rule implies.

The main-deletion prohibition is stated on its own and does not disappear into the
general deletion rule.

---

## 4. Destination identity **[changed in r3: D05]**

`$2` is never used raw. The identifier is computed from a normalised form:

- **Local path** (absolute or relative): resolved against the repository's top
  level at hook time, then `realpath`, so `../remote.git` from two different
  repositories is two different identifiers, and `/a/../remote.git` and
  `/remote.git` are one.
- **URL:** scheme and host lowercased, userinfo removed (a rotated token is the
  same repository), path kept as given, query removed.
- **Anything else:** the string as given, with a fixed label in messages.

The identifier is a SHA-256 of that normalised form. It is an **opaque identifier,
not a proof of physical identity**: two aliases of one repository produce two
identifiers, and one identifier does not prove which machine holds the bytes. The
design says this rather than implying more.

Messages never carry the identifier's input. Every message says "the push
destination". There is no heuristic deciding whether a label looks
credential-bearing.

---

## 5. The store: one lock, one transaction, three sections **[changed in r3: D06, D09]**

One file, `docs/review-verdicts.json`, tracked, with a schema version.

### The transaction contract

Every writer - the hook, `record`, `freeze` - uses the same contract:

```
acquire exclusive lock on docs/.review-verdicts.lock
    read
    validate the complete schema
    evaluate and modify state
    write a temporary file in the same directory, fsync, rename over the store
release lock
```

- The lock is `flock` on a lock file held open for the whole transaction. The
  kernel releases it when the process exits, so a dead process cannot hold it: the
  stale-lock case is answered by the mechanism rather than by a timeout heuristic.
- If the lock cannot be acquired within a short bounded wait, the operation is
  **refused**. The gate never proceeds without the lock and never skips a check
  because another writer holds it.
- A failed write, a failed rename, or a validation failure is a refusal. The store
  is never left truncated: the rename is the only mutation.
- If `flock` is unavailable on the platform, the gate refuses to run rather than
  running unserialized.

### The three sections

- **`verdicts`**: per commit, per reviewer, per phase. Written by `record` only.
- **`observations`**: generations (ordinal, tip, observed_at, per ref and
  destination) and attempts (history, never evidence).
- **`freeze`**: state `open` or `closed`, scope (a full ref, or `*`), reason,
  opened_at, closed_at, note. Transitions: absent or closed to open (needs reason
  and scope); open to closed (needs note); open to open refused. A scope that is
  not a non-blank string makes the freeze invalid, and an invalid freeze refuses
  everything.

### Validation, and migration **[changed in r3: D09]**

On every load: schema version; every commit key a full 40-character SHA; every
entry agreeing with its key; every row's phase, verdict and source; every
timestamp parseable and aware; no duplicate keys at any level (the JSON is parsed
with a pairs hook that refuses a duplicate rather than keeping the last).

Migration from the current schema is explicit, runs under the same lock, and is
never implicit in the hook: the hook refuses a store whose version is not current,
and `migrate` performs the change and reports what it did. Historical **verdict**
rows keep their exact-SHA meaning after validation. Historical **observation** rows
must not become receipts: they are moved to a `legacy` section that the gate never
reads, and the first run after migration opens generation 1 from git's own report.

### Trust boundary, restated

The gate trusts local writers and the local operator (section 1). The store is a
file in a repository; its integrity is whatever the repository's review gives it.
No signature exists, and none is implied.

---

## 6. The defect classes of 15 December, and where each is answered

| # | Defect class | Where it is answered |
| --- | --- | --- |
| 1 | An observation manufactured from unverified input | One path, and the trust boundary states that a fabricated stdin record is inside it (D03). No argument names a commit. |
| 2 | Two paths disagreeing about identity | One path; identity is one function over git's fields. |
| 3 | An observation keyed by SHA alone | Generations per (destination, ref) with receipts per commit, and generations never become current again. |
| 4 | Freshness by array order or an unvalidated timestamp | Latest verdict by parsed aware instant; missing, unparseable or offset-less timestamps refuse at load; future rows do not count; a tie resolves to `NOT CLEAR`. |
| 5 | Duplicate keys in a merged store | Refused at parse, at any level. |
| 6 | A credential reaching a message or a tracked file | Normalised identifier, hashed; fixed message label; git stderr never forwarded. |
| 7 | `insteadOf` applied twice, or not at all | The gate never resolves or contacts a URL. |
| 8 | Ref names matched by tail | Exact equality on the full ref; LF-only splitting. |
| 9 | Branch deletion and recreation wiping a checkpoint | Deletion requires the deleted tip's current receipt and post-push clearance; recreation opens a new generation needing fresh reviews. |
| 10 | The scope diff honouring replacement objects or relative paths | `--no-replace-objects`, `--no-relative`, `--no-renames`, `--ignore-submodules=none`, `-z`, revisions before `--`, per-commit diffing. |
| 11 | A success line claiming more than it proves | One line per ref, generated from the checks that ran, each naming its P-section promise in the wording of section 3. |

---

## 7. Files and budget

### Files that disappear

- `scripts/pre_push_check.py` (277 lines)
- `scripts/post_push_check.py` (302 lines)
- `scripts/review_freeze.py` (164) - state editing becomes `push_gate.py freeze open|close|status`
- `scripts/push_scope_check.py` (110)

Six test files (1,230 lines measured: 266 + 306 + 258 + 176 + 100 + 124) collapse
into `tests/test_push_gate.py` and `tests/test_review_verdicts.py`.

### Files that remain, with a budget rather than a promise

| File | Role | Budget |
| --- | --- | --- |
| `scripts/push_gate.py` | the one path: input grammar, range, generations, decisions, freeze, scope | 450-600 |
| `scripts/review_verdicts.py` | the record: lock, load, validate, record, migrate, latest, clear-after | 300-350 |
| `tools/hooks/pre-push` | passes git's arguments to the gate | 10-15 |

**Production budget: 750-950 lines** (the reviewer's estimate, adopted here over
revision 2's 722). **Test budget: 900-1,200 lines.** Today: 1,208 production lines
in 6 files (934 enforced), 1,230 test lines in 6 files. Revision 2's "1,330" was
arithmetically wrong; the measured figure is 1,230.

The budget is not an acceptance criterion. Correctness and regression coverage
come first; if the gate needs more lines to keep a promise, it gets them and the
budget is revised.

---

## 8. What is not in this design

- **No network.** A landing is known only when git reports it. Transitions between
  two reports are invisible.
- **No standalone checker.**
- **No authenticity.** Verdicts and observations are records, not signatures, and
  the local operator is inside the trust boundary.
- **No history-rewrite policing.** Non-fast-forward to main is refused; elsewhere
  it is allowed and the range rule applies to what it introduces.
- **No ocr verdict on this design.** open-code-review's rules exclude markdown; a
  scan of this file reports "1 file(s) discovered, reviewing 0" and stops. ChatGPT
  reviews the design, ocr reviews the implementation. The approval record must
  distinguish the design revision ChatGPT reviewed from the implementation SHA both
  reviewers reviewed, so a later reader cannot take one as approval of the other.
- **No freeze covering a push already in flight.** P3 is a decision-instant
  promise.

---

## 9. How it will be reviewed and tested

- Each promise gets a test that breaks it in the code and is watched to fail, then
  restored and watched to pass. A promise whose test cannot be made to fail is
  reported as unenforced rather than counted.
- The state machine gets its own tests: bootstrap without an attempt; same tip
  preserves the timestamp; a different tip opens a new generation; a returning tip
  needs fresh reviews; a refused push followed by a retry keeps the reviews.
- The transaction contract gets a test with two writers and a held lock: the second
  refuses, and no update is lost.
- Each of the eleven defect classes gets its own counterexample.
- The success line is checked against the checks that ran.
- The design is reviewed before any code exists. A rejection revises the design.

---

## Appendix: the verdict this revision answers

ChatGPT web, against revision 2 at `fad6974`, verbatim (excerpts):

> "Design verdict: REJECT — Revision 2 ... Revision 2 makes three sound decisions:
> separating attempts from receipts, requiring individual commit verdicts across a
> range, and restricting main to fast-forward updates. However, several findings
> from revision 1 remain unresolved despite being described as addressed. In
> particular, the receipt identity still permits repeated landings to collide, the
> store transaction model still lacks serialization, and the scope-check command
> retains incorrect argument ordering."

> "Q1 ... No. The attempt/receipt separation is correct, but the receipt identity
> is insufficient ... The identity needs a generation per destination and ref, not
> merely the previous SHA ... The timestamp should also be named observed_at,
> rather than landed_at."

> "Q2 ... Yes. This decision is accepted ... The gate should never need to
> reconstruct the original range ... One qualification: the reviewer must actually
> intend to clear every commit in that batch."

> "Q3 ... Yes. Accept the policy ... However, fast-forward-only does not establish
> path scope by itself. A fast-forward range can modify an unrelated file in one
> commit and restore it in another."

> "D03 ... The executable accepts stdin. A person or process can invoke it directly
> and supply a fabricated ref line. Removing standalone commands is useful
> simplification, but it does not authenticate the remaining interface."

> "D04 ... Arguments after `--` are pathspecs, not revision arguments."

> "D06 ... Atomic replacement cannot prevent these writers from losing each
> other's updates ... Lock acquisition or write failure must refuse the operation."

> "Final verdict: REJECT revision 2 at fad6974. Keep the architecture, the
> attempt/receipt separation, batch recording of individual verdicts and
> fast-forward-only main. Revision 3 should address the outstanding findings rather
> than redesign those accepted decisions. Most importantly, define the observation
> lifecycle as an explicit state machine and the store as a serialized transaction."

Disposition of its findings in this revision: D01 section 2 (bootstrap, multiple
attempts, retry preserving the timestamp); D02 section 2 (generations); D03
section 1 (trust boundary, honest weaker claim); D04 section 3/P4 (argument order,
ancestry, main policy table, per-commit path check, deletion stated separately);
D05 section 4 (relative destinations, normalisation, opaque identifier); D06
section 5 (lock and transaction contract, freeze schema, decision-instant limit);
D07 section 3/P1 (range enumeration, tip always, conservative creation, unavailable
history refused); D08 section 1 (input grammar); D09 section 5 (explicit
migration, legacy observations); D10 section 1 and 5 (trust boundary stated).
