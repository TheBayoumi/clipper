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
would refuse an unreviewed push is inside the push that installs it. This is a
property of the design rather than a gap in it, and it recurs every time a
reviewer is unavailable.

The honest way out is an owner-recorded exception for exactly one batch, naming
the SHAs, the verdicts that exist, the reviewers whose verdicts do not, and when
the exception ends. What is not a way out is writing a verdict no reviewer gave,
or enabling the gate in a way its own refusal cannot be exercised. Both turn a
fail-closed gate into a decorative one, which is the defect he objected to on
7 December when open-code-review had never actually run.

On 15 December the exception was not needed: the reviewers were available, so the
batch goes out through the gate's own path. The exception stays recorded in
docs/fix-plan.md as an unused contingency.
