# Scoped Modal public-synthetic CPU rehearsal — offline lifecycle evidence

## Authority and boundaries

A narrowly scoped owner request calls for one **model-free public-synthetic
dry run before any model or chapter processing**, using existing included
credits only, with **paid overage not authorized**. The explicit provenance
references stored in a temporary approval are `2026-11-25T11:09:05+02:00` and
`2026-11-25T15:00:33+02:00`. They are stable operational labels, **not** independent
authentication, account-spend enforcement, or a guarantee that an included
credit balance remains. No fabricated positive hard-dollar cap is recorded.

No workspace is hardcoded. A future trusted workflow selects the account by
supplying its existing token pair as `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`,
with `MODAL_PROFILE` absent. For example, a bb run would supply the bb token
pair and use `"workspace":"mahmoud-bayoumi-bb"` in both the manifest and owner
signed approval. The manifest's `"credential_route":"actions-existing-secret-route"`
stays fixed. The worker blocks if the SDK detects a different workspace.
This does not wire a workflow or authorize any new credential or resource.
The approved operation is `PUBLIC_SYNTHETIC_MODEL_FREE_BOOK_REHEARSAL` only,
never private books, model inference, deployment, publishing, or paid overage.

## Historical one-shot execution and removal

The approved one-shot GitHub Actions run **45706539297** (activation commit
`a3086078e8eab7f3782d45befecbccabdf7ce704`) reached
`RESULT_ACCEPTED` with a validated compact public-synthetic DTO and
`worker_error=null`. Its overall result was **BLOCKED**, because exact-App
lifecycle cleanup returned `stop:nonzero` and lacked terminal-task confirmation
inside the original deadline. This is not a green end-to-end run.

Independent exact-ID reconciliation run **45707136210** at
`f0233b4260b2652a469296a6ecbba2ccf6a38fac` verified workspace
`mahmoud-bayoumi-mm` and App `ap-nirChhIeShCg0vsWZnrrhi`
in state `stopped`, with tasks string `"0"`, no errors and no stop attempt.
The provider reason for the original nonzero stop remains unknown. A stopped
App with zero observed tasks is not a deletion, billing or quality guarantee.

The one-shot activation, request and reconciliation workflows have all been
removed. No retry, provider read or new live action is authorized by this
offline change. The earlier 20,646-byte return size was an offline synthetic
reproduction, not a retained successful historical report.

## Existing limited launcher path

The default CLI remains an inert JSON plan. The bounded parent revalidates
clean full-SHA local checkout, exact approval bytes/digest, strict field set,
unexpired manifest and selected Actions token route.
It creates a temporary journal and single-use worker capability.
The internal worker rechecks all input constraints, verifies the independent
owner signature, confirms one-use approval consumption and rechecks expiry
before SDK access. It performs the client-bound workspace lookup **within** the bounded
control-plane window, requires an exact workspace match and verifies
approval expiry **after** identity but before any App/Image construction.

A still-earlier historical trial reached the Modal 1.5.5 BlobCreate offload
boundary and failed with AuthError/HTTP 401. It does not establish which
authorization condition caused the error. Neither historical run certifies
private book adaptation or model performance.

The offline correction now validates the **full synthetic report inside the
remote Function**, then returns only a fixed-schema compact DTO before the
Modal SDK can serialize the Function result. The original 97-entry path-keyed
SHA-256 inventory remains internal to the Function; its canonical sorted,
compact JSON is validated with the existing 512-entry/64-KiB limits and
represented outside the Function only by its SHA-256 digest and count.
The DTO includes exact source SHA/pin, status, both fixed track statuses,
false publishing permission, empty guard attempts and strict zero model/
network/publication counts. The worker, parent and CLI independently
validate the same exact DTO keys and types; no arbitrary nested fields,
artifact paths, source excerpts, raw logs or secrets may be published.

The bounded worker journals only safe exception class, last phase and bounded
numeric error metadata. The parent validates the **complete exact App/Call
identity binding** against journal entries before accepting an execution
envelope. It retains the compact fixed-schema DTO for an accepted execution
even when lifecycle reconciliation remains BLOCKED, while rejecting malformed,
incomplete, interrupted, mismatched or unverified reports. Public output
distinguishes `execution_status=ACCEPTED` from
`lifecycle_status=TERMINAL_CONFIRMED|UNKNOWN`; overall success requires both
accepted execution and complete, positively confirmed cleanup.

A positive exact-ID `stopped` / tasks `"0"` observation skips stop. Otherwise
one exact-ID stop is attempted at most once, followed by no more than three
bounded terminal observations, with short waits under the **existing**
deadline and 8-second list/stop command caps. A nonzero stop or transient
bounded command diagnostic becomes a **warning only after** later positive
exact-ID terminal evidence. Missing/duplicate IDs, invalid schemas, incorrect
task types, or remaining active tasks never prove terminal state. With no
positive confirmation, the lifecycle remains UNKNOWN and overall BLOCKED;
the original failure is not rewritten as green.

Only canonical inventory SHA-256/count, accepted track statuses, fixed identity
and zero-call evidence are exposed. The 97-entry path map, raw provider logs,
exception messages, secrets and unreviewed private material are not published.
Offline protocol-4 pickle tests remain distinct from actual Modal SDK 1.5.5
wire encoding, which must not be claimed from a pickle approximation.

The existing Function configuration remains exactly:
`cpu=(1,1)`, `memory=(512,512)`, `gpu=None`,
`block_network=True`, `restrict_modal_access=True`,
`include_source=False`, `single_use_containers=True`,
`max_containers=1`, `min_containers=0`,
`buffer_containers=0`, `retries=0`,
`timeout=30`, `startup_timeout=60`, and
`scaledown_window=2`. The image uses an anonymous public source
checkout, pinned to the exact source SHA. The accepted synthetic
rehearsal maintains a real human-review pause and a separately labeled
synthetic test continuation, with model/network/publish call guards.
It does **not** touch private chapters or production drivers.

The control-plane parent allows 120 seconds, including source preparation,
identity, App/context, call and stop/list reconciliation. If the worker
stalls, it kills the worker process group and attempts bounded cleanup.
App IDs are considered actionable only with `ap-` plus 22 ASCII
alphanumeric characters, including recovered journal entries. App
creation during context entry may occur before its ID is known; such a
case is **UNKNOWN/BLOCKED**, not proof of absence. Cancel occurs inside
the App context before a possibly blocking exit. KeyboardInterrupt
retains interrupted evidence and attempts bounded reconciliation.

## Current disposition

**OFFLINE RECONCILIATION/EVIDENCE CORRECTION — NO RUNTIME EXECUTION.**
The historical one-shot reached accepted compact execution but failed the
original job's cleanup gate. Later independent exact-ID observation settled
the App as stopped with zero tasks. This does not retroactively change the
original job result or certify source quality, adaptation, inference, or
publication.

Resource and security constraints are unchanged: one CPU, 512 MiB, one
container, zero Function retries, blocked network, restricted Modal access,
no ambient source and the same function, startup, parent and outer deadlines.
Any future runtime operation requires separate explicit approval. The
unrounded 95% coverage gate and both Python-version CI jobs still require
independent verification after this correction.
