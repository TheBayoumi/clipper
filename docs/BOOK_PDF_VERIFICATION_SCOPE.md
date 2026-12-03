# Private PDF page verification: scope and known limits

This note records what the private PDF verification worker handoff does and does not cover. It
was reviewed by Codex over many rounds; the two items under "Declared out of scope" are open
review findings that the owner accepted as out of scope (decision of 3 December 2026).

## What is covered

- Worker processes are launched only before a fixed launch cutoff, and only through the
  verification transaction. Reply parsing and acceptance stop at the acceptance deadline.
- A worker is killed and reaped on timeout, on error and on any exception raised in the
  launching code. If the 2 second reap grace expires, a daemon reaper thread takes ownership
  of the child. If that thread cannot start, the child is reaped inline.
- Pipes are closed on every path. Reply and glyph preflight limits follow the normalizer limits.
- A `KeyboardInterrupt` raised while the reaper thread is starting is re-raised after the child
  is reaped (it is not turned into `VerificationFailure`).

## Declared out of scope: asynchronous interrupt injection (Codex round 23, findings 1 and 2)

The following are NOT handled. They need a signal delivered at an exact bytecode position in
the owner's own process, and Python cannot make every line interrupt-proof.

1. An interrupt delivered on the very first line of the `finally` block in the worker exchange
   skips `_close_worker`, so the child is not killed or reaped by that code path.
2. An interrupt delivered inside the fallback `kill()` poll leaves the child alive.

Related known limit: an interrupt delivered between `Popen` returning and the handle being
recorded cannot be handled in Python.

The threat model assumes the process is not sent asynchronous interrupts at chosen points.
A stronger guarantee would need an independent owner of child cleanup (a process-group or
registry that kills and reaps registered children). That is a separate design change and was
not made.

Reviewers: treat the items above as declared scope, not as unnoticed gaps.

## Retry feedback for wrong-key replies (hybrid argument and argument batch)

When a reply has wrong top-level keys, the second attempt now receives code-authored feedback
(`misspelled_allowed_keys`, `unexpected_key_count`, `missing_keys`, `allowed_keys`). The model's
own wrong key is not echoed, to keep retry feedback free of model text. The exception message
and rejection digest are unchanged. Receipts written before this change still verify through a
legacy fallback in the chapter stage.
