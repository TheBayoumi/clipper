# Private workspace durability

The agent's working box can be reset without warning (it was, at about 01:17 on 30 Nov 2026,
and took the checkout, venv, packet, checkpoints and scripts with it). Rule: no private
artifact and no script exists only in the working directory.

## What lives where
- Code, scripts, docs, run records: this repo (branch `review/unified-tts-cleanup`). Nothing private.
- Credentials: the vault only. Never in the repo, chat or reports.
- Private artifacts (source archive, chapter packets, run checkpoints, review packets,
  manifests): the owner-only Drive folder "Clipper private output checkpoints"
  (id 1K1Jbn9r48xMRcb-zd_8D1XeomMLBdQnV, shared=false). Never in the repo.
- Run identity (commit, digests, counts): `run-records/run-NNN.json`, committed, non-private.

## Rebuild in one go
1. Fetch the GitHub credential from the private vault. Select the intended Modal account
   using the procedure below. Keep all credentials on the host.
2. (tools) Download `clipper-source-recovery-20261126.tar.gz` from the Drive folder; check sha256 against `source-backup-index-20261126.json` in the same folder; extract into `~/w/restore`.
3. Run `scripts/private_workspace_bootstrap.sh [COMMIT]`. It clones, installs, writes `env10.sh`, runs the guard and integration tests, and checks the credential files exist.
4. Rebuild the chapter packet from the extracted bundle with the strict importer (`selected_scope.import_chapter`) and compare bundle sha256, section manifest sha256 and unit counts with the run record before any paid run.

## Select one numbered Modal account

Set `MODAL_ACCOUNT_SLOT` on the private host to the approved backup slot. For a slot
number N supply `MODAL_EXPECTED_WORKSPACE_N` independently from its reviewed configuration.
Use either `MODAL_TOKEN_ID_N` and `MODAL_TOKEN_SECRET_N` injected by the secret manager, or
`CLIPPER_MODAL_CREDENTIAL_DIR_N` pointing to an owner-only vault directory containing
`username` and `password`. Substitute the slot number for N in each variable name.
The selector rejects a missing or incomplete pair, competing sources, an active profile,
shell tracing or an unnumbered account. It never tries another slot.

To refresh only the selector on a prepared Linux host, run the following in Bash.

```sh
set -eu
scripts/private_workspace_bootstrap.sh --modal-env-only
source "${CLIPPER_W:-$HOME/w}/env10.sh"
```

The selector contains no credentials or account names. Source it again in a fresh shell
before polling. Keep the original slot, manifest digest and journal for the entire run.
Changing the slot cannot transfer a running job to another workspace. The live launcher
checks the provider identity before creating a Volume or sending input. Compute approval
and confirmed zero paid overage remain separate requirements.

## Mirror routine (every run)
Before launch: upload manifest and digest. After each poll that returns a checkpoint or output:
upload it to the Drive folder and record its sha256 in the run record. Verify by downloading
and comparing the hash. No paid run starts until step 4 matches.

## Journal root
`private_modal_detached start` needs an existing mode-0700 journal directory, and the env file
must set `MODAL_ENVIRONMENT=main`. A claimed journal blocks a retry; use a new directory only
when the journal shows the failure came before any volume or app was created.

## Local full suite
The bootstrap venv has no torch or transformers, so three tests that need them fail locally
(`test_real_child_cli_proves_source_pin_before_remote_compaction`,
`test_oversized_full_prompt_is_rejected_before_book_model_loading`,
`test_mocked_real_qwen_raw_receipt_uses_generated_token_ids_without_weights`). CI installs them
and is the authority. Install the CPU torch wheel and transformers==4.57.3 to run them locally.

## Inventories and reported numbers

Any inventory, count, or list we report must come from a complete read that states its total
and what the total covers. If a tool returns only a page or a truncated table, report
“the first N of an unknown total.” A number with no denominator is not an inventory.

Taking an inventory is a read, and a read must never create what it measures. A volume listing
that resolves a name with `create_if_missing=True` creates an empty volume when the name is
absent, so an inventory taken that way reports a volume that exists only because it was
measured. Every volume reference in this repo resolves with `create_if_missing=False`, so an
absent volume raises instead of appearing; a missing volume is a fact to report, not a
condition to repair silently.

A guard must measure the scope of the operation it is about to perform, not the scope of the
plan that produced it, and when those two can differ the guard measures the larger one. A copy
plan can list one file while the operation it drives touches a whole prefix, a whole volume, or
a re-download; a guard that only adds up the plan will pass an operation that fills the disk.
Before the guard runs, resolve the actual operation: the bytes it will fetch, the paths it will
write, and the widest prefix it will touch, and compare that against the space and the limits
available.

## Known open limitation: a host that fabricates its own archive

The supervisor verifies the integrity of the archive it receives and the per-chapter identities
inside it. A compromised host can still withhold the real outputs and send a complete-looking,
self-consistent archive that authorises deletion. This is an open hole. Closing it requires a
terminal inventory the owner can trust independently of the host.

Two related limitations, recorded rather than fixed:

- The owner chapter history is not independent evidence yet. The run key is a hash of the
  codespace `created_at`, so it identifies a codespace lifetime, not a unique execution
  attempt, and the observations inside the history were supplied by the remote. Wiring the
  history into the NOT_STARTED decision makes that claim checkable against what the owner has
  already seen; it does not make the history authoritative about what the host actually did.
- Recovery authorisation is decided by archive status, not by the run's own outcome. A failed
  run whose archive happens to verify can still reach cleanup. The intended direction is that a
  failed or partial run preserves the owner's work and is cleaned up by hand. Requiring a
  successful original status in that path was attempted and reverted because it broke six
  existing supervisor tests; it is open work, not a closed gap.
