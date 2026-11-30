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
1. (tools) Fetch credential files from the vault: `tools vault write-file --key password --name "GitHub token instinct_harness 7d"`, and the Modal mm item (`--key username`, `--key password`).
2. (tools) Download `clipper-source-recovery-20261126.tar.gz` from the Drive folder; check sha256 against `source-backup-index-20261126.json` in the same folder; extract into `~/w/restore`.
3. Run `scripts/private_workspace_bootstrap.sh [COMMIT]`. It clones, installs, writes `env10.sh`, runs the guard and integration tests, and checks the credential files exist.
4. Rebuild the chapter packet from the extracted bundle with the strict importer (`selected_scope.import_chapter`) and compare bundle sha256, section manifest sha256 and unit counts with the run record before any paid run.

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
