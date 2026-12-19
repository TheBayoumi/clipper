# Configurable chapter pipeline

`pipeline-plan` is offline. `pipeline-replay` cannot invoke a model. The separate
`pipeline-run` command advances a private CPU sequence through human reviews.
Local inference, preproduction and private media each require an explicit flag.
By default the sequence prepares and verifies private packets and waits for
human reviews. The opt-in controller below supports private draft decisions and
specifically authorized workers. All execution paths keep publication disabled.

## Operator commands

Generate a script target configuration using the SHA-256 of the selected
chapter bundle (not the parent EPUB):

```sh
python -c 'import json,sys; from clipper.books.pipeline_plan import template; print(json.dumps(template(sys.argv[1], "script"), indent=2))' "$BUNDLE_SHA256" > "$PRIVATE/config.json"
clipper books pipeline-plan --config "$PRIVATE/config.json" --artifact-root "$PRIVATE"
```

The configuration declares every stage explicitly. Edit `enabled`, `semantic`,
and `input` independently. Targets are source, brief, script, narration,
direction, preproduction, visuals, video, render and publish. The planner marks
private media as awaiting human review. Publication remains unsupported.
Standalone direction uses estimated timing. Preproduction measures the actual
narration before calling the director.

A source descriptor can be prepared using the actual public planner API:

```python
from pathlib import Path
import hashlib
import json

from clipper.books.pipeline_plan import (
    DESCRIPTOR_SCHEMA,
    registry,
    stage_input_identity,
    template,
)

root = Path("/absolute/private/artifacts")
relative = "selected-chapter.json"
raw = (root / relative).read_bytes()
digest = hashlib.sha256(raw).hexdigest()
config = template(digest, "script")
config["stages"]["source"]["enabled"] = False
config["stages"]["source"]["input"] = {
    "schema": DESCRIPTOR_SCHEMA,
    "identity": stage_input_identity("source", registry()["source"], digest, {}, ()),
    "output_sha256": digest,
    "path": relative,
}
(root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
```

Use owner-private files and a directory outside the repository. Never commit the
bundle or config containing private references. The CLI validates actual selected
bundle bytes using strict selected-scope import in a temporary directory. It does
not write into the supplied artifact root.

The report contains ordered stage decisions, identities where actual dependency
output hashes are available, semantic lineage, configuration hash, and reasons.
It contains no source prose or paths. Exit 0 means the target has a resolved
*plan*, exit 1 means blocked, exit 2 means invalid configuration. All reports
are DRY_RUN_ONLY, never execution approval.

## Reuse and semantics

A disabled dependency cannot run. A matching descriptor alone is insufficient:
a trusted application validator must read and independently validate the actual
artifact and its provenance against the supplied dependency bytes. Without one,
the planner reports unverified input. No configuration boolean can grant trust.
The CLI currently wires only the selected-source validator; integration of
existing Qwen raw replay, human review and other stage validators is outstanding.
The Python resolver accepts trusted validators from application code for future
integration. They must be offline and independently verify provenance; test
fixtures are not production validators.

Stage identity uses StageContract and stage_identity. It binds source digest,
stage schema, provider, pinned model/revision, effective stage-local limits,
dependency output hashes and transitive semantic lineage. Target selection and
unrelated stage configuration are excluded. Pending dependencies have no
fabricated output hash or final cache key. Existing legacy cache keys are not
migrated automatically. Explicit compatibility validation is required.

Human review is an independent gate, not a model invocation. A disabled review
does not become an approved review. A verified review remains human attestation,
not independent semantic certification.

## Chapter boundaries

On the retained-source host, choose exactly one of `--chapter-sections`,
`--auto-chapters` and `--contents`. For example, to discover chapters locally
without supplying a contents file, run

```sh
python -m clipper.books.selected_scope --artifact-root "$PRIVATE" \
  --candidate-ref "$PRIVATE/candidate.json" --chapter-number 1 --auto-chapters
```

Automatic mapping uses whole sections in physical order. It recognizes contiguous
numbered headings beginning at 1, including short split number/title openers.
With no numbers it uses the highest detected EPUB heading level (h1 or h2).
It requires 2–256 chapters within 4,096 sections. Inspect the private map and
confirm the boundaries, especially for part titles, repeated running headings,
end matter and unnumbered books. Supply reviewed boundaries if the structure is
ambiguous. Retain all selected body sections and mark linked notes separately.
Changing this selection changes ledger identity and can require fresh evidence.

For a reviewed contents file, its source digest identifies the edition. Use contiguous
chapter numbers beginning with 1. Supply the first excluded section ID as
`end_before` or explicitly use `END_OF_BOOK` when no back matter follows.

```json
{
  "source_sha256": "<original file SHA-256>",
  "chapters": [{"number": 1, "title": "First trial"}, {"number": 2, "title": "Next trial"}],
  "end_before": "page-0041"
}
```

```sh
python -m clipper.books.selected_scope --artifact-root "$PRIVATE" \
  --candidate-ref "$PRIVATE/candidate.json" --chapter-number 1 \
  --contents "$PRIVATE/contents.json"
```

For physical PDF page sections, optionally add `--opener-pdf "$PRIVATE/edition.pdf"`.
Only missing opener evidence triggers local Tesseract on eligible image pages
at 200 dpi, cropped to the top 35 percent. The private chapter map records the
engine identity and heading hashes. OCR never replaces canonical body text.
Repeated, conflicting or missing headings stop export. Inspect unresolved images,
linked notes, chapters sharing one section and other ambiguous boundaries on the
retained-source host. Existing reviewed PDF extraction remains available.

## Sequential execution on a private CPU host

Keep inputs, outputs and the pinned model snapshot private. Install the project
with the runtime extras for the chosen profile. A GPU-bound profile belongs on
the separately approved private worker. The local command refuses Codespaces,
GitHub Actions and local CUDA text inference. Use a separate root per edition.
Export each selected scope to that root and create a script configuration per
bundle using the command above. A minimal private job file looks like this.

```json
{
  "schema": "clipper-private-sequence-v1",
  "chapters": [
    {"config":"chapter-1.json","review":null,"brief_identity":null,"approval":null},
    {"config":"chapter-7.json","review":null,"brief_identity":null,"approval":null}
  ]
}
```

```sh
clipper books pipeline-run --job "$PRIVATE/sequence.json" --artifact-root "$PRIVATE" \
  --allow-local-inference
```

1. The command stops at `AWAITING_BRIEF_REVIEW`. Inspect the source and each
   qualification in `book-candidates/private-host/chapter-1-review-packet.json`.
   Complete its review template, keeping the returned artifact identity.
   Leave `loop_question` null for a statement ending. Set the job row's `review`
   to the relative review filename and `brief_identity` to the returned digest.
2. Run the command again. It replays the exact analysis before adaptation.
   Every configured profile must pass source, coverage, ordering, evidence and
   beat checks. Constrained profiles also verify narrative flags. Script results
   bind the acceptance report digest, which is checked again on import. The editorial
   rewrite selects complete source passages within the budget. The host inserts
   each reviewed caveat, preserves beat order and rejects model-supplied speech.
   An insufficient or ambiguous source stops the chapter. Inspect the actual
   narration in the validated chapter script before accepting its meaning.
3. At `AWAITING_SCRIPT_REVIEW`, an authorized reviewer may supply a separate
   file matching the following format and set the row's `approval` to its relative
   name. Use the returned result identity. A reviewer's name is an attestation
   and provides no independent identity authentication.

```json
{
  "schema": "clipper-private-script-approval-v1",
  "result_identity": "<exact result identity>",
  "reviewer": "<reviewer>",
  "decision": "ACCEPT_FAITHFUL_SCRIPT"
}
```

4. The accepted row must replay every text stage with zero new inference before
   the next chapter can advance. The private acceptance file binds the reviewer,
   result and replay receipt. Omit `--allow-local-inference` to require replay
   for the entire sequence. Never put source or review files in version control.
5. For an independently authorized media run, add `--allow-preproduction` with
   the local inference flag. The sequence rechecks each approved script, uses
   cached Kokoro PCM at 24 kHz and validates continuous scene and entity state.
   It returns the storyboard identity and stops for story review. There is no
   automated approval of narration, shots or publication.

## Supervised private drafts

Start on a private POSIX host with a prepared, rights-cleared chapter sequence
as above. Each config selects exactly one target from `script`, `preproduction`,
`visuals`, `video` or `render`. Enable every required stage. The controller
keeps chapter order, respects the target and stops on the first unresolved
chapter. An operator must review the source boundaries and approve each compute
path. Neither a model score nor a successful draft grants publication rights.

For a single chapter, start with this private policy. Replace the placeholder
with the canonical digest of the approved config. For multiple chapters, supply
one digest per row in order. Confirm source rights before setting the boolean.

```json
{
  "schema": "clipper-private-controller-v1",
  "configurations": ["<config digest>"],
  "source_rights_confirmed": true,
  "draft": true,
  "budget_seconds": 3600,
  "poll_seconds": 5,
  "max_steps": 12,
  "max_attempts": 2,
  "manifests": [],
  "nli_revision": null,
  "media": null
}
```

Calculate each config digest and then the policy digest privately, after
reviewing the files. The pin uses canonical JSON, so whitespace is immaterial.

```sh
python -c 'from pathlib import Path; import sys; from clipper.books.pipeline_plan import strict_json; from clipper.stage_contracts import content_fingerprint; print(content_fingerprint(strict_json(Path(sys.argv[1]).read_bytes())))' "$PRIVATE/config.json"
# Repeat with "$PRIVATE/policy.json". Supply the reviewed policy digest independently.
clipper books pipeline-run --job "$PRIVATE/sequence.json" --artifact-root "$PRIVATE" \
  --autonomous "$PRIVATE/policy.json" --policy-sha256 "$REVIEWED_POLICY_SHA256" \
  --allow-local-inference
```

For automated text, leave the chapter review fields null. The local CPU path
checks mandatory acceptance, omitted evidence, numbers and named terms. With
`nli_revision` null, only complete verbatim source units qualify. Paraphrases
need a locally cached `cross-encoder/nli-deberta-v3-base` revision pinned by its
40-character commit. The classifier must expose named labels. It must score
support at least 0.98 for every beat field and the argument. The checker holds
overlong individual units, conflicting windows and missing models. Scores are
heuristics. The final narration must equal the ordered, supported spoken text.
No dialogue or reviewer identity is invented. A separate receipt records
`AUTOMATED_DRAFT_ONLY`. Script replay must use the same result with no new text
inference. Human-reviewed rows keep their existing approval requirements.

Add `--allow-preproduction` for CPU Kokoro and direction. To authorize local
visual inference, additionally pass **both** `--allow-private-media` and
`--allow-local-gpu` and replace `media` with the following object before pinning.
The owner confirms rights to the exact reference file and the local GPU budget.

```json
{
  "reference": "approved-reference.png",
  "reference_sha256": "<file SHA-256>",
  "rights_confirmed": true,
  "local_gpu": true,
  "vision_revision": "<40 hexadecimal characters>",
  "asr_revision": "<40 hexadecimal characters>",
  "max_generations": 24
}
```

Use a source checkout with the runtime dependencies and model snapshots already
installed. Worker processes set Hugging Face offline mode. This does not isolate
the host network. Keep private inputs off shared machines. The local media
provider requires one visible CUDA device with at least 79 GiB of VRAM, a
compatible Diffusers build exposing `QwenImageEditPlusPipeline`, and a clean
Wan checkout at `/opt/Wan2.2` on `1ea34ff48f87168174e12956e200b1d908b1c5ff`.
Qwen Image Edit 2511 and Wan 2.2 S2V 14B use the existing pinned revisions.
Provide FFmpeg with libx264, ffprobe, faster-whisper and the vision runtime.
Pin local `Systran/faster-whisper-small` and `Qwen/Qwen3-VL-8B-Instruct`
snapshots via the ASR and vision fields. Text workers keep their separate CPU
and private compute permissions. A 24 GiB L4 cannot run this local media path.

Whisper compares normalized narration words before generation. Visual checks
use the reference, the preceding shot when available and five samples per clip.
A clear failure can retry that shot with seed increased by 1000, up to
`max_attempts` including the first attempt. The policy-wide generation cap
counts images, clips and retries. Unknown checks, confidence below 0.95,
missing evidence or ambiguous dispatch hold the run. Sampling cannot prove
every frame is correct or verify lip sync. Assembly uses the full original WAV,
checks duration, frame coverage, geometry and decode, and rehashes inputs on
resume. Inspect the output privately at
`book-candidates/private-media/<storyboard_identity>/final/clean-master.mp4`.

- `PRIVATE_DRAFT_READY` means every requested target completed. A render has
  nested status `DRAFT_MASTER_READY`. All drafts retain `publish_eligible=false`.
- `REVIEW_REQUIRED` exits 3. Inspect the private evidence before switching to
  the manual review path. A human may review the frozen brief and continue
  through the ordinary review process. Draft receipts cannot serve as approvals.
- `PRIVATE_SEQUENCE_STOPPED` exits 2. Inspect the private journal. Never delete
  an unfinished claim or retry unknown work without reconciliation.

Use the same root, flags and pin to resume. A single writer locks the root.
Under `book-candidates/controllers/<policy digest>`, each claim precedes
execution, each outcome names the claim and `HEAD` binds the journal tail.
The time and step limits span restarts. Budgets allow up to 86400 seconds,
2048 steps, 1–300 seconds between polls, three attempts and 960 generations.
A policy change starts a different budget and requires new authorization.
Private storage must be trusted. Local digests detect incidental changes and
do not authenticate an operator who can replace the entire store.

With `draft` false, leave `media` and `nli_revision` null. The supervisor can
wait for reviewed job updates or media evidence without repeating inference.
Write complete reviews first, then atomically replace the job file. Private
phase transfers retain human brief and script review. An exact approved
manifest digest in `manifests` plus `--allow-private-workers` enables managed
start, poll and cleanup for that phase only. All existing live qualification,
workspace, checkout, merchant and compute checks still apply. Unlisted phases
remain manual packet handoffs. An unresolved call is never resubmitted.

## Offline private worker handoff

A chapter row may include the following `transfer` object. Paths are relative to
the artifact root. The manifest digest is the canonical `content_fingerprint` of
the independently reviewed phase manifest.

```json
{
  "manifest": "brief-manifest.json",
  "manifest_sha256": "<reviewed digest>",
  "previous": null,
  "report": null,
  "checkpoint": null
}
```

1. Use a native script or media configuration. A row without a brief review
   prepares the brief phase. Its configuration enables source, argument, audits
   and reconciliation. Other stages are disabled. The manifest must bind this
   phase configuration and exact inputs.
2. Run `pipeline-run` without inference flags for text transfer. At
   `AWAITING_PRIVATE_BRIEF` or `AWAITING_PRIVATE_SCRIPT` the verified input is
   `book-candidates/private-host/<input_sha256>.packet`. The sequence stops here
   until an independently authorized provider returns evidence. No GPU is allocated.
3. Set `report` and `checkpoint` together to the worker response JSON and the
   unpackaged binary checkpoint from that same phase. Run again. Only a complete,
   matching response can be imported. The isolated replay root is
   `book-candidates/private-imports/<checkpoint_sha256>`. Read its brief review
   packet under `book-candidates/private-host`. The CPU host still needs matching
   runtime identities and tokenizer files for cache verification.
4. For script resume set the row's `review` and `brief_identity`, replace the
   manifest and digest with those for script, set `previous` to the verified
   brief checkpoint and reset `report` and `checkpoint` to null. The script
   configuration enables source, adaptation and script. The incoming archive
   must preserve the prior evidence. Supply the script approval only after
   reviewing the verified result. CPU and CUDA text provenance stay distinct.

## Approved private rendering

For a sequence from a source checkout, choose `visuals`, `video` or `render` in
the configuration template. Enable all required downstream stages. Run

```sh
clipper books pipeline-run --job "$PRIVATE/sequence.json" --artifact-root "$PRIVATE" \
  --allow-local-inference --allow-preproduction --allow-private-media
```

Keep the following files under `book-candidates/private-media/<storyboard_identity>`.
Rerun the same command after each independently reviewed handoff.

- For reference-conditioned keyframes supply `reference.png` and
  `reference-approval.json`. Use schema `clipper-chapter-reference-approval-v1`,
  decision `APPROVE_KEYFRAME_INPUT`, a nonempty `reviewer`, `rights_confirmed`
  set to true, the exact `storyboard_identity` and the file's `reference_sha256`.
  The sequence writes `keyframe-requests.json` with one pinned Qwen Image Edit
  request per directed shot. A separate producer must return each
  `frames/shot-001.png` and matching `frames/shot-001.json` candidate evidence.
  Changed prompts, references and approvals invalidate reuse.
- You can instead supply already reviewed frames directly. Both paths require
  `story-approval.json` in the format below. The `visuals` target stops after
  validating the frames against the storyboard and narration.
- For `video` and `render`, consume `source/render-jobs.json` and return the
  Wan clips, model evidence and shot reviews in the numbered directories below.
  The `video` target stops after validating the shots.
- The `render` target uses FFmpeg and ffprobe. Inspect `final/clean-master.mp4`
  at `AWAITING_MASTER_REVIEW`. For an accepted private master, supply
  `final-review.json` with schema `clipper-private-master-review-v1`, decision
  `ACCEPT_PRIVATE_MASTER`, a nonempty `reviewer`, `publish_eligible` set to false
  and the returned `storyboard_identity`, `edl_fingerprint`, `assets_sha256` and
  `video_sha256`. Resume rechecks the inputs, individual stream durations,
  geometry, frame count and full decode. The sequence advances only after the
  requested target passes. Publication stays disabled.

### Standalone preparation and assembly

The private storyboard contains source material. Inspect it before preparing
visuals. Place a reviewed PNG per directed shot in a `frames` directory beside
the story approval file. The file binds the storyboard, rights and every image.

```json
{
  "schema": "clipper-private-story-approval-v1",
  "storyboard_identity": "<storyboard digest>",
  "decision": "APPROVE_PRIVATE_RENDER_INPUTS",
  "reviewer": "<reviewer>",
  "rights_confirmed": true,
  "reference_sha256": {"shot-001":"<PNG digest>", "shot-002":"<PNG digest>"}
}
```

```sh
python scripts/book_episode_two_prepare.py chapter --storyboard "$BOARD" \
  --story-approval "$PRIVATE/story-approval.json" --output "$PRIVATE/render/source"
```

Use a fresh private output directory. The command checks the approved production
provenance, concatenates the original PCM in sample order and creates a chapter
edit decision list and bounded Wan requests. Each request covers 1 to 6.5 seconds,
with at most 240 requests and 900 seconds total. Slices use measured audio offsets.
They carry scene context without claiming word alignment. No worker is launched.

Run only an independently authorized private renderer. For each job index, place
the verified Wan output, model evidence and creative review in
`render/rendered/shot-00` and subsequent numbered directories. The existing
assembler checks source hashes, prompts, seeds, review evidence, timing and output
geometry. Missing assets or review evidence block assembly.

```sh
python scripts/book_episode_two_assemble.py --root "$PRIVATE/render"
```

The clean master remains private and pending creative review.

## Bounded configured hybrid evaluator API

The existing `chapter.evaluate_hybrid_chapter` accepts optional
`pipeline_config=template(bundle_sha256, "brief")` or the "script" target.
Pass the existing canonical selected bundle and section manifest paths, the
existing explicit ChapterPlan CPU permissions, and explicit producer bindings.
Configuration alone never grants CPU permissions.

For a reviewed script resume, retain the exact returned brief identity and
the human review file. Use the script target, disable argument, audits and
reconcile for native cache-only replay, and pass expected_brief_identity and
review_file. Human review remains mandatory even if its stage is disabled.
Only the replay-only prefix followed by enabled work is supported; a disabled
stage after a potentially new stage is rejected before any producer call.
A missing or invalid native cache in the replay prefix fails closed.

Configured source identity is versioned separately from legacy source identity.
Each configured request binds its stage semantic lineage and relevant limits.
Target selection, CPU permission flags and unrelated voice settings do not
enter those configured text keys. The existing raw validator, attempt
reservation, EOS and provenance checks remain authoritative. No legacy cache
migration or external text descriptor import is performed. Canonical native
cache replay is not the same as the CLI descriptor verifier.

For `narration`, `direction` and `preproduction`, supply `script_approval` and
disable every text stage through script, including human review. Supply the
existing brief review and expected brief identity. Explicit plan permissions and
matching producer bindings are required for every requested downstream stage.

## Configured execution evidence

Each successful configured brief, human-review pause or script invocation retains
a content-addressed private execution receipt. It binds the exact configuration,
semantic lineage, stage decisions, source and artifact identities. This receipt
is separate from the stable script content artifact: replay can change invocation
evidence from RAN to REUSED without changing the script identity.

The brief target reports BRIEF_READY_UNREVIEWED and review REQUIRED_NEXT. It is
not human-approved. The source stage always strictly imports the caller-supplied
immutable selected bundle and never acquires source data. The native evaluator currently requires source validation enabled. Disabling it
is rejected before any import or producer call, rather than silently ignoring the
flag. The offline planner can validate a disabled source from an explicit input
descriptor, but the native evaluator does not yet implement that descriptor bridge. Producer callbacks on disabled
text stages are provenance bindings for exact native cache verification, never
permission to invoke them. Human review disabled means reuse a matching actual
attestation, never waive the review requirement.

## Native replay CLI

`clipper books pipeline-replay --config PRIVATE/config.json --selected-source
PRIVATE/chapter.json --section-manifest PRIVATE/sections.json --artifact-root PRIVATE`
consumes the configuration in the existing hybrid evaluator. Disable all compute
stages in this replay-only command; source validation stays enabled. For a script
replay, also pass `--review-file` and `--expected-brief-identity`. Only retained
actual-Qwen native artifacts with matching provenance can pass; injected test
artifacts do not become actual-model output. Missing caches fail closed without
inference, model downloads or network tokenizer fallback.

This is an actual configuration-consuming cache replay entrypoint, not permission
to generate missing work. Real inference still needs the separately verified
private execution host and resource approval. No Modal launch or private transfer
bridge is implemented by this command.


## Private phase packet boundary (not a launch command)

The `clipper.books.private_phase` module defines a bounded binary packet,
reviewed phase manifest, restore/collect functions and the worker consumer
`execute_private_phase`. The packet carries only explicit selected source,
section manifest, configuration and optional review bytes. The separate
checkpoint contains allowlisted native evidence, not a mounted repository.
The worker uses the configured hybrid evaluator, not a synthetic launcher.

The manifest binds exact commit, workspace, configuration, source, section,
phase, checkpoint, review and brief identities plus owner and resource bounds.
Four CPU cores and 16 GiB are candidate limits, not measured performance.
The timeout is a finite platform phase bound, not a whole-campaign deadline.

The separate SDK launcher verifies the workspace and records dispatch evidence.
The worker cannot authorize itself. Completed transfers require the configuration
receipt and the native source, argument, audit, reconciliation and phase outputs.
The receiving host checks winning attempts, payload hashes and real token receipts.
Script resume revalidates the brief archive before calling any model. Keep book
bytes and credentials outside repository workflows.

The caller can use `pack`, `preflight` and `persist_checkpoint` offline.
Checkpoint output must be durably saved and verified before remote teardown.
An owner-only Drive backup is a separate caller operation, not an in-container
backup. The worker returns a private review packet at the brief boundary and
native script evidence after review; a failed phase may return partial evidence
with a no-retry status. Platform termination can still prevent output return.
No automatic retry or recovery of an ambiguous remote invocation is authorized.


## Private SDK launcher (unqualified, no execution approval)

The launcher module is `clipper.books.private_modal`. Its default command
is offline preflight:

```sh
python -m clipper.books.private_modal \
    --manifest "$PRIVATE/manifest.json" --packet "$PRIVATE/input.bin" \
    --approved-manifest-sha256 "$REVIEWED_MANIFEST_SHA256" \
    --checkout "$REVIEWED_CHECKOUT" --journal-root "$PRIVATE/journal" \
    --output "$PRIVATE/checkpoint.bin"
```

A script phase also takes `--checkpoint` for the exact previous brief archive.
The reviewed digest is the canonical content_fingerprint of the manifest.
The public `launch` entry point returns only preflight status. Even `--execute`
only adds the resource and merchant qualification check there. Separate worker
integration code uses the pinned 1.5.5 SDK, injected environment credentials and
live workspace validation before constructing an App. Do not pass credentials
on command lines or use public Actions for private bytes. An exclusive durable
phase directory prevents a second dispatch in the same journal root.

The CPU Function design uses an ephemeral worker without a public endpoint. It uses
the public pinned repository checkout, no ambient source mount, a single
container and explicit CPU/memory request/limit pairs. The SDK returns private
bytes; checkpoint persistence and reread precede App context exit. Positive
cleanup requires exact stopped state and the string task count "0"; otherwise
the result is blocked, even if checkpoint bytes were saved.

This implementation has not been run or qualified. Image dependency resolution,
SDK serialization, image-build bounds, caller-side hard interruption handling,
durable recovery of an unknown App/Call, complete checkpoint validation and
credential availability remain qualification blockers. No live authorization is
implied by the code or manifest. Never automatically retry an ambiguous phase.


### Failed phase retention

The worker now guards archive finalization as well as evaluator execution.
A failure returns a fixed no-retry envelope with the manifest and owner
identities, safe artifact digests where known, and either a marked partial
archive or explicit OUTPUT_NOT_RETAINED. Partial archives record omitted
member counts and whether inventory was truncated; they are not valid
automatic resume inputs. The caller journals the sanitized response before
attempting to save bytes, including when no packet exists. A failed brief
cannot automatically resume. A human expert may inspect retained valid
brief evidence after a review-packet failure; a full rerun requires separate
owner approval and reconciliation of the original dispatch.

The image build now requests repository-compatible gdown and yt-dlp
versions and imports the actual worker module before staging pinned model
material. This build remains unqualified. Cleanup observations use bounded
backoff and one exact-ID stop, and client handles are closed on exit.
The private journal and output directories must be owner-only directories.


### Live authorization hold and CPU image qualification

The public launcher currently rejects every execute request before authentication
or resource creation. The internal dispatch implementation remains available
for offline lifecycle qualification, not as an alternate operational entrypoint.
A future reviewed change must explicitly lift the hold only after the owner
approves the exact phase resource estimate/cap and effective paid-overage zero
is verified with the merchant. Neither the manifest approval string nor
included credits establishes a zero-cost guarantee. No billing API is assumed.

The CPU image recipe follows the retained public CPU smoke workflow pins:
torch 2.6.0+cpu from the PyTorch CPU wheel index, transformers 4.57.3,
huggingface_hub 0.36.2 and lm-format-enforcer 0.11.3. The repository-compatible
base dependencies are additionally pinned. The public workflow is not proof
that this complete image builds or that a real chapter fits the candidate
four-core/16-GiB limits. Image construction fetches public code, dependencies
and pinned public model material; private invocation has network blocked.
The remote workspace constant represents caller-side authenticated workspace
verification, not independent remote workspace attestation. SDK transport
does not by itself establish any provider at-rest privacy guarantee.

Cleanup uses the same Python interpreter and pinned Modal package as the
launcher. The get timeout includes 120 seconds for platform startup and a
separate 180-second result/transport margin beyond the phase timeout.
The exclusive dispatch claim is permanent on failure or uncertainty; any
manual operator reset requires explicit new approval and reconciliation of
the original exact App/Call, never automatic retry.

Cleanup uses a 45-second monotonic observation/stop budget after workspace
verification, with bounded CLI calls and increasing backoff. A timed-out exact
stop is recorded as ambiguous; the same App is reobserved without resubmitting
the stop. Missing or malformed exact-App evidence remains unverified.

Checkpoints cross the restricted Modal container boundary LZMA-compressed and
the host calls the Function synchronously with `remote()`. A restricted container
cannot call Modal's API, so results above Modal's inline limit (2 MiB for
`remote()`, only 8 KiB for `spawn()` results in modal 1.5.5) would fail with a
401 blob-upload error. Compressed checkpoints above 1.9 MB therefore fail closed
with `PRIVATE_PHASE_FAILED_NO_RETRY` and `OUTPUT_NOT_RETAINED`, without a Volume
or relaxing `restrict_modal_access=True`. Because `remote()` exposes no Call ID,
the exact App ID is the journal and cleanup identity. The caller performs
bounded XZ decompression (memory limit and size cap) before existing checkpoint
identity and checksum verification. The client is closed through the SDK
context-manager exit, since Modal 1.5.5 has no public `close()`.
