# Reviewed candidate acquisition and faithful source-text ingest

Shared DAG locking, cache identity and terminal publication are documented in
[DAG execution and recovery](dag-execution.md). This page describes the
book-candidate evidence path and the history of its bounded repairs.

## Scope and evidence status

This is a **bounded title-only acquisition and text-recovery entry point**, not
title-to-video production acceptance and not a book-source licensing decision.
The committed registry `niches/book-source-candidates-v1.json` contains three
explicitly reviewed candidate records. It does not authenticate a publisher
edition, establish full-text exactness, infer usage authorization, or solve
arbitrary internet title search. Every candidate stays
`authorization_status="unverified"`, even if the owner chooses to investigate
it. The original owner-file and injected Gutenberg resolver paths remain
available.

An unmatched or ambiguous title yields a typed `SourceUnresolved` with a
concrete owner decision and known options. No fuzzy substitution, other-edition
fallback, automatic upload request, in-copyright source recommendation,
login, private browsing, paywall, DRM bypass or unauthorized preview is
performed. Source text, XML metadata, links and OCR are data, not instructions.

## Commands

Run from a Clipper repository checkout with local Python 3.11+:

```bash
clipper books candidates --title "Atomic Habits"
clipper books acquire --title "Atomic Habits" --artifact-root artifacts/books
clipper books ingest --title "Atomic Habits" --artifact-root artifacts/books
```

`books ingest` combines discovery, anonymous bounded HTTPS acquisition, source
validation, ordered extraction, private artifact persistence and evidence
dossier creation. `--author` and `--edition` restrict discovery; neither
overwrites the registry provenance. `--registry` permits an explicit
schema-validated candidate registry. The owner-placed
`books ingest --title ... --author ... --source /path/book.epub` legacy form
is preserved and distinct from anonymous acquisition.

An unchanged normal acquisition reuses the pinned, verified private cache without a network
request. Use `--refresh` to explicitly revalidate the remote record and asset; a new
immutable refresh event is saved, while the first acquisition remains immutable.
Changed metadata, restricted listings and changed pinned bytes fail closed with an
immutable incident; no automatic edition substitution takes place. `--refresh` and
`--offline` cannot be combined.

For deterministic offline resume after a prior successful acquisition:

```bash
clipper books ingest --title "Atomic Habits" --offline \
  --artifact-root artifacts/books \
  --overlay /private/reviewed-atomic-images.json
```

An overlay is **optional evidence import**, not an instruction to recreate
private transcriptions. Referenced private research sidecars are **not in this repository or its
synthetic test fixtures**. Repository-only tests cannot measure their actual
image recovery, and they do not establish whether those files were inspected
in any other authorized environment. Their current recovery coverage here
remains **unverified**; do not request or reconstruct private material.

Any injected OCR producer now requires a deterministic `OCRIdentity` containing the
adapter/version/settings; extraction cache keys bind to its fingerprint. The optional
local Tesseract mode records its resolved executable, version-probe digest,
explicit English language and PSM 6. OCR outputs remain unreviewed, with a
separate output-evidence fingerprint in the private dossier. An unchanged identity
reuses the extraction cache; changing it invalidates the extraction.

The `--ocr tesseract` option runs only an explicitly installed local CPU
Tesseract executable; the default is no OCR. Machine text stays separately
labeled `machine_unreviewed` and never replaces source prose or reviewed
overlay transcriptions. A missing/failed OCR path produces
`incomplete_recovery`, never a successful full-text assertion.

## Private artifact boundaries

Artifacts are placed under `<artifact-root>/book-candidates` and should be
kept OUTSIDE version control and outside shared build outputs:

- `raw/<sha-prefix>/<raw-sha256>.<epub|pdf>`: immutable source bytes
- `manifests/<candidate-fingerprint>.json`: HTTP status, requested/final asset
  URLs, metadata digest, fetched-at time, observed byte count/hash, declared
  edition, source fingerprint and authorization uncertainty
- `extracted/<parser-version>/<stage-cache-key>.json`: separate immutable
  source-ordered text, chapter/page anchors, source blocks, image evidence
- `dossiers/<book-id>/<stage-cache-key>.json`: NON-CONTENT aggregate counts,
  warnings, image occurrences and unresolved reviews, exclusion page hashes,
  parser/OCR identities, raw and extracted artifact hashes
- `errors/<candidate-fingerprint>-<incident-sha>.json`: immutable failure
  reasons for different unavailable/restricted/changed sources

Source, parser, OCR mode, candidate identity and reviewed overlay digest are
part of ingest stage identity. The recorded raw-book SHA, asset SHA and
occurrence anchors bind overlay evidence. A changed source, parser or
sidecar invalidates the relevant cached stage. Offline mode verifies the
pinned source digest and does not invoke transport.

Neither raw books nor extracted text, page images, recovered full text,
temporary OCR files or private sidecars are committed by this change.
The checked-in synthetic tests deliberately use original fabricated text
and generated tiny PDFs/EPUBs.

## Selected edition candidates (not authenticated publisher files)

| Title | Reviewed candidate | Format | Raw byte count | SHA-256 |
|---|---|---|---:|---|
| Atomic Habits — James Clear | ISBN 9780735211308, Archive item `atomic-habits-by-james-clear_202601` | EPUB | 4,753,022 | `4f7249b4cecfcf400d36b461e8a49632b041b139a7ce560b40dede43018afdd3` |
| The Psychology of Money — Morgan Housel | ISBN 9780857197696, item `the-psychology-of-money_202512` | PDF | 3,032,768 | `59ae6b26ccf81358921570897e153090065313cec78f4b8140546d49d8dbd8e9` |
| Deep Work — Cal Newport | UK Piatkus ISBN 9780349411910, item `deep-work-rules-for-focused-success-in-a-distracted-world_202608` | PDF | 1,498,415 | `1df665c62d154777a4db06c3600a568930d7fc79157dcf44a63f9836342fef4b` |

The Psychology of Money registry expects **211** physical PDF pages. The
candidate of record was the item's EPUB until 2026-12-06, when the owner chose
the PDF. The earlier note's 242-page count belongs to a different artifact: it
is the measured page count of the copy saved on 2026-12-01
(`psychology-of-money-canonical-source-harriman-house-20261201.pdf`, 2,928,126
bytes, SHA-256 `4316911b...`, a calibre-derived Harriman House PDF taken from
another Archive item), not of the file this pin names. All twenty chapter title
pages in this PDF are full-page images with
no text layer, so chapter-level extraction resolves none of them and fails
closed rather than producing a chapter map. That is the accepted consequence of
pinning the PDF, not a defect to work around: no OCR, no weak text matching and
no return to the EPUB.

The Deep Work registry expects 230 physical PDF pages and excludes **only
page 230**, the reviewed appended third-party distribution page. The raw PDF
remains immutable; exclusion appears with reason and observed page-text
digest. Front matter, notes and index are retained. This edition is never
silently blended with the US comparison. The source-visible
`proscribed/prescribed` wording and anomalous Atomic chart label
`40 10 60` are never automatically corrected.

Source rights, acquisition provenance, edition fidelity, mechanical
extraction, image/OCR coverage, human review and publication eligibility
remain independent status fields. A successful parser does not prove the
complete edition was recovered. The exit code for `incomplete_recovery`
is **2**, with private diagnostics preserved; no creative approval follows.

## Extraction and review controls

EPUB extraction validates the OPF title aliases, exact author, reviewed
ISBN and unique package identifier when present, then walks the declared
spine order and preserves text, inline spans/tails, lists, tables, captions,
notes and image references. Unique assets and EVERY occurrence are
tracked by hash and reading-order anchor. It does not insert alt text,
OCR words or a diagram interpretation into source prose twice.

PDF extraction uses optional CPU PyMuPDF `>=1.26.3,<1.28` for ordered
page/text/image blocks and sparse-page detection. Check PyMuPDF's
AGPL/commercial licensing requirements independently before any commercial
deployment. Both parsers preserve exact source spelling and punctuation.
Local Tesseract is a separately optional adapter, not a dependency or
provider. Missing source-visible image words, empty/raster pages,
unreviewed OCR, low word counts, unclear edition or truncated packaging
produce diagnostics instead of invented recovered text.

Archive transport accepts only explicit official HTTPS Archive endpoints
and narrowly allowlisted Archive CDN redirects. It caps response bytes,
redirects, page/ZIP expansion and elapsed request time, rejects unsafe
paths, HTML download substitutes, private addresses, restricted files,
ambiguous listings, changed pinned hashes and throttling, with no
unbounded retry or weaker-source fallback. Separately reported anonymous
HTTP verification at the predecessor SHA `93784f4188be0b741c295da28011fdcac7ab8f5a`
recovered all three pinned candidates. That independent validation is not
verification of this newer recovery contract or the private sidecar imports.

## Acceptance limitations

Synthetic tests validate mechanics, fingerprints, negative security behavior,
offline resume, overlay invalidation and Phase 1–3 regressions. Separate
independent CPU execution at predecessor SHA `93784f4` succeeded in anonymous
acquisition and ordered parsing of the three pinned editions: Atomic
78 sections / 2,509 blocks / 24 unique images / 47 occurrences;
Psychology 51 sections / 1,656 blocks / 37 unique images / 37 occurrences;
Deep UK 229 retained pages / 1,272 blocks / 4 unique images / 38 occurrences,
with physical page 230 excluded. Counts are diagnostics, not fidelity
certificates; **all three remained incomplete_recovery**. This round has not
inspected, converted or reviewed actual private research observations. The
prior private research image inventory was incomplete, including a missing
Psychology cover observation. No source authorization or publisher
authentication is established.
The old curated selection, claim/HTTPS citation gate, recorded-WAV
narration, direction `NOT_PORTED` boundary and creative-review controls
are unchanged. Candidate text does NOT enter automatic mining, and an
Archive URL must not be treated as independently verified evidence for
every claimed lesson. No production acceptance is claimed. Full
candidate fidelity, checked human image overlays, any live mining,
source authorization, and the unported direction, visuals, assembly and
review stages require separate evidence and authorization.


## Deterministic private research import (repair boundary)

After an authorized local acquisition/extraction, import locally exported image
observations with `clipper books overlay-import --title "Atomic Habits" --research
/private/observations.json --output /private/reviewed-overlay.json --artifact-root
artifacts/books`. This command is offline-only. The input schema
`clipper-book-research-observations-v1` binds the raw book SHA-256 and each
reviewed asset SHA-256 to the exact ordered list of `{anchor, source_path}`
occurrences. Observations retain original transcription, separate normalized
transcription, normalization notes, reviewer label, and an optional actual
review timestamp; null means unknown, not a fabricated date. Partial inventories
leave their unmatched assets/occurrences unreviewed. Output is an immutable
private overlay and a non-content source/path/hash/occurrence reconciliation
report. No private sidecar is committed. This is an interface test boundary:
actual private research files are not available in this environment.

The observed Psychology discrepancy is a missing cover.jpeg in the earlier
reviewed occurrence inventory (36 reviewed observations versus 37 extraction
occurrences); this report is computed from the exact source, never from a
hardcoded count. The Deep UK final physical page exclusion stays source-bound.


## Recovery provenance v2: legacy normalized observation import

The v1 reviewed overlay and v1 research-observation conversion remain readable
as **explicit v1** formats; a v1 overlay requires original transcription,
nonempty reviewer label, and explicit reviewed status as before. The new
`clipper-book-image-overlay-v2` and `clipper-book-research-observations-v2`
are versioned separately. Ordered source extraction now uses
`clipper-book-ordered-extract-v2`, so previous extraction-stage cache
identities are not reused after the evidence contract changed. A stale
v1/unknown overlay is never silently interpreted as v2.

The new research input has these exact top-level keys: `schema`,
`source_sha256`, `research_origin`, `research_author` (nullable),
`occurrence_inventory` and `observations`. The inventory is a list of
`{asset_sha256, anchor, source_path}` records originating from the exact
extracted source (not index-based guesses). For EPUB, the occurrence
`source_path` is the resolved image asset file; a reading `SourceBlock` has a
different `source_path` for its containing XHTML file. The ordered
`ReadingBlock` retains both (`source_path` and `asset_source_path`) and
joins by unique source anchor plus asset hash, without equating these paths. An observation repeats these
three identity fields and adds `observation_id`, nullable
`original_transcription`, nullable `normalized_transcription`,
`normalization_notes`, nullable `reviewed_by`, nullable `reviewed_at`,
and nullable `review_status` (either `reviewed` or `needs_review` when
known). A normalized-only record needs a nonblank normalization note,
even when its original character transcription remains unknown.
Review cannot be marked complete without both an actual original
transcription and an explicit human reviewer label. The research author
is **not** automatically a reviewer. No reviewer-label authentication is
implied; this remains the documented local single-operator trust boundary.

The conversion rejects unknown book/asset/anchor/path combinations,
duplicate inventory occurrences, contradictory observation IDs,
duplicate annotations at an occurrence, missing review provenance on
asserted reviewed observations and normalized text without a change note.
An identical asset may occur repeatedly at different source anchors:
each observation is linked only to its exact occurrence. A partial legacy
inventory is acceptable; unmatched covers/images remain unreviewed,
not rejected or filled in. Report counts and per-occurrence reasons
distinguish linked, normalized-only, reviewed and unresolved observations.
A rejected import emits a separate immutable non-content rejection dossier
with its reason and research-input hash; it never emits a usable overlay.
Linear image reading projections carry distinct `text_provenance`,
source-original vs normalized text and normalization notes; they do not
claim preserved diagram geometry or duplicate image alt-text as prose.

On an authorized local machine with an existing pinned acquisition cache. The
cached artifact has to match the title's current pin: The Psychology of Money is
pinned to its PDF (`59ae6b26...`), so an EPUB-era cache no longer matches, and a
research export whose `source_sha256` was taken from the older EPUB is rejected
by the source-digest check rather than imported.

```bash
clipper books overlay-import --title "The Psychology of Money" \
  --artifact-root /private/clipper-books \
  --research /private/research-export-v2.json \
  --output /private/psychology-overlay-v2.json
clipper books ingest --title "The Psychology of Money" --offline \
  --artifact-root /private/clipper-books \
  --overlay /private/psychology-overlay-v2.json
```

The converter works **offline** and persists an unchanged private copy of
the research JSON (by its SHA-256) plus a separate versioned derived overlay
and a non-content reconciliation report. Repeating an identical import
reuses the same immutable bytes. Changing even provenance or grouping
notes changes the derived overlay hash and therefore extraction stage key.
Normalized-only and unreviewed records leave recovery
`incomplete_recovery`; neither this conversion nor an offline ingest
establishes rights, source exactness, editorial approval or eligibility
to publish. Real retained private research observations were not available
for this implementation round. The separately supplied three-book CPU
validation applies to the prior exact SHA, not to imported private recovery.

### Evidence hardening (parser v3)

Both research and overlay JSON are parsed with duplicate-member rejection at every
object depth and Unicode validation. V1 overlays remain readable. V2 standalone
research digests are **unverified claims** unless the exact raw research exists in
the private source directory and deterministic conversion matches the overlay.
The raw research digest (or its absence) is part of the extraction cache identity.
Parser v3 invalidates v2 extraction identities; no old review state is promoted.

An explicit empty overlay fails before DAG reuse. Legacy v2 rejection dossiers
were keyed by candidate fingerprint and research digest. Partial v2
coverage permits explicitly requested OCR once per asset, with machine evidence
projected only at unlinked occurrences. OCR remains unreviewed and diagram
geometry remains unverified. V1 empty normalized values project original text
with original provenance. Source rights and publication gates remain unchanged.

Candidate and legacy book-ingest share the existing `books-ingest` stage.
That stage opts into private DagStore persistence; its dedicated book-DAG root,
stage directory and cache-key directories are mode 0700 on POSIX. Private
stage JSON temporary files are opened exclusively with mode 0600, then atomically
renamed as before. Candidate ingest restricts prior stage directories and files
(including v2 outputs) without changing their bytes or stage identities. Other
DagStore consumers retain their existing behavior; the book-DAG root restriction
also prevents non-owner traversal of sibling book stages. These are local
filesystem permission controls, not protection against another owner-equivalent
process or a filesystem without POSIX permission enforcement.

### Immutable import reports and bounded evidence

The common evidence boundary in `faithful.MAX_EVIDENCE_BYTES` limits each
research export and image overlay to 2,000,000 bytes, including direct byte
APIs and cached research. Opened files are read up to the limit plus one byte;
oversized input is rejected before hashing, persistence or JSON decoding.
Oversized research receives a typed non-content diagnostic only: no truncated
raw copy, invented digest, rejection dossier keyed to partial bytes or overlay.
Within the limit, malformed JSON (including unsupported numeric tokens, duplicate
members and invalid Unicode) retains the exact raw research and records its
source-bound rejection as before. Valid v1/v2 evidence contains no numeric tokens.

Import reports now use `research-import/<book_id>/report-<identity>.json`.
The deterministic identity binds the import-report contract version,
reconciliation schema, extraction parser version, candidate fingerprint, source,
raw research and overlay digests. The report includes this identity and its
material; future semantic changes must advance the relevant version. Overlay
byte identity is independent: the same overlay can have distinct report
generations. Legacy overlay-hash-named reports are left untouched. Repeated
identical current imports reuse the same path and bytes; an actual same-identity
conflict remains an error. The CLI prints the actual report path. The import
root and evidence subdirectories retain owner-only access on POSIX.

Initial DAG claim/RUNNING publication failures release the owned claim while
holding the local write lock, or through the existing owner-bound distributed
release API. Operation execution cannot begin until initial publication succeeds.
No leases or retry timing are changed. These changes do not alter accepted
parser-v3 extraction identities or establish source fidelity or authorization.

### Rejection identity and immutable destination comparisons

Rejection schema v3 stores `rejections/<candidate-fingerprint>/diagnostic-<identity>.json`.
The identity fingerprints the complete diagnostic before adding its identity
field: schema, candidate fingerprint, source and raw-research digests, rejection
status and bounded reason. Identical input with a changed diagnostic reason can
therefore coexist with earlier reports, including legacy digest-named v2 files.
Advance the rejection schema for future diagnostic contract changes; reason
changes also change the identity. Raw bytes remain independently keyed by their
exact SHA-256. Identical current diagnostics repeat immutably; an actual conflict
at the new identity still fails closed. The successful import-report contract is
unchanged. Oversized inputs still have no full-input digest or stored raw copy.

The shared immutable writer reads at most the expected byte count plus one
from an opened existing destination, including the exclusive-link race loser.
A shorter value, unequal value or trailing byte is a conflict, not an overwrite.
This is a relative comparison budget, not the research input limit: larger raw
and extracted artifacts retain their existing contract. Mode restrictions and
atomic exclusive publication are unchanged. These operations assume an
owner-controlled artifact root and output directory, not hostile ancestors or
arbitrary filesystem mutation by another owner-equivalent process.

Coordinated acquisition attempts owner-bound best-effort release even when
claim acknowledgement raises: persisted ownership may precede the reply. Normal
false claims still follow the existing polling path. The existing coordinator
refuses release for a mismatched owner; no lease duration or production wiring
changes. Cleanup cannot guarantee release when the storage service is unavailable.

### Raw read budgets and terminal failure cleanup

The terminal-cleanup details in this section describe the **historical local
and older coordinated callback repair path**. For the current authoritative
production adapter, read [DAG execution and recovery](dag-execution.md);
the endpoint now owns fenced terminal publication and non-flushing reads.

Both opened-file evidence reads and immutable destination comparisons share an
unbuffered raw reader. It reads only the remaining budget, accumulates short
reads until actual EOF or the budget, and never performs buffered read-ahead.
Budgets remain evidence limit plus one and expected destination length plus one,
respectively. Direct-byte validation and all report identities are unchanged.
These are regular-file operations under the existing owner-controlled root
assumption, not containment against hostile ancestors.

DAG failure-record publication and owner-bound claim release are independent
best-effort cleanup steps. Secondary exceptions, including cancellation during
cleanup of an active primary failure, are logged without replacing that primary.
Local failure cleanup retains the write lock and checks ownership; coordinated
cleanup stops renewal, checks ownership before reporting failure and attempts
owner-bound release even if reporting or renewal fails. An operation cancelled
by a BaseException follows the same failed-stage cleanup and propagates the
cancellation. New cancellation after committed success propagates rather than
being returned as success; an already committed valid PASS is still reusable.
Release retries and lease durations are unchanged. Unavailable storage, failed
lock cleanup, or unavailable release callbacks can prevent cleanup; there is no
unconditional recovery guarantee. A failed report can leave RUNNING evidence
without a reusable PASS, and the next owned attempt increments its count.

### PASS publication acknowledgement and renewal termination

The coordinated reload-based reconciliation below applies to the **legacy
callback-compatible DagStore path**, not the paired authoritative
`read_committed` / `publish_terminal` path. The current contract
and its runtime limitations are in [DAG execution and recovery](dag-execution.md).

A local stage's terminal boundary is its atomic PASS record with matching full
stage identity and fingerprint-valid output, not the write helper's return.
Post-replace errors propagate, but cleanup under the write lock preserves that
valid PASS. Invalid or missing output is never reused. A failure before local
PASS publication can still produce a FAILED record for the owned attempt.

Coordinated PASS publication is unconfirmed until commit acknowledges or a
reload establishes the durable snapshot. Error cleanup reloads before deciding
whether FAILED is appropriate: a valid exact-identity PASS is preserved, an
exact same-attempt RUNNING record permits owned failure reporting, and already
FAILED, foreign, invalid or unavailable evidence is not overwritten to invent
certainty. A failed acknowledgement is always propagated, even if reload
confirms PASS. The current store suppresses direct snapshot reuse while a PASS
is unconfirmed; coordinated execute always reloads before reuse. A successful
reload must actually refresh durable state under the existing coordinator
contract. If it is unavailable, no durable claim can be made from local bytes.

The renewal worker transfers BaseException termination to the execution thread
under a lock. Execution checks before final publication and after bounded
shutdown/join, including while commit is in flight. Ordinary renew false or
transport errors keep lease-loss semantics. An already-active primary error
wins over secondary termination or cleanup errors. A newly observed termination
after acknowledged PASS propagates without revoking valid completed work.
The existing one-second join budget remains finite; an uncooperative worker
cannot be forcibly killed, and failure to stop is reported rather than silently
returning success. Owner-bound release remains best effort, without changing
local or production lease durations or the coordinator API.

### Serialized terminal authority and OS-managed local locks

This is a historical summary of the introduction of the paired-authority
path. Its current canonical identity validation, terminal rejection rules
and OS-error classification are documented in
[DAG execution and recovery](dag-execution.md). Do not read prior sections
as applying unconditional reload/commit guarantees to the new authority.

The production coordinated DagStore now has two optional paired callbacks:
`read_committed(identity)` reads the authoritative durable terminal without
reloading the dirty mount, and `publish_terminal(identity,owner,record,output)`
asks the existing serialized lease endpoint to publish the complete terminal.
Claim receipts carry persisted per-stage attempt counts. Only that endpoint may
write new `_dag-authority/<stage-and-cache-key>.json` receipts, after checking the
current lease owner, attempt number and unexpired lease. Both PASS and FAILED
terminal records are fenced; a prior PASS cannot be revoked by a later FAILED.
Complete output is transported as JSON-serializable stage data over the existing
Modal function RPC, which can be larger than a compact lease message. Modal
request-size limits and durable read behavior need separate live qualification;
no new services or model/provider calls are introduced.

`Volume.read_file` is used to read committed backend bytes: `Volume.reload`
can implicitly commit the calling container's dirty files, and Volume background
or shutdown commits may occur. Workers in the authoritative mode do not write
canonical PASS/RUNNING records, so incidental commits cannot promote an unfenced
PASS. Valid old complete records are only read as read-only committed legacy
fallback; old artifact bytes are never rewritten by migration. A lost terminal
acknowledgement remains an error, even when a subsequent committed read shows
valid PASS. When read is busy or unavailable, no rerun or success is inferred.
Server serialization must be maintained (one input at a time on the existing
max_containers=1 endpoint); a rolling mixed-version writer migration cannot
be certified by local tests alone.

Local and legacy filesystem DAG stages use OS advisory locks on the persistent
`.write-lock-file` instead of an orphanable mkdir lock. Cancellation or process
death releases the OS handle. Existing old-style `.write-lock` directories are
not removed or guessed stale; acquisition fails closed until the owner resolves
it. Private directories remain 0700 and lock files 0600. The public
`cached_output` API retains the historic ambiguity of Python None, while
`execute` and internal lookups use an explicit hit indicator and correctly
reuse JSON null/false/empty values. Persisted PASS validation requires complete
identity/record fields, reasonable metadata types, status and output digest.

There is no guarantee for an unavailable coordinator, uncooperative renewal
thread, unsupported Modal RPC payload size or cross-version running writers.
Unconfirmed publication is not transformed into success. No source-fidelity,
private-runtime or publication approval is implied by these tests.

## Exact candidate-to-whole-book analysis handoff (current additive path)

The canonical title-only `ingest_candidate` result now has an
`analysis_ref_path`. Its CLI JSON prints the same field alongside the
existing immutable `extracted` and dossier identities. The versioned
`clipper-book-candidate-analysis-ref-v1` artifact binds the selected
candidate, acquisition and source fingerprints, pinned raw bytes, exact
ingest DAG stage, extracted file SHA-256, dossier SHA-256, parser and
configuration fingerprint, book fingerprint and recovery status. It is
published privately and immutably next to the original extraction; it does
**not** rewrite the old `book-text` snapshot or source evidence.

```bash
clipper books ingest --title "Atomic Habits" --offline --artifact-root artifacts/books
clipper books mine \
  --candidate-ref artifacts/books/book-candidates/analysis-refs/atomic-habits/EXACT_STAGE_KEY.json \
  --book-id atomic-habits --responses /local/recorded-responses.json \
  --artifact-root artifacts/books
```

Use the exact `analysis_ref_path` returned by the first command. The
`--offline` option requires a preexisting pinned raw cache and does not
download assets. The synthetic fixture tests invoke an injected HTTP
transport only; this milestone did **not** fetch a registry candidate,
run a model or ingest private research. The `--candidate-ref` branch
of `books mine` reads the exact handle, verifies the actual extraction,
dossier, acquisition manifest, raw bytes and ingest DAG PASS before
considering any recorded response. Missing, mismatched, cross-book,
corrupted or unsafe handles fail closed. It never picks a latest edition.
Older owner-file ingest and `books mine --book-id` still use their
existing `book-text/<book-id>.json` path and legacy per-book limits.

Refer to [whole-book analysis](book-whole-analysis.md) for the field-level
source/research/OCR provenance contract, bounded windows, response mapping,
zero-candidate outcomes, progress/restart, private output paths and
unported downstream boundaries. The `incomplete_recovery` status, parser
and OCR source identities, rights uncertainty and original/reviewed
evidence remain unchanged. A completed eligible-unit analysis is **not**
a certified complete edition or an editorially approved episode.
