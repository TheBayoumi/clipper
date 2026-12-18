"""The push gate: one path, five promises.

This is the only executable that decides whether a push may proceed. git runs it
through `tools/hooks/pre-push`, which passes git's own arguments: the ref records
on stdin, the remote as `$1`, and the destination as `$2`. Nothing else in the
tree can approve, refuse or record a push.

The design this implements is `docs/gate-design-2026-12-15-r5.md`, accepted at
commit `ff9fb25`. Section 8a of that document is the acceptance contract; the
promises are:

- **P1** every commit in the required locally enumerated range, including the
  proposed tip, has both exact-SHA pre-push CLEAR verdicts.
- **P2** the prior tip's current observed generation has both post-push CLEAR
  verdicts recorded after its observation.
- **P3** a ref that is frozen at the decision instant is refused.
- **P4** main updates are fast-forward only, introduced merges are refused, and
  every introduced commit's path comparison contains no unauthorised change.
- **P5** the gate does not emit or persist raw destination arguments and does not
  forward git diagnostics.

The gate never contacts a remote. What git reports is the input; what git next
reports is the only evidence a commit landed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote_to_bytes, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_verdicts import (
    REQUIRED_REVIEWERS,
    STORE_DEFAULT,
    ZERO_SHA,
    Refusal,
    close_freeze,
    decode_store,
    freeze_status,
    load,
    observe_generation,
    open_freeze,
    receipt_time,
    require_clear_after_in,
    require_clear_in,
    require_not_frozen,
    transaction,
)
from scripts.store_schema import describe

# The one path main may carry, from the owner's rule that main stays out of scope
# except for the authorisation workflow.
MAIN_ALLOWED: tuple[str, ...] = (".github/workflows/production-authorisation.yml",)

SHA_RE = re.compile(r"[0-9a-f]{40}")


# --------------------------------------------------------------------------
# input grammar


class Record(tuple):
    """One `<local ref> <local sha> <remote ref> <remote sha>` record from git."""

    __slots__ = ()

    def __new__(cls, local_ref: str, local_sha: str, remote_ref: str, remote_sha: str):
        return super().__new__(cls, (local_ref, local_sha, remote_ref, remote_sha))

    local_ref = property(lambda self: self[0])
    local_sha = property(lambda self: self[1])
    remote_ref = property(lambda self: self[2])
    remote_sha = property(lambda self: self[3])


def parse_records(text: str) -> list[Record]:
    """Split git's pre-push records on LF and each record on ASCII spaces only.

    `str.splitlines()` also splits on U+2028 and friends, which git permits in ref
    names, so a ref containing one would be cut into fragments. A malformed record
    is a refusal, not a skip.
    """
    records: list[Record] = []
    seen: set[str] = set()
    # One trailing newline is the record terminator. Any other blank line is a
    # malformed record: an empty stream is the only legitimate "nothing to check".
    body = text[:-1] if text.endswith("\n") else text
    for line in body.split("\n"):
        if not line.strip():
            raise Refusal("malformed pre-push record, expected 4 non-empty fields", line=line)
        parts = line.split(" ")
        if len(parts) != 4 or any(not field for field in parts):
            raise Refusal("malformed pre-push record, expected 4 non-empty fields", line=line)
        local_ref, local_sha, remote_ref, remote_sha = parts
        if not remote_ref.startswith("refs/"):
            raise Refusal(
                describe(
                    "pre-push record names a ref that is not a full destination ref",
                    remote_ref=remote_ref,
                )
            )
        for label, sha in (("local", local_sha), ("remote", remote_sha)):
            if sha != ZERO_SHA and not SHA_RE.fullmatch(sha):
                raise Refusal(
                    describe(
                        f"pre-push record has a {label} sha that is not 40 hex characters",
                        sha=sha,
                    )
                )
        deletion_marker = local_ref == "(delete)"
        if deletion_marker and local_sha != ZERO_SHA:
            raise Refusal("a (delete) record must carry an all-zero local sha")
        if local_sha == ZERO_SHA and not deletion_marker:
            raise Refusal("an all-zero local sha must be marked (delete)", local_ref=local_ref)
        if remote_ref in seen:
            raise Refusal(
                describe(
                    "two records name one ref; one push cannot both move and delete it",
                    remote_ref=remote_ref,
                )
            )
        seen.add(remote_ref)
        records.append(Record(local_ref, local_sha, remote_ref, remote_sha))
    return records


# --------------------------------------------------------------------------
# destination identity


DESTINATION_UNREADABLE = (
    "push refused: the push destination cannot be read as a repository this gate can "
    "name. Nothing about it is printed, because it may carry a credential."
)


def _instead_of(spec: str, repo: str | None) -> str:
    """Git's own rewrite: `url.<base>.insteadOf` maps a prefix to a base.

    An alias and the URL it expands to are one destination, and git treats them as
    one, so the gate does too. Longest prefix wins, as in git. A missing or
    unreadable config is no rewrite rather than a refusal: the alias then stands as
    the string it was given, which is still one identity per string.
    """
    result = _git(repo, "config", "--get-regexp", r"^url\..*\.insteadof$")
    if result.returncode != 0:
        return spec
    best_prefix = ""
    best_base = ""
    for line in result.stdout.splitlines():
        key, _, prefix = line.partition(" ")
        if not key or not prefix:
            continue
        base = key[len("url.") : -len(".insteadof")]
        if spec.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix, best_base = prefix, base
    return best_base + spec[len(best_prefix) :] if best_prefix else spec


def _looks_like_url(spec: str) -> bool:
    scheme, sep, _ = spec.partition("://")
    return bool(sep) and bool(scheme)


def _looks_like_short_form(spec: str) -> bool:
    """Git's own rule: a colon before any slash is an SSH short form, user or not.

    `host:repo.git` without a user is as much a remote as `user@host:repo.git`, and
    reading it as a local path is how it would otherwise collide with `./host:repo.git`.
    """
    if "://" in spec or spec.startswith("/"):
        return False
    head, sep, path = spec.partition(":")
    return bool(sep) and bool(path) and bool(head) and "/" not in head


def _canonical_url(spec: str, repo: str | None) -> str:
    try:
        urlsplit(spec)
    except ValueError:
        raise Refusal(DESTINATION_UNREADABLE) from None
    scheme, _, rest = spec.partition("://")
    ends = [at for at in (rest.find("/"), rest.find("?"), rest.find("#")) if at >= 0]
    end = min(ends) if ends else len(rest)
    authority, suffix = rest[:end], rest[end:]
    userinfo, _, hostport = authority.rpartition("@")
    if hostport.startswith("["):
        # A bracketed IPv6 literal carries colons of its own; split at the bracket.
        host, _, port = hostport.partition("]")
        host += "]"
        port = port[1:] if port.startswith(":") else ""
    else:
        host, _, port = hostport.partition(":")
    if (not host and scheme.lower() != "file") or (port and not port.isdigit()):
        # A URL with no host is malformed unless it is the local transport, where
        # `file:///path` is the whole of it.
        raise Refusal(DESTINATION_UNREADABLE)
    if host.startswith("[") and "%" in host:
        # A zone identifier names an interface and is case-sensitive; lowercasing it
        # would let two machines' link-local addresses share one identity.
        address, _, zone = host.partition("%")
        host = address.lower() + "%" + zone
    else:
        host = host.lower()
    netloc = (userinfo + "@" if userinfo else "") + host
    if port:
        netloc += ":" + port
    # The suffix after the authority is kept exactly as given, so an empty fragment
    # or an empty query still separates two destinations: git's file transport reads
    # `#` as part of the path, and `file:///srv/repo#` is not `file:///srv/repo`.
    return f"{scheme.lower()}://{netloc}{suffix}"


def _canonical_short_form(spec: str, repo: str | None) -> str:
    """Kept as given: the design gives the short form its own kind and its own text."""
    return spec


def _canonical_path(spec: str, repo: str | None) -> str:
    base = Path(repo) if repo else Path.cwd()
    try:
        return str(Path(spec).resolve()) if spec.startswith("/") else str((base / spec).resolve())
    except OSError:
        raise Refusal(DESTINATION_UNREADABLE) from None


# One table, first row that matches decides both the kind and the descriptor.
# Nothing here trims: a trailing space is part of the string, so it is part of the
# identity, and two destinations that differ only by one are two identities.
FORMS: tuple[tuple[str, Callable[[str], bool], Callable[[str, str | None], str]], ...] = (
    ("url", _looks_like_url, _canonical_url),
    ("ssh", _looks_like_short_form, _canonical_short_form),
    ("path", lambda spec: spec != "", _canonical_path),
)


def destination_identifier(
    spec: str, repo: str | None = None, *, expand_aliases: bool = False
) -> str:
    """A stable, opaque identity for the destination, with nothing printable in it.

    A local path and its absolute file URI address the same observation stream.
    Remote transports keep every identity-bearing component. Do not infer remote
    equivalence from a hostname, transport change or optional .git suffix.

    Aliases are not expanded here unless asked. Git hands the pre-push hook the
    transport URL after it has already applied `insteadOf`, so rewriting the hook's
    argument applies the rules a second time: with A to B and B to C, a push to A
    would be recorded as C, and a push to C could then share B's clearance. Callers
    that hold a raw spec from somewhere other than git may pass `expand_aliases`.
    """
    if expand_aliases:
        spec = _instead_of(spec, repo)
    try:
        if spec.startswith("file:///"):
            # Git decodes escapes once and treats literal ? and # as filename bytes.
            spec = os.fsdecode(unquote_to_bytes(spec[len("file://") :]))
            if "\0" in spec:
                raise Refusal(DESTINATION_UNREADABLE)
        for kind, matches, canonicalise in FORMS:
            if matches(spec):
                descriptor = canonicalise(spec, repo)
                raw = (kind + "\n" + descriptor).encode("utf-8", "surrogatepass")
                return hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RuntimeError):
        raise Refusal(DESTINATION_UNREADABLE) from None
    raise Refusal(DESTINATION_UNREADABLE)


# --------------------------------------------------------------------------
# git, read-only


def _git_env() -> dict[str, str]:
    """Keep lazy fetching disabled for gate children, not the parent process."""
    return {**os.environ, "GIT_NO_LAZY_FETCH": "1"}


def _git(repo: str | None, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-replace-objects", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
        env=_git_env(),
    )


def _digest(value: object) -> str:
    """How a rejected value is named: a short digest, never its text."""
    return "digest " + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:12]


def is_commit(sha: str, repo: str | None) -> bool:
    result = _git(repo, "cat-file", "-t", sha)
    return result.returncode == 0 and result.stdout.strip() == "commit"


ANCESTRY_UNPROVABLE = (
    "push refused: the ancestry this push needs cannot be proved here ({why}). The gate "
    "does not guess: a range it cannot enumerate is a range whose commits it cannot check."
)


def prove_ancestry(repo: str | None) -> None:
    """One probe, one refusal. Every way of not knowing lands here.

    The design promises the gate never contacts a network, and it promises that a
    range it checks is the range that moves. Both need ancestry that is complete and
    unrewritten, and there are five ways this repository might not offer that:
    a shallow clone, a partial clone with a promisor remote, replacement refs,
    grafts, and a git command that fails when asked. Each is checked here, before any
    range is enumerated, so a promisor remote is refused rather than contacted.
    """
    promisor = _git(
        repo,
        "config",
        "--get-regexp",
        r"^(extensions\.partialclone|remote\..*\.promisor|remote\..*\.partialclonefilter)$",
    )
    if promisor.returncode not in (0, 1):
        # 1 is git's answer for "no key matched". Anything else is a probe that
        # failed, and a failed probe must not be read as a confirmed no-match: the
        # objects inspected afterwards could be the ones a promisor remote would fetch.
        raise Refusal(
            ANCESTRY_UNPROVABLE.format(why="git would not report this repository's clone settings")
        )
    for line in promisor.stdout.splitlines():
        key, sep, value = line.partition(" ")
        setting = value.strip().lower()
        if key.lower().endswith(".promisor"):
            # `remote.origin.promisor false` is a setting that is switched off and must
            # not block every push. A bare `promisor` key is the opposite: git reads it
            # as true, `--get-regexp` prints it with no value, and treating that empty
            # value as "off" would let an enabled promisor remote through.
            # `promisor =` (explicitly empty) is false in git and --get-regexp prints a
            # trailing space for it, so the separator alone distinguishes it from a
            # bare `promisor` key, which is true.
            if sep and setting in ("", "false", "no", "off", "0"):
                continue
        elif not setting:
            continue
        raise Refusal(
            ANCESTRY_UNPROVABLE.format(why="this is a partial clone with a promisor remote")
        )

    shallow = _git(repo, "rev-parse", "--is-shallow-repository")
    if shallow.returncode != 0:
        raise Refusal(ANCESTRY_UNPROVABLE.format(why="git would not report whether it is shallow"))
    if shallow.stdout.strip() != "false":
        raise Refusal(ANCESTRY_UNPROVABLE.format(why="this is a shallow clone"))

    graft_path = _git(repo, "rev-parse", "--git-path", "info/grafts")
    if graft_path.returncode != 0 or not graft_path.stdout.removesuffix("\n"):
        # Skipping the check because git would not name the file would leave grafts
        # unexamined, which is the whole way of not knowing this probe exists for.
        raise Refusal(
            ANCESTRY_UNPROVABLE.format(why="git would not name this repository's graft file")
        )
    graft = Path(repo or ".") / graft_path.stdout.removesuffix("\n")
    try:
        present = graft.is_file() and graft.read_text(errors="replace").strip()
    except OSError:
        raise Refusal(
            ANCESTRY_UNPROVABLE.format(why="this repository's graft file cannot be read")
        ) from None
    if present:
        raise Refusal(ANCESTRY_UNPROVABLE.format(why="this repository carries grafts"))

    replacements = _git(repo, "replace", "-l")
    if replacements.returncode != 0:
        raise Refusal(ANCESTRY_UNPROVABLE.format(why="git would not list replacement refs"))
    if replacements.stdout.strip():
        raise Refusal(ANCESTRY_UNPROVABLE.format(why="this repository carries replacement refs"))


def is_ancestor(ancestor: str, descendant: str, repo: str | None) -> bool:
    """Whether `ancestor` is an ancestor of `descendant`, or a refusal if git cannot say."""
    result = _git(repo, "merge-base", "--is-ancestor", ancestor, descendant)
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    raise Refusal(
        ANCESTRY_UNPROVABLE.format(why=f"git could not answer for {ancestor}..{descendant}")
    )


def commit_parents(sha: str, repo: str | None) -> list[str]:
    """The parents of one commit. A failure is a refusal, never an empty list."""
    result = _git(repo, "rev-list", "--parents", "-n", "1", sha)
    if result.returncode != 0:
        raise Refusal("push refused: cannot read the parents of a commit", sha=sha)
    fields = result.stdout.split()
    if not fields or fields[0] != sha:
        raise Refusal("push refused: cannot read the parents of a commit", sha=sha)
    return fields[1:]


def introduced_commits(
    remote_sha: str | None,
    local_sha: str,
    repo: str | None,
    other_tips: list[str] | None = None,
) -> list[str]:
    """Every commit this push introduces, plus the tip itself.

    A successful `rev-list` is not evidence of complete ancestry: a shallow clone
    answers zero while enumerating only what it has. That question is settled once,
    in `prove_ancestry`, before any range is enumerated, so this function is only
    reached by a repository whose ancestry was already proved.
    """
    commits: list[str] = []
    if remote_sha is not None:
        result = _git(repo, "rev-list", f"{remote_sha}..{local_sha}")
        if result.returncode != 0:
            raise Refusal(
                "push refused: cannot enumerate the range",
                range=f"{remote_sha}..{local_sha}",
            )
        commits = [line.strip() for line in result.stdout.split("\n") if line.strip()]
    else:
        # A created ref introduces everything it can reach that the destination's
        # other reported tips cannot: git's hook input does not enumerate every ref
        # the destination holds, so this is conservative, not exhaustive.
        subtract = [tip for tip in (other_tips or []) if tip]
        argv = ["rev-list", local_sha]
        if subtract:
            argv += ["--not", *subtract]
        result = _git(repo, *argv)
        if result.returncode != 0:
            raise Refusal("push refused: cannot enumerate the history", range=local_sha)
        commits = [line.strip() for line in result.stdout.split("\n") if line.strip()]
    if local_sha not in commits:
        commits.append(local_sha)
    return commits


def changed_paths(base: str, sha: str, repo: str | None) -> list[str]:
    """The paths one commit changes, with every setting that could hide one disabled."""
    result = subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "diff",
            "--name-only",
            "--no-relative",
            "--no-renames",
            "--ignore-submodules=none",
            "-z",
            base,
            sha,
            "--",
        ],
        capture_output=True,
        check=False,
        cwd=repo,
        env=_git_env(),
    )
    if result.returncode != 0:
        # P5: git's own diagnostics are never forwarded. They can carry a URL, and
        # a URL can carry a token; the refusal names the range and nothing else.
        raise Refusal(
            "push refused: cannot read the tree difference",
            range=f"{base}..{sha}",
        )
    return [part.decode("utf-8", "replace") for part in result.stdout.split(b"\0") if part]


# --------------------------------------------------------------------------
# the one commit that may move without its own verdict

# A commit whose only change is the verdict store is the record of the verdict on the
# commit it sits on top of. It may move unreviewed for that reason and no other, so
# both halves are proved here: what the commit changes, and what the store it writes
# says about its parent. Anything this cannot prove is a refusal, not an exemption.
STORE_ONLY_PATH = str(STORE_DEFAULT)


def _read_committed_store(sha: str, store_path: str, repo: str | None) -> dict:
    """Read a regular committed blob through the working-store decoder."""
    entry = _git(repo, "ls-tree", sha, "--", store_path)
    if entry.returncode != 0:
        raise Refusal(
            "push refused: a commit that changes only the verdict store must carry one, "
            f"and {sha} does not",
            sha=sha,
        )
    fields = entry.stdout.split()
    if len(fields) < 3 or fields[0] != "100644" or fields[1] != "blob":
        # A symbolic link is a blob too, and its contents can be anything at all.
        raise Refusal(
            "push refused: the verdict store a store-only commit carries is not a regular file",
            sha=sha,
        )
    # The blob is read as bytes and decoded inside this boundary: a text-mode read
    # raises UnicodeDecodeError before the decoder is reached, which is a traceback
    # rather than the controlled refusal every other path in this gate gives.
    result = subprocess.run(
        ["git", "--no-replace-objects", "show", f"{sha}:{store_path}"],
        capture_output=True,
        check=False,
        cwd=repo,
        env=_git_env(),
    )
    if result.returncode != 0:
        raise Refusal(
            "push refused: the verdict store a store-only commit carries cannot be read",
            sha=sha,
        )
    try:
        raw = result.stdout.decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal(
            "push refused: the verdict store a store-only commit carries is not UTF-8 text",
            sha=sha,
        ) from None
    return decode_store(raw, Path(store_path))


def _rows_preserved(before: dict, after: dict) -> bool:
    """Every prior reviewer and row must remain in its original position."""
    return all(
        reviewer in after and after[reviewer][: len(rows)] == rows
        for reviewer, rows in before.items()
    )


def _require_parent_only_delta(sha: str, parent: str, before: dict, after: dict) -> None:
    """Only append rows for the parent, by reviewers required by this gate."""
    prefix = f"push refused: {sha} changes only the verdict store, and that store"
    old_verdicts, new_verdicts = before["verdicts"], after["verdicts"]
    for key in sorted((old_verdicts.keys() | new_verdicts.keys()) - {parent}):
        if key in old_verdicts and key in new_verdicts:
            if old_verdicts[key] == new_verdicts[key]:
                continue
            preserved = _rows_preserved(
                old_verdicts[key]["verdicts"], new_verdicts[key]["verdicts"]
            )
        else:
            preserved = key not in old_verdicts
        if not preserved:
            raise Refusal(f"{prefix} also removes a verdict for ({_digest(key)})")
        raise Refusal(
            f"{prefix} also adds a verdict for a commit other than its parent ({_digest(key)})"
        )

    # Both entries, if present, have already been validated against their keys.
    old_rows = old_verdicts.get(parent, {"verdicts": {}})["verdicts"]
    new_rows = new_verdicts[parent]["verdicts"]
    if not _rows_preserved(old_rows, new_rows):
        raise Refusal(f"{prefix} also removes a verdict for ({_digest(parent)})")
    appended = False
    for reviewer, rows in new_rows.items():
        if not rows:
            raise Refusal(f"{prefix} carries an empty reviewer entry ({_digest(reviewer)})")
        if len(rows) > len(old_rows.get(reviewer, [])):
            if reviewer not in REQUIRED_REVIEWERS:
                raise Refusal(
                    f"{prefix} also adds a verdict by a reviewer who is not required "
                    f"({_digest(reviewer)})"
                )
            # The exemption is for rows that were already in the parent's store. A row
            # this commit appends cannot be one of them, so a legacy claim here is a
            # claim that the transition itself makes false.
            for appended_row in rows[len(old_rows.get(reviewer, [])) :]:
                if appended_row.get("legacy") is True:
                    raise Refusal(
                        f"{prefix} also appends a verdict that claims to predate the rule "
                        f"({_digest(reviewer)})"
                    )
            appended = True
    if before["observations"] != after["observations"]:
        raise Refusal(f"{prefix} also rewrites the observation history")
    for key in sorted((before.keys() | after.keys()) - {"verdicts", "observations"}):
        if (
            key not in before
            or key not in after
            or type(before[key]) is not type(after[key])
            or before[key] != after[key]
        ):
            raise Refusal(f"{prefix} also rewrites a store field ({_digest(key)})")
    if not appended:
        raise Refusal(f"{prefix} adds no verdict for its parent ({_digest(parent)})")


def _store_clears_parent(sha: str, store_path: str, parent: str, repo: str | None) -> bool:
    """Prove parent clearance and that the store changed only to record it."""
    data = _read_committed_store(sha, store_path, repo)
    try:
        require_clear_in(data, [parent])
    except Refusal:
        return False
    # A missing or unreadable parent store is not an empty history. Without two
    # validated blobs there is no delta we can prove eligible for exemption.
    try:
        before = _read_committed_store(parent, store_path, repo)
    except Refusal as refusal:
        raise Refusal(
            f"push refused: {sha} changes only the verdict store, but its parent's "
            f"store cannot be compared ({_digest(parent)})"
        ) from refusal
    _require_parent_only_delta(sha, parent, before, data)
    return True


def classify_commit(sha: str, repo: str | None) -> tuple[str, str]:
    """'reviewed', 'exempt' or 'refused', with the reason either way."""
    parents = commit_parents(sha, repo)
    if len(parents) != 1:
        return ("reviewed", "a commit with one parent is the only shape a store commit has")
    parent = parents[0]
    paths = changed_paths(parent, sha, repo)
    if paths != [STORE_ONLY_PATH]:
        return ("reviewed", "it changes more than the verdict store")
    if not _store_clears_parent(sha, STORE_ONLY_PATH, parent, repo):
        return (
            "refused",
            f"push refused: {sha} changes only the verdict store but that store carries "
            f"no CLEAR for {parent}, the commit it sits on top of",
        )
    return ("exempt", f"{sha} records the verdict on {parent}")


# --------------------------------------------------------------------------
# the decision


def _refuse_advance(
    data: dict,
    record: Record,
    destination: str,
    repo: str | None,
    refusals: list[str],
    other_tips: list[str] | None = None,
) -> list[str]:
    """P1, P2 and P4 for one advancing record. Returns the checks that ran."""
    checks: list[str] = []
    local_sha = record.local_sha
    remote_sha = None if record.remote_sha == ZERO_SHA else record.remote_sha

    if not is_commit(local_sha, repo):
        refusals.append(f"push refused for {local_sha}: not a commit in this repository")
        return checks

    commits = introduced_commits(remote_sha, local_sha, repo, other_tips)
    reviewed: list[str] = []
    exempted: list[str] = []
    for sha in commits:
        kind, reason = classify_commit(sha, repo)
        if kind == "exempt":
            exempted.append(reason)
        elif kind == "refused":
            refusals.append(reason)
        else:
            reviewed.append(sha)
    try:
        require_clear_in(data, reviewed)
        checks.append(f"P1 {len(reviewed)} commit(s)")
        if exempted:
            checks.append(f"P1 {len(exempted)} store commit(s)")
    except Refusal as refusal:
        refusals.append(str(refusal))

    if remote_sha is not None:
        observed_at = receipt_time(data, destination, record.remote_ref, remote_sha)
        if observed_at is None:
            refusals.append(
                f"push refused: {remote_sha} is the tip {record.remote_ref} replaces, and "
                "this gate has no observation of it; a post-push review cannot be ordered "
                "against a push nobody saw"
            )
        else:
            try:
                require_clear_after_in(
                    data,
                    remote_sha,
                    "post_push",
                    observed_at,
                    destination=destination,
                    ref=record.remote_ref,
                )
                checks.append("P2 checkpoint")
            except Refusal as refusal:
                refusals.append(f"push refused: the checkpoint before this one. {refusal}")

    if record.remote_ref == "refs/heads/main":
        if remote_sha is None:
            refusals.append(
                "push refused: a push that creates main has no comparison base, so what it "
                "carries cannot be established"
            )
            return checks
        if not is_ancestor(remote_sha, local_sha, repo):
            refusals.append(
                f"push refused: {remote_sha} is not an ancestor of {local_sha}, so this is not a "
                "fast-forward and main may not be rewritten"
            )
            return checks
        outside: list[str] = []
        for commit in commits:
            parents = commit_parents(commit, repo)
            if len(parents) > 1:
                refusals.append(
                    f"push refused: {commit} is a merge commit and main may not carry one"
                )
                continue
            if not parents:
                refusals.append(
                    f"push refused: {commit} has no parent, so its path comparison cannot be made"
                )
                continue
            parent = parents[0]
            for path in changed_paths(parent, commit, repo):
                if path not in MAIN_ALLOWED:
                    outside.append(path)
        if outside:
            refusals.append(
                "push refused: a push to main may carry only "
                + ", ".join(MAIN_ALLOWED)
                + f", and this one changes {len(outside)} other path(s): "
                + ", ".join(outside[:20])
                + (" ..." if len(outside) > 20 else "")
            )
        else:
            checks.append("P4 main scope")
    return checks


def observe_reported_tips(data: dict, records: list[Record], destination: str) -> None:
    """Write every tip git reported, before anything can refuse.

    Section 2 makes the observation a record of what the destination held, not of
    what was allowed. A refusal raised before this pass - an unreadable destination,
    a malformed ref, unprovable ancestry - would otherwise lose a tip transition, and
    the next push that reported the older tip could reuse a clearance that was never
    re-observed. It is one pass over the records, inside the transaction, so a
    refusal after it still persists what it wrote.
    """
    for record in records:
        observe_generation(
            data,
            destination,
            record.remote_ref,
            None if record.remote_sha == ZERO_SHA else record.remote_sha,
        )


def decide(
    data: dict,
    records: list[Record],
    destination: str,
    repo: str | None,
) -> tuple[list[str], list[str]]:
    """Refusal texts and the checks that ran, for every record git supplied."""
    refusals: list[str] = []
    checks: list[str] = []
    # What the destination is reported to hold under its other refs. A created ref
    # introduces only what those tips cannot reach, and a tip this repository does
    # not have cannot be subtracted - which leaves more commits to check, the safe
    # direction, rather than fewer.
    reported_tips = [
        r.remote_sha for r in records if r.remote_sha != ZERO_SHA and is_commit(r.remote_sha, repo)
    ]
    for record in records:
        # The observation was written by `observe_reported_tips`, before anything
        # that can refuse. It records what git reported, not what was allowed.
        # P3 is still decided at the decision instant.
        try:
            require_not_frozen(data, record.remote_ref)
            checks.append(f"P3 {record.remote_ref}")
        except Refusal as refusal:
            refusals.append(str(refusal))
            continue

        if record.local_sha == ZERO_SHA:
            if record.remote_ref == "refs/heads/main":
                refusals.append(f"push refused: {record.remote_ref} may not be deleted")
                continue
            deleted_tip = record.remote_sha
            observed_at = receipt_time(data, destination, record.remote_ref, deleted_tip)
            if observed_at is None:
                refusals.append(
                    f"push refused: deleting {record.remote_ref} would drop {deleted_tip}, which "
                    "this gate has no observation of"
                )
                continue
            try:
                require_clear_after_in(
                    data,
                    deleted_tip,
                    "post_push",
                    observed_at,
                    destination=destination,
                    ref=record.remote_ref,
                )
                checks.append(f"P2 deletion {record.remote_ref}")
            except Refusal as refusal:
                refusals.append(
                    f"push refused: deleting {record.remote_ref} would drop a checkpoint whose "
                    f"post-push review has not cleared. {refusal}"
                )
            continue

        checks.extend(_refuse_advance(data, record, destination, repo, refusals, reported_tips))
    return refusals, checks


# --------------------------------------------------------------------------
# CLI


def hook(store: Path, remote_label: str, destination: str, stdin_text: str) -> int:
    """The one enforcement path. Returns the process exit code."""
    del remote_label  # a label only; never identity, never printed
    if stdin_text == "":
        # git supplies an empty stream for a no-op push. Nothing moves, so nothing
        # is checked, and that is a success rather than a malformed record.
        print("nothing to check: this push moves no ref")
        return 0
    try:
        records = parse_records(stdin_text)
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1
    top = _git(None, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or not top.stdout.removesuffix("\n"):
        print(
            "push refused: this is not inside a work tree, so the repository the gate "
            "would check cannot be named",
            file=sys.stderr,
        )
        return 1
    # Only the terminating newline: a worktree directory name may end in a space, and
    # stripping it would point every later git command at a sibling that may exist.
    repo: str | None = top.stdout.removesuffix("\n")
    try:
        identity = destination_identifier(destination, repo)
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1
    try:
        with transaction(store) as data:
            # The records are validated before anything is written, so a malformed
            # ref can never be persisted as an observation; then what git reported is
            # written, before ancestry or any decision can refuse.
            for record in records:
                if _git(repo, "check-ref-format", record.remote_ref).returncode != 0:
                    raise Refusal(
                        describe(
                            "malformed pre-push record: this is not a valid ref",
                            remote_ref=record.remote_ref,
                        )
                    )
            observe_reported_tips(data, records, identity)
            prove_ancestry(repo)
            refusals, checks = decide(data, records, identity, repo)
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1
    if refusals:
        for refusal in refusals:
            print(refusal, file=sys.stderr)
        print(
            "\nthe push is refused. record the verdicts for the exact commit, then push again.",
            file=sys.stderr,
        )
        return 1
    print(
        f"{len(records)} ref(s) checked: " + ", ".join(sorted(set(checks))) + " - and nothing else"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    parser.add_argument("--remote-label", default="")
    parser.add_argument("--destination", default="")
    sub = parser.add_subparsers(dest="command")
    freeze = sub.add_parser("freeze", help="open, close or read the freeze state")
    freeze.add_argument("action", choices=("open", "close", "status"))
    freeze.add_argument("--reason", default="")
    freeze.add_argument("--scope", default="*")
    freeze.add_argument("--note", default="")
    sub.add_parser("status", help="print what the store holds; approves nothing")
    args = parser.parse_args(argv)

    try:
        if args.command == "freeze":
            if args.action == "open":
                state = open_freeze(args.store, args.reason, args.scope)
                print(f"frozen {state['scope']} since {state['opened_at']}: {state['reason']}")
                return 0
            if args.action == "close":
                state = close_freeze(args.store, args.note)
                print(f"freeze closed at {state['closed_at']}")
                return 0
            state = freeze_status(load(args.store))
            print(
                "no freeze is open"
                if state is None
                else f"{state['scope']} since {state['opened_at']}"
            )
            return 0
        if args.command == "status":
            data = load(args.store)
            generations = data["observations"]["generations"]
            print(f"commits with verdicts: {len(data['verdicts'])}")
            print(f"observation generations: {len(generations)}")
            return 0
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1

    text = sys.stdin.read()
    return hook(args.store, args.remote_label, args.destination, text)


if __name__ == "__main__":
    raise SystemExit(main())
