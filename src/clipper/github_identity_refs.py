"""GitHub adapter for D-01. Writes are exclusively create operations."""

from __future__ import annotations

import json
import re
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from clipper.identity_store import IdentityError

_MAX_BODY_BYTES = 65_536


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: object, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        return None


class GitHubRefs:
    def __init__(self, repository: str, token: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repository) or not token:
            raise IdentityError("repository name and Actions token required")
        self._base = f"https://api.github.com/repos/{repository}/git/"
        self._token = token
        self._opener = build_opener(_NoRedirect())

    def _request(
        self, path: str, payload: dict[str, str] | None = None, *, missing_ok: bool = False
    ) -> dict[str, object] | None:
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(  # noqa: S310 - the base is checked to be https above
            self._base + path,
            data=data,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
        )
        # The base is a fixed https API root; refuse anything else before opening.
        if not self._base.startswith("https://"):
            raise IdentityError("GitHub API base is not https")
        try:
            with self._opener.open(request, timeout=15) as response:
                raw = response.read(_MAX_BODY_BYTES + 1)
                status = getattr(response, "status", None)
                if status is None:
                    getcode = getattr(response, "getcode", None)
                    status = getcode() if callable(getcode) else None
                if status != (200 if data is None else 201):
                    raise IdentityError("GitHub did not confirm the ref operation")
                if len(raw) > _MAX_BODY_BYTES:
                    raise IdentityError("GitHub response is oversized")
                declared = getattr(response, "length", None)
                if isinstance(declared, int) and declared != len(raw):
                    raise IdentityError("GitHub response ended early and is incomplete")
                body = json.loads(raw)
        except IdentityError:
            raise
        except HTTPError as exc:
            if missing_ok and exc.code == 404:
                return None
            if exc.code in {401, 403, 404} and data is not None:
                raise IdentityError(
                    "GitHub write refused; check repository and contents: write"
                ) from None
            if exc.code in {409, 422}:
                raise IdentityError("GitHub refused the create; duplicate or invalid ref") from None
            raise IdentityError(f"GitHub ref request failed (HTTP {exc.code})") from None
        except (URLError, TimeoutError, OSError, ValueError, HTTPException):
            raise IdentityError("GitHub ref request could not be verified") from None
        if not isinstance(body, dict):
            raise IdentityError("GitHub returned malformed object metadata")
        return body

    @staticmethod
    def _sha(value: object) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
            raise IdentityError("invalid Git object SHA")
        return value

    @staticmethod
    def _ref(ref: str) -> str:
        if not re.fullmatch(r"refs/clipper-(?:mints|nonces)/[A-Za-z0-9/.-]+", ref):
            raise IdentityError("ref is outside the D-01 namespaces")
        if ".." in ref or "//" in ref:
            raise IdentityError("invalid ref")
        return ref

    def create_tag(self, head: str, message: str) -> str:
        """Create the annotated tag and confirm the object GitHub returned is that tag."""
        body = self._request(
            "tags",
            {
                "tag": "clipper-identity",
                "message": message,
                "object": self._sha(head),
                "type": "commit",
            },
        )
        if body is None:
            raise IdentityError("GitHub did not return the created tag")
        tag_sha = self._sha(body.get("sha"))
        if body.get("tag") != "clipper-identity" or body.get("message") != message:
            raise IdentityError("GitHub returned a tag with different identity metadata")
        obj = body.get("object")
        if not isinstance(obj, dict) or obj.get("type") != "commit" or obj.get("sha") != head:
            raise IdentityError("the created tag does not point at the requested commit")
        return tag_sha

    def create_ref(self, ref: str, tag_sha: str) -> None:
        body = self._request("refs", {"ref": self._ref(ref), "sha": self._sha(tag_sha)})
        if body is None or body.get("ref") != ref or self._ref_target(body) != tag_sha:
            raise IdentityError("GitHub did not return the expected ref target")

    @classmethod
    def _ref_target(cls, body: dict[str, object]) -> str:
        obj = body.get("object")
        if not isinstance(obj, dict) or obj.get("type") != "tag":
            raise IdentityError("ref does not point to an annotated tag")
        return cls._sha(obj.get("sha"))

    def read_ref(self, ref: str) -> str | None:
        body = self._request("ref/" + self._ref(ref).removeprefix("refs/"), missing_ok=True)
        if body is None:
            return None
        if body.get("ref") != ref:
            raise IdentityError("GitHub returned a different ref")
        return self._ref_target(body)

    def read_tag(self, tag_sha: str) -> tuple[str, str]:
        body = self._request("tags/" + self._sha(tag_sha))
        obj = (body or {}).get("object")
        message = (body or {}).get("message")
        if (body or {}).get("sha") != tag_sha or not isinstance(obj, dict):
            raise IdentityError("GitHub returned an unexpected tag")
        if obj.get("type") != "commit" or not isinstance(message, str):
            raise IdentityError("tag metadata lacks the commit or message")
        return self._sha(obj.get("sha")), message
