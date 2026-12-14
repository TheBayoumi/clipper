"""Authenticated deployment identity carried between a caller and its callees.

FP-07/T8: the receiving side checks the identity it was called with. That proves
the request was meant for this deployment. It does not prove the *answer* came
from it, because a response is just data on the way back. So a worker returns the
identity of the deployment that produced the answer, and the caller compares that
returned record with the one it sent before it uses the result.
"""

from __future__ import annotations

from typing import Any

FIELDS = ("app", "deployed_git_sha", "deployment_run_id", "deployment_attempt")


class ResponseIdentityError(RuntimeError):
    """A response did not come from the deployment the request was verified against."""


def require_matching_identity(
    response: Any, expected: Any, *, consumer: str = ""
) -> dict[str, str]:
    """Refuse a response whose returned deployment identity is not the expected one.

    Both sides must establish every field: a field absent from both records is not
    a match, it is two unknowns that happen to agree.
    """
    where = f"the {consumer} response" if consumer else "the response"
    if not isinstance(response, dict):
        raise ResponseIdentityError(f"{where} is not a record")
    returned = response.get("deployment_identity")
    if not isinstance(returned, dict):
        raise ResponseIdentityError(f"{where} carries no deployment identity")
    if not isinstance(expected, dict):
        raise ResponseIdentityError(f"the request for {where} has no expected deployment identity")
    for field in FIELDS:
        got = returned.get(field)
        want = expected.get(field)
        if not isinstance(got, str) or not got.strip():
            raise ResponseIdentityError(f"{where} carries no {field}")
        if not isinstance(want, str) or not want.strip():
            raise ResponseIdentityError(f"the expected identity for {where} has no {field}")
        if got != want:
            raise ResponseIdentityError(
                f"{where} was produced by a different deployment at {field}: "
                f"returned={got!r} expected={want!r}"
            )
    return {field: str(returned[field]) for field in FIELDS}
