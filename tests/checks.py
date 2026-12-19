"""Test expectations that remain active with Python optimization.

Copyright 2026 Scrawler MCP contributors.
"""

import re
from collections.abc import Generator
from contextlib import contextmanager


def present[T](value: T | None) -> T:
    """Require a value that the protocol allows a caller to omit.

    Returns:
        The supplied value.

    Raises:
        AssertionError: The value is absent.

    """
    if value is None:
        msg = "Expected a value, got None"
        raise AssertionError(msg)
    return value


def equal(actual: object, expected: object, detail: object = "") -> None:
    """Compare values and show both sides when they differ.

    Raises:
        AssertionError: The values differ.

    """
    if actual != expected:
        msg = f"{actual!r} != {expected!r} {detail}"
        raise AssertionError(msg)


def require(
    condition: object, detail: object = "Expected a true condition"
) -> None:
    """Fail the test if a predicate is false.

    Raises:
        AssertionError: The predicate is false.

    """
    if not condition:
        raise AssertionError(detail)


def close(actual: float, expected: float, detail: object = "") -> None:
    """Check equality at the default unittest precision.

    Raises:
        AssertionError: The rounded difference is nonzero.

    """
    if actual != expected and round(abs(actual - expected), 7):
        msg = f"{actual!r} and {expected!r} differ {detail}"
        raise AssertionError(msg)


class Caught[E: BaseException]:
    """The exception captured by a completed expectation."""

    exception: E


@contextmanager
def raises[E: BaseException](
    expected: type[E], pattern: str | None = None
) -> Generator[Caught[E], None, None]:
    """Match the exception type and optionally the diagnostic text.

    Yields:
        The exception holder populated on context exit.

    Raises:
        AssertionError: The exception or its message did not match.

    """
    caught = Caught[E]()
    try:
        yield caught
    except expected as exc:
        if pattern is not None and not re.search(pattern, str(exc)):
            msg = f"{pattern!r} did not match {str(exc)!r}"
            raise AssertionError(msg) from exc
        caught.exception = exc
    else:
        msg = f"Expected {expected.__name__}"
        raise AssertionError(msg)
