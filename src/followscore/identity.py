"""Preserve the distinction between numeric handles and account IDs."""

import re


def identifier(value: str) -> tuple[str | None, str | None]:
    token = str(value).strip()
    if token.isascii() and token.isdigit():
        return token, None
    if not re.fullmatch(r"@?[A-Za-z0-9_]{1,20}", token):
        raise ValueError(f"Invalid handle or user ID: {token!r}")
    return None, token.removeprefix("@").lower()


def handle_token(value: str) -> str:
    """Keep numeric handle fields unambiguous in mixed lists of IDs and handles."""
    handle = str(value).strip().removeprefix("@").lower()
    return "@" + handle if handle.isdigit() else handle
