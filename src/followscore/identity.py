"""Preserve the distinction between numeric handles and account IDs."""

import re


def valid_user_id(value: object) -> bool:
    """IDs in exports may be JSON integers or strings, never handles."""
    token = str(value)
    return token.isascii() and token.isdigit() and not token.startswith("0")


def identifier(value: str) -> tuple[str | None, str | None]:
    token = str(value).strip()
    if token.isascii() and token.isdigit():
        if not valid_user_id(token):
            raise ValueError(f"Invalid numeric user ID: {token}")
        return token, None
    if not re.fullmatch(r"@?[A-Za-z0-9_]{1,20}", token):
        raise ValueError(f"Invalid handle or user ID: {token!r}")
    return None, token.removeprefix("@").lower()


def handle_token(value: str) -> str:
    """Keep numeric handle fields unambiguous in mixed lists of IDs and handles."""
    handle = str(value).strip().removeprefix("@").lower()
    return "@" + handle if handle.isdigit() else handle
