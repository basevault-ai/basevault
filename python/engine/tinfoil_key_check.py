"""Validate a Tinfoil API key through the kernel's attested provider.

This module is the Rust settings/wizard key-check target. It deliberately
imports no raw transport: the kernel's TinfoilProvider module owns the TinfoilAI
SDK import and construction lock, and this entrypoint sends one tiny
authenticated request through a throwaway attested client.
"""

from __future__ import annotations

import sys
import traceback


class TinfoilKeyCheckError(RuntimeError):
    pass


class TinfoilInvalidKey(TinfoilKeyCheckError):
    pass


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    return None


def validate_tinfoil_key(key: str) -> None:
    key = key.strip()
    if not key:
        raise TinfoilKeyCheckError("key is empty")

    from kernel import tinfoil_provider

    # Construct a throwaway attested client with the candidate key. The kernel
    # provider owns the SDK import and the construction lock; this path never
    # touches the provider singleton, so an unsaved key cannot poison it.
    with tinfoil_provider.TinfoilProvider._tinfoil_client_lock:
        client = tinfoil_provider.TinfoilAI(api_key=key)
    try:
        client.chat.completions.create(
            model="gemma4-31b",
            messages=[{"role": "user", "content": "ping"}],
            max_completion_tokens=1,
            timeout=10,
        )
    except Exception as e:  # noqa: BLE001 - classify SDK exceptions by status
        code = _status_code(e)
        msg = str(e)
        lower = msg.lower()
        if code == 401 or "401" in lower or "unauthorized" in lower:
            raise TinfoilInvalidKey("401 unauthorized") from e
        raise


def main() -> int:
    try:
        validate_tinfoil_key(sys.stdin.read())
    except Exception as e:  # noqa: BLE001 - CLI prints full context for Rust UI
        print(f"ERROR: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
