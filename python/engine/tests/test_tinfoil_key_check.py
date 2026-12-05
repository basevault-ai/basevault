from __future__ import annotations

import sys
import threading
import types

import pytest
import kernel

from engine import tinfoil_key_check


class _SdkError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _Completions:
    def __init__(self, exc: Exception | None):
        self.exc = exc

    def create(self, **kwargs):
        if self.exc:
            raise self.exc
        return object()


class _Client:
    def __init__(self, exc: Exception | None):
        self.chat = types.SimpleNamespace(
            completions=_Completions(exc),
        )


def _install_provider(monkeypatch, exc: Exception | None) -> None:
    module = types.ModuleType("kernel.tinfoil_provider")
    clients = []

    class TinfoilAI:
        def __init__(self, api_key: str):
            self.api_key = api_key
            clients.append(self)

        @property
        def chat(self):
            return _Client(exc).chat

    class TinfoilProvider:
        _tinfoil_client = object()
        _tinfoil_client_lock = threading.Lock()

        @staticmethod
        def _get_client():
            raise AssertionError("key check must not touch the provider singleton")

    module.TinfoilAI = TinfoilAI
    module.TinfoilProvider = TinfoilProvider
    monkeypatch.setitem(sys.modules, "kernel.tinfoil_provider", module)
    monkeypatch.setattr(kernel, "tinfoil_provider", module, raising=False)
    return clients, TinfoilProvider._tinfoil_client


def test_validate_rejects_empty_key():
    with pytest.raises(tinfoil_key_check.TinfoilKeyCheckError, match="key is empty"):
        tinfoil_key_check.validate_tinfoil_key("")


def test_validate_accepts_success_without_touching_singleton(monkeypatch):
    clients, singleton = _install_provider(monkeypatch, None)

    tinfoil_key_check.validate_tinfoil_key("candidate")

    assert [c.api_key for c in clients] == ["candidate"]
    provider = sys.modules["kernel.tinfoil_provider"].TinfoilProvider
    assert provider._tinfoil_client is singleton


def test_validate_rejects_unauthorized(monkeypatch):
    _install_provider(monkeypatch, _SdkError(401, "unauthorized"))

    with pytest.raises(tinfoil_key_check.TinfoilInvalidKey, match="401"):
        tinfoil_key_check.validate_tinfoil_key("candidate")


def test_validate_surfaces_non_auth_probe_errors(monkeypatch):
    _install_provider(monkeypatch, _SdkError(500, "router unavailable"))

    with pytest.raises(_SdkError, match="router unavailable"):
        tinfoil_key_check.validate_tinfoil_key("candidate")
