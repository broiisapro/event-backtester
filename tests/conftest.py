"""Rules for every test."""

import socket
from typing import Any

import pytest
from hypothesis import settings

# Hypothesis fails an example that takes over 200 ms. That says how busy the machine is,
# not whether the code is right, so there is no time limit. The examples all still run.
settings.register_profile("evbt", deadline=None)
settings.load_profile("evbt")

_LOCAL = {"localhost", "127.0.0.1", "::1", "", None}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that reaches for another machine. A server on this one is fine."""
    look_up, connect = socket.getaddrinfo, socket.socket.connect

    def guarded_look_up(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in _LOCAL:
            raise RuntimeError(f"a test tried to reach {host}")
        return look_up(host, *args, **kwargs)

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] not in _LOCAL:
            raise RuntimeError(f"a test tried to reach {address[0]}")
        connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_look_up)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
