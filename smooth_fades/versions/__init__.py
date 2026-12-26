"""
The versions of the server that the fades support.

Each module holds the playback loop of a server, changed to fade; what the servers share is in
fades.py. A module fits every server whose Sendspin code is the same, so it is found by a checksum
of that code, not by a version number.
"""

from __future__ import annotations

import hashlib
import inspect
from importlib import import_module
from typing import TYPE_CHECKING

from music_assistant.providers.sendspin import playback, player

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

# the module, by the checksums of the server's playback.py and of its SendspinPlayer.play_media;
# scripts/port.py adds to this
_SUPPORTED = {
    # 2.11.0
    (
        "5ad1c26ecec5a6b43b163aae222fdedf5b8e0a9e240b59d9198a8e892a5dca68",
        "f70d70f46b88d345a64bf0601083d53505e90321bb9daf4d81c13f4555297787",
    ): "v2_11_0",
}


def find_version() -> ModuleType | None:
    """Return the module made for this server, or None when it is not supported (blocking)."""
    name = _SUPPORTED.get((_checksum(playback), _checksum(player.SendspinPlayer.play_media)))
    return import_module(f"{__name__}.{name}") if name else None


def _checksum(code: ModuleType | Callable[..., object]) -> str:
    return hashlib.sha256(inspect.getsource(code).encode()).hexdigest()
