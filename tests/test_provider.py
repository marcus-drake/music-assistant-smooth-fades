"""Tests of the plugin, loaded by a real server."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
from music_assistant_models.enums import ProviderTier
from music_assistant_models.errors import SetupFailedError

import smooth_fades
from music_assistant.mass import MusicAssistant
from music_assistant.providers.sendspin import playback, player
from smooth_fades import versions
from tests import DOMAIN


def _server_functions() -> tuple[Any, ...]:
    """Return the functions of the Sendspin provider that the plugin replaces."""
    return (
        playback.SendspinPlaybackSession._run_playback,
        playback.SendspinPlaybackSession.cancel,
        playback.SendspinPlaybackSession.start,
        player.SendspinPlayer.hold,
        player.SendspinPlayer.volume_set,
        player.SendspinPlayer._take_reported_volume,
    )


async def test_it_puts_the_functions_of_the_server_back(mass: MusicAssistant) -> None:
    """The plugin replaces functions while it is loaded, and no longer."""
    assert mass.get_provider_manifest(DOMAIN).tier == ProviderTier.COMMUNITY
    original = _server_functions()

    step = await mass.config.setup_provider(DOMAIN)
    assert step.result is not None
    instance_id = step.result["instance_id"]
    provider = mass.get_provider(instance_id)
    assert provider is not None
    assert provider.available
    assert all(new is not old for new, old in zip(_server_functions(), original, strict=True))

    await mass.unload_provider(instance_id)
    assert _server_functions() == original


async def test_it_leaves_a_server_it_does_not_know_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another version of the Sendspin code does not get the functions of this one."""
    monkeypatch.setattr(versions, "_SUPPORTED", {})
    original = _server_functions()
    unknown = cast("Any", SimpleNamespace(version="9.9.9"))
    with pytest.raises(SetupFailedError, match=r"9\.9\.9"):
        await smooth_fades.setup(unknown, cast("Any", None), cast("Any", None))
    assert _server_functions() == original
