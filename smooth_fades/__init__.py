"""
Smooth Fades: fade the sound instead of cutting it, wherever you interrupt or start the music.

It fades when you skip, seek, pause, start and turn up the volume, each over its own length.

Music Assistant has no hook for this, so this plugin replaces a few functions of the built-in
Sendspin provider while it is loaded. They rely on the internals of that provider, so the plugin
only loads on a server whose Sendspin code it was made for, and otherwise changes nothing.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

from music_assistant_models.config_entries import ConfigEntry
from music_assistant_models.enums import ConfigEntryType
from music_assistant_models.errors import SetupFailedError

from music_assistant.models.plugin import PluginProvider

from .versions import find_version

if TYPE_CHECKING:
    from types import ModuleType

    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType

CONF_SKIP_DURATION = "skip_fade_duration"
CONF_SEEK_DURATION = "seek_fade_duration"
CONF_PAUSE_DURATION = "pause_fade_duration"
CONF_START_DURATION = "start_fade_duration"
CONF_VOLUME_DURATION = "volume_fade_duration"
# in seconds: the longest and the default; 0 turns a fade off
_DURATIONS = {
    CONF_SKIP_DURATION: (15, 3),
    CONF_SEEK_DURATION: (3, 0.5),
    CONF_PAUSE_DURATION: (10, 1),
    CONF_START_DURATION: (10, 2),
    CONF_VOLUME_DURATION: (3, 0.3),
}


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize the provider with the given configuration."""
    if (version := await asyncio.to_thread(find_version)) is None:
        msg = (
            f"Smooth Fades does not support Music Assistant {mass.version} yet. "
            "Playback works as usual, without the fades."
        )
        raise SetupFailedError(msg)
    provider = SmoothFadesProvider(mass, manifest, config, set())
    provider.version = version
    return provider


class SmoothFadesProvider(PluginProvider):
    """Lets Sendspin players fade instead of cutting the sound while this is loaded."""

    # the module of versions/ that was made for this server
    version: ModuleType

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return the options of the plugin."""
        return tuple(
            ConfigEntry(
                key=key,
                type=ConfigEntryType.FLOAT,
                range=(0, longest),
                step=0.1,
                default_value=default,
                requires_reload=False,
            )
            for key, (longest, default) in _DURATIONS.items()
        )

    async def handle_async_init(self) -> None:
        """Put the fades in place."""
        from . import hooks  # noqa: PLC0415 - needs a server that is supported

        self._apply_durations()
        hooks.install(self.version)

    async def update_config(self, config: ProviderConfig, changed_keys: set[str]) -> None:
        """Let the next fade use a changed duration, without a reload."""
        self.config = config
        self._apply_durations()

    async def unload(self, is_removed: bool = False) -> None:
        """Take the fades away again; what plays now plays on."""
        from . import hooks  # noqa: PLC0415 - needs a server that is supported

        hooks.uninstall()

    def _apply_durations(self) -> None:
        from .fades import LENGTHS  # noqa: PLC0415 - needs a server that is supported

        seconds = {
            key: float(cast("float", self.config.get_value(key, default)))
            for key, (_, default) in _DURATIONS.items()
        }
        LENGTHS.skip_us = round(seconds[CONF_SKIP_DURATION] * 1_000_000)
        LENGTHS.seek_us = round(seconds[CONF_SEEK_DURATION] * 1_000_000)
        LENGTHS.pause_us = round(seconds[CONF_PAUSE_DURATION] * 1_000_000)
        LENGTHS.start_us = round(seconds[CONF_START_DURATION] * 1_000_000)
        LENGTHS.volume_s = seconds[CONF_VOLUME_DURATION]
