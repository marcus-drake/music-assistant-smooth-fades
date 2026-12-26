"""Puts the fades in place of functions of the Sendspin provider, and takes them away again."""

from __future__ import annotations

from typing import TYPE_CHECKING

from music_assistant.providers.sendspin.playback import SendspinPlaybackSession
from music_assistant.providers.sendspin.player import SendspinPlayer

from . import fades

if TYPE_CHECKING:
    from types import ModuleType

    from music_assistant.models.player import PlayerMedia

_SERVER_RUN_PLAYBACK = SendspinPlaybackSession._run_playback
_SERVER_CANCEL = SendspinPlaybackSession.cancel
_SERVER_START = SendspinPlaybackSession.start
_SERVER_HOLD = SendspinPlayer.hold
_SERVER_VOLUME_SET = SendspinPlayer.volume_set
_SERVER_TAKE_REPORTED_VOLUME = SendspinPlayer._take_reported_volume


def install(version: ModuleType) -> None:
    """
    Put the fades in place.

    :param version: The module of versions/ that was made for this server.
    """

    async def _run_playback(self: SendspinPlaybackSession, media: PlayerMedia) -> None:
        self._can_fade = True
        try:
            await version._run_playback(self, media)
        finally:
            # a later playback can be one of the server's own loop
            self._can_fade = False

    session = SendspinPlaybackSession
    session._crossfade = None
    session._pause_fade = None
    session._start_fade_us = 0
    session._faded_into = None
    session._can_fade = False
    session._crossfade_us_to = fades.crossfade_us_to
    session._awaits_item = fades.awaits_item
    session._crossfade_end_us = fades.crossfade_end_us
    session._pcm_size = fades.pcm_size
    session.crossfade_to = _crossfade_to
    session.fade_out = _fade_out
    session.cancel = _cancel
    session.start = _start
    session._run_playback = _run_playback

    player = SendspinPlayer
    player._volume_ramp = None
    player._volume_target = None
    player._volume_sent = None
    player.hold = _hold
    player.volume_set = _volume_set
    player._take_reported_volume = _take_reported_volume


def uninstall() -> None:
    """Put the server's own functions back; the helpers stay for a playback that still runs."""
    SendspinPlaybackSession._run_playback = _SERVER_RUN_PLAYBACK
    SendspinPlaybackSession.cancel = _SERVER_CANCEL
    SendspinPlaybackSession.start = _SERVER_START
    SendspinPlayer.hold = _SERVER_HOLD
    SendspinPlayer.volume_set = _SERVER_VOLUME_SET
    SendspinPlayer._take_reported_volume = _SERVER_TAKE_REPORTED_VOLUME


async def _crossfade_to(self: SendspinPlaybackSession, media: PlayerMedia) -> bool:
    # a playback that began before the plugin loaded cannot fade
    return self._can_fade and await fades.crossfade_to(self, media)


async def _fade_out(self: SendspinPlaybackSession) -> None:
    if self._can_fade:
        await fades.fade_out(self)


async def _cancel(self: SendspinPlaybackSession, reason: str, *, keep_stream: bool = False) -> None:
    async def original() -> None:
        await _SERVER_CANCEL(self, reason, keep_stream=keep_stream)

    # play_media cancels what plays with this reason, and then starts the new item
    if keep_stream and reason == "new media requested":
        await fades.cancel_for_new_media(self, original)
    else:
        await original()


async def _start(self: SendspinPlaybackSession, media: PlayerMedia, restart: bool = False) -> None:
    if self._faded_into is media:
        # it plays already, over the end of the item before it
        self._faded_into = None
        return
    await _SERVER_START(self, media, restart)


async def _hold(self: SendspinPlayer) -> None:
    await fades.hold(self, _SERVER_HOLD)


async def _volume_set(self: SendspinPlayer, volume_level: int) -> None:
    await fades.volume_set(self, volume_level, _SERVER_VOLUME_SET)


def _take_reported_volume(self: SendspinPlayer, volume: int, muted: bool) -> None:
    fades.take_reported_volume(self, volume, muted, _SERVER_TAKE_REPORTED_VOLUME)
