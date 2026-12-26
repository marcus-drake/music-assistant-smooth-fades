"""
The fades: how long they are, how they sound, and when one is possible.

The functions that take ``self`` become methods of the playback session or the player of the
Sendspin provider, see hooks.py. The playback loop that carries them out differs per version of the
server and is in versions/.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from music_assistant_models.enums import CrossfadeMode, MediaType, PlaybackState
from music_assistant_models.errors import MusicAssistantError

from music_assistant.constants import PlaybackMethod
from music_assistant.controllers.streams.audio_processing import get_media_session_id
from music_assistant.controllers.streams.constants import get_standard_crossfade_duration
from music_assistant.helpers.audio import iter_pcm_slices
from music_assistant.providers.sendspin import playback

if TYPE_CHECKING:
    from aiosendspin.server.push_stream import PushStream
    from music_assistant_models.media_items.audio_format import AudioFormat

    from music_assistant.models.player import PlayerMedia
    from music_assistant.providers.sendspin.playback import SendspinPlaybackSession
    from music_assistant.providers.sendspin.player import SendspinPlayer


@dataclass(slots=True)
class Lengths:
    """The length of each fade, which the options of the plugin set. 0 turns one off."""

    # the longest crossfade into another item
    skip_us: int = 3_000_000
    # the crossfade between two positions of the same item
    seek_us: int = 500_000
    # the fade out of what plays
    pause_us: int = 1_000_000
    # the fade in of what starts while nothing plays
    start_us: int = 2_000_000
    # how long the volume takes to rise
    volume_s: float = 0.3


LENGTHS = Lengths()

# Drops the audio that was sent, from as soon as the players can take other audio. Takes how much of
# it the fade out needs, and returns that, when it plays and where that is in the session audio.
type CutPlaying = Callable[[int], Awaitable[tuple[bytes, int, int] | None]]

# How often the volume is sent while it rises.
_VOLUME_STEP_S = 0.05
# How long after a rise the player may still report a level from on the way.
_VOLUME_REPORT_S = 1.0
# Silence after a fade out: what the DSP of a member holds back is then not part of the fade.
_PAUSE_SILENCE_US = 2_000_000
# How long the pause may take to reach a playback that faded out.
_PAUSE_HOLD_S = 15
# How long the audio of an item may take to arrive before it starts without a crossfade.
_CROSSFADE_LOAD_TIMEOUT_S = 10
# How long a playback stays open for a crossfade once the queue moved on to another item, which first
# loads that item and only then has the player play it.
CROSSFADE_HOLD_S = 15
# How far past the earliest possible moment what plays may be cut for a fade.
CUT_MAX_WAIT_US = 1_000_000
# A smart fade into the next item can start this long before that item does.
_SMART_FADE_MAX_US = 45_000_000
# What starts as it is, also while nothing plays.
NO_START_FADE = (MediaType.ANNOUNCEMENT, MediaType.SOUND_EFFECT, MediaType.AUDIO_SOURCE)


@dataclass(slots=True)
class Crossfade:
    """A crossfade from the middle of the playing item into another one, or into itself."""

    media: PlayerMedia
    duration_us: int
    # False when only a restart plays the item
    done: asyncio.Future[bool]
    # the audio of the item with the fade mixed in, once the fade is placed
    stream: AsyncGenerator[bytes] | None = None


@dataclass(slots=True)
class PauseFade:
    """A fade out of the playing item, after which nothing is heard until the pause."""

    # the server-clock time it ends at, or None when the pause has to cut
    done: asyncio.Future[int | None]


def ramp_pcm(
    pcm: bytes, pcm_format: AudioFormat, start_frame: int, frames: int, *, fade_in: bool
) -> bytes:
    """
    Fade audio in or out.

    :param pcm: The audio, as 32-bit float PCM.
    :param pcm_format: The format of the audio.
    :param start_frame: Where in the fade the audio starts.
    :param frames: The length of the whole fade.
    :param fade_in: Whether it fades in rather than out.
    """
    samples = np.frombuffer(pcm, dtype="<f4").reshape(-1, pcm_format.channels)
    position = np.arange(start_frame, start_frame + len(samples), dtype=np.float32)
    angle = np.clip(position / max(1, frames), 0.0, 1.0)[:, np.newaxis] * (np.pi / 2)
    faded: bytes = (samples * (np.sin(angle) if fade_in else np.cos(angle))).astype("<f4").tobytes()
    return faded


def crossfade_pcm(tail: bytes, head: bytes, pcm_format: AudioFormat) -> bytes:
    """
    Return the start of an item with the audio it takes over from faded out over it.

    :param tail: The audio that fades out, as 32-bit float PCM. Its length sets that of the
        fade, unless the head is shorter.
    :param head: The start of the item that fades in, in the same format.
    :param pcm_format: The format of both.
    """
    channels = pcm_format.channels
    frames = min(len(tail), len(head)) // (4 * channels)
    if not frames:
        return head
    size = frames * 4 * channels
    # equal power, so two unrelated tracks do not dip in the middle
    angle = np.linspace(0.0, np.pi / 2, frames, dtype=np.float32)[:, np.newaxis]
    outgoing = np.frombuffer(tail[:size], dtype="<f4").reshape(-1, channels)
    incoming = np.frombuffer(head[:size], dtype="<f4").reshape(-1, channels)
    mixed = np.clip(outgoing * np.cos(angle) + incoming * np.sin(angle), -1.0, 1.0)
    faded: bytes = mixed.astype("<f4").tobytes()
    return faded + head[size:]


async def prepend_pcm(pcm: bytes, stream: AsyncGenerator[bytes]) -> AsyncGenerator[bytes]:
    """Yield audio, then the rest of the stream it was taken from, and close that."""
    try:
        yield pcm
        async for chunk in stream:
            yield chunk
    finally:
        await stream.aclose()


async def crossfade_to(self: SendspinPlaybackSession, media: PlayerMedia) -> bool:
    """
    Fade from the middle of the playing item into another one, without a gap.

    What plays now plays on until the audio of the other item is there.

    :param media: The item to play instead of the playing one and all after it.
    :return: False when only a restart plays the item.
    """
    task = self._producer_task
    if (
        task is None
        or task.done()
        or not self.plays_audio
        or self._crossfade is not None
        or self._pause_fade is not None
        or self._replacement is not None
        or self._announcement is not None
        or not (duration_us := self._crossfade_us_to(media))
    ):
        return False
    crossfade = self._crossfade = Crossfade(
        media, duration_us, asyncio.get_running_loop().create_future()
    )
    task.cancel()
    return await asyncio.shield(crossfade.done)


async def place_crossfade(
    self: SendspinPlaybackSession, crossfade: Crossfade, cut_playing: CutPlaying
) -> bool:
    """
    Cut the audio that was sent and mix the start of another item into what it leaves.

    :param crossfade: The fade to place.
    :param cut_playing: Drops the audio that was sent.
    :return: False when the item has to start without a fade.
    """
    # the queue hands over the item after this one once this one loads
    self._next_media = None
    self._next_media_ready.clear()
    self._queue_id = crossfade.media.source_id
    self._queue_session_id = get_media_session_id(crossfade.media)
    # the audio that was sent and queued plays on meanwhile
    if (opened := await _open_item(self, crossfade.media, crossfade.duration_us)) is None:
        return False
    head, stream = opened
    placed = False
    try:
        if (cut := await cut_playing(crossfade.duration_us)) is None:
            return False
        tail = cut[0]
        # in a thread, since the event loop plays the audio of all players
        faded = await asyncio.to_thread(crossfade_pcm, tail, head, self._pcm_format)
        crossfade.stream = prepend_pcm(faded, stream)
        placed = True
        self.player.logger.debug(
            "Fading into %s over %.1fs",
            crossfade.media.uri,
            self._duration_us(tail, self._pcm_format) / 1_000_000,
        )
        return True
    finally:
        if not placed:
            await stream.aclose()


async def _open_item(
    self: SendspinPlaybackSession, media: PlayerMedia, duration_us: int
) -> tuple[bytes, AsyncGenerator[bytes]] | None:
    """Open the audio of an item and read what the fade into it takes."""
    stream: AsyncGenerator[bytes] | None = None
    needed = self._pcm_size(duration_us)
    head: list[bytes] = []
    size = 0
    opened = False
    try:
        async with asyncio.timeout(_CROSSFADE_LOAD_TIMEOUT_S):
            await self._load_item_streamdetails(media)
            if (streamdetails := self._get_item_streamdetails(media)) is not None:
                streamdetails.fade_in = False
            stream = self.player.mass.streams.get_stream(
                media, self._pcm_format, self.player.protocol_id
            )
            async for chunk in stream:
                head.append(chunk)
                size += len(chunk)
                if size >= needed:
                    break
        opened = size > 0
    except (MusicAssistantError, TimeoutError) as err:
        self.player.logger.debug("Not fading into %s: %r", media.uri, err)
    finally:
        if not opened and stream is not None:
            await stream.aclose()
    return (b"".join(head), stream) if opened and stream is not None else None


async def produce_pause_fade(
    self: SendspinPlaybackSession,
    pause_fade: PauseFade,
    push_stream: PushStream,
    cut_playing: CutPlaying,
    queue_pcm: Callable[[bytes], Awaitable[None]],
) -> None:
    """
    Replace the audio that was sent with a fade out, and wait for the pause.

    :param pause_fade: The fade to place.
    :param push_stream: The stream that plays.
    :param cut_playing: Drops the audio that was sent.
    :param queue_pcm: Sends audio after what is left.
    """
    end_us: int | None = None
    try:
        if (cut := await cut_playing(LENGTHS.pause_us)) is not None and cut[0]:
            tail, cut_us, _ = cut
            frame_size = 4 * self._pcm_format.channels
            faded = await asyncio.to_thread(
                ramp_pcm, tail, self._pcm_format, 0, len(tail) // frame_size, fade_in=False
            )
            duration_us = self._duration_us(faded, self._pcm_format)
            silence = self._silence_for_duration_us(_PAUSE_SILENCE_US)
            for pcm in iter_pcm_slices(
                faded + silence,
                self._pcm_format,
                target_duration_ms=playback._PRODUCER_SLICE_US // 1000,
            ):
                await queue_pcm(pcm)
            end_us = cut_us + duration_us
            self.player.logger.debug(
                "Fading out for a pause over %.1fs, starting in %.1fs",
                duration_us / 1_000_000,
                (cut_us - push_stream.now_us()) / 1_000_000,
            )
    finally:
        if not pause_fade.done.done():
            pause_fade.done.set_result(end_us)
    await asyncio.sleep(_PAUSE_HOLD_S)


async def end(self: SendspinPlaybackSession) -> None:
    """Let go of the fades of a playback that ends, and of who waits for them."""
    if (pause_fade := self._pause_fade) is not None:
        self._pause_fade = None
        if not pause_fade.done.done():
            pause_fade.done.set_result(None)
    if (crossfade := self._crossfade) is not None:
        self._crossfade = None
        if crossfade.stream is not None:
            with suppress(Exception):
                await crossfade.stream.aclose()
        if not crossfade.done.done():
            crossfade.done.set_result(False)


async def fade_out(self: SendspinPlaybackSession) -> None:
    """Fade out what plays and return once that was heard, or right away when it cannot."""
    task = self._producer_task
    if (
        not LENGTHS.pause_us
        or task is None
        or task.done()
        or not self.plays_audio
        or self._crossfade is not None
        or self._pause_fade is not None
        or self._replacement is not None
        or self._announcement is not None
        or (push_stream := self._push_stream) is None
    ):
        return
    pause_fade = self._pause_fade = PauseFade(asyncio.get_running_loop().create_future())
    task.cancel()
    # the pause shows right away, and a play meanwhile takes over from the fade
    self.player._attr_playback_state = PlaybackState.IDLE
    self.player.update_state()
    end_us = await asyncio.shield(pause_fade.done)
    playback_task = self.playback_task
    while (
        end_us is not None
        and self._pause_fade is pause_fade
        and playback_task is not None
        and not playback_task.done()
        and (remaining_us := end_us - push_stream.now_us()) > 0
    ):
        # in steps, since a stop or another item can end the playback meanwhile
        await asyncio.sleep(min(remaining_us, 100_000) / 1_000_000)


def crossfade_us_to(self: SendspinPlaybackSession, media: PlayerMedia) -> int:
    """
    Return how long the playing item fades into the one the queue is moved to, 0 for a cut.

    :param media: The item the queue is moved to, which can be another position of the same.
    """
    mass = self.player.mass
    if (
        not media.source_id
        or not media.queue_item_id
        or self.player.flow_mode
        or PlaybackMethod.PLAYER_QUEUE not in self.player.playback_methods
        or (queue := mass.player_queues.get(media.source_id)) is None
        or (push_stream := self._push_stream) is None
        or (anchor_us := self._timeline_start_us) is None
        or media.media_type != MediaType.TRACK
    ):
        return 0
    _, playing = self._playing_item(anchor_us, push_stream.now_us())
    if playing is None or playing.media_type != MediaType.TRACK:
        return 0
    if playing.queue_item_id == media.queue_item_id:
        return LENGTHS.seek_us
    if mass.streams.get_crossfade_mode(queue) == CrossfadeMode.DISABLED:
        return 0
    return LENGTHS.skip_us


def awaits_item(self: SendspinPlaybackSession) -> bool:
    """Return whether the queue moved on to another item that the player is yet to play."""
    mass = self.player.mass
    if (
        self._queue_id is None
        or self._queue_session_id is None
        or (queue := mass.player_queues.get(self._queue_id)) is None
        or (queue_data := mass.player_queues.queue_data_or_none(self._queue_id)) is None
    ):
        return False
    return (
        # a queue that stopped has no session
        queue_data.session_id is not None
        and queue_data.session_id != self._queue_session_id
        and not self.player.flow_mode
        # a seek fades also when crossfade is off for the player
        and (
            LENGTHS.seek_us > 0
            or (
                LENGTHS.skip_us > 0
                and mass.streams.get_crossfade_mode(queue) != CrossfadeMode.DISABLED
            )
        )
    )


def crossfade_end_us(self: SendspinPlaybackSession, cut_offset_us: int, duration_us: int) -> int:
    """
    Return where in the session audio a fade out of the item playing at a cut has to end.

    :param cut_offset_us: Where the cut is in the session audio.
    :param duration_us: How long the fade is at most.
    """
    end_us = cut_offset_us + duration_us
    next_us = next((o for o, _ in self._item_starts if o > cut_offset_us), None)
    if next_us is None:
        return end_us
    if next_us in self._faded_in_offsets:
        # the end of the item has the item after it mixed in, which is not to be heard
        mass = self.player.mass
        queue = mass.player_queues.get(self._queue_id) if self._queue_id else None
        smart = queue is not None and (
            mass.streams.get_crossfade_mode(queue) == CrossfadeMode.SMART_CROSSFADE
        )
        next_us -= (
            _SMART_FADE_MAX_US if smart else get_standard_crossfade_duration(mass) * 1_000_000
        )
    return max(cut_offset_us, min(end_us, next_us))


def pcm_size(self: SendspinPlaybackSession, duration_us: int) -> int:
    """Return the frame-aligned size of audio in the current session format."""
    frame_size = max(1, int(self._pcm_format.bit_depth // 8)) * int(self._pcm_format.channels)
    return round(duration_us * int(self._pcm_format.sample_rate) / 1_000_000) * frame_size


async def cancel_for_new_media(
    self: SendspinPlaybackSession, original: Callable[[], Awaitable[None]]
) -> None:
    """
    Fade into the item the player is to play next, or cancel what plays when it cannot.

    :param original: The server's own cancel.
    """
    player = self.player
    generation = player._play_generation
    media = player._attr_current_media
    self._faded_into = None
    if media is not None and await self.crossfade_to(media):
        self._faded_into = media
        return
    if generation != player._play_generation:
        # stopped, replaced or regrouped meanwhile: what plays now is not ours to cancel
        return
    # what starts while nothing plays, or while that fades out for a pause, fades in
    starts = self.playback_task is None or self.playback_task.done() or self._pause_fade is not None
    self._start_fade_us = LENGTHS.start_us if starts else 0
    await original()


async def hold(self: SendspinPlayer, original: Callable[[SendspinPlayer], Awaitable[None]]) -> None:
    """
    Fade out, then silence the player as the server does for a pause.

    :param original: The server's own function.
    """
    generation = self._play_generation
    # a second pause meanwhile finds a fade that runs already, and cuts it short
    await self.playback_session.fade_out()
    if generation == self._play_generation:
        await original(self)


async def volume_set(
    self: SendspinPlayer,
    volume_level: int,
    original: Callable[[SendspinPlayer, int], Awaitable[None]],
) -> None:
    """
    Raise the volume in small steps while something plays; lower it at once.

    :param volume_level: The level to end at.
    :param original: The server's own function.
    """
    if self._volume_ramp is not None:
        # the next step goes on from the level the last one was sent
        self._volume_ramp.cancel()
        self._volume_ramp = None
        level = self._volume_sent
    else:
        level = self._attr_volume_level
    if (
        not LENGTHS.volume_s
        or level is None
        or volume_level <= level + 1
        or self._attr_volume_muted
        or not self._player_playing
    ):
        self._volume_target = None
        await original(self, volume_level)
        return
    start = level
    self._volume_target = volume_level
    self._volume_sent = start

    async def _ramp() -> None:
        steps = max(1, round(LENGTHS.volume_s / _VOLUME_STEP_S))
        for step in range(1, steps + 1):
            level = round(start + (volume_level - start) * step / steps)
            if level != self._volume_sent:
                self._volume_sent = level
                await original(self, level)
            if step < steps:
                await asyncio.sleep(_VOLUME_STEP_S)
        self._volume_ramp = None
        await asyncio.sleep(_VOLUME_REPORT_S)
        if self._volume_target == volume_level and self._volume_ramp is None:
            self._volume_target = None

    self._volume_ramp = asyncio.create_task(_ramp())


def take_reported_volume(
    self: SendspinPlayer,
    volume: int,
    muted: bool,
    original: Callable[[SendspinPlayer, int, bool], None],
) -> None:
    """
    Show the level the volume rises to, not the ones on the way.

    :param volume: The level the player reported.
    :param muted: Whether it reported to be muted.
    :param original: The server's own function.
    """
    original(self, volume if self._volume_target is None else self._volume_target, muted)
