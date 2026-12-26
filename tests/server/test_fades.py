"""Tests of the fades, with the playback of the Sendspin provider."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aiosendspin.server.push_stream import MAIN_CHANNEL
from music_assistant_models.enums import CrossfadeMode, MediaType
from music_assistant_models.errors import MediaNotFoundError
from tests.providers.sendspin.test_announcement_mix import _MixHarness
from tests.providers.sendspin.test_dsp_channel_alignment import LEADER_ID, SAMPLE_RATE
from tests.providers.sendspin.test_per_track_playback import (
    _CHUNK_DURATION_US,
    _PCM_FORMAT,
    _T0,
    _FakePushStream,
    _next_item_in,
    _player,
    _real_sleep,
    _session,
)

from music_assistant.models.player import PlayerMedia
from music_assistant.providers.sendspin.playback import SendspinPlaybackSession
from smooth_fades import versions
from smooth_fades.fades import LENGTHS, crossfade_pcm, ramp_pcm, take_reported_volume, volume_set
from smooth_fades.hooks import install, uninstall

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

_FADE_CHUNKS = LENGTHS.skip_us // _CHUNK_DURATION_US
_OLD_LEVEL = 0.5
_NEW_LEVEL = 0.25


class _RecordingPushStream(_FakePushStream):
    """Keeps the level of each committed chunk by the time it plays, also after a cut."""

    def __init__(self) -> None:
        super().__init__()
        self.plays: dict[int, float] = {}
        self._pcm = b""

    def prepare_audio(self, _pcm: bytes, audio_format: Any, **kwargs: Any) -> None:
        super().prepare_audio(_pcm, audio_format, **kwargs)
        self._pcm = _pcm

    async def commit_audio(self) -> int:
        start_us = await super().commit_audio()
        # the listener is still at the start of what was sent
        self.now = _T0 + 100_000
        self.plays[start_us] = float(np.frombuffer(self._pcm, dtype="<f4").mean())
        return start_us

    async def clear_from(self, timestamp_us: int) -> bool:
        if kept := await super().clear_from(timestamp_us):
            self.plays = {at: level for at, level in self.plays.items() if at < timestamp_us}
        return kept


@pytest.fixture(autouse=True)
def _plugin() -> Iterator[None]:
    """Run each test with the plugin in place."""
    version = versions.find_version()
    assert version is not None
    install(version)
    yield
    uninstall()


async def _level(level: float, count: int) -> AsyncIterator[bytes]:
    frames = round(_CHUNK_DURATION_US / 1_000_000 * _PCM_FORMAT.sample_rate) * 2
    for _ in range(count):
        yield np.full(frames, level, dtype="<f4").tobytes()


def _track(item_id: str) -> PlayerMedia:
    return PlayerMedia(
        uri=f"library://track/{item_id}",
        media_type=MediaType.TRACK,
        source_id="queue",
        queue_item_id=item_id,
    )


async def _playing(
    monkeypatch: pytest.MonkeyPatch, *, second: Any = None
) -> tuple[SendspinPlaybackSession, _RecordingPushStream, MagicMock, asyncio.Task[None]]:
    """Start a long item, sent well ahead of what plays, with another one after it."""
    player = _player()
    player.flow_mode = False
    player._attr_current_media = first = _track("item-1")
    player.mass.player_queues.get_next_item.side_effect = _next_item_in(["item-1", "item-2"])
    player.mass.streams.get_crossfade_mode.return_value = CrossfadeMode.STANDARD_CROSSFADE
    player.mass.streams.audio.fade_into_pending.return_value = False
    streams = {
        "item-1": lambda: _level(_OLD_LEVEL, 10_000),
        "item-2": second or (lambda: _level(_NEW_LEVEL, 100)),
    }
    player.mass.streams.get_stream.side_effect = lambda media, *_args: streams[
        media.queue_item_id
    ]()
    session, _ = _session(monkeypatch, player)
    push_stream = _RecordingPushStream()
    push_stream.hold_commits_after = 100
    monkeypatch.setattr(session, "_create_push_stream", lambda: push_stream)

    async def _sleep(delay: float) -> None:
        push_stream.now += round(delay * 1_000_000)
        await _real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _sleep)
    monkeypatch.setattr(SendspinPlaybackSession, "_wait_for_buffer_drain", AsyncMock())
    await session.start(first)
    playback = session.playback_task
    assert playback is not None
    while len(push_stream.plays) < 100:
        await asyncio.sleep(0)
    return session, push_stream, player, playback


async def test_the_next_item_fades_in_over_the_playing_one_without_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skip keeps the audio before the cut and mixes the two items after it."""
    session, push_stream, player, playback = await _playing(monkeypatch)
    player._attr_current_media = skipped_to = _track("item-2")
    push_stream.commits_released.set()

    assert await asyncio.wait_for(session.crossfade_to(skipped_to), timeout=5)
    await asyncio.wait_for(playback, timeout=5)

    assert len(push_stream.cleared_from) == 1
    cut_us = push_stream.cleared_from[0]
    # it starts within a second of the skip
    assert _T0 + 100_000 < cut_us <= _T0 + 1_100_000
    times = sorted(push_stream.plays)
    # every moment has audio, once
    assert times == list(range(_T0, times[-1] + 1, _CHUNK_DURATION_US))
    before = [level for at, level in push_stream.plays.items() if at < cut_us]
    assert before == pytest.approx([_OLD_LEVEL] * len(before))
    after = [push_stream.plays[at] for at in times if at >= cut_us]
    # the whole item plays, from its very start
    assert len(after) == 100
    assert after[0] == pytest.approx(_OLD_LEVEL, abs=0.02)
    assert after[_FADE_CHUNKS // 2] == pytest.approx((_OLD_LEVEL + _NEW_LEVEL) * 0.707, abs=0.02)
    assert after[_FADE_CHUNKS - 1] == pytest.approx(_NEW_LEVEL, abs=0.02)
    assert after[_FADE_CHUNKS:] == pytest.approx([_NEW_LEVEL] * (100 - _FADE_CHUNKS))
    assert player.mass.streams.get_stream.call_count == 2


async def test_a_stream_the_skip_itself_ended_still_fades(monkeypatch: pytest.MonkeyPatch) -> None:
    """The queue ends the stream of the playing item before it has the player play the other."""
    session, push_stream, player, _ = await _playing(monkeypatch)
    queue_data = player.mass.player_queues.queue_data_or_none.return_value
    session._queue_session_id = "old"
    queue_data.session_id = "old"
    assert not session._awaits_item()
    queue_data.session_id = "new"
    assert session._awaits_item()
    # a stop leaves nothing to fade into
    queue_data.session_id = None
    assert not session._awaits_item()
    queue_data.session_id = "new"
    player.mass.streams.get_crossfade_mode.return_value = CrossfadeMode.DISABLED
    # a seek fades without a crossfade too
    assert session._awaits_item()
    monkeypatch.setattr(LENGTHS, "seek_us", 0)
    assert not session._awaits_item()
    push_stream.commits_released.set()
    await session.cancel("test")


async def test_an_item_that_does_not_load_starts_without_a_fade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller restarts playback when the audio of the item cannot be opened."""

    async def _fails() -> AsyncIterator[bytes]:
        raise MediaNotFoundError("gone")
        yield b""  # type: ignore[unreachable]

    session, push_stream, _, playback = await _playing(monkeypatch, second=_fails)

    assert not await asyncio.wait_for(session.crossfade_to(_track("item-2")), timeout=5)
    assert push_stream.cleared_from == []
    push_stream.commits_released.set()
    await session.cancel("test")
    assert playback.done()


async def test_a_stop_while_the_item_loads_ends_the_fade(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop, or another skip, does not wait for the item the fade was for."""
    closed = asyncio.Event()

    async def _never_loads() -> AsyncIterator[bytes]:
        try:
            await asyncio.Event().wait()
            yield b""
        finally:
            closed.set()

    session, _, _, playback = await _playing(monkeypatch, second=_never_loads)
    fade = asyncio.create_task(session.crossfade_to(_track("item-2")))
    for _ in range(10):
        await asyncio.sleep(0)
    # another skip meanwhile takes the restart
    assert not await session.crossfade_to(_track("item-3"))
    await asyncio.wait_for(session.cancel("stop"), timeout=5)

    assert not await asyncio.wait_for(fade, timeout=5)
    assert closed.is_set()
    assert playback.done()


@pytest.mark.parametrize(
    "reason", ["crossfade off", "skip fade off", "same item, seek fade off", "flow", "radio"]
)
async def test_what_does_not_fade_restarts(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """A skip cuts as before where the listener did not ask for a crossfade, or none can be."""
    session, _, player, _ = await _playing(monkeypatch)
    media = _track("item-1" if reason.startswith("same item") else "item-2")
    if reason.startswith("same item"):
        monkeypatch.setattr(LENGTHS, "seek_us", 0)
    if reason == "skip fade off":
        monkeypatch.setattr(LENGTHS, "skip_us", 0)
    elif reason == "crossfade off":
        player.mass.streams.get_crossfade_mode.return_value = CrossfadeMode.DISABLED
    elif reason == "flow":
        player.flow_mode = True
    elif reason == "radio":
        media.media_type = MediaType.RADIO

    assert not await session.crossfade_to(media)
    assert session._producer_task is not None
    assert not session._producer_task.done()
    await session.cancel("test")


def test_a_fade_ends_before_the_audio_the_next_item_is_mixed_into() -> None:
    """The old item fades out before the end that has the item after it in it."""
    player = _player()
    player.mass.config.get_raw_core_config_value.return_value = 8
    player.mass.streams.get_crossfade_mode.return_value = CrossfadeMode.STANDARD_CROSSFADE
    session = SendspinPlaybackSession(player)
    session._queue_id = "queue"
    session._item_starts = [(0, _track("item-1")), (20_000_000, _track("item-2"))]

    assert session._crossfade_end_us(5_000_000, 4_000_000) == 9_000_000
    assert session._crossfade_end_us(18_000_000, 4_000_000) == 20_000_000
    session._faded_in_offsets = {20_000_000}
    assert session._crossfade_end_us(10_000_000, 4_000_000) == 12_000_000
    assert session._crossfade_end_us(18_000_000, 4_000_000) == 18_000_000


def test_a_fade_without_audio_to_leave_starts_the_item_as_it_is() -> None:
    """Nothing is lost of an item whose fade has no audio to fade out."""
    head = np.full(8, 0.25, dtype="<f4").tobytes()
    assert crossfade_pcm(b"", head, _PCM_FORMAT) == head


@pytest.mark.parametrize("with_dsp", [False, True])
async def test_a_real_push_stream_gets_one_unbroken_fade(
    monkeypatch: pytest.MonkeyPatch, with_dsp: bool
) -> None:
    """Every sample around and in the fade is where it belongs, also after a member's DSP."""
    harness = _MixHarness(monkeypatch, {LEADER_ID} if with_dsp else None)
    channel = harness.dsp_channel or MAIN_CHANNEL
    session = harness.session
    monkeypatch.setattr(session, "_crossfade_us_to", lambda _media: 4_000_000)
    try:
        await harness.start()
        await harness.commit(60)
        _, before = harness.timeline(channel)
        cast("MagicMock", session.player).mass.streams.get_stream.side_effect = lambda *_args: (
            _level(_NEW_LEVEL, 10_000)
        )

        skip = asyncio.create_task(session.crossfade_to(_track("item-2")))
        await harness.commit(60)

        assert await asyncio.wait_for(skip, timeout=1)
        # also checks that nothing is missing or sent twice
        _, after = harness.timeline(channel)
        cut_us = harness.session._item_starts[-1][0]
        start = cut_us * SAMPLE_RATE // 1_000_000
        assert 300_000 <= cut_us <= 1_300_000
        np.testing.assert_array_equal(after[:start], before[:start])
        frames = 4 * SAMPLE_RATE
        angle = np.linspace(0, np.pi / 2, frames, dtype=np.float32)
        np.testing.assert_allclose(
            after[start : start + frames],
            before[start : start + frames] * np.cos(angle) + _NEW_LEVEL * np.sin(angle),
            atol=1e-5,
        )
        np.testing.assert_array_equal(after[start + frames :], _NEW_LEVEL)
        assert len(after) > start + frames
    finally:
        await harness.close()


async def test_a_seek_fades_briefly_into_the_same_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving within a song overlaps the two positions, also when crossfade is off."""
    session, push_stream, player, playback = await _playing(monkeypatch)
    player.mass.streams.get_crossfade_mode.return_value = CrossfadeMode.DISABLED
    player.mass.streams.get_stream.side_effect = lambda *_args: _level(_NEW_LEVEL, 100)
    player.mass.player_queues.get_next_item.side_effect = lambda *_args: None
    player._attr_current_media = moved = _track("item-1")
    push_stream.commits_released.set()

    assert await asyncio.wait_for(session.crossfade_to(moved), timeout=5)
    for _ in range(300):
        await _real_sleep(0)
    cut_us = push_stream.cleared_from[0]
    after = [push_stream.plays[at] for at in sorted(push_stream.plays) if at >= cut_us]
    assert after[0] == pytest.approx(_OLD_LEVEL, abs=0.05)
    assert after[5:20] == pytest.approx([_NEW_LEVEL] * 15)
    await session.cancel("test")
    assert playback.done()


async def test_a_pause_fades_out_before_it_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    """What was sent ahead gives way to a fade out followed by silence."""
    session, push_stream, _, playback = await _playing(monkeypatch)
    push_stream.commits_released.set()

    await asyncio.wait_for(session.fade_out(), timeout=5)

    cut_us = push_stream.cleared_from[0]
    for _ in range(300):
        await _real_sleep(0)
    times = sorted(push_stream.plays)
    assert times == list(range(_T0, times[-1] + 1, _CHUNK_DURATION_US))
    after = [push_stream.plays[at] for at in times if at >= cut_us]
    assert after[0] == pytest.approx(_OLD_LEVEL, abs=0.02)
    assert after[:10] == sorted(after[:10], reverse=True)
    assert after[10:] == pytest.approx([0.0] * len(after[10:]))
    # nothing fades from here, so what plays next restarts
    assert not await session.crossfade_to(_track("item-2"))
    await session.cancel("test")
    assert playback.done()


async def test_a_stop_during_the_fade_out_ends_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop or another item does not wait for the fade."""
    session, _, _, playback = await _playing(monkeypatch)
    fade = asyncio.create_task(session.fade_out())
    for _ in range(3):
        await _real_sleep(0)
    # a second pause does not wait either
    await asyncio.wait_for(session.fade_out(), timeout=1)
    await asyncio.wait_for(session.cancel("stop"), timeout=5)
    await asyncio.wait_for(fade, timeout=5)
    assert playback.done()
    assert session._pause_fade is None


async def test_only_a_start_from_silence_fades_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first item rises to its level once, the one after it starts as it is."""
    session, _ = _session(monkeypatch, _player())
    pcm = np.full(2 * 48_000, 0.5, dtype="<f4").tobytes()
    ramped = np.frombuffer(ramp_pcm(pcm, _PCM_FORMAT, 0, 24_000, fade_in=True), dtype="<f4")
    assert ramped[0] == 0
    assert ramped[24_000] == pytest.approx(0.5 * 0.7071, abs=0.001)
    assert ramped[48_000:] == pytest.approx(0.5)
    assert session._start_fade_us == 0


class _VolumePlayer:
    """The part of a player that the volume goes through."""

    def __init__(self, level: int, playing: bool = True) -> None:
        self._attr_volume_level = level
        self._attr_volume_muted = False
        self._player_playing = playing
        self._volume_ramp = self._volume_target = self._volume_sent = None
        self.sent: list[int] = []


async def _send(player: _VolumePlayer, level: int) -> None:
    player.sent.append(level)


async def test_the_volume_rises_in_steps_and_drops_at_once() -> None:
    """A new level takes over from a rise that still runs."""
    player: Any = _VolumePlayer(20)
    await volume_set(player, 50, _send)
    ramp = player._volume_ramp
    await asyncio.sleep(0.4)
    assert player.sent == [25, 30, 35, 40, 45, 50]
    # the levels on the way are not shown
    shown: list[int] = []
    take_reported_volume(player, 30, False, lambda _p, level, _m: shown.append(level))
    assert shown == [50]
    ramp.cancel()

    player = _VolumePlayer(20)
    await volume_set(player, 80, _send)
    await asyncio.sleep(0.07)
    await volume_set(player, 10, _send)
    await asyncio.sleep(0.2)
    assert player.sent == [30, 40, 10]
    assert player._volume_target is None

    player = _VolumePlayer(20, playing=False)
    await volume_set(player, 80, _send)
    assert player.sent == [80]


async def test_new_media_fades_over_what_plays_and_is_not_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cancel and start of play_media become a fade, for the item it was for only."""
    session, push_stream, player, playback = await _playing(monkeypatch)
    player._play_generation = 1
    player._attr_current_media = skipped_to = _track("item-2")
    push_stream.commits_released.set()

    await asyncio.wait_for(session.cancel("new media requested", keep_stream=True), timeout=5)
    await session.start(skipped_to)
    assert session.playback_task is playback
    with pytest.raises(RuntimeError, match="already active"):
        await session.start(skipped_to)
    await asyncio.wait_for(playback, timeout=5)


async def test_a_skip_that_was_overtaken_cancels_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """What a later skip started plays on when the fade of the one before it falls through."""
    session, _, player, playback = await _playing(monkeypatch)
    player._play_generation = 1
    player._attr_current_media = _track("item-2")

    async def _overtaken(_media: PlayerMedia) -> bool:
        player._play_generation = 2
        return False

    monkeypatch.setattr(session, "crossfade_to", _overtaken)
    await session.cancel("new media requested", keep_stream=True)
    assert session.playback_task is playback
    assert not playback.done()
    await session.cancel("test")
