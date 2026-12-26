"""
The playback of Music Assistant 2.11.0, with the fades added.

``_run_playback`` is a changed copy of the server's own function (Apache-2.0). It keeps the shape of
the original, so the two can be compared, and scripts/port.py makes the one for the next version.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from aiosendspin.server.push_stream import MAIN_CHANNEL, PushStream, StreamStoppedError
from music_assistant_models.enums import MediaType
from music_assistant_models.errors import MusicAssistantError

from music_assistant.controllers.streams.audio_processing import get_media_session_id
from music_assistant.helpers.audio import iter_pcm_slices
from music_assistant.helpers.util import import_module_in_thread
from music_assistant.models.player import PlayerMedia
from music_assistant.providers.sendspin import playback

from .. import fades

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine

    from music_assistant.controllers.streams.live_sources import AudioSourceStream
    from music_assistant.providers.sendspin.playback import SendspinPlaybackSession


@dataclass(slots=True)
class _PendingChunk(playback._PendingChunk):
    """One chunk of audio that waits to be sent."""

    # whether the players keep the format they have for the item that starts
    keeps_format: bool = False


async def _run_playback(self: SendspinPlaybackSession, media: PlayerMedia) -> None:
    """
    Run the playback pipeline for a single media session.

    Pulls PCM from the MA stream, feeds main + per-member DSP channels into the
    Sendspin push stream, and commits audio continuously. Supports dynamic group
    membership changes and late-join historical backfill while running.
    """
    # aiosendspin resamples and encodes with PyAV, which it imports lazily on first use -
    # from inside commit_audio(), on the event loop. Pull that import forward to a thread,
    # before the play timeline exists, so its cost can neither stall audio production nor
    # push the timeline into a forward rebase.
    await import_module_in_thread("av")
    push_stream: PushStream | None = None
    source_stream: AudioSourceStream | None = None
    setup_done = False
    try:
        # A line-in has no queue item, so it is opened first to learn its format.
        if media.media_type == MediaType.AUDIO_SOURCE:
            source_stream = await self.player.mass.streams.open_audio_source_stream(
                media, self.player.protocol_id
            )
        # let the Sendspin formats follow the first item's sample rate, then
        # refresh the session PCM format from the members' preferred outputs before
        # building any pipelines; member ffmpeg pipelines and pre-computed filter
        # params depend on this rate so the cache must also be cleared
        self._item_streamdetails = (
            source_stream.streamdetails
            if source_stream is not None
            else self._get_item_streamdetails(media)
        )
        self._start_mixes = self._get_start_mixes(media)
        await self._follow_session_sample_rate(
            [client.client_id for client in self.player.api.group.clients]
        )
        self._pcm_format, self._sendspin_pcm_format = self._select_session_pcm_formats()
        self._queue_id = media.source_id
        self._queue_session_id = get_media_session_id(media)
        self._pipeline_config_cache.clear()
        self.player.logger.debug(
            "Sendspin session PCM format: %d Hz / F32",
            self._pcm_format.sample_rate,
        )
        # the group this playback streams to, which stays behind when its leader leaves it
        group = self.player.api.group
        push_stream = self._create_push_stream()
        push_stream.set_live_source(self._is_live_source(media))
        async with self._state_lock:
            self._push_stream = push_stream
            self._playback_running = True
            self._producer_eof_sent = False
            self._history.clear()
            self._produced_audio_us = 0
            self._member_format_offset_us = 0
            self._timeline_start_us = None
            self._mapping_dirty = True
        setup_done = True
    except Exception:
        # A track change stops the previous stream without stream/end, so a failed
        # setup has to end this one. Cancellation propagates untouched, since there
        # the successor keeps the stream.
        if push_stream is not None:
            with suppress(Exception):
                push_stream.stop()
        await self._reset_session_state()
        raise
    finally:
        if not setup_done and source_stream is not None:
            await source_stream.aclose()
    # Bounded queue between producer (stream reader) and consumer (committer).
    pending_chunks = playback._PendingQueue(maxsize=playback._PRODUCER_BACKLOG_SIZE)
    # Shadow deque mirroring pending_chunks for join-catchup backlog peeking.
    pending_backlog: deque[_PendingChunk] = deque()
    pending_duration_us = 0

    def _wake_commit_loop() -> None:
        # a commit loop that waits for audio does not see an announcement to start
        if pending_chunks.empty():
            wake_up = _PendingChunk(pcm=b"", duration_us=0)
            pending_chunks.put_nowait(wake_up)
            pending_backlog.append(wake_up)

    self._wake_commit_loop = _wake_commit_loop
    # Set once the first commit may go out. Live audio has nothing ahead to wait for.
    start_queued = asyncio.Event()
    if self._plays_live_audio(media):
        start_queued.set()
    # where the next produced chunk starts in the session audio
    produced_us = 0
    last_elapsed_update_s: float | None = None
    reported_anchor_us: int | None = None
    reported_upcoming: tuple[PlayerMedia | None, float | None] = (None, None)

    async def _produce_pending_chunks(item_media: PlayerMedia | None) -> None:
        while item_media is not None:
            if (
                self._item_starts
                and item_media.source_id
                and item_media.queue_item_id
                and self.player.mass.streams.audio.fade_into_pending(
                    item_media.source_id, item_media.queue_item_id
                )
            ):
                self._faded_in_offsets.add(produced_us)
            item_start_us = produced_us
            self._opening_item = item_media
            try:
                await _produce_item_chunks(item_media)
                # A source shorter than the start queue plays what it has.
                start_queued.set()
            finally:
                # an item that ends without audio still takes its turn, so the queue moves on
                self._opening_item = None
            if (
                produced_us == item_start_us
                and len(self._item_starts) > 1
                and item_media.source_id
                and item_media.queue_item_id
            ):
                # The queue hands over the item after this one once this one loads, which
                # its stream only reports with its first audio.
                self.player.mass.player_queues.track_loaded_in_buffer(
                    item_media.source_id, item_media.queue_item_id
                )
            item_media = await _next_item_media(item_media)
        await _play_out_announcement()
        self._audio_ended = True

    async def _play_out_announcement() -> None:
        # an announcement that runs past the last audio plays on over silence
        if (overlay := self._announcement) is None:
            return
        placed = asyncio.create_task(overlay.wait_placed())
        try:
            await asyncio.wait({placed, commit_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            placed.cancel()
            await asyncio.gather(placed, return_exceptions=True)
        while (
            self._announcement is overlay
            and not overlay.cancelled
            and (end_offset_us := overlay.end_offset_us) is not None
            and (
                silence := self._silence_for_duration_us(
                    min(playback._PRODUCER_SLICE_US, end_offset_us - produced_us)
                )
            )
        ):
            await _queue_chunk(_PendingChunk(silence, self._duration_us(silence, self._pcm_format)))

    async def _queue_chunk(pending: _PendingChunk) -> None:
        nonlocal pending_duration_us, produced_us
        async with self._dsp_feed_lock:
            await self._refresh_member_mappings()
        await pending_chunks.put(pending)
        if (overlay := self._announcement) is not None:
            pending.pcm = overlay.mix(pending.pcm, produced_us, self._pcm_format)
        pending_backlog.append(pending)
        pending_duration_us += pending.duration_us
        # A full queue blocks the producer, so it cannot grow any further.
        if pending_duration_us >= playback._START_QUEUE_US or pending_chunks.full():
            start_queued.set()
        produced_us += pending.duration_us
        dsp_generation = self._dsp_generation
        async with self._dsp_feed_lock:
            # an announcement that started meanwhile had the member DSP processes take
            # all queued audio again, this chunk included
            if dsp_generation == self._dsp_generation:
                await self._transform_member_chunks(
                    await self._live_transform_pipelines(), pending.pcm
                )

    async def _next_item_media(item_media: PlayerMedia) -> PlayerMedia | None:
        while True:
            if not self._next_media_ready.is_set():
                if not self._takes_handovers(item_media):
                    return None
                if self._following_item_id(item_media) is None:
                    # nothing follows, so the end of the audio goes out with its full lead
                    await _flush_member_pipelines()
                # the queue hands over the next item once the last one plays, or once one is
                # added after it, so wait for it until the audio sent so far is about to end
                await _wait_for_handover(_play_out(playback._LAST_AUDIO_LEAD_US))
            if not self._next_media_ready.is_set() and self._following_item_id(item_media):
                # the item after a short one is handed over once that one plays, which can be
                # after its audio played out, so it follows after a gap
                await _flush_member_pipelines()
                await _wait_for_handover(_late_handover())
            self._next_media_ready.clear()
            next_media, self._next_media = self._next_media, None
            # drop an item handed over before the queue changed, and wait for the one that
            # follows now, which the queue hands over only when there is one
            if next_media is None or next_media.queue_item_id == self._following_item_id(
                item_media
            ):
                return next_media

    async def _wait_for_handover(deadline: Coroutine[Any, Any, None]) -> None:
        waiters = {
            asyncio.create_task(self._next_media_ready.wait()),
            asyncio.create_task(deadline),
        }
        try:
            await asyncio.wait({*waiters, commit_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    async def _late_handover() -> None:
        await _play_out(0)
        await asyncio.sleep(playback._LATE_HANDOVER_TIMEOUT_S)

    async def _play_out(lead_us: int) -> None:
        # Timed from the clock: a member's DSP holds back the last chunk until more
        # audio follows, so the commits never catch up while this waits.
        while True:
            anchor_us = self._timeline_start_us
            # before the first commit, nothing played yet
            remaining_us = (
                produced_us if anchor_us is None else anchor_us + produced_us - push_stream.now_us()
            )
            if remaining_us <= lead_us:
                return
            await asyncio.sleep((remaining_us - lead_us) / 1_000_000)

    async def _produce_item_chunks(item_media: PlayerMedia) -> None:
        starts_item = item_media if self._item_starts else None
        item_start_us = produced_us
        self._item_starts.append((produced_us, item_media))
        faded_stream: AsyncGenerator[bytes] | None = None
        # only the first item of a playback starts from silence
        fade_in_us, self._start_fade_us = self._start_fade_us, 0
        if item_media.media_type in fades.NO_START_FADE:
            fade_in_us = 0
        if (crossfade := self._crossfade) is not None and crossfade.media is item_media:
            faded_stream = crossfade.stream
            self._crossfade = None
        audio_source = faded_stream
        completed = False
        try:
            await self._load_item_streamdetails(item_media)
            realtime_since_us = (
                push_stream.now_us() if self._leaves_source_room_for_fade(item_media) else None
            )
            # the fade was mixed in the format of the item it leaves
            if starts_item is not None and faded_stream is None:
                await _switch_to_item_format(item_media)
            if (fade_in_us or faded_stream is not None) and (
                streamdetails := self._get_item_streamdetails(item_media)
            ) is not None:
                # the server's own fade in after a long pause, which would come on top
                streamdetails.fade_in = False
            if audio_source is None:
                audio_source = (
                    source_stream.stream(self._pcm_format)
                    if source_stream is not None
                    else self.player.mass.streams.get_stream(
                        item_media,
                        self._pcm_format,
                        self.player.protocol_id,
                    )
                )
            async for chunk in audio_source:
                if not chunk:
                    continue
                for slice_chunk in iter_pcm_slices(
                    chunk, self._pcm_format, target_duration_ms=playback._PRODUCER_SLICE_US // 1000
                ):
                    if not slice_chunk:
                        continue
                    duration_us = self._duration_us(slice_chunk, self._pcm_format)
                    if duration_us <= 0:
                        continue
                    if (faded_us := produced_us - item_start_us) < fade_in_us:
                        rate = self._pcm_format.sample_rate
                        slice_chunk = fades.ramp_pcm(
                            slice_chunk,
                            self._pcm_format,
                            round(faded_us * rate / 1_000_000),
                            round(fade_in_us * rate / 1_000_000),
                            fade_in=True,
                        )
                    pending = _PendingChunk(
                        pcm=slice_chunk,
                        duration_us=duration_us,
                        starts_item=starts_item,
                        keeps_format=faded_stream is not None,
                    )
                    starts_item = self._opening_item = None
                    await _queue_chunk(pending)
                if realtime_since_us is not None:
                    await _play_out(
                        max(
                            playback._realtime_send_ahead_us(
                                push_stream.now_us() - realtime_since_us
                            ),
                            self._announcement_lead_us(),
                            self._scheduled_lead_us() + playback._REALTIME_LEAD_HEADROOM_US,
                        )
                    )
            completed = True
            if self._awaits_item():
                # its stream ended because of the skip: what was sent of it plays on meanwhile
                await asyncio.sleep(fades.CROSSFADE_HOLD_S)
        except MusicAssistantError as err:
            # an item that fails after another one keeps that one's audio playing
            if len(self._item_starts) == 1:
                raise
            self.player.logger.warning("Skipping %s: %s", item_media.uri, err)
        finally:
            if not completed and audio_source is not None:
                close_task = asyncio.create_task(audio_source.aclose())
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    await close_task
                    raise

    async def _switch_to_item_format(item_media: PlayerMedia) -> None:
        if (streamdetails := self._get_item_streamdetails(item_media)) is None:
            return
        sample_rate = await self._later_item_sample_rate(streamdetails)
        if sample_rate == self._pcm_format.sample_rate:
            return
        pcm_format, sendspin_pcm_format = playback._session_pcm_formats(sample_rate)
        # the member DSP processes run at one rate, so they play out and restart at the new one
        # and a join catch-up promoted while they drain gets its EOF too
        self._producer_eof_sent = True
        await self._write_eof_to_member_pipelines()
        await _commit_queued_chunks()
        async with self._state_lock:
            self._pcm_format = pcm_format
            self._sendspin_pcm_format = sendspin_pcm_format
            self._producer_eof_sent = False
        await self._restart_member_pipelines()
        if (overlay := self._announcement) is not None:
            await overlay.convert(pcm_format)
        self.player.logger.debug("Sendspin session PCM format: %d Hz / F32", pcm_format.sample_rate)

    async def _flush_member_pipelines() -> None:
        # the member DSP processes hold back their last chunk until their input ends
        self._producer_eof_sent = True
        await self._write_eof_to_member_pipelines()
        await _commit_queued_chunks()
        async with self._state_lock:
            self._producer_eof_sent = False
        await self._restart_member_pipelines()

    async def _commit_queued_chunks() -> None:
        drained = asyncio.create_task(pending_chunks.join())
        try:
            await asyncio.wait({drained, commit_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            drained.cancel()
            await asyncio.gather(drained, return_exceptions=True)

    async def _cut_items_from(replacement: playback._ItemReplacement) -> bool:
        nonlocal produced_us
        offset_us = replacement.offset_us
        # the queued audio of the replaced items follows all queued audio before them
        queued = [pending_chunks.get_nowait() for _ in range(pending_chunks.qsize())]
        for _ in queued:
            pending_chunks.task_done()
        dropped: list[_PendingChunk] = []
        while pending_backlog and produced_us > offset_us:
            dropped.append(pending_backlog.pop())
            produced_us -= dropped[-1].duration_us
        # audio an announcement has sent again can be more than the queue takes
        pending_chunks.requeue(
            [pending for pending in queued[: len(pending_backlog)] if pending is not None]
        )
        produced_us = offset_us
        if pending_backlog:
            # nothing from the cut on was committed, so the cut needs no stream/clear
            replacement.done.set_result(True)
        await self._drop_from_dsp_refeed(dropped)
        # the member DSP processes hold back their last chunk until their input ends
        self._producer_eof_sent = True
        await self._write_eof_to_member_pipelines()
        await _commit_queued_chunks()
        async with self._state_lock:
            cut_us = next(
                (
                    chunk.start_time_us
                    for chunk in self._history
                    if chunk.start_time_us - chunk.timeline_start_us >= offset_us
                ),
                None,
            )
        if cut_us is not None and (
            cut_us < push_stream.now_us() + self._announcement_lead_us()
            or not await push_stream.clear_from(cut_us)
        ):
            return False
        async with self._state_lock:
            self._history = deque(
                chunk
                for chunk in self._history
                if chunk.start_time_us - chunk.timeline_start_us < offset_us
            )
            self._produced_audio_us = min(self._produced_audio_us, offset_us)
            self._item_starts = [item for item in self._item_starts if item[0] < offset_us]
            self._faded_in_offsets = {o for o in self._faded_in_offsets if o < offset_us}
            self._producer_eof_sent = False
        self._next_media = None
        self._next_media_ready.clear()
        # the member DSP processes hold audio of the replaced items
        await self._restart_member_pipelines()
        if (anchor_us := self._timeline_start_us) is not None:
            await _report_timeline(anchor_us, push_stream.now_us())
        return True

    anchor_move_task_id = f"sendspin_anchor_move_{uuid4().hex}"
    first_heard_task_id = f"sendspin_first_heard_{uuid4().hex}"
    first_heard_scheduled = False
    first_heard_reported = False
    report_when_heard = False
    item_start_task_id = f"sendspin_item_start_{uuid4().hex}"

    async def _cut_playing(duration_us: int) -> tuple[bytes, int, int] | None:
        """
        Drop the audio that was sent and queued, from as soon as the players can take other audio.

        :param duration_us: How much of what was dropped the fade out of it takes.
        :return: That audio, the time it starts at and where that is in the session audio, or
            None when the players keep what they have.
        """
        nonlocal produced_us, pending_duration_us
        # the queued audio follows all audio that was sent
        for _ in range(pending_chunks.qsize()):
            pending_chunks.get_nowait()
            pending_chunks.task_done()
        dropped = list(pending_backlog)
        pending_backlog.clear()
        pending_duration_us = 0
        await self._drop_from_dsp_refeed(dropped)
        self._producer_eof_sent = True
        await self._write_eof_to_member_pipelines()
        await _commit_queued_chunks()
        async with self._state_lock:
            earliest_us, _, resend = self._replaceable_audio(push_stream)
        resend = await self._cut_sent_audio(
            push_stream, resend, earliest_us + fades.CUT_MAX_WAIT_US
        )
        if not resend:
            return None
        cut_us = resend[0].start_time_us
        cut_offset_us = cut_us - resend[0].timeline_start_us
        tail = b"".join([*(chunk.pcm for chunk in resend), *(chunk.pcm for chunk in dropped)])
        tail_us = self._crossfade_end_us(cut_offset_us, duration_us) - cut_offset_us
        async with self._state_lock:
            self._history = deque(chunk for chunk in self._history if chunk.start_time_us < cut_us)
            self._produced_audio_us = produced_us = cut_offset_us
            self._item_starts = [i for i in self._item_starts if i[0] < cut_offset_us]
            self._faded_in_offsets = {
                offset for offset in self._faded_in_offsets if offset < cut_offset_us
            }
            self._producer_eof_sent = False
        # the member DSP processes hold audio of the item that is left
        await self._restart_member_pipelines()
        return tail[: self._pcm_size(tail_us)], cut_us, cut_offset_us

    async def _queue_pcm(pcm: bytes) -> None:
        await _queue_chunk(_PendingChunk(pcm, self._duration_us(pcm, self._pcm_format)))

    async def _report_timeline(anchor_us: int, now_us: int) -> None:
        nonlocal last_elapsed_update_s, reported_anchor_us, reported_upcoming
        nonlocal first_heard_scheduled, first_heard_reported, report_when_heard
        if self._crossfade is not None:
            # the player shows the item it fades into already, which has no position yet
            return
        # The first commit reports too, since beats published before it were timed
        # from an estimated start. Later moves are compared against the last reported
        # anchor so small ones add up.
        if (
            reported_anchor_us is None
            or abs(anchor_us - reported_anchor_us) >= playback.ANCHOR_REBASE_SIGNIFICANT_US
        ):
            timeline_changed = True
            reported_anchor_us = anchor_us
        else:
            timeline_changed = False
        stream_position_s = (now_us - anchor_us) / 1_000_000
        heard = False
        if not first_heard_reported and stream_position_s < 0:
            # The first commits happen the players' lead time before position 0 plays,
            # so the position published now runs ahead by that much. Publish it again
            # once the audio is heard: the later updates are too small a correction
            # to re-anchor a published position by themselves. Follow the anchor until
            # then: a new stream can start out on the old one's schedule.
            if not first_heard_scheduled or timeline_changed or report_when_heard:
                first_heard_scheduled = True
                self.player.mass.call_later(
                    -stream_position_s, _report_when_heard, task_id=first_heard_task_id
                )
        elif not first_heard_reported and first_heard_scheduled:
            heard = True
        item_offset_us, item_media = self._playing_item(anchor_us, now_us)
        shown = next(
            (
                (index, offset_us)
                for index, (offset_us, media) in enumerate(self._item_starts)
                if media is self.player.current_media
            ),
            None,
        )
        # An item only takes over from an earlier item of this session the player shows.
        item_changed = shown is not None and any(
            media is item_media for _, media in self._item_starts[shown[0] + 1 :]
        )
        if item_changed:
            self.player._attr_current_media = item_media
        elif shown is not None:
            # A schedule moved on after the audio ran out can put an earlier item at now.
            item_offset_us = shown[1]
        elapsed_real_s = max(0.0, (now_us - anchor_us - item_offset_us) / 1_000_000)
        # A rebase or a new item can step the position back, which would keep the gate shut.
        if (
            timeline_changed
            or heard
            or item_changed
            or last_elapsed_update_s is None
            or elapsed_real_s - last_elapsed_update_s >= 1.0
        ):
            last_elapsed_update_s = elapsed_real_s
            self.player._attr_elapsed_time = elapsed_real_s
            self.player._attr_elapsed_time_last_updated = time.time()
            # The correction when the first audio is heard is smaller than what
            # update_state() takes for a moved position, so it has to insist.
            self.player.update_state(force_update=heard)
        if heard:
            first_heard_reported = True
            report_when_heard = False
            self.player.mass.cancel_timer(first_heard_task_id)
            self.player.on_first_audio_heard()
        if timeline_changed:
            self.player.on_flow_timeline_changed()
        upcoming = self._upcoming_item_start()
        if (
            timeline_changed
            or upcoming[0] is not reported_upcoming[0]
            or upcoming[1] != reported_upcoming[1]
        ):
            reported_upcoming = upcoming
            self.player.on_upcoming_item_changed()
        # A move queued behind the playing audio must apply even if no commit follows.
        async with self._state_lock:
            move_start_us = self._queued_move_start_us_locked(now_us, reported_anchor_us)
        if move_start_us is None:
            self.player.mass.cancel_timer(anchor_move_task_id)
        else:
            self.player.mass.call_later(
                (move_start_us - now_us) / 1_000_000,
                _apply_queued_move,
                task_id=anchor_move_task_id,
            )
        # The next item can start while nothing is committed, like after the last item.
        if (next_item_start_us := self._next_item_start_us(anchor_us, now_us)) is None:
            self.player.mass.cancel_timer(item_start_task_id)
        else:
            self.player.mass.call_later(
                (next_item_start_us - now_us) / 1_000_000,
                _apply_item_start,
                task_id=item_start_task_id,
            )

    async def _report_when_heard() -> None:
        nonlocal report_when_heard
        now_us = push_stream.now_us()
        async with self._state_lock:
            if not self._history:
                return
            anchor_us = self._playing_timeline_start_us_locked(now_us)
        report_when_heard = True
        await _report_timeline(anchor_us, now_us)

    async def _apply_queued_move() -> None:
        now_us = push_stream.now_us()
        async with self._state_lock:
            if not self._history:
                return
            anchor_us = self._playing_timeline_start_us_locked(now_us)
            self._timeline_start_us = anchor_us
        await _report_timeline(anchor_us, now_us)

    async def _apply_item_start() -> None:
        if (anchor_us := self._timeline_start_us) is not None:
            await _report_timeline(anchor_us, push_stream.now_us())

    def _take_start_queue(first: _PendingChunk) -> tuple[_PendingChunk, bool]:
        """
        Join the audio queued for the start of the stream to its first chunk.

        :param first: The first chunk of the stream, already taken from the queue.
        :return: The joined chunk, and whether the source ended with it.
        """
        nonlocal pending_duration_us
        chunks = [first]
        queued_us = first.duration_us
        source_ended = False
        while queued_us < playback._START_QUEUE_US and not pending_chunks.empty():
            pending = pending_chunks.get_nowait()
            if pending is None:
                source_ended = True
                break
            pending_chunks.task_done()
            pending_backlog.popleft()
            pending_duration_us = max(0, pending_duration_us - pending.duration_us)
            chunks.append(pending)
            queued_us += pending.duration_us
        if len(chunks) == 1:
            return first, source_ended
        pcm = b"".join(chunk.pcm for chunk in chunks)
        return _PendingChunk(pcm, self._duration_us(pcm, self._pcm_format)), source_ended

    async def _commit_pending_chunks() -> None:
        nonlocal pending_duration_us
        commit_count = 0
        previous_timeline_start_us: int | None = None
        # Clock times of the commit loop, for the debug line about a moved timeline.
        first_lead_us = 0
        previous_commit_called_us = 0
        await start_queued.wait()
        source_ended = False
        while not source_ended:
            waiting_since_us = push_stream.now_us()
            pending = await pending_chunks.get()
            if pending is None:
                break
            if await self._start_pending_announcement(
                pending, push_stream, pending_chunks, pending_backlog
            ):
                continue
            pending_backlog.popleft()
            pending_duration_us = max(0, pending_duration_us - pending.duration_us)
            # a member that joined before the start gets its audio in the commits after
            # the first, so those are left to come
            if commit_count == 0 and not self._join_catchup:
                pending, source_ended = _take_start_queue(pending)
            await self._inject_ready_join_historical(push_stream, pending_backlog, pending.pcm)
            if pending.starts_item is not None:
                client_ids = [client.client_id for client in self.player.api.group.clients]
                if not pending.keeps_format and (
                    streamdetails := self._get_item_streamdetails(pending.starts_item)
                ):
                    await self._follow_later_item(client_ids, streamdetails)
                for client_id in client_ids:
                    self._get_output_plan(client_id, pending.starts_item.queue_item_id)
            push_stream.prepare_audio(
                pending.pcm, self._sendspin_pcm_format, channel_id=MAIN_CHANNEL
            )
            join_pending_ids, pipelines = await self._snapshot_active_pipelines()
            transform_pipelines: list[playback._MemberPipeline] = []
            for member_id, pipeline in pipelines:
                if not pipeline.config.requires_transform:
                    continue
                if member_id in join_pending_ids:
                    continue
                transform_pipelines.append(pipeline)
            transformed_chunks = await asyncio.gather(
                *(
                    self._read_member_chunk(pipeline, pending.duration_us)
                    for pipeline in transform_pipelines
                ),
                return_exceptions=True,
            )
            for pipeline, transformed_chunk in zip(
                transform_pipelines, transformed_chunks, strict=True
            ):
                if isinstance(transformed_chunk, BaseException):
                    self.player.logger.warning(
                        "Transform read failed for channel %s: %s",
                        pipeline.channel_id,
                        transformed_chunk,
                    )
                    continue
                if transformed_chunk is None:
                    continue
                push_stream.prepare_audio(
                    transformed_chunk,
                    self._sendspin_pcm_format,
                    channel_id=pipeline.channel_id,
                )
            commit_called_us = push_stream.now_us()
            try:
                commit_start_us = await push_stream.commit_audio()
            except StreamStoppedError:
                # Stream stopped since it was replaced by another stream
                self.player.logger.debug("Stopping commit loop due to stopped push stream")
                break
            await push_stream.sleep_to_limit_buffer(playback._PRODUCER_BUFFER_LIMIT_US)
            commit_now_us = push_stream.now_us()
            committed_history_chunk = playback._HistoryChunk(
                start_time_us=int(commit_start_us),
                duration_us=pending.duration_us,
                pcm=pending.pcm,
                # aiosendspin moves the schedule forward when the producer falls behind.
                timeline_start_us=int(commit_start_us) - self._produced_audio_us,
                pcm_format=self._pcm_format,
            )
            async with self._state_lock:
                # A commit in flight when the next playback replaced this stream still
                # returns, stamped from the old stream's buffer (up to 30 s ahead). The
                # session state belongs to the new stream by then: leave it alone.
                if push_stream.is_stopped or self._push_stream is not push_stream:
                    self.player.logger.debug("Stopping commit loop: the push stream was replaced")
                    break
                self._history.append(committed_history_chunk)
                anchor_us = self._playing_timeline_start_us_locked(commit_now_us)
                self._timeline_start_us = anchor_us
                if (overlay := self._announcement) is not None:
                    overlay.on_committed(
                        self._produced_audio_us, int(commit_start_us), pending.duration_us
                    )
                self._produced_audio_us += pending.duration_us
                self._prune_history_locked(commit_now_us)
            commit_count += 1
            timeline_start_us = committed_history_chunk.timeline_start_us
            lead_us = int(commit_start_us) - commit_called_us
            if commit_count == 1:
                first_lead_us = lead_us
            elif (
                previous_timeline_start_us is not None
                # anything smaller is rounding
                and abs(moved_us := timeline_start_us - previous_timeline_start_us) >= 1_000
            ):
                if commit_count <= playback._START_LOG_COMMITS:
                    self.player.logger.debug(
                        "Play timeline moved %+.1f ms at commit %d of the stream: the commit "
                        "before it and what follows it took %.1f ms, then getting the audio "
                        "of this one ready %.1f ms; scheduled %.1f ms ahead, the first "
                        "commit %.1f ms",
                        moved_us / 1000,
                        commit_count,
                        (waiting_since_us - previous_commit_called_us) / 1000,
                        (commit_called_us - waiting_since_us) / 1000,
                        lead_us / 1000,
                        first_lead_us / 1000,
                    )
                else:
                    timeline_moves.add(moved_us, lead_us, commit_now_us)
            previous_timeline_start_us = timeline_start_us
            previous_commit_called_us = commit_called_us
            await _report_timeline(anchor_us, commit_now_us)
            await self._fanout_history_chunk_to_join_processors(committed_history_chunk)
            pending_chunks.task_done()

    timeline_moves = playback._TimelineMoveWarnings(self.player.logger)
    commit_task = asyncio.create_task(_commit_pending_chunks())
    self._attach_task_exception_logger(commit_task, "commit_pending_chunks")
    # however the stream ends, the moves since the last warning are reported too
    commit_task.add_done_callback(lambda _task: timeline_moves.flush())
    producer_stopped_cleanly = False
    try:
        item_media: PlayerMedia | None = media
        while item_media is not None:
            producer_task = self._producer_task = asyncio.create_task(
                _produce_pending_chunks(item_media)
            )
            item_media = None
            try:
                await producer_task
            except asyncio.CancelledError:
                replacement = self._replacement
                crossfade = self._crossfade
                pause_fade = self._pause_fade
                current_task = asyncio.current_task()
                if (replacement is None and crossfade is None and pause_fade is None) or (
                    current_task and current_task.cancelling()
                ):
                    raise
                if pause_fade is not None:
                    if pause_fade.done.done():
                        # an item that was to be replaced after what was already faded out
                        raise
                    self._producer_task = asyncio.create_task(
                        fades.produce_pause_fade(
                            self, pause_fade, push_stream, _cut_playing, _queue_pcm
                        )
                    )
                    try:
                        await self._producer_task
                    finally:
                        self._producer_task.cancel()
                    continue
                if crossfade is not None:
                    if faded := await fades.place_crossfade(self, crossfade, _cut_playing):
                        item_media = crossfade.media
                        # the position steps back to the start of the item
                        last_elapsed_update_s = None
                    if not crossfade.done.done():
                        crossfade.done.set_result(faded)
                    continue
                assert replacement is not None  # for type checker
                kept = await _cut_items_from(replacement)
                self._replacement = None
                if not replacement.done.done():
                    replacement.done.set_result(kept)
                if kept:
                    self.player.logger.debug(
                        "Replaced the item sent ahead with %s", replacement.media.uri
                    )
                    # the queue may have moved on from the replacement while the cut ran
                    self._next_media = replacement.media
                    self._next_media_ready.set()
                    item_media = await _next_item_media(self._item_starts[-1][1])
        self._audio_ended = True
        producer_stopped_cleanly = True
    finally:
        await fades.end(self)
        # an ending session leaves nothing to replace
        if (replacement := self._replacement) is not None:
            self._replacement = None
            if not replacement.done.done():
                replacement.done.set_result(True)
        if producer_stopped_cleanly and not self._cancel_requested and not commit_task.done():
            # Mark EOF so that catchup processors promoted after this
            # point also get flushed (see _promote_join_catchup_processor).
            self._producer_eof_sent = True
            await self._write_eof_to_member_pipelines()
            # Producer finished normally; send a None sentinel so the
            # consumer exits cleanly.  The queue may be full, so retry
            # with a deadline before falling back to cancellation.
            sentinel_sent = False
            deadline = time.monotonic() + 1.0
            while not sentinel_sent and not commit_task.done():
                try:
                    pending_chunks.put_nowait(None)
                    sentinel_sent = True
                except asyncio.QueueFull:
                    if time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(0.01)
            if not sentinel_sent:
                commit_task.cancel()
        else:
            commit_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await commit_task
        # On clean EOF, wait for clients to finish playing their
        # buffered audio before sending stream/end (which clears
        # client buffers per the Sendspin spec). Skip this when a
        # new playback is superseding this one, so skipping tracks is still fast.
        if producer_stopped_cleanly and not self._cancel_requested:
            try:
                # resamplers and encoders hold the end of the audio back until flushed
                try:
                    await push_stream.flush_audio()
                except Exception:
                    self.player.logger.exception("Failed to flush the end of the audio")
                await self._wait_for_buffer_drain()
            except asyncio.CancelledError:
                # New playback interrupted the drain — treat as
                # non-clean stop so we skip group.stop() below
                # and let the new playback handle the transition.
                producer_stopped_cleanly = False
        for task_id in (anchor_move_task_id, first_heard_task_id, item_start_task_id):
            self.player.mass.cancel_timer(task_id)
            self.player.mass.cancel_task(task_id)
        self._wake_commit_loop = None
        await self._stop_dsp_refeed()
        with suppress(Exception):
            # Same condition as the group.stop() at a natural end below. That stop resets
            # the reported position to 0 (spec: stop rewinds), so the snapshot only
            # carries the position if the stop below raises.
            self._stop_push_stream(
                snapshot_progress=producer_stopped_cleanly and not self._cancel_requested,
            )
        await self._clear_join_catchup()
        await self._clear_member_pipelines()
        await self._reset_session_state()
        self.player.on_upcoming_item_changed()
        if producer_stopped_cleanly and not self._cancel_requested:
            with suppress(Exception):
                # the clip of an announcement ends where the held track stands still
                await group.stop(keep_progress=self.player.announcement_held())
        elif not group.has_active_stream and (
            not self._cancel_requested or group is not self.player.api.group
        ):
            # Nothing takes over from a playback that failed, or whose leader left the
            # group, so its players would keep reporting playing without a stream. A cancel
            # for new media, a seek or a stop leaves the group to its caller.
            with suppress(Exception):
                await group.stop(keep_progress=True)
