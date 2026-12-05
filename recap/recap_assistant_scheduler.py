# recap_assistant_scheduler.py
# -*- coding: utf-8 -*-
"""
Asynchronous per-chat response scheduler for the personal AI assistant.

One logical worker per chat collects valid triggers (mentions of the assistant
bot and replies to its messages) into a pending queue and turns them into
logical response batches:

  1. The first trigger opens a fixed collection window (debounce, 10 s).
     Further triggers join the same pending batch. A message from the author
     of a pending trigger may extend the window by a short interval, never
     beyond the hard maximum wait counted from the first trigger.
  2. A batch never starts while the previous one is being generated or
     dispatched, nor earlier than the cooldown after the first successfully
     sent message of the previous batch. Triggers arriving meanwhile are
     queued, not dropped, and form the next batch.
  3. Pending triggers are bounded, deduplicated (duplicate Telegram updates)
     and expire after a TTL. An owner reply to a pending trigger resolves it.

The worker never holds locks while sleeping or while the batch handler runs
(LLM calls, Telegram API calls). Time comes from an injectable monotonic
clock so the whole state machine is testable without real waiting.
"""

import asyncio
import logging
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Awaitable, Callable, Dict, List, Optional, Set

logger = logging.getLogger("recap-bot.assistant.scheduler")


class Clock:
    """Monotonic time source; replaced by a fake clock in tests."""

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


@dataclass
class SchedulerConfig:
    debounce: float = 10.0
    cooldown: float = 20.0
    max_batch_wait: float = 40.0
    same_author_extension: float = 3.0
    max_pending: int = 30
    trigger_ttl: float = 180.0
    dedupe_memory: int = 2000


@dataclass
class Trigger:
    """One message that asks the assistant to respond."""
    chat_id: int
    message_id: int
    topic_id: Optional[int]
    user_id: int
    user_name: str
    kind: str                      # "mention" | "reply" | "owner_mention" | "owner_reply" | "keyword" | "streak"
    text: str
    received_at: float             # monotonic
    date: Optional[datetime] = None
    reply_to_message_id: Optional[int] = None
    reply_to_text: Optional[str] = None
    media_kind: Optional[str] = None   # "photo" | "voice" | "video_note" | None
    media_group_id: Optional[str] = None
    # Seconds to wait for the owner to answer himself before the trigger
    # joins a batch (tags of the owner). Any owner message in the same
    # chat/topic during the hold cancels the trigger.
    hold_seconds: float = 0.0


@dataclass
class Batch:
    """A logical response batch handed to the pipeline."""
    batch_id: str
    chat_id: int
    triggers: List[Trigger]
    created_at: float
    # Trigger ids the owner answered manually while the batch was in flight.
    owner_resolved: Set[int] = field(default_factory=set)
    # Topics where the owner wrote something while the batch was in flight.
    owner_active_topics: Set[Optional[int]] = field(default_factory=set)
    cancelled: bool = False

    @property
    def trigger_ids(self) -> List[int]:
        return [t.message_id for t in self.triggers]


@dataclass
class BatchOutcome:
    # Monotonic time of the first successfully sent (or, in dry-run,
    # simulated) message. None when nothing was sent: no cooldown then.
    first_sent_at: Optional[float] = None
    sent_count: int = 0


BatchHandler = Callable[[Batch], Awaitable[BatchOutcome]]


def new_batch_id() -> str:
    return "b-" + secrets.token_hex(4)


class ChatWorker:
    """The logical response worker of one chat."""

    def __init__(self, chat_id: int, config: SchedulerConfig, clock: Clock, handler: BatchHandler):
        self.chat_id = chat_id
        self.config = config
        self.clock = clock
        self.handler = handler
        self.pending: "OrderedDict[int, Trigger]" = OrderedDict()
        self.held: "OrderedDict[int, Trigger]" = OrderedDict()
        self._hold_tasks: Dict[int, asyncio.Task] = {}
        self.window_start: Optional[float] = None
        self.window_deadline: Optional[float] = None
        self.cooldown_until: float = float("-inf")
        self.in_flight: Optional[Batch] = None
        self.task: Optional[asyncio.Task] = None
        self.state = "idle"
        self._seen: "OrderedDict[int, None]" = OrderedDict()
        self.stats = {"batches": 0, "expired": 0, "dropped": 0, "duplicates": 0, "owner_resolved": 0}

    # -- intake -------------------------------------------------------------

    def add_trigger(self, trigger: Trigger) -> bool:
        if trigger.message_id in self._seen:
            self.stats["duplicates"] += 1
            logger.info("assistant.trigger_duplicate chat_id=%s msg_id=%s", self.chat_id, trigger.message_id)
            return False
        self._seen[trigger.message_id] = None
        while len(self._seen) > self.config.dedupe_memory:
            self._seen.popitem(last=False)
        if trigger.hold_seconds > 0:
            if trigger.kind == "streak":  # one held streak per author and topic: the newest
                for mid in [m for m, t in self.held.items()
                            if t.kind == "streak" and t.user_id == trigger.user_id and t.topic_id == trigger.topic_id]:
                    self._drop_held(mid)
            if len(self.held) >= self.config.max_pending:
                mid, dropped = self.held.popitem(last=False)
                task = self._hold_tasks.pop(mid, None)
                if task:
                    task.cancel()
                self.stats["dropped"] += 1
            self.held[trigger.message_id] = trigger
            self._hold_tasks[trigger.message_id] = asyncio.ensure_future(
                self._release_after(trigger.message_id, trigger.hold_seconds)
            )
            logger.info(
                "assistant.trigger_held chat_id=%s msg_id=%s seconds=%.0f",
                self.chat_id, trigger.message_id, trigger.hold_seconds,
            )
            return True
        self._enqueue(trigger)
        return True

    async def _release_after(self, message_id: int, seconds: float) -> None:
        try:
            await self.clock.sleep(seconds)
        except asyncio.CancelledError:
            return
        self._hold_tasks.pop(message_id, None)
        trigger = self.held.pop(message_id, None)
        if trigger is None:
            return
        trigger.received_at = self.clock.now()  # TTL counts from the release
        logger.info("assistant.trigger_released chat_id=%s msg_id=%s", self.chat_id, message_id)
        self._enqueue(trigger)

    def _enqueue(self, trigger: Trigger) -> None:
        while len(self.pending) >= self.config.max_pending:
            _, dropped = self.pending.popitem(last=False)
            self.stats["dropped"] += 1
            logger.warning(
                "assistant.trigger_dropped chat_id=%s msg_id=%s reason=queue_full",
                self.chat_id, dropped.message_id,
            )

        now = self.clock.now()
        same_author = any(t.user_id == trigger.user_id for t in self.pending.values())
        self.pending[trigger.message_id] = trigger
        if self.window_start is None:
            self.window_start = now
            self.window_deadline = now + self.config.debounce
        elif same_author:
            self._extend(now)
        logger.info(
            "assistant.trigger_queued chat_id=%s msg_id=%s kind=%s topic=%s queue=%s",
            self.chat_id, trigger.message_id, trigger.kind, trigger.topic_id, len(self.pending),
        )
        self._ensure_task()

    def _drop_held(self, message_id: int) -> Optional[Trigger]:
        task = self._hold_tasks.pop(message_id, None)
        if task:
            task.cancel()
        return self.held.pop(message_id, None)

    def participant_message(self, topic_id: Optional[int], user_id: int) -> None:
        """
        A participant (not the owner) wrote in a chat/topic. A held streak of
        somebody else there got its answer and is dropped; the author's own
        held streak waits the full silence again, counted from this message.
        """
        for mid, t in list(self.held.items()):
            if t.kind != "streak" or t.topic_id != topic_id:
                continue
            if t.user_id != user_id:
                self._drop_held(mid)
                self.stats["answered_by_others"] = self.stats.get("answered_by_others", 0) + 1
                logger.info("assistant.streak_answered chat_id=%s msg_id=%s", self.chat_id, mid)
            else:
                old = self._hold_tasks.pop(mid, None)
                if old:
                    old.cancel()
                self._hold_tasks[mid] = asyncio.ensure_future(self._release_after(mid, t.hold_seconds))

    def note_message(self, user_id: Optional[int]) -> None:
        """An ordinary message: the author of a pending trigger may extend the window."""
        if user_id is None or self.window_start is None:
            return
        if any(t.user_id == user_id for t in self.pending.values()):
            self._extend(self.clock.now())

    def _extend(self, now: float) -> None:
        if self.window_start is None or self.config.same_author_extension <= 0:
            return
        hard = self.window_start + self.config.max_batch_wait
        self.window_deadline = min(max(self.window_deadline or now, now + self.config.same_author_extension), hard)

    def owner_message(self, topic_id: Optional[int], reply_to_message_id: Optional[int]) -> None:
        """
        The owner wrote in the chat. Held triggers of that topic are dropped
        (the owner is around and answers himself); a pending or in-flight
        trigger is resolved when the owner replied to it explicitly.
        """
        for mid in [m for m, t in self.held.items() if t.topic_id == topic_id or m == reply_to_message_id]:
            self.held.pop(mid)
            task = self._hold_tasks.pop(mid, None)
            if task:
                task.cancel()
            self.stats["owner_resolved"] += 1
            logger.info("assistant.trigger_answered_by_owner chat_id=%s msg_id=%s", self.chat_id, mid)
        if reply_to_message_id is not None and reply_to_message_id in self.pending:
            self.pending.pop(reply_to_message_id)
            self.stats["owner_resolved"] += 1
            logger.info(
                "assistant.trigger_resolved_by_owner chat_id=%s msg_id=%s", self.chat_id, reply_to_message_id
            )
            if not self.pending:
                self.window_start = None
                self.window_deadline = None
        batch = self.in_flight
        if batch is not None:
            batch.owner_active_topics.add(topic_id)
            if reply_to_message_id is not None and reply_to_message_id in batch.trigger_ids:
                batch.owner_resolved.add(reply_to_message_id)
                self.stats["owner_resolved"] += 1

    def remove_user(self, user_id: int) -> None:
        for mid in [m for m, t in self.pending.items() if t.user_id == user_id]:
            self.pending.pop(mid)
        for mid in [m for m, t in self.held.items() if t.user_id == user_id]:
            self.held.pop(mid)
            task = self._hold_tasks.pop(mid, None)
            if task:
                task.cancel()

    # -- worker loop --------------------------------------------------------

    def wake_time(self) -> float:
        deadline = self.window_deadline if self.window_deadline is not None else self.clock.now()
        return max(deadline, self.cooldown_until)

    def _ensure_task(self) -> None:
        if self.task is None or self.task.done():
            self.task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        try:
            while self.pending:
                while self.pending:
                    now = self.clock.now()
                    wake = self.wake_time()
                    if now >= wake:
                        break
                    self.state = "cooldown" if self.cooldown_until > now and (
                        self.window_deadline is None or self.cooldown_until >= self.window_deadline
                    ) else "collecting"
                    await self.clock.sleep(wake - now)
                if not self.pending:
                    break

                now = self.clock.now()
                triggers: List[Trigger] = []
                for t in self.pending.values():
                    if now - t.received_at > self.config.trigger_ttl:
                        self.stats["expired"] += 1
                        logger.info("assistant.trigger_expired chat_id=%s msg_id=%s", self.chat_id, t.message_id)
                    else:
                        triggers.append(t)
                self.pending.clear()
                self.window_start = None
                self.window_deadline = None
                if not triggers:
                    continue

                batch = Batch(new_batch_id(), self.chat_id, triggers, now)
                self.in_flight = batch
                self.state = "processing"
                self.stats["batches"] += 1
                logger.info(
                    "assistant.batch_created chat_id=%s batch=%s triggers=%s",
                    self.chat_id, batch.batch_id, len(triggers),
                )
                try:
                    outcome = await self.handler(batch)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # the worker must survive a failed batch
                    logger.exception("assistant.batch_failed chat_id=%s batch=%s: %s", self.chat_id, batch.batch_id, exc)
                    outcome = BatchOutcome()
                finally:
                    self.in_flight = None
                if outcome and outcome.first_sent_at is not None:
                    self.cooldown_until = outcome.first_sent_at + self.config.cooldown
                    logger.info(
                        "assistant.cooldown chat_id=%s batch=%s seconds=%.1f",
                        self.chat_id, batch.batch_id, self.config.cooldown,
                    )
        finally:
            self.state = "idle"

    async def cancel(self) -> None:
        self.pending.clear()
        self.held.clear()
        for task in self._hold_tasks.values():
            task.cancel()
        self._hold_tasks.clear()
        self.window_start = None
        self.window_deadline = None
        if self.in_flight is not None:
            self.in_flight.cancelled = True
        task = self.task
        self.task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.state = "idle"

    def status(self) -> dict:
        return {
            "state": self.state,
            "pending": len(self.pending),
            "held": len(self.held),
            "in_flight": self.in_flight.batch_id if self.in_flight else None,
            "cooldown_left": max(0.0, self.cooldown_until - self.clock.now()),
            **self.stats,
        }


class AssistantScheduler:
    """Registry of per-chat workers."""

    def __init__(self, handler: BatchHandler, config: Optional[SchedulerConfig] = None, clock: Optional[Clock] = None):
        self.handler = handler
        self.config = config or SchedulerConfig()
        self.clock = clock or Clock()
        self.workers: Dict[int, ChatWorker] = {}

    def worker(self, chat_id: int) -> ChatWorker:
        w = self.workers.get(chat_id)
        if w is None:
            w = ChatWorker(chat_id, self.config, self.clock, self.handler)
            self.workers[chat_id] = w
        return w

    def add_trigger(self, trigger: Trigger) -> bool:
        return self.worker(trigger.chat_id).add_trigger(trigger)

    def note_message(self, chat_id: int, user_id: Optional[int]) -> None:
        w = self.workers.get(chat_id)
        if w is not None:
            w.note_message(user_id)

    def participant_message(self, chat_id: int, topic_id: Optional[int], user_id: int) -> None:
        w = self.workers.get(chat_id)
        if w is not None:
            w.participant_message(topic_id, user_id)

    def owner_message(self, chat_id: int, topic_id: Optional[int], reply_to_message_id: Optional[int]) -> None:
        w = self.workers.get(chat_id)
        if w is not None:
            w.owner_message(topic_id, reply_to_message_id)

    def remove_user(self, chat_id: int, user_id: int) -> None:
        w = self.workers.get(chat_id)
        if w is not None:
            w.remove_user(user_id)

    async def cancel_chat(self, chat_id: int) -> None:
        w = self.workers.pop(chat_id, None)
        if w is not None:
            await w.cancel()
            logger.info("assistant.chat_cancelled chat_id=%s", chat_id)

    async def shutdown(self) -> None:
        for chat_id in list(self.workers):
            await self.cancel_chat(chat_id)

    def status(self, chat_id: int) -> Optional[dict]:
        w = self.workers.get(chat_id)
        return w.status() if w else None
