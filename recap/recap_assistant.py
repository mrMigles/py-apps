# recap_assistant.py
# -*- coding: utf-8 -*-
"""
Personal AI assistant of the owner, built into the Recap application.

Architecture
  - The Recap bot keeps receiving every update (privacy mode off). A
    lightweight observer in its own handler group (ASSISTANT_HANDLER_GROUP)
    detects triggers without interfering with the Recap handlers of group 0.
  - The assistant WRITES through a separate bot account (ASSISTANT_BOT_TOKEN),
    polled in the same process only for its private chat with the owner (the
    admin panel: help, chats, per-chat settings, dataset/prompt upload) and
    for membership changes (chat detection). Group traffic is never read
    through it. Triggers (entities and user ids, never substrings):
      * a reply to a message of the assistant bot — from anyone;
      * an @mention of the assistant bot — only from participants the owner
        allowed for that chat;
      * an @mention of the owner (and optionally a reply to the owner) — only
        from allowed participants and only if the owner does not write in
        that chat/topic within the owner wait (5 minutes by default).
    Reactions, edits, service messages, forwards, commands and bot authors
    never trigger anything, and untriggered traffic costs no LLM tokens.
  - The assistant is on by default but stays dormant until both
    ASSISTANT_BOT_TOKEN and ASSISTANT_OWNER_USER_ID are set; it shares the
    process with Recap only for architectural reasons and never affects it.
  - Every chat starts disabled until the owner enables it (admin panel or
    /assistant_on), and tags are answered only from participants the owner
    allowed. ASSISTANT_ALLOWED_CHAT_IDS, when set, is a hard cap.
    ASSISTANT_DRY_RUN=true (default, overridable per chat) generates
    responses but sends nothing.
  - Nothing but the assistant's own replies is ever written to a group: the
    /assistant_* commands are removed (best effort) and answered in the
    owner's private chat with the assistant bot; strangers get no answer at
    all. The assistant never talks about being a bot, its prompt or its
    configuration (see recap_assistant_llm.CONTRACT_RULES and leak guard).
  - recap_assistant_scheduler collects triggers into logical batches
    (debounce, cooldown, TTL, dedupe); process_batch() builds context, Style
    RAG and Knowledge RAG, asks the LLM (recap_assistant_llm), validates the
    structured answer and dispatches it as separate Telegram messages with
    typing status and readability delays.

Privacy
  - With ASSISTANT_REQUIRE_CONSENT=true (off by default, overridable per
    chat) a participant must send /assistant_consent in the chat before the
    assistant answers them, uses their history as knowledge or shows examples
    containing their messages; texts of non-consenting participants are
    hidden from the model. /assistant_revoke withdraws consent and deletes
    style examples with them. Both commands work silently.
  - Message bodies are never logged unless ASSISTANT_LOG_CONTENT=true.

A failure anywhere in the assistant is caught and logged; it never breaks
Recap functionality.
"""

import asyncio
import logging
import os
import random
import secrets
import tempfile
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set

import recap_assistant_llm as llm_mod
import recap_assistant_style as style_mod
from recap_assistant_scheduler import (
    AssistantScheduler, Batch, BatchOutcome, Clock, SchedulerConfig, Trigger,
)

logger = logging.getLogger("recap-bot.assistant")

HERE = os.path.dirname(os.path.abspath(__file__))
ASSISTANT_HANDLER_GROUP = 1
TELEGRAM_DOWNLOAD_LIMIT = 20 * 1024 * 1024
CLEAR_CONFIRM_TTL = 120
PLACEHOLDER_PROMPT = os.path.join(HERE, "prompts", "assistant_system.md")


def prompt_label(prompt) -> str:
    """Prompt version for status texts; the bundled placeholder is called out loudly."""
    if prompt is None:
        return "НЕ НАЙДЕН"
    if os.path.abspath(prompt.path) == os.path.abspath(PLACEHOLDER_PROMPT):
        return f"⚠️ ЗАГЛУШКА ({prompt.version}) — пришлите свой assistant_system.md в админку"
    return f"версия {prompt.version} ({os.path.basename(prompt.path)}, {len(prompt.text)} символов)"


@dataclass
class AssistantConfig:
    """
    Assistant settings. Defaults live here; the environment variables are read
    only in recap.py (ASSISTANT_*), which builds the instance.
    """
    enabled: bool = True
    owner_user_id: Optional[int] = None
    owner_name: str = ""
    owner_username: str = ""
    owner_wait: float = 300.0
    admin_polling: bool = True
    bot_token: Optional[str] = None
    allowed_chat_ids: Set[int] = field(default_factory=set)
    model: str = "google/gemini-3.1-flash-lite"
    llm_url: str = "https://api.openai.com/v1"
    llm_token: Optional[str] = None
    system_prompt_path: Optional[str] = None
    data_dir: str = os.path.join(HERE, "data")
    style_import_paths: List[str] = field(default_factory=list)
    context_messages: int = 250
    style_top_k: int = 8
    search_top_k: int = 5
    max_search_iterations: int = 2
    max_input_tokens: int = 12000
    max_output_tokens: int = 600
    llm_timeout: float = 30.0
    max_parallel: int = 4
    dry_run: bool = True
    dry_run_preview: bool = False
    debounce: float = 10.0
    cooldown: float = 20.0
    max_batch_wait: float = 40.0
    same_author_extension: float = 3.0
    max_messages_per_response: int = 5
    max_pending: int = 30
    trigger_ttl: float = 180.0
    max_message_chars: int = 1500
    chars_per_second: float = 14.0
    min_delay: float = 0.8
    max_delay: float = 4.0
    media_wait: float = 15.0
    require_consent: bool = False
    cross_chat_style: bool = False
    notify_owner_on_defer: bool = True
    log_content: bool = False
    known_bot_ids: Set[int] = field(default_factory=set)
    extra_secrets: List[str] = field(default_factory=list)  # Recap/PG secrets never to be echoed

    def prompt_candidates(self) -> List[str]:
        if self.system_prompt_path:
            path = self.system_prompt_path
            return [path if os.path.isabs(path) else os.path.join(HERE, path)]
        return [
            os.path.join(self.data_dir, "assistant_system.md"),
            os.path.join(HERE, "prompts", "assistant_system.local.md"),
            os.path.join(HERE, "prompts", "assistant_system.md"),
        ]

    def scheduler_config(self) -> SchedulerConfig:
        return SchedulerConfig(
            debounce=self.debounce, cooldown=self.cooldown, max_batch_wait=self.max_batch_wait,
            same_author_extension=self.same_author_extension, max_pending=self.max_pending,
            trigger_ttl=self.trigger_ttl,
        )

    def secrets(self) -> List[str]:
        return [s for s in (self.bot_token, self.llm_token, *self.extra_secrets) if s]


# ---------------------------------------------------------------------------
# Trigger detection (pure)
# ---------------------------------------------------------------------------

def message_topic(msg) -> Optional[int]:
    """Forum topic of a message; None for the General topic and non-forum chats."""
    return msg.message_thread_id if getattr(msg, "is_topic_message", False) else None


def _has_content(msg) -> bool:
    return any(getattr(msg, a, None) for a in (
        "text", "caption", "photo", "voice", "video_note", "sticker", "animation", "video", "document", "audio",
    ))


def is_eligible(msg, owner_id: Optional[int] = None) -> bool:
    """
    A new message by a human participant (not the owner) that may trigger the
    assistant at all: no bots, channels, forwards, inline bots, edits, empty
    service messages or commands.
    """
    if msg is None:
        return False
    user = msg.from_user
    if user is None or user.is_bot or getattr(msg, "sender_chat", None) is not None:
        return False
    if owner_id is not None and user.id == owner_id:
        return False
    if getattr(msg, "forward_origin", None) is not None or getattr(msg, "via_bot", None) is not None:
        return False
    if getattr(msg, "edit_date", None) or not _has_content(msg):
        return False
    text = msg.text or msg.caption or ""
    return not text.lstrip().startswith("/")


def keyword_hit(text: str, keywords) -> Optional[str]:
    """The first keyword contained in *text* (plain substring, case-insensitive), else None."""
    low = (text or "").casefold()
    if not low:
        return None
    return next((k for k in keywords or [] if k and k.casefold() in low), None)


def detect_trigger(
    msg, assistant_id: Optional[int], assistant_username: Optional[str],
    owner_id: Optional[int] = None, owner_username: Optional[str] = None,
) -> Optional[str]:
    """
    'reply' (to the assistant bot), 'mention' (of the assistant bot),
    'owner_mention' (of the owner), 'owner_reply' (reply to the owner) or None.
    Uses entities and user ids only. Keyword and streak triggers depend on
    per-chat settings and are detected in AssistantRuntime.observe.
    """
    if assistant_id is None or not is_eligible(msg, owner_id):
        return None

    reply = msg.reply_to_message
    # In forums every topic message "replies" to the topic root; that is not a reply.
    if reply is not None and getattr(reply, "forum_topic_created", None) is not None:
        reply = None
    if reply is not None and reply.from_user is not None and reply.from_user.id == assistant_id:
        return "reply"

    from telegram import MessageEntity
    types = [MessageEntity.MENTION, MessageEntity.TEXT_MENTION]
    try:
        entities = msg.parse_entities(types) if msg.text else msg.parse_caption_entities(types)
    except Exception:
        entities = {}
    bot_tag = f"@{(assistant_username or '').lower()}"
    owner_tag = f"@{(owner_username or '').lower()}"
    kind = None
    for entity, value in entities.items():
        if entity.type == MessageEntity.MENTION:
            if assistant_username and value.lower() == bot_tag:
                return "mention"
            if owner_username and value.lower() == owner_tag:
                kind = "owner_mention"
        elif entity.type == MessageEntity.TEXT_MENTION and entity.user:
            if entity.user.id == assistant_id:
                return "mention"
            if owner_id is not None and entity.user.id == owner_id:
                kind = "owner_mention"
    if kind:
        return kind
    if reply is not None and owner_id is not None and reply.from_user is not None and reply.from_user.id == owner_id:
        return "owner_reply"
    return None


# Per-chat settings (stored in the chat row "config", edited in the admin panel).
CHAT_DEFAULTS: Dict[str, Any] = {
    "owner_wait_seconds": None,   # None: ASSISTANT_OWNER_WAIT_SECONDS
    "tag_owner": True,            # answer tags of the owner (after the wait)
    "tag_bot": True,              # answer tags of the assistant bot
    "reply_owner": False,         # treat replies to the owner like tags (after the wait)
    "all_taggers": False,         # tags from everybody, not only allowed_taggers
    "allowed_taggers": [],        # user ids whose tags are answered
    "keywords": [],               # answer messages containing any of them (substring, any case)
    "streak_messages": 0,         # N messages in a row by one person without an answer; 0: off
    "streak_seconds": 300,        # ... and nobody (incl. the owner) wrote for that long
    "dry_run": None,              # None: ASSISTANT_DRY_RUN
    "require_consent": None,      # None: ASSISTANT_REQUIRE_CONSENT
    "people": {},                 # user id -> display name (seen participants)
}


def chat_config(row: Optional[dict]) -> Dict[str, Any]:
    conf = dict(CHAT_DEFAULTS)
    if row and isinstance(row.get("config"), dict):
        conf.update({k: v for k, v in row["config"].items() if k in CHAT_DEFAULTS})
    conf["allowed_taggers"] = [int(u) for u in conf.get("allowed_taggers") or []]
    conf["keywords"] = [str(k) for k in conf.get("keywords") or [] if str(k).strip()]
    conf["streak_messages"] = int(conf.get("streak_messages") or 0)
    conf["streak_seconds"] = float(conf.get("streak_seconds") or CHAT_DEFAULTS["streak_seconds"])
    conf["people"] = {str(k): str(v) for k, v in (conf.get("people") or {}).items()}
    return conf


def _media_kind(msg) -> Optional[str]:
    if getattr(msg, "photo", None):
        return "photo"
    if getattr(msg, "voice", None):
        return "voice"
    if getattr(msg, "video_note", None):
        return "video_note"
    return None


def reply_delay(text: str, cfg: AssistantConfig) -> float:
    """Readability pause before a follow-up message."""
    return max(cfg.min_delay, min(cfg.max_delay, len(text or "") / max(cfg.chars_per_second, 1.0)))


# ---------------------------------------------------------------------------
# History access (injected by recap.py to avoid importing the __main__ module)
# ---------------------------------------------------------------------------

@dataclass
class HistoryAccess:
    snapshot: Callable[[int], Any]                    # async (chat_id) -> List[ChatMessage]
    add_assistant_message: Callable[[Any], Any]       # async (telegram.Message) -> None


async def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embeddings with the existing Recap embedding model/configuration."""
    import recap_search

    def run():
        resp = recap_search._get_client().embeddings.create(model=recap_search.EMBEDDING_MODEL, input=texts)
        return [d.embedding for d in resp.data]
    return await asyncio.to_thread(run)


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

class AssistantRuntime:
    def __init__(
        self, cfg: AssistantConfig, *, store, llm: llm_mod.AssistantLLM, history: HistoryAccess,
        sender_bot=None, notify_bot=None, clock: Optional[Clock] = None,
        embed_fn: Optional[Callable] = None, retrieve_fn: Optional[Callable] = None,
        recap_bot_id: Optional[int] = None,
    ):
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.history = history
        self.bot = sender_bot
        self.notify_bot = notify_bot
        self.clock = clock or Clock()
        self.embed_fn = embed_fn
        self.retrieve_fn = retrieve_fn
        self.recap_bot_id = recap_bot_id
        self.assistant_id: Optional[int] = getattr(sender_bot, "id", None)
        self.assistant_username: Optional[str] = getattr(sender_bot, "username", None)
        self.prompts = llm_mod.PromptStore(cfg.prompt_candidates())
        self.scheduler = AssistantScheduler(self.process_batch, cfg.scheduler_config(), self.clock)
        self._consent_cache: Dict[int, tuple] = {}
        self.album_members: "OrderedDict[str, Set[int]]" = OrderedDict()
        self.dry_runs: deque = deque(maxlen=20)
        self.rng = random.Random()  # response shapes (replaced by a seeded one in tests)
        self.clear_requests: Dict[int, float] = {}       # chat id -> expires
        self.pending_uploads: Dict[str, dict] = {}       # token -> uploaded file awaiting a target chat
        self.people: Dict[int, "OrderedDict[int, str]"] = {}  # chat -> participants seen (memory)
        # (chat, topic) -> (user id, messages in a row) for streak triggers.
        self.streaks: "OrderedDict[tuple, tuple]" = OrderedDict()
        self.pending_input: Optional[dict] = None  # admin panel: waiting for the owner's text (keywords)
        self.known_chats: Dict[int, str] = {}            # group chats seen by the Recap bot
        self.owner_username: str = cfg.owner_username
        self.admin_app = None
        self.import_task: Optional[asyncio.Task] = None
        self.stats = {
            "triggers": 0, "no_consent": 0, "batches": 0, "sent": 0, "ignored": 0, "deferred": 0,
            "invalid": 0, "errors": 0, "regenerated": 0, "partial": 0,
        }
        self.last_error = ""
        self.last_batch_at: Optional[str] = None

    # -- helpers ------------------------------------------------------------

    def is_live(self, conf: Dict[str, Any]) -> bool:
        dry = self.cfg.dry_run if conf.get("dry_run") is None else bool(conf["dry_run"])
        return not dry and self.bot is not None

    def consent_required(self, conf: Dict[str, Any]) -> bool:
        return self.cfg.require_consent if conf.get("require_consent") is None else bool(conf["require_consent"])

    def owner_wait(self, conf: Dict[str, Any]) -> float:
        wait = conf.get("owner_wait_seconds")
        return float(self.cfg.owner_wait if wait is None else wait)

    async def chat_row(self, chat_id: int) -> Optional[dict]:
        try:
            return await self.store.get_chat(chat_id)
        except Exception as exc:
            logger.warning("assistant.store_unavailable chat_id=%s: %s", chat_id, exc)
            return None

    async def chat_conf(self, chat_id: int) -> Dict[str, Any]:
        return chat_config(await self.chat_row(chat_id))

    @property
    def assistant_ids(self) -> Set[int]:
        return {self.assistant_id} if self.assistant_id else set()

    @property
    def excluded_user_ids(self) -> Set[int]:
        ids = set(self.cfg.known_bot_ids) | self.assistant_ids
        if self.recap_bot_id:
            ids.add(self.recap_bot_id)
        return ids

    def allowed(self, chat_id: int) -> bool:
        """Group chats only; ASSISTANT_ALLOWED_CHAT_IDS (if set) is a hard cap."""
        if chat_id > 0:
            return False
        return not self.cfg.allowed_chat_ids or chat_id in self.cfg.allowed_chat_ids

    async def chat_enabled(self, chat_id: int) -> bool:
        if not self.allowed(chat_id):
            return False
        try:
            return await self.store.is_enabled(chat_id)
        except Exception as exc:
            logger.warning("assistant.store_unavailable chat_id=%s: %s", chat_id, exc)
            return False

    async def consented(self, chat_id: int, conf: Optional[Dict[str, Any]] = None) -> Optional[Set[int]]:
        """Consenting user ids (owner included), or None when consent is not enforced."""
        if conf is None:
            conf = await self.chat_conf(chat_id)
        if not self.consent_required(conf):
            return None
        cached = self._consent_cache.get(chat_id)
        if cached and cached[1] > time.monotonic():
            return cached[0]
        try:
            users = set(await self.store.consented(chat_id))
        except Exception as exc:
            logger.warning("assistant.consent_unavailable chat_id=%s: %s", chat_id, exc)
            users = set()
        if self.cfg.owner_user_id:
            users.add(self.cfg.owner_user_id)
        self._consent_cache[chat_id] = (users, time.monotonic() + 60)
        return users

    def invalidate_consent(self, chat_id: int) -> None:
        self._consent_cache.pop(chat_id, None)

    def note_album(self, media_group_id: str, message_id: int) -> None:
        self.album_members.setdefault(media_group_id, set()).add(message_id)
        while len(self.album_members) > 500:
            self.album_members.popitem(last=False)

    def _content(self, text: str) -> str:
        return text if self.cfg.log_content else f"<{len(text or '')} chars>"

    # -- observer -----------------------------------------------------------

    def remember_person(self, chat_id: int, user) -> None:
        if user is None or user.is_bot:
            return
        people = self.people.setdefault(chat_id, OrderedDict())
        people.pop(user.id, None)
        people[user.id] = (user.full_name or user.username or str(user.id))[:40]
        while len(people) > 60:
            people.popitem(last=False)

    async def observe(self, msg) -> None:
        """Cheap per-message hook: no LLM, no embeddings, no Telegram calls."""
        chat = msg.chat
        if chat is None or chat.type == "private" or not self.allowed(chat.id):
            return
        self.known_chats[chat.id] = chat.title or str(chat.id)
        user = msg.from_user
        self.remember_person(chat.id, user)
        if user is not None and user.id == self.cfg.owner_user_id and user.username:
            self.owner_username = user.username
        row = await self.chat_row(chat.id)
        if not row or not row.get("enabled"):
            return
        conf = chat_config(row)
        topic = message_topic(msg)
        if getattr(msg, "media_group_id", None) and getattr(msg, "photo", None):
            self.note_album(msg.media_group_id, msg.message_id)
        text = msg.text or msg.caption or ""
        reply = msg.reply_to_message
        reply_id = reply.message_id if reply is not None and getattr(reply, "forum_topic_created", None) is None else None

        if user is not None and user.id == self.cfg.owner_user_id:
            if not text.lstrip().startswith("/"):
                self.streaks.pop((chat.id, topic), None)
                self.scheduler.owner_message(chat.id, topic, reply_id)
            return

        eligible = is_eligible(msg, self.cfg.owner_user_id)
        streak = 0
        if eligible:
            # Somebody else wrote: a held streak of another person got its answer.
            self.scheduler.participant_message(chat.id, topic, user.id)
            streak = self._count_streak(chat.id, topic, user.id)
        kind = detect_trigger(
            msg, self.assistant_id, self.assistant_username, self.cfg.owner_user_id, self.owner_username,
        )
        if kind is None and eligible and keyword_hit(text, conf["keywords"]):
            kind = "keyword"
        if kind is None and eligible and conf["streak_messages"] >= 2 and streak >= conf["streak_messages"]:
            kind = "streak"
        if kind is None:
            self.scheduler.note_message(chat.id, user.id if user else None)
            return
        hold = 0.0
        if kind != "reply":
            enabled_kind = {
                "mention": conf["tag_bot"], "owner_mention": conf["tag_owner"], "owner_reply": conf["reply_owner"],
                "keyword": True, "streak": True,
            }[kind]
            tagger_ok = conf["all_taggers"] or user.id in conf["allowed_taggers"]
            if not (enabled_kind and tagger_ok):
                logger.info("assistant.trigger_not_allowed chat_id=%s msg_id=%s kind=%s", chat.id, msg.message_id, kind)
                self.scheduler.note_message(chat.id, user.id)
                return
            if kind in ("owner_mention", "owner_reply", "keyword"):
                hold = self.owner_wait(conf)
            elif kind == "streak":
                hold = conf["streak_seconds"]
        allowed = await self.consented(chat.id, conf)
        if allowed is not None and user.id not in allowed:
            self.stats["no_consent"] += 1
            logger.info("assistant.trigger_without_consent chat_id=%s msg_id=%s", chat.id, msg.message_id)
            return
        self.stats["triggers"] += 1
        trigger = Trigger(
            chat_id=chat.id, message_id=msg.message_id, topic_id=topic, user_id=user.id,
            user_name=user.full_name or user.username or str(user.id), kind=kind, text=text,
            received_at=self.clock.now(), date=msg.date, reply_to_message_id=reply_id,
            reply_to_text=(reply.text or reply.caption) if reply_id else None,
            media_kind=_media_kind(msg), media_group_id=getattr(msg, "media_group_id", None),
            hold_seconds=hold,
        )
        logger.info(
            "assistant.trigger chat_id=%s msg_id=%s kind=%s topic=%s media=%s hold=%.0f",
            chat.id, msg.message_id, kind, topic, trigger.media_kind, hold,
        )
        self.scheduler.add_trigger(trigger)
        if kind == "streak":
            self.streaks[(chat.id, topic)] = (user.id, 0)  # the next streak needs N new messages

    def _count_streak(self, chat_id: int, topic: Optional[int], user_id: int) -> int:
        """Messages in a row by *user_id* in this chat/topic, this one included."""
        key = (chat_id, topic)
        prev = self.streaks.pop(key, None)
        count = prev[1] + 1 if prev and prev[0] == user_id else 1
        self.streaks[key] = (user_id, count)
        while len(self.streaks) > 2000:
            self.streaks.popitem(last=False)
        return count

    # -- batch pipeline -----------------------------------------------------

    async def process_batch(self, batch: Batch) -> BatchOutcome:
        outcome = BatchOutcome()
        chat_id = batch.chat_id
        self.stats["batches"] += 1
        self.last_batch_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if not await self.chat_enabled(chat_id):
            return outcome
        prompt = self.prompts.get()
        if prompt is None:
            self.last_error = "system prompt missing"
            logger.error("assistant.prompt_missing batch=%s paths=%s", batch.batch_id, self.prompts.paths)
            return outcome
        conf = await self.chat_conf(chat_id)
        live = self.is_live(conf)
        consented = await self.consented(chat_id, conf)
        topics: "OrderedDict[Optional[int], List[Trigger]]" = OrderedDict()
        for t in batch.triggers:
            if t.message_id in batch.owner_resolved:
                continue
            if consented is not None and t.user_id not in consented:
                continue
            topics.setdefault(t.topic_id, []).append(t)
        for topic, triggers in topics.items():
            if batch.cancelled:
                break
            try:
                await self._process_topic(batch, topic, triggers, prompt, consented, outcome, live)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stats["errors"] += 1
                self.last_error = type(exc).__name__
                logger.exception("assistant.topic_failed batch=%s topic=%s: %s", batch.batch_id, topic, exc)
        return outcome

    async def _wait_for_media(self, chat_id: int, triggers: List[Trigger]) -> None:
        """Wait (bounded) until image descriptions / transcripts of trigger media exist."""
        pending = [t for t in triggers if t.media_kind]
        if not pending:
            return
        deadline = self.clock.now() + self.cfg.media_wait
        while True:
            history = await self.history.snapshot(chat_id)
            missing = [t for t in pending if not self._enriched(t, history)]
            if not missing or self.clock.now() >= deadline:
                if missing:
                    logger.warning("assistant.media_unavailable chat_id=%s count=%s", chat_id, len(missing))
                return
            await self.clock.sleep(0.5)

    def _enriched(self, t: Trigger, history) -> bool:
        ids = {t.message_id} | self.album_members.get(t.media_group_id or "", set())
        for cm in history:
            if t.media_kind == "photo" and cm.content_kind == "image_description" and cm.message_id in ids:
                return True
            if t.media_kind in ("voice", "video_note") and cm.media_source_message_id == t.message_id:
                return True
        return False

    async def _recent_messages(self, chat_id: int, topic: Optional[int], triggers: List[Trigger]) -> List[llm_mod.CtxMessage]:
        history = await self.history.snapshot(chat_id)
        msgs = [llm_mod.from_chat_message(cm) for cm in history]
        msgs = [m for m in msgs if m.topic_id == topic]
        if len(msgs) < self.cfg.context_messages:
            msgs = llm_mod.merge_history(msgs, await self._db_supplement(chat_id, topic, msgs))
        present = {m.message_id for m in msgs}
        for t in triggers:  # a trigger is always in context, even before enrichment
            if t.message_id not in present:
                label = {"photo": "[photo] ", "voice": "[voice message] ", "video_note": "[video note] "}.get(t.media_kind or "", "")
                msgs.append(llm_mod.CtxMessage(
                    message_id=t.message_id, user_id=t.user_id, user_name=t.user_name,
                    text=label + (t.text or ""), date=t.date, reply_to_message_id=t.reply_to_message_id,
                    reply_to_text=t.reply_to_text, topic_id=topic,
                ))
        msgs = llm_mod.merge_history(msgs, [])
        return msgs[-self.cfg.context_messages:] if len(msgs) > self.cfg.context_messages else msgs

    async def _db_supplement(self, chat_id: int, topic: Optional[int], msgs) -> List[llm_mod.CtxMessage]:
        import recap_db
        try:
            if not (recap_db.is_enabled() and recap_db.has_pool() and await recap_db.is_search_enabled(chat_id)):
                return []
            before = msgs[0].date if msgs else None
            rows = await recap_db.get_recent_messages(chat_id, self.cfg.context_messages - len(msgs), before)
        except Exception as exc:
            logger.warning("assistant.db_context_failed chat_id=%s: %s", chat_id, exc)
            return []
        out = []
        for r in rows:
            m = llm_mod.from_db_row(r)
            if topic is None or m.topic_id == topic:
                out.append(m)
        return out

    async def _style_block(self, chat_id: int, recent: List[llm_mod.CtxMessage], triggers: List[Trigger],
                           consented: Optional[Set[int]]) -> tuple:
        lines = []
        for m in recent[-style_mod.RETRIEVAL_LINES:]:
            if m.redacted:
                continue
            name = "me" if m.user_id == self.cfg.owner_user_id else m.user_name
            lines.append(f"{name}: {' '.join((m.text or '').split())[:style_mod.CONTEXT_TEXT_CHARS]}")
        query = "\n".join(lines)
        embedding = None
        if self.embed_fn is not None and getattr(self.store, "supports_embeddings", False):
            try:
                embedding = (await self.embed_fn([query or " "]))[0]
            except Exception as exc:
                logger.warning("assistant.style_embedding_failed chat_id=%s: %s", chat_id, exc)
        try:
            candidates = await self.store.search(
                chat_id, query, embedding, consented, self.cfg.cross_chat_style, 40
            )
        except Exception as exc:
            logger.warning("assistant.style_search_failed chat_id=%s: %s", chat_id, exc)
            candidates = []
        technical = any(style_mod._TECH_RE.search(t.text or "") for t in triggers)
        examples = style_mod.select_diverse(
            candidates, self.cfg.style_top_k, interlocutor_id=triggers[-1].user_id,
            technical=technical, current_chat=chat_id,
        )
        return llm_mod.render_style_examples(examples, chat_id), len(examples)

    async def _knowledge(self, chat_id: int, topic: Optional[int], queries: List[str],
                         consented: Optional[Set[int]], seen: Set[int]) -> List[llm_mod.Evidence]:
        allowed = None if consented is None else set(consented)
        return await llm_mod.knowledge_search(
            chat_id, queries, topic_id=topic, allowed_authors=allowed,
            exclude_user_ids=self.excluded_user_ids, top_k=self.cfg.search_top_k,
            seen=seen, retrieve=self.retrieve_fn,
        )

    async def _knowledge_available(self, chat_id: int) -> bool:
        if self.retrieve_fn is not None:
            return True
        import recap_db
        try:
            return recap_db.is_enabled() and recap_db.has_pool() and await recap_db.is_search_enabled(chat_id)
        except Exception:
            return False

    async def _build_parts(self, batch: Batch, topic, triggers, consented, system_tokens, reserved_tokens):
        recent = await self._recent_messages(batch.chat_id, topic, triggers)
        recent = llm_mod.apply_consent(recent, consented, self.cfg.owner_user_id or 0, self.assistant_ids)
        budget = max(1000, self.cfg.max_input_tokens - system_tokens - reserved_tokens - 600)
        packed = llm_mod.pack_context(
            recent, [t.message_id for t in triggers], budget, self.cfg.context_messages,
            self.cfg.owner_user_id or 0, self.assistant_ids,
        )
        allowed_targets = {m.message_id for m in packed if m.message_id > 0 and not m.redacted}
        allowed_targets |= {t.message_id for t in triggers}
        parts = llm_mod.PromptParts(
            chat_title=str(batch.chat_id), topic_id=topic, context=packed, triggers=triggers,
            clusters=llm_mod.cluster_triggers(triggers), allowed_targets=allowed_targets,
            owner_id=self.cfg.owner_user_id or 0, assistant_ids=self.assistant_ids,
        )
        return parts, recent

    def _changed_since(self, recent_before, recent_after, triggers: List[Trigger], batch: Batch, topic) -> bool:
        """Critical context change during generation (owner wrote, an asker added something)."""
        if topic in batch.owner_active_topics:
            return True
        before = {m.message_id for m in recent_before}
        authors = {t.user_id for t in triggers}
        ids = {t.message_id for t in triggers}
        for m in recent_after:
            if m.message_id in before or m.ai_generated:
                continue
            if m.user_id in authors or m.reply_to_message_id in ids or m.user_id == self.cfg.owner_user_id:
                return True
        return False

    async def _process_topic(self, batch: Batch, topic, triggers: List[Trigger], prompt, consented,
                             outcome: BatchOutcome, live: bool = False):
        cid = batch.batch_id
        chat_id = batch.chat_id
        await self._wait_for_media(chat_id, triggers)
        knowledge_ok = await self._knowledge_available(chat_id)
        plan = llm_mod.plan_route([t.text for t in triggers], knowledge_ok)
        if plan.route == llm_mod.ROUTE_IGNORE:
            return
        owner = self.cfg.owner_name or (f"the owner (Telegram user id {self.cfg.owner_user_id})")
        system = prompt.text + "\n\n" + llm_mod.CONTRACT_RULES.format(
            owner=owner, max_messages=self.cfg.max_messages_per_response, max_chars=self.cfg.max_message_chars,
        )
        system_tokens = llm_mod.estimate_tokens(system)

        recent_raw = await self._recent_messages(chat_id, topic, triggers)
        recent_raw = llm_mod.apply_consent(recent_raw, consented, self.cfg.owner_user_id or 0, self.assistant_ids)
        style_block, n_style = await self._style_block(chat_id, recent_raw, triggers, consented)
        seen: Set[int] = set()
        evidence = await self._knowledge(chat_id, topic, plan.prefetch_queries, consented, seen) if plan.prefetch_queries else []
        reserved = llm_mod.estimate_tokens(style_block) + 1500 * (1 + (self.cfg.max_search_iterations if knowledge_ok else 0)) // 2
        parts, recent = await self._build_parts(batch, topic, triggers, consented, system_tokens, reserved)
        parts.style_block = style_block
        logger.info(
            "assistant.route batch=%s topic=%s route=%s triggers=%s context=%s style=%s evidence=%s",
            cid, topic, plan.route, len(triggers), len(parts.context), n_style, len(evidence),
        )

        async def search_fn(queries):
            return await self._knowledge(chat_id, topic, queries, consented, seen)

        shape, shape_hint = llm_mod.pick_shape(self.rng)
        logger.info("assistant.shape batch=%s topic=%s shape=%s", cid, topic, shape)
        typing = self._start_typing(chat_id, topic, live)
        try:
            decision, info = await llm_mod.decide(
                self.llm, system, parts, evidence=evidence,
                max_searches=self.cfg.max_search_iterations if knowledge_ok else 0,
                search_fn=search_fn if knowledge_ok else None,
                max_messages=self.cfg.max_messages_per_response, max_chars=self.cfg.max_message_chars,
                cid=cid, secrets=self.cfg.secrets(), note=shape_hint,
            )
            if decision.action in ("reply", "defer_to_owner") and not batch.cancelled:
                after = await self._recent_messages(chat_id, topic, triggers)
                if self._changed_since(recent, after, triggers, batch, topic):
                    self.stats["regenerated"] += 1
                    logger.info("assistant.regenerate batch=%s topic=%s", cid, topic)
                    parts, recent = await self._build_parts(batch, topic, triggers, consented, system_tokens, reserved)
                    parts.style_block = style_block
                    decision, _ = await llm_mod.decide(
                        self.llm, system, parts, evidence=evidence, max_searches=0, search_fn=None,
                        max_messages=self.cfg.max_messages_per_response, max_chars=self.cfg.max_message_chars,
                        cid=cid, secrets=self.cfg.secrets(),
                        note="The conversation changed while you were answering. Re-check whether a reply is still needed; "
                             "if the owner or someone else has already answered, use ignore.\n\n" + shape_hint,
                    )
        except llm_mod.LLMError as exc:
            self.stats["errors"] += 1
            self.last_error = f"llm: {exc}"
            return
        finally:
            if typing is not None:
                typing.cancel()

        if info.get("validation_failures"):
            self.stats["invalid"] += info["validation_failures"]
        if decision.action == "reply":
            decision.chains = [
                c for c in decision.chains if not set(c.covered_trigger_ids) <= batch.owner_resolved
            ]
            if not decision.chains:
                decision = llm_mod.Decision("ignore", reason="owner_answered")
        if batch.cancelled or not await self.chat_enabled(chat_id):
            logger.info("assistant.batch_discarded batch=%s reason=disabled", cid)
            return
        if decision.action == "reply":
            delayed = {t.message_id for t in triggers if t.kind in ("owner_mention", "owner_reply", "keyword", "streak")}
            await self._dispatch(batch, topic, decision, outcome, live, delayed)
        elif decision.action == "defer_to_owner":
            self.stats["deferred"] += 1
            logger.info("assistant.defer batch=%s reason=%s", cid, decision.reason)
            await self._notify_owner_defer(chat_id, triggers, decision, live)
        else:
            self.stats["ignored"] += 1
            logger.info("assistant.ignore batch=%s reason=%s", cid, decision.reason)

    # -- delivery -----------------------------------------------------------

    def _start_typing(self, chat_id: int, topic, live: bool) -> Optional[asyncio.Task]:
        if not live:
            return None

        async def loop():
            from telegram.constants import ChatAction
            while True:
                try:
                    await self.bot.send_chat_action(chat_id, ChatAction.TYPING, message_thread_id=topic)
                except Exception as exc:
                    logger.debug("assistant.typing_failed: %s", exc)
                await self.clock.sleep(4.0)
        return asyncio.ensure_future(loop())

    async def _send(self, chat_id: int, topic, text: str, reply_to: Optional[int]):
        from telegram import LinkPreviewOptions, ReplyParameters
        from telegram.error import RetryAfter
        kwargs: Dict[str, Any] = dict(
            chat_id=chat_id, text=text, message_thread_id=topic,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
        )
        if reply_to:
            kwargs["reply_parameters"] = ReplyParameters(message_id=reply_to, allow_sending_without_reply=True)
        for attempt in range(2):
            try:
                return await self.bot.send_message(**kwargs)
            except RetryAfter as exc:
                wait = exc.retry_after
                wait = wait.total_seconds() if hasattr(wait, "total_seconds") else float(wait)
                logger.warning("assistant.telegram_retry_after chat_id=%s seconds=%s", chat_id, wait)
                if attempt == 0 and wait <= 60:
                    await self.clock.sleep(wait)
                    continue
                raise

    async def _dispatch(self, batch: Batch, topic, decision: llm_mod.Decision, outcome: BatchOutcome,
                        live: bool, delayed: Optional[Set[int]] = None) -> None:
        chat_id = batch.chat_id
        single_chain = len(decision.chains) == 1
        planned = decision.message_count
        sent_here = 0
        for chain in decision.chains:
            for i, msg in enumerate(chain.messages):
                if batch.cancelled or not await self.chat_enabled(chat_id):
                    logger.info("assistant.dispatch_stopped batch=%s sent=%s", batch.batch_id, sent_here)
                    return
                if i == 0:
                    # An answer to a delayed tag (minutes later) always quotes it.
                    plain_ok = single_chain and msg.delivery == "plain" and chain.target_message_id not in (delayed or ())
                    reply_to = None if plain_ok else chain.target_message_id
                else:
                    reply_to = chain.target_message_id if msg.delivery == "reply" else None
                if outcome.sent_count > 0:
                    if live:
                        try:
                            from telegram.constants import ChatAction
                            await self.bot.send_chat_action(chat_id, ChatAction.TYPING, message_thread_id=topic)
                        except Exception:
                            pass
                    await self.clock.sleep(reply_delay(msg.text, self.cfg))
                if not live:
                    self.dry_runs.append({
                        "batch": batch.batch_id, "chat_id": chat_id, "topic": topic,
                        "reply_to": reply_to, "text": msg.text,
                    })
                    logger.info(
                        "assistant.dry_run_message batch=%s reply_to=%s text=%s",
                        batch.batch_id, reply_to, self._content(msg.text),
                    )
                else:
                    try:
                        sent = await self._send(chat_id, topic, msg.text, reply_to)
                    except Exception as exc:
                        self.stats["partial"] += 1 if outcome.sent_count else 0
                        self.stats["errors"] += 1
                        self.last_error = f"telegram: {type(exc).__name__}"
                        logger.warning(
                            "assistant.delivery_failed batch=%s sent=%s planned=%s error=%s",
                            batch.batch_id, sent_here, planned, type(exc).__name__,
                        )
                        return  # never resend blindly; the rest of the batch is dropped
                    await self._after_sent(batch, topic, sent, reply_to)
                if outcome.first_sent_at is None:
                    outcome.first_sent_at = self.clock.now()
                outcome.sent_count += 1
                sent_here += 1
                self.stats["sent"] += 1
        logger.info(
            "assistant.dispatched batch=%s chains=%s messages=%s live=%s",
            batch.batch_id, len(decision.chains), sent_here, live,
        )
        if not live and self.cfg.dry_run_preview:
            await self._preview_to_owner(batch, decision)

    async def _after_sent(self, batch: Batch, topic, sent, reply_to) -> None:
        self.streaks.pop((batch.chat_id, topic), None)  # the assistant answered: a streak starts anew
        try:
            await self.store.record_sent(batch.chat_id, sent.message_id, batch.batch_id, topic, reply_to)
        except Exception as exc:
            logger.warning("assistant.provenance_failed: %s", exc)
        try:
            await self.history.add_assistant_message(sent)
        except Exception as exc:
            logger.warning("assistant.history_add_failed: %s", exc)

    async def _notify_owner(self, text: str) -> None:
        """Private notice to the owner from the assistant bot (his admin chat)."""
        bot = self.notify_bot or self.bot
        if bot is None or not self.cfg.owner_user_id:
            return
        try:
            await bot.send_message(chat_id=self.cfg.owner_user_id, text=text[:3900])
        except Exception as exc:
            logger.info("assistant.owner_notify_failed: %s", type(exc).__name__)

    async def _notify_owner_defer(self, chat_id: int, triggers: List[Trigger], decision, live: bool) -> None:
        if not (live and self.cfg.notify_owner_on_defer):
            return
        import recap_search
        prefix = recap_search._link_prefix(chat_id, None)
        refs = ", ".join(f"{prefix}{t.message_id}" if prefix else f"#{t.message_id}" for t in triggers)
        note = f"\nЗаметка: {decision.note}" if decision.note else ""
        await self._notify_owner(f"🤖 Ассистент передал вам вопрос ({decision.reason}): {refs}{note}")

    async def _preview_to_owner(self, batch: Batch, decision) -> None:
        lines = [f"🧪 Dry-run, чат {batch.chat_id}, батч {batch.batch_id}:"]
        for ch in decision.chains:
            lines.append(f"↩ {ch.target_message_id}:")
            lines.extend(f"  • {m.text}" for m in ch.messages)
        await self._notify_owner("\n".join(lines))

    # -- status -------------------------------------------------------------

    async def status_text(self, chat_id: int) -> str:
        prompt = self.prompts.get()
        row = await self.chat_row(chat_id)
        conf = chat_config(row)
        sched = self.scheduler.status(chat_id) or {"state": "idle", "pending": 0, "held": 0, "cooldown_left": 0.0}
        try:
            style = await self.store.stats(chat_id)
        except Exception:
            style = {}
        consented = await self.consented(chat_id, conf)
        lines = [
            f"Чат: {(row or {}).get('title') or chat_id} ({chat_id})",
            f"Ассистент: {'включён' if row and row.get('enabled') else 'выключен'}",
            f"Режим: {'боевой' if self.is_live(conf) else 'dry-run (сообщения не отправляются)'}",
            f"Бот ассистента: @{self.assistant_username or '—'}",
            f"Модель: {self.cfg.model}",
            f"Системный промпт: {prompt_label(prompt)}",
            f"Хранилище: {getattr(self.store, 'kind', '?')}; примеров стиля: {style.get('total', 0)}",
            f"Согласие: {'обязательно' if consented is not None else 'не требуется'}"
            + (f", дали согласие: {len(consented) - 1}" if consented is not None else ""),
            f"Очередь: {sched['pending']}, ждут моего ответа: {sched.get('held', 0)}, "
            f"состояние: {sched['state']}, cooldown: {sched['cooldown_left']:.0f} с",
            "Статистика: " + ", ".join(f"{k}={v}" for k, v in self.stats.items()),
            f"LLM: запросов {self.llm.stats['requests']}, токенов "
            f"{self.llm.stats['prompt_tokens']}+{self.llm.stats['completion_tokens']}"
            + (f", стоимость ${self.llm.stats['cost']:.4f}" if self.llm.stats["cost"] else ""),
        ]
        if self.last_batch_at:
            lines.append(f"Последний батч: {self.last_batch_at}")
        if self.last_error:
            lines.append(f"Последняя ошибка: {self.last_error}")
        return "\n".join(lines)

    async def global_status_text(self) -> str:
        prompt = self.prompts.get()
        chats = await self.active_chats()
        enabled = [c for c in chats if c.get("enabled")]
        return "\n".join([
            f"Бот ассистента: @{self.assistant_username or '—'}",
            f"Модель: {self.cfg.model}",
            f"Системный промпт: {prompt_label(prompt)}",
            f"Хранилище: {getattr(self.store, 'kind', '?')}",
            f"Режим по умолчанию: {'dry-run' if self.cfg.dry_run else 'боевой'}",
            f"Чатов: {len(chats)}, включено: {len(enabled)}",
            "Статистика: " + ", ".join(f"{k}={v}" for k, v in self.stats.items()),
            f"LLM: запросов {self.llm.stats['requests']}, токенов "
            f"{self.llm.stats['prompt_tokens']}+{self.llm.stats['completion_tokens']}"
            + (f", стоимость ${self.llm.stats['cost']:.4f}" if self.llm.stats["cost"] else ""),
            f"Импорт выполняется: {'да' if self.import_task and not self.import_task.done() else 'нет'}",
        ] + ([f"Последняя ошибка: {self.last_error}"] if self.last_error else []))

    # -- chats --------------------------------------------------------------

    async def active_chats(self) -> List[dict]:
        """Group chats the assistant bot is in (or that are enabled), allowed only."""
        try:
            rows = await self.store.list_chats()
        except Exception as exc:
            logger.warning("assistant.list_chats_failed: %s", exc)
            return []
        return [
            r for r in rows
            if self.allowed(r["chat_id"]) and (r.get("enabled") or r.get("member_status") in ACTIVE_MEMBER)
        ]

    async def discover_chats(self) -> None:
        """Check group chats seen by the Recap bot for the assistant bot's membership."""
        if self.bot is None or self.assistant_id is None:
            return
        try:
            rows = {r["chat_id"]: r for r in await self.store.list_chats()}
        except Exception:
            rows = {}
        candidates = set(self.known_chats) | set(self.cfg.allowed_chat_ids)
        for chat_id in sorted(candidates):
            if not self.allowed(chat_id):
                continue
            if rows.get(chat_id, {}).get("member_status") in ACTIVE_MEMBER and rows[chat_id].get("title"):
                continue
            try:
                member = await self.bot.get_chat_member(chat_id, self.assistant_id)
            except Exception:
                continue
            title = self.known_chats.get(chat_id)
            if not title:
                try:
                    title = (await self.bot.get_chat(chat_id)).title
                except Exception:
                    title = str(chat_id)
            await self.store.update_chat(chat_id, title=title, member_status=member.status)

    def people_for(self, chat_id: int, conf: Dict[str, Any]) -> "OrderedDict[int, str]":
        merged: "OrderedDict[int, str]" = OrderedDict((int(k), v) for k, v in conf["people"].items())
        for uid, name in self.people.get(chat_id, {}).items():
            merged.pop(uid, None)
            merged[uid] = name
        for uid in conf["allowed_taggers"]:
            merged.setdefault(uid, str(uid))
        merged.pop(self.cfg.owner_user_id, None)
        return OrderedDict(list(merged.items())[-40:])

    async def update_conf(self, chat_id: int, **changes) -> Dict[str, Any]:
        row = await self.chat_row(chat_id)
        stored = dict((row or {}).get("config") or {})
        stored.update(changes)
        await self.store.update_chat(chat_id, config=stored, user_id=self.cfg.owner_user_id)
        self.invalidate_consent(chat_id)
        return chat_config({"config": stored})

    # -- import -------------------------------------------------------------

    async def run_import(self, path: str, name: str, target_chat_id: int, progress=None) -> style_mod.ImportReport:
        report = await style_mod.import_file(
            self.store, path, owner_id=self.cfg.owner_user_id, name=name, target_chat_id=target_chat_id,
            bot_ids=self.excluded_user_ids, embed_fn=self.embed_fn, progress=progress,
        )
        try:
            await self.store.mark_import(style_mod.file_fingerprint(path), {"file": name, "summary": report.summary()})
        except Exception as exc:
            logger.warning("assistant.import_mark_failed: %s", exc)
        return report

    async def auto_import(self) -> None:
        """
        Import ASSISTANT_STYLE_IMPORT_PATH files once (fingerprinted). Examples
        go to their verified source chats (restricted to the allowlist if set).
        """
        targets = sorted(self.cfg.allowed_chat_ids) or [None]
        for path in self.cfg.style_import_paths:
            if not os.path.isfile(path):
                logger.warning("assistant.auto_import_missing path=%s", path)
                continue
            try:
                fingerprint = style_mod.file_fingerprint(path)
                if await self.store.import_done(fingerprint):
                    continue
                for chat_id in targets:
                    report = await style_mod.import_file(
                        self.store, path, owner_id=self.cfg.owner_user_id, target_chat_id=chat_id,
                        bot_ids=self.excluded_user_ids, embed_fn=self.embed_fn,
                    )
                    logger.info("assistant.auto_import chat_id=%s %s", chat_id, report.summary())
                await self.store.mark_import(fingerprint, {"file": os.path.basename(path)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = f"import: {type(exc).__name__}"
                logger.exception("assistant.auto_import_failed path=%s: %s", path, exc)
        try:
            await self.store.embed_missing()
        except Exception as exc:
            logger.warning("assistant.embed_missing_failed: %s", exc)

    async def save_prompt(self, path: str) -> Optional[llm_mod.PromptInfo]:
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        dest = os.path.join(self.cfg.data_dir, "assistant_system.md")
        with open(path, "rb") as src, open(dest + ".tmp", "wb") as out:
            out.write(src.read())
        os.replace(dest + ".tmp", dest)
        return self.prompts.get()


ACTIVE_MEMBER = ("member", "administrator", "creator", "restricted")
RUNTIME: Optional[AssistantRuntime] = None
_HISTORY: Optional[HistoryAccess] = None


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def install(application, history: HistoryAccess) -> None:
    """Register the Recap-side handlers (called from recap.build_application)."""
    from telegram.ext import CommandHandler, MessageHandler, filters

    global _HISTORY
    _HISTORY = history
    for name, fn in (
        ("assistant_on", cmd_on), ("assistant_off", cmd_off), ("assistant_status", cmd_status),
        ("assistant_style_import", cmd_style_import), ("assistant_style_status", cmd_style_status),
        ("assistant_style_clear", cmd_style_clear), ("assistant_consent", cmd_consent),
        ("assistant_revoke", cmd_revoke),
    ):
        application.add_handler(CommandHandler(name, fn))
    # Own group: python-telegram-bot runs only the first matching handler of a
    # group, so the observer never steals updates from the Recap handlers.
    application.add_handler(MessageHandler(filters.ALL, on_update), group=ASSISTANT_HANDLER_GROUP)


def build_admin_application(token: str, request=None):
    """The assistant bot's own Application: owner's private chat + membership updates."""
    from telegram.ext import (
        Application, CallbackQueryHandler, ChatMemberHandler, CommandHandler, MessageHandler, filters,
    )
    builder = Application.builder().token(token)
    if request is not None:
        builder = builder.request(request)
    app = builder.build()
    private = filters.ChatType.PRIVATE
    app.add_handler(CommandHandler(["start", "help", "menu"], admin_start, filters=private))
    app.add_handler(CommandHandler("status", admin_status, filters=private))
    app.add_handler(CallbackQueryHandler(admin_callback, pattern=rf"^{ADMIN_PREFIX}:"))
    app.add_handler(MessageHandler(private & filters.Document.ALL, admin_document))
    app.add_handler(MessageHandler(private & ~filters.COMMAND, admin_other))
    app.add_handler(ChatMemberHandler(admin_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER))

    async def on_error(update, context):
        logger.exception("assistant.admin_error: %s", context.error)
    app.add_error_handler(on_error)
    return app


async def startup(application, *, config: Optional[AssistantConfig] = None, store=None, llm=None,
                  clock: Optional[Clock] = None, sender_request=None, embed_fn=None,
                  retrieve_fn=None, history: Optional[HistoryAccess] = None) -> Optional[AssistantRuntime]:
    """Create the runtime (post_init). Any failure leaves Recap running without the assistant."""
    global RUNTIME
    cfg = config or AssistantConfig()
    if not cfg.enabled:
        logger.info("Assistant disabled (ASSISTANT_ENABLED=false)")
        return None
    if not cfg.owner_user_id and not cfg.bot_token:
        logger.info("Assistant not configured (ASSISTANT_BOT_TOKEN, ASSISTANT_OWNER_USER_ID): Recap only")
        return None
    admin_app = None
    try:
        problems = []
        if not cfg.owner_user_id:
            problems.append("ASSISTANT_OWNER_USER_ID")
        if not cfg.bot_token:
            problems.append("ASSISTANT_BOT_TOKEN")
        if cfg.bot_token and cfg.bot_token == getattr(application.bot, "token", None):
            problems.append("ASSISTANT_BOT_TOKEN must differ from TELEGRAM_BOT_TOKEN")
        if problems:
            logger.error("Assistant not started, missing/invalid: %s", ", ".join(problems))
            return None

        admin_app = build_admin_application(cfg.bot_token, sender_request)
        await admin_app.initialize()
        if embed_fn is None:  # default: the existing Recap embedding configuration
            embed_fn = embed_texts
        store = store or style_mod.make_store(cfg.data_dir, embed_fn)
        llm = llm or llm_mod.AssistantLLM(
            cfg.model, cfg.llm_url, cfg.llm_token, cfg.llm_timeout, cfg.max_output_tokens, cfg.max_parallel,
        )
        RUNTIME = AssistantRuntime(
            cfg, store=store, llm=llm, history=history or _HISTORY, sender_bot=admin_app.bot,
            notify_bot=None, clock=clock, embed_fn=embed_fn, retrieve_fn=retrieve_fn,
            recap_bot_id=getattr(application.bot, "id", None),
        )
        RUNTIME.admin_app = admin_app
        if cfg.admin_polling:
            await admin_app.start()
            await admin_app.updater.start_polling(
                allowed_updates=["message", "callback_query", "my_chat_member"],
            )
        prompt = RUNTIME.prompts.get()
        if prompt is None:
            logger.error("assistant.prompt_missing paths=%s", RUNTIME.prompts.paths)
        elif os.path.abspath(prompt.path) == os.path.abspath(PLACEHOLDER_PROMPT):
            logger.warning("assistant.prompt_placeholder path=%s", prompt.path)
            await RUNTIME._notify_owner(
                "⚠️ Системный промпт не загружен, работаю на нейтральной заглушке — ответы будут безликими. "
                "Пришлите сюда свой assistant_system.md."
            )
        if cfg.style_import_paths:
            RUNTIME.import_task = asyncio.ensure_future(RUNTIME.auto_import())
        logger.info(
            "Assistant ready: bot=@%s store=%s dry_run=%s allowed_chats=%s",
            RUNTIME.assistant_username, store.kind, cfg.dry_run, sorted(cfg.allowed_chat_ids) or "any (owner enables)",
        )
        return RUNTIME
    except Exception as exc:
        logger.exception("Assistant failed to start: %s", exc)
        RUNTIME = None
        if admin_app is not None:
            await _stop_admin_app(admin_app)
        return None


async def _stop_admin_app(app) -> None:
    try:
        if app.updater is not None and app.updater.running:
            await app.updater.stop()
        if app.running:
            await app.stop()
        await app.shutdown()
    except Exception as exc:
        logger.warning("assistant.admin_stop_failed: %s", exc)


async def shutdown() -> None:
    global RUNTIME
    rt = RUNTIME
    RUNTIME = None
    if rt is None:
        return
    if rt.import_task is not None:
        rt.import_task.cancel()
    await rt.scheduler.shutdown()
    if rt.admin_app is not None:
        await _stop_admin_app(rt.admin_app)


# ---------------------------------------------------------------------------
# Recap-bot handlers (group commands and the observer)
# ---------------------------------------------------------------------------

async def on_update(update, context) -> None:
    """Observer (own handler group): trigger detection and owner activity. Never raises."""
    rt = RUNTIME
    msg = getattr(update, "message", None)  # new messages only: edits/channel posts are ignored
    if rt is None or msg is None:
        return
    try:
        await rt.observe(msg)
    except Exception as exc:
        logger.exception("assistant.observe_failed: %s", exc)


async def _role(update, context, rt: AssistantRuntime) -> str:
    user = update.effective_user
    chat = update.effective_chat
    if user is None or chat is None:
        return "none"
    if user.id == rt.cfg.owner_user_id:
        return "owner"
    if chat.type == "private":
        return "member"
    try:
        member = await context.bot.get_chat_member(chat.id, user.id)
        if member.status in ("administrator", "creator"):
            return "admin"
    except Exception as exc:
        logger.warning("assistant.get_chat_member_failed: %s", exc)
    return "member"


async def _gate(update, context, roles) -> Optional[AssistantRuntime]:
    """
    Common gate of the /assistant_* commands (received by the Recap bot).
    Nothing is ever written to a group: the command message is removed (best
    effort) and the caller gets no visible answer; results go to the owner's
    private chat with the assistant bot (see _answer). Strangers are ignored.
    """
    rt, msg, chat = RUNTIME, update.effective_message, update.effective_chat
    if rt is None or msg is None or chat is None:
        return None
    if chat.type != "private":
        try:
            await msg.delete()
        except Exception as exc:
            logger.debug("assistant.command_delete_failed: %s", type(exc).__name__)
    role = await _role(update, context, rt)
    if role not in roles:
        logger.info("assistant.command_ignored chat_id=%s role=%s", chat.id, role)
        return None
    return rt


async def _answer(rt: AssistantRuntime, update, text: str) -> None:
    """A command result: in a private chat — right there, from a group — to the owner's admin chat."""
    chat = update.effective_chat
    if chat.type == "private":
        if update.effective_user is not None and update.effective_user.id == rt.cfg.owner_user_id:
            await update.effective_message.reply_text(text)
        return
    await rt._notify_owner(f"«{chat.title or chat.id}»: {text}")


async def cmd_on(update, context) -> None:
    rt = await _gate(update, context, ("owner",))
    if rt is None:
        return
    chat = update.effective_chat
    if chat.type == "private" or not rt.allowed(chat.id):
        await _answer(rt, update, f"Этот чат не в списке разрешённых (ASSISTANT_ALLOWED_CHAT_IDS). ID чата: {chat.id}")
        return
    try:
        await rt.store.update_chat(chat.id, enabled=True, title=chat.title, user_id=update.effective_user.id)
    except Exception as exc:
        logger.exception("assistant.enable_failed: %s", exc)
        await _answer(rt, update, "Не удалось сохранить настройку. Попробуйте позже.")
        return
    conf = await rt.chat_conf(chat.id)
    mode = "боевой режим" if rt.is_live(conf) else "dry-run: ответы генерируются, но не отправляются"
    await _answer(rt, update, f"Ассистент включён ({mode}). Настройки: /start → 💬 Чаты.")


async def cmd_off(update, context) -> None:
    rt = await _gate(update, context, ("owner", "admin"))
    if rt is None:
        return
    chat, user = update.effective_chat, update.effective_user
    try:
        await rt.store.update_chat(chat.id, enabled=False, user_id=user.id)
    except Exception as exc:
        logger.exception("assistant.disable_failed: %s", exc)
    await rt.scheduler.cancel_chat(chat.id)
    who = "" if user.id == rt.cfg.owner_user_id else f" (выключил администратор {user.full_name})"
    await _answer(rt, update, f"Ассистент выключен, ожидающие ответы отменены{who}.")


async def cmd_status(update, context) -> None:
    rt = await _gate(update, context, ("owner",))
    if rt is None:
        return
    await _answer(rt, update, await rt.status_text(update.effective_chat.id))


async def cmd_style_status(update, context) -> None:
    rt = await _gate(update, context, ("owner",))
    if rt is None:
        return
    await _answer(rt, update, await style_status_text(rt, update.effective_chat.id))


async def style_status_text(rt: AssistantRuntime, chat_id: int) -> str:
    try:
        stats = await rt.store.stats(chat_id)
    except Exception:
        stats = {}
    prompt = rt.prompts.get()
    return (
        f"Style RAG чата {chat_id}:\n"
        f"  примеров: {stats.get('total', 0)} (без эмбеддинга: {stats.get('without_embedding', 0)}, "
        f"без проверенных участников: {stats.get('unverified', 0)}, any_chat: {stats.get('any_chat', 0)})\n"
        f"  версии датасета: {', '.join(v or '—' for v in stats.get('dataset_versions', [])) or '—'}\n"
        f"  источники: {', '.join(stats.get('sources', [])) or '—'}\n"
        f"  версия профиля (промпта): {prompt.version if prompt else 'не найден'}\n"
        f"  импорт выполняется: {'да' if rt.import_task and not rt.import_task.done() else 'нет'}"
    )


async def cmd_style_import(update, context) -> None:
    rt = await _gate(update, context, ("owner",))
    if rt is None:
        return
    await _answer(
        rt, update,
        f"Загрузка данных — в личке с @{rt.assistant_username}: отправьте туда файл (экспорт Telegram Desktop, "
        "style_examples.jsonl(.gz) или assistant_system.md) и выберите чат.",
    )


async def cmd_style_clear(update, context) -> None:
    rt = await _gate(update, context, ("owner",))
    if rt is None:
        return
    target = update.effective_chat.id
    args = [a.lower() for a in (getattr(context, "args", None) or [])]
    if "confirm" not in args:
        stats = await rt.store.stats(target)
        rt.clear_requests[target] = time.monotonic() + CLEAR_CONFIRM_TTL
        await _answer(
            rt, update,
            f"Будут удалены все примеры стиля чата {target} ({stats.get('total', 0)} шт.). "
            "Для подтверждения в течение 2 минут отправьте в тот чат: /assistant_style_clear confirm",
        )
        return
    if rt.clear_requests.pop(target, 0) < time.monotonic():
        await _answer(rt, update, "Сначала отправьте /assistant_style_clear без аргументов.")
        return
    removed = await rt.store.clear(target)
    await _answer(rt, update, f"Удалено примеров стиля: {removed}.")


async def cmd_consent(update, context) -> None:
    rt = await _gate(update, context, ("owner", "admin", "member"))
    chat, user = update.effective_chat, update.effective_user
    if rt is None or user is None or chat.type == "private" or not rt.allowed(chat.id):
        return
    try:
        await rt.store.set_consent(chat.id, user.id, True)
    except Exception as exc:
        logger.warning("assistant.consent_failed: %s", exc)
        return
    rt.invalidate_consent(chat.id)
    logger.info("assistant.consent chat_id=%s", chat.id)


async def cmd_revoke(update, context) -> None:
    rt = await _gate(update, context, ("owner", "admin", "member"))
    chat, user = update.effective_chat, update.effective_user
    if rt is None or user is None or chat.type == "private":
        return
    try:
        await rt.store.set_consent(chat.id, user.id, False)
        rt.invalidate_consent(chat.id)
        rt.scheduler.remove_user(chat.id, user.id)
        removed = await rt.store.delete_participant_examples(chat.id, user.id)
    except Exception as exc:
        logger.warning("assistant.revoke_failed: %s", exc)
        return
    logger.info("assistant.revoke chat_id=%s removed_examples=%s", chat.id, removed)


# ---------------------------------------------------------------------------
# Admin panel: the owner's private chat with the assistant bot
# ---------------------------------------------------------------------------

ADMIN_PREFIX = "adm"
WAIT_STEPS = [0, 60, 180, 300, 600, 900]
STREAK_COUNTS = [0, 2, 3, 4, 5, 7, 10]
STREAK_WAITS = [60, 180, 300, 600, 900, 1800, 3600]
MAX_KEYWORDS = 50
MAX_KEYWORD_CHARS = 60
INPUT_TTL = 600

ADMIN_HELP = """\
🤖 Панель AI-ассистента

Кому отвечает ассистент (в каждом чате настраивается отдельно):
• ответы (reply) на сообщения ассистента — всем;
• теги ассистента — только выбранным людям;
• ваши теги (@{owner}) — только от выбранных людей и только если вы сами не написали в этот чат за время ожидания (по умолчанию 5 минут). Любое ваше сообщение в чате/топике отменяет ответ;
• реплаи на ваши сообщения — так же, как теги (по умолчанию выключено);
• ключевые слова — сообщение содержит одно из ваших слов (без учёта регистра, просто вхождение) — так же, как ваши теги;
• серия — человек написал N сообщений подряд, и за заданное время ему никто не ответил (по умолчанию выключено). Любое сообщение другого участника или ваше отменяет ответ.
Обычные сообщения ничего не стоят: без обращения LLM не вызывается.

Как начать:
1. Добавьте меня в группу (Recap-бот тоже должен там быть).
2. «💬 Чаты» → выберите чат → «✅ Включить», настройте «👥 Кто может тегать».
3. Пришлите сюда файлы: системный промпт assistant_system.md и датасет style_examples.jsonl.gz или экспорт Telegram Desktop (.json.gz/.zip, до 20 МБ) — я спрошу, в какой чат импортировать. Импорт можно повторять.
4. Проверьте ответы в режиме dry-run (ничего не отправляется), затем переключите чат в «🟢 боевой».

Команды: /start — это меню, /status — общий статус.
В группе (бот там ничего не пишет, ответ придёт сюда): /assistant_on, /assistant_off (вы и админы), /assistant_status."""

UPLOAD_HELP = """\
📥 Загрузка данных

Просто отправьте файл в этот чат:
• assistant_system.md — системный промпт (сразу применяется, версия — строка version:);
• style_examples.jsonl или .jsonl.gz — готовый датасет стиля;
• result.json, .json.gz или .zip — экспорт Telegram Desktop (примеры построятся автоматически).

Telegram даёт ботам скачивать файлы до 20 МБ — большой файл сожмите (gzip -9). Для очень больших экспортов есть CLI: python recap/recap_assistant_style.py import …"""


def _kb(rows):
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    return InlineKeyboardMarkup([[InlineKeyboardButton(t, callback_data=d) for t, d in row] for row in rows])


def _main_kb():
    return _kb([
        [("💬 Чаты", f"{ADMIN_PREFIX}:chats"), ("📊 Статус", f"{ADMIN_PREFIX}:status")],
        [("📥 Загрузка данных", f"{ADMIN_PREFIX}:upload"), ("❓ Помощь", f"{ADMIN_PREFIX}:help")],
    ])


def _help_text(rt: AssistantRuntime) -> str:
    return ADMIN_HELP.format(owner=rt.owner_username or "вы")


def _is_owner(rt: Optional[AssistantRuntime], user) -> bool:
    return rt is not None and user is not None and user.id == rt.cfg.owner_user_id


def _onoff(v: bool) -> str:
    return "✅" if v else "⛔"


def _wait_label(seconds: float) -> str:
    seconds = int(seconds)
    return "без ожидания" if seconds <= 0 else (f"{seconds // 60} мин" if seconds % 60 == 0 else f"{seconds} с")


async def admin_start(update, context) -> None:
    rt, user, msg = RUNTIME, update.effective_user, update.effective_message
    if rt is None or msg is None:
        return
    if not _is_owner(rt, user):
        return  # strangers get no answer at all
    if user.username:
        rt.owner_username = user.username
    await msg.reply_text(_help_text(rt), reply_markup=_main_kb())


async def admin_status(update, context) -> None:
    rt, user, msg = RUNTIME, update.effective_user, update.effective_message
    if not _is_owner(rt, user) or msg is None:
        return
    await msg.reply_text(await rt.global_status_text(), reply_markup=_main_kb())


async def admin_other(update, context) -> None:
    rt, user, msg = RUNTIME, update.effective_user, update.effective_message
    if rt is None or msg is None:
        return
    if not _is_owner(rt, user):
        return  # strangers get no answer at all
    pending = rt.pending_input
    if pending and pending["expires"] > time.monotonic() and msg.text:
        rt.pending_input = None
        added = await _add_keywords(rt, pending["chat_id"], msg.text)
        text, kb = await _keywords_view(rt, pending["chat_id"])
        await msg.reply_text(f"Добавлено слов: {added}.\n\n{text}", reply_markup=kb)
        return
    await msg.reply_text("Меню ассистента:", reply_markup=_main_kb())


async def admin_my_chat_member(update, context) -> None:
    """The assistant bot was added to / removed from a chat: keep the chat registry current."""
    rt = RUNTIME
    cmu = getattr(update, "my_chat_member", None)
    if rt is None or cmu is None or cmu.chat.type == "private":
        return
    chat, status = cmu.chat, cmu.new_chat_member.status
    try:
        if status in ACTIVE_MEMBER:
            await rt.store.update_chat(chat.id, title=chat.title, member_status=status)
            if rt.allowed(chat.id) and cmu.old_chat_member.status not in ACTIVE_MEMBER:
                await rt._notify_owner(
                    f"Меня добавили в «{chat.title}». Включить и настроить: /start → 💬 Чаты."
                )
        else:
            await rt.store.update_chat(chat.id, title=chat.title, member_status=status, enabled=False)
            await rt.scheduler.cancel_chat(chat.id)
        logger.info("assistant.membership chat_id=%s status=%s", chat.id, status)
    except Exception as exc:
        logger.warning("assistant.membership_update_failed: %s", exc)


async def _chats_view(rt: AssistantRuntime):
    await rt.discover_chats()
    chats = await rt.active_chats()
    if not chats:
        text = ("Я пока не вижу чатов. Добавьте меня в группу, где есть Recap-бот, "
                "и напишите там любое сообщение, затем нажмите «🔄 Обновить».")
    else:
        text = "Чаты, где я состою. Выберите чат для настройки:"
    rows = [[(f"{_onoff(c.get('enabled'))} {(c.get('title') or str(c['chat_id']))[:40]}",
              f"{ADMIN_PREFIX}:c:{c['chat_id']}")] for c in chats]
    rows.append([("🔄 Обновить", f"{ADMIN_PREFIX}:chats"), ("⬅️ Меню", f"{ADMIN_PREFIX}:main")])
    return text, _kb(rows)


async def _chat_view(rt: AssistantRuntime, chat_id: int):
    row = await rt.chat_row(chat_id) or {}
    conf = chat_config(row)
    title = row.get("title") or str(chat_id)
    people = rt.people_for(chat_id, conf)
    if conf["all_taggers"]:
        taggers = "все участники"
    elif conf["allowed_taggers"]:
        taggers = ", ".join(people.get(u, str(u)) for u in conf["allowed_taggers"])
    else:
        taggers = "никто (выберите людей)"
    consented = await rt.consented(chat_id, conf)
    try:
        examples = (await rt.store.stats(chat_id)).get("total", 0)
    except Exception:
        examples = 0
    live = rt.is_live(conf)
    default_note = " (по умолчанию)" if conf["dry_run"] is None else ""
    owner_tag = f"@{rt.owner_username}" if rt.owner_username else "владельца"
    text = (
        f"💬 {title}\nID: {chat_id}\n\n"
        f"Ассистент: {'✅ включён' if row.get('enabled') else '⛔ выключен'}\n"
        f"Режим: {'🟢 боевой' if live else '🧪 dry-run'}{default_note}\n"
        f"Ждать моего ответа: {_wait_label(rt.owner_wait(conf))}\n"
        f"Теги {owner_tag}: {_onoff(conf['tag_owner'])} · теги бота: {_onoff(conf['tag_bot'])} · "
        f"реплаи мне: {_onoff(conf['reply_owner'])}\n"
        f"Ответы на сообщения бота: всем\n"
        f"Ключевые слова: {', '.join(conf['keywords']) if conf['keywords'] else 'нет'}\n"
        f"Серия сообщений без ответа: {_streak_label(conf)}\n"
        f"Кто может тегать: {taggers}\n"
        f"Согласие участников: {'требуется, дали ' + str(len(consented) - 1) if consented is not None else 'не требуется'}\n"
        f"Примеров стиля: {examples}"
    )
    c = f"{ADMIN_PREFIX}:%s:{chat_id}"
    rows = [
        [("⛔ Выключить" if row.get("enabled") else "✅ Включить", c % ("off" if row.get("enabled") else "on")),
         ("🧪 → dry-run" if live else "🟢 → боевой", c % "dry")],
        [(f"⏱ Ожидание: {_wait_label(rt.owner_wait(conf))}", c % "wait")],
        [(f"🏷 Теги меня {_onoff(conf['tag_owner'])}", c % "to"), (f"🤖 Теги бота {_onoff(conf['tag_bot'])}", c % "tb")],
        [(f"↩️ Реплаи мне {_onoff(conf['reply_owner'])}", c % "ro"), ("👥 Кто может тегать", c % "ppl")],
        [(f"🔑 Слова ({len(conf['keywords'])})", c % "kw"),
         (f"📨 Серия: {conf['streak_messages'] if conf['streak_messages'] >= 2 else 'выкл'}", c % "sn"),
         (f"⏳ {_wait_label(conf['streak_seconds'])}", c % "sw")],
        [(f"🔐 Согласие {_onoff(rt.consent_required(conf))}", c % "cons"), ("📊 Статус", c % "st")],
        [("🧹 Очистить стиль", c % "clr"), ("⬅️ К чатам", f"{ADMIN_PREFIX}:chats")],
    ]
    return text, _kb(rows)


def parse_keywords(text: str) -> List[str]:
    """Keywords from the owner's message: separated by commas, semicolons or new lines."""
    out = []
    for part in (text or "").replace(";", ",").replace("\n", ",").split(","):
        word = " ".join(part.split())[:MAX_KEYWORD_CHARS]
        if len(word) >= 2:
            out.append(word)
    return out


async def _add_keywords(rt: AssistantRuntime, chat_id: int, text: str) -> int:
    conf = await rt.chat_conf(chat_id)
    words = list(conf["keywords"])
    known = {w.casefold() for w in words}
    added = 0
    for word in parse_keywords(text):
        if word.casefold() not in known and len(words) < MAX_KEYWORDS:
            words.append(word)
            known.add(word.casefold())
            added += 1
    await rt.update_conf(chat_id, keywords=words)
    return added


def _streak_label(conf: Dict[str, Any]) -> str:
    if conf["streak_messages"] < 2:
        return "выкл"
    return f"{conf['streak_messages']} подряд, {_wait_label(conf['streak_seconds'])} без ответа"


async def _keywords_view(rt: AssistantRuntime, chat_id: int):
    conf = await rt.chat_conf(chat_id)
    words = conf["keywords"]
    text = (
        "🔑 Ключевые слова\n\n"
        "Сообщение, в котором есть одно из слов (без учёта регистра, простое вхождение: «футбол» сработает "
        "и на «футболе»), обрабатывается как ваш тег: только от людей из «Кто может тегать» и только если "
        "вы сами не написали в чат за время ожидания.\n\n"
        + ("Слова: " + ", ".join(words) if words else "Слов пока нет.")
        + "\n\nНажмите на слово, чтобы удалить."
    )
    rows = []
    for i in range(0, len(words), 3):
        rows.append([(f"❌ {w[:20]}", f"{ADMIN_PREFIX}:kwd:{chat_id}:{j}") for j, w in enumerate(words[i:i + 3], i)])
    rows.append([("➕ Добавить", f"{ADMIN_PREFIX}:kwa:{chat_id}")]
                + ([("🧹 Удалить все", f"{ADMIN_PREFIX}:kwc:{chat_id}")] if words else []))
    rows.append([("⬅️ Назад", f"{ADMIN_PREFIX}:c:{chat_id}")])
    return text, _kb(rows)


async def _people_view(rt: AssistantRuntime, chat_id: int):
    conf = await rt.chat_conf(chat_id)
    people = rt.people_for(chat_id, conf)
    # Remember names so the list survives restarts.
    await rt.update_conf(chat_id, people={str(k): v for k, v in people.items()})
    rows = []
    items = list(people.items())
    for i in range(0, len(items), 2):
        rows.append([
            (f"{'✅' if uid in conf['allowed_taggers'] else '▫️'} {name[:24]}", f"{ADMIN_PREFIX}:p:{chat_id}:{uid}")
            for uid, name in items[i:i + 2]
        ])
    rows.append([(f"🌐 Все участники {_onoff(conf['all_taggers'])}", f"{ADMIN_PREFIX}:all:{chat_id}")])
    rows.append([("⬅️ Назад", f"{ADMIN_PREFIX}:c:{chat_id}")])
    text = ("Чьи теги (ваши и бота) обрабатывать. Ответы на сообщения бота принимаются от всех.\n"
            "Список — участники, которых Recap-бот видел в чате.")
    if not items:
        text += "\n\nПока никого не видно: люди появятся здесь, когда напишут в чат."
    return text, _kb(rows)


async def _ensure_member(rt: AssistantRuntime, chat_id: int) -> bool:
    row = await rt.chat_row(chat_id) or {}
    if row.get("member_status") in ACTIVE_MEMBER:
        return True
    try:
        member = await rt.bot.get_chat_member(chat_id, rt.assistant_id)
    except Exception:
        return False
    await rt.store.update_chat(chat_id, member_status=member.status)
    return member.status in ACTIVE_MEMBER


async def admin_callback(update, context) -> None:
    rt, q = RUNTIME, update.callback_query
    if rt is None or q is None:
        return
    if not _is_owner(rt, q.from_user):
        await q.answer()
        return
    parts = (q.data or "").split(":")
    action = parts[1] if len(parts) > 1 else ""
    if action != "kwa":
        rt.pending_input = None  # any other button cancels waiting for keywords
    alert = ""
    view = None
    try:
        if action in ("main", "help"):
            view = (_help_text(rt), _main_kb())
        elif action == "status":
            view = (await rt.global_status_text(), _kb([[("⬅️ Меню", f"{ADMIN_PREFIX}:main")]]))
        elif action == "upload":
            view = (UPLOAD_HELP, _kb([[("⬅️ Меню", f"{ADMIN_PREFIX}:main")]]))
        elif action == "chats":
            view = await _chats_view(rt)
        elif action == "impx":
            rt.pending_uploads.pop(parts[2], None)
            view = ("Импорт отменён.", _main_kb())
        elif action == "imp":
            await q.answer()
            await _start_import(rt, q, parts[2], int(parts[3]))
            return
        else:
            chat_id = int(parts[2])
            if not rt.allowed(chat_id):
                await q.answer("Чат не разрешён (ASSISTANT_ALLOWED_CHAT_IDS).", show_alert=True)
                return
            conf = await rt.chat_conf(chat_id)
            if action == "on":
                if await _ensure_member(rt, chat_id):
                    await rt.store.update_chat(chat_id, enabled=True, user_id=rt.cfg.owner_user_id)
                else:
                    alert = "Бот-ассистент не состоит в этом чате."
            elif action == "off":
                await rt.store.update_chat(chat_id, enabled=False, user_id=rt.cfg.owner_user_id)
                await rt.scheduler.cancel_chat(chat_id)
            elif action == "dry":
                await rt.update_conf(chat_id, dry_run=rt.is_live(conf))
            elif action == "wait":
                current = int(rt.owner_wait(conf))
                nxt = next((w for w in WAIT_STEPS if w > current), WAIT_STEPS[0])
                await rt.update_conf(chat_id, owner_wait_seconds=nxt)
            elif action in ("to", "tb", "ro"):
                key = {"to": "tag_owner", "tb": "tag_bot", "ro": "reply_owner"}[action]
                await rt.update_conf(chat_id, **{key: not conf[key]})
            elif action == "cons":
                await rt.update_conf(chat_id, require_consent=not rt.consent_required(conf))
            elif action == "all":
                await rt.update_conf(chat_id, all_taggers=not conf["all_taggers"])
                view = await _people_view(rt, chat_id)
            elif action == "p":
                uid = int(parts[3])
                allowed = set(conf["allowed_taggers"])
                allowed.symmetric_difference_update({uid})
                await rt.update_conf(chat_id, allowed_taggers=sorted(allowed))
                view = await _people_view(rt, chat_id)
            elif action == "ppl":
                view = await _people_view(rt, chat_id)
            elif action == "kw":
                view = await _keywords_view(rt, chat_id)
            elif action == "kwa":
                rt.pending_input = {"chat_id": chat_id, "expires": time.monotonic() + INPUT_TTL}
                view = ("Пришлите слова или фразы одним сообщением — через запятую или каждое с новой строки.",
                        _kb([[("Отмена", f"{ADMIN_PREFIX}:kw:{chat_id}")]]))
            elif action == "kwd":
                words = list(conf["keywords"])
                idx = int(parts[3])
                if 0 <= idx < len(words):
                    words.pop(idx)
                    await rt.update_conf(chat_id, keywords=words)
                view = await _keywords_view(rt, chat_id)
            elif action == "kwc":
                await rt.update_conf(chat_id, keywords=[])
                view = await _keywords_view(rt, chat_id)
            elif action == "sn":
                current = conf["streak_messages"]
                nxt = next((n for n in STREAK_COUNTS if n > current), STREAK_COUNTS[0])
                await rt.update_conf(chat_id, streak_messages=nxt)
            elif action == "sw":
                current = int(conf["streak_seconds"])
                nxt = next((w for w in STREAK_WAITS if w > current), STREAK_WAITS[0])
                await rt.update_conf(chat_id, streak_seconds=nxt)
            elif action == "st":
                text = await rt.status_text(chat_id) + "\n\n" + await style_status_text(rt, chat_id)
                view = (text, _kb([[("⬅️ Назад", f"{ADMIN_PREFIX}:c:{chat_id}")]]))
            elif action == "clr":
                stats = await rt.store.stats(chat_id)
                view = (f"Удалить все примеры стиля этого чата ({stats.get('total', 0)} шт.)?",
                        _kb([[("🧹 Да, удалить", f"{ADMIN_PREFIX}:clry:{chat_id}"),
                              ("Отмена", f"{ADMIN_PREFIX}:c:{chat_id}")]]))
            elif action == "clry":
                removed = await rt.store.clear(chat_id)
                alert = f"Удалено примеров: {removed}"
            if view is None:
                view = await _chat_view(rt, chat_id)
    except Exception as exc:
        logger.exception("assistant.admin_callback_failed: %s", exc)
        alert = "Ошибка, см. логи."
    await q.answer(alert or None, show_alert=bool(alert))
    if view is not None:
        try:
            await q.edit_message_text(view[0], reply_markup=view[1])
        except Exception as exc:  # e.g. "message is not modified"
            logger.debug("assistant.admin_edit_skipped: %s", exc)


async def admin_document(update, context) -> None:
    """A file from the owner: the prompt is applied at once, datasets ask for the target chat."""
    rt, user, msg = RUNTIME, update.effective_user, update.effective_message
    if rt is None or msg is None or msg.document is None:
        return
    if not _is_owner(rt, user):
        return  # strangers get no answer at all
    doc = msg.document
    name = doc.file_name or "upload"
    lower = name.lower()
    if doc.file_size and doc.file_size > TELEGRAM_DOWNLOAD_LIMIT:
        await msg.reply_text(
            "Файл больше 20 МБ — Telegram не даст боту его скачать. Сожмите его (gzip -9 / zip) "
            "или положите на сервер и укажите в ASSISTANT_STYLE_IMPORT_PATH."
        )
        return
    if lower.endswith((".md", ".txt")):
        path = await _download(rt, doc.file_id, lower)
        try:
            prompt = await rt.save_prompt(path)
        finally:
            os.remove(path)
        note = "" if rt.prompts.resolve_path() == os.path.join(rt.cfg.data_dir, "assistant_system.md") \
            else "\nВнимание: ASSISTANT_SYSTEM_PROMPT_PATH указывает на другой файл."
        await msg.reply_text(f"Системный промпт сохранён (версия {prompt.version if prompt else '?'}).{note}")
        return
    if not style_mod.detect_kind(name):
        await msg.reply_text("Неподдерживаемый файл. Нужен .md, .jsonl(.gz), .json, .json.gz или .zip.")
        return
    chats = await rt.active_chats()
    if not chats:
        await msg.reply_text("Сначала добавьте меня в группу — тогда я спрошу, куда импортировать.")
        return
    token = secrets.token_hex(4)
    now = time.monotonic()
    for t in [t for t, v in rt.pending_uploads.items() if v["expires"] < now]:
        rt.pending_uploads.pop(t, None)
    rt.pending_uploads[token] = {"file_id": doc.file_id, "name": name, "expires": now + 3600}
    rows = [[(f"📥 {(c.get('title') or str(c['chat_id']))[:40]}", f"{ADMIN_PREFIX}:imp:{token}:{c['chat_id']}")]
            for c in chats]
    rows.append([("Отмена", f"{ADMIN_PREFIX}:impx:{token}")])
    await msg.reply_text(
        f"Импортировать «{name}» в какой чат? Примеры берутся только из истории выбранного чата.",
        reply_markup=_kb(rows),
    )


async def _download(rt: AssistantRuntime, file_id: str, suffix_name: str) -> str:
    fd, path = tempfile.mkstemp(prefix="assistant-upload-", suffix="-" + os.path.basename(suffix_name)[-24:])
    os.close(fd)
    try:
        tg_file = await rt.bot.get_file(file_id)
        await tg_file.download_to_drive(custom_path=path)
    except Exception:
        os.remove(path)
        raise
    return path


async def _start_import(rt: AssistantRuntime, q, token: str, chat_id: int) -> None:
    upload = rt.pending_uploads.pop(token, None)
    message = q.message
    if upload is None:
        await message.edit_text("Файл устарел — пришлите его ещё раз.")
        return
    if not rt.allowed(chat_id):
        await message.edit_text("Этот чат не разрешён.")
        return
    if rt.import_task is not None and not rt.import_task.done():
        await message.edit_text("Уже идёт импорт, дождитесь окончания и пришлите файл снова.")
        return
    await message.edit_text(f"Загружаю «{upload['name']}»…")
    try:
        path = await _download(rt, upload["file_id"], upload["name"].lower())
    except Exception as exc:
        logger.exception("assistant.download_failed: %s", exc)
        await message.edit_text("Не удалось скачать файл.")
        return

    async def progress(n):
        if n % 2000 < 200:
            try:
                await message.edit_text(f"Импортирую… {n:,} примеров")
            except Exception:
                pass

    async def run():
        try:
            report = await rt.run_import(path, upload["name"], chat_id, progress)
            skipped = "".join(f"\nпропущен чат {c}: {why}" for c, why in report.chats_skipped.items())
            await message.edit_text(
                f"✅ Импорт завершён ({rt.store.kind}): {report.summary()}{skipped}",
                reply_markup=_kb([[("⚙️ Настройки чата", f"{ADMIN_PREFIX}:c:{chat_id}")]]),
            )
        except Exception as exc:
            logger.exception("assistant.import_failed: %s", exc)
            await message.edit_text(f"Ошибка импорта: {type(exc).__name__}")
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    rt.import_task = asyncio.ensure_future(run())
