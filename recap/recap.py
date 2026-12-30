# recap_bot.py
# -*- coding: utf-8 -*-
"""
Telegram recap-bot: summarizes chat discussion for the last 24 hours
starting from a specific message (/recap as reply).

Now:
- Recap is a lively 1–2 paragraph story (not bullet chapters)
- Links are embedded inline inside the story (HTML <a href="...">)
- The model only marks phrases as [фраза](message_id); the app builds the URLs:
  - an unknown id is re-pointed to the message the phrase is about
  - every paragraph (topic) without a link gets one deterministically
- Forwarded messages are explicitly marked in model input (FORWARDED from ...)
- Persistent semantic search via PostgreSQL/pgvector (optional)

Env: all environment variables (Recap, PostgreSQL and the personal assistant)
are declared in the "Configuration" section below and nowhere else.
"""

import asyncio
import base64
import html
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Set, Tuple

import httpx
from openai import OpenAI
from telegram import Message, Update
from telegram.constants import ParseMode
from telegram.error import TelegramError
from telegram.ext import (
  ApplicationBuilder,
  CallbackQueryHandler,
  CommandHandler,
  ContextTypes,
  MessageHandler,
  filters,
)

import recap_assistant
import recap_assistant_style
import recap_db
import recap_index
import recap_search
import recap_import

# ==========================
# Logging
# ==========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("recap-bot")

logging.getLogger("telegram").setLevel(logging.INFO)
logging.getLogger("telegram.ext").setLevel(logging.INFO)

# ==========================
# Configuration and globals
# ==========================
#
# The ONLY place where environment variables are read. Every variable is read
# with a literal os.getenv call and a quoted name (PyManager discovers variables by
# searching for exactly that), the _env_* helpers only convert the value. Every other module
# keeps plain defaults that are overridden below. Required for Recap:
# TELEGRAM_BOT_TOKEN, OPENAI_TOKEN. The assistant additionally needs
# ASSISTANT_BOT_TOKEN and ASSISTANT_OWNER_USER_ID; without them it stays off
# and Recap works as usual. Everything else is optional.


def _env_str(value: Optional[str], default: Optional[str] = None) -> Optional[str]:
  """A raw os.getenv() value: stripped, empty means unset."""
  return value.strip() if value and value.strip() else default


def _env_num(value: Optional[str], default, cast):
  """A number; an invalid value is logged and replaced by the default."""
  value = _env_str(value)
  if value is None:
    return default
  try:
    return cast(value)
  except ValueError:
    logger.warning("Ignoring invalid number %r in the environment, using %r", value, default)
    return default


def _env_int(value: Optional[str], default: Optional[int] = None) -> Optional[int]:
  return _env_num(value, default, int)


def _env_float(value: Optional[str], default: float) -> float:
  return _env_num(value, default, float)


def _env_bool(value: Optional[str], default: bool) -> bool:
  value = _env_str(value)
  return default if value is None else value.lower() in ("1", "true", "yes", "on")


def _env_ids(value: Optional[str]) -> Set[int]:
  ids = set()
  for part in (_env_str(value) or "").replace(";", ",").split(","):
    part = part.strip()
    if part:
      try:
        ids.add(int(part))
      except ValueError:
        logger.warning("Ignoring non-numeric chat/user id %r in the environment", part)
  return ids


# --- Recap: Telegram and LLM ---
TELEGRAM_BOT_TOKEN = _env_str(os.getenv("TELEGRAM_BOT_TOKEN"))
OPENAI_TOKEN = _env_str(os.getenv("OPENAI_TOKEN"))  # API key of the OpenAI-compatible LLM provider
RECAP_LLM_URL = _env_str(os.getenv("RECAP_LLM_URL"), "https://api.openai.com/v1")
RECAP_MODEL = _env_str(os.getenv("RECAP_OPENAI_MODEL"), "google/gemini-2.5-flash-lite")
RECAP_LLM_TIMEOUT = _env_float(os.getenv("RECAP_LLM_TIMEOUT_SECONDS"), 120.0)
TRANSCRIPTION_MODEL = _env_str(os.getenv("RECAP_TRANSCRIPTION_MODEL"), "openai/whisper-large-v3")
TRANSCRIPTION_LANGUAGE = _env_str(os.getenv("RECAP_TRANSCRIPTION_LANGUAGE"))
TRANSCRIPTION_URL = _env_str(os.getenv("RECAP_TRANSCRIPTION_URL"))
TRANSCRIPTION_TOKEN = _env_str(os.getenv("RECAP_TRANSCRIPTION_TOKEN"))
TRANSCRIPTION_TIMEOUT = _env_float(os.getenv("RECAP_TRANSCRIPTION_TIMEOUT_SECONDS"), 240.0)
if not math.isfinite(TRANSCRIPTION_TIMEOUT) or TRANSCRIPTION_TIMEOUT <= 0:
  logger.warning("Invalid transcription timeout, using 240 seconds")
  TRANSCRIPTION_TIMEOUT = 240.0
TRANSCRIPTION_MAX_ATTEMPTS = max(1, min(5, _env_int(os.getenv("RECAP_TRANSCRIPTION_MAX_ATTEMPTS"), 3)))
IMAGE_MODEL_BIG = _env_str(os.getenv("RECAP_IMAGE_MODEL_BIG"), "google/gemini-3.1-flash-lite")  # single images
IMAGE_MODEL_SIMPLE = _env_str(os.getenv("RECAP_IMAGE_MODEL_SIMPLE"), "google/gemini-2.5-flash-lite")  # albums
LOG_RAW_UPDATES = _env_bool(os.getenv("RECAP_LOG_RAW_UPDATES"), False)

# --- Recap: persistent search (PostgreSQL + pgvector; off without PG_DATABASE) ---
PG_HOST = _env_str(os.getenv("PG_HOST"), "localhost")
PG_PORT = _env_int(os.getenv("PG_PORT"), 5432)
PG_DATABASE = _env_str(os.getenv("PG_DATABASE"))
PG_USERNAME = _env_str(os.getenv("PG_USERNAME"), "")
PG_PASSWORD = _env_str(os.getenv("PG_PASSWORD"), "")
EMBEDDING_MODEL = _env_str(os.getenv("RECAP_EMBEDDING_MODEL"), "openai/text-embedding-3-small")
EMBEDDING_DIM = _env_int(os.getenv("RECAP_EMBEDDING_DIM"), 1536)
INDEX_INTERVAL = _env_int(os.getenv("RECAP_INDEX_INTERVAL_SECONDS"), 120)
INDEX_BATCH = _env_int(os.getenv("RECAP_INDEX_BATCH"), 60)

# --- Personal AI assistant (see recap_assistant.py; defaults in AssistantConfig) ---
_A = recap_assistant.AssistantConfig()
ASSISTANT_CONFIG = recap_assistant.AssistantConfig(
    # On by default, but dormant until the bot token and the owner id are set.
    enabled=_env_bool(os.getenv("ASSISTANT_ENABLED"), True),
    bot_token=_env_str(os.getenv("ASSISTANT_BOT_TOKEN")),
    owner_user_id=_env_int(os.getenv("ASSISTANT_OWNER_USER_ID")),
    owner_name=_env_str(os.getenv("ASSISTANT_OWNER_NAME"), ""),
    owner_username=(_env_str(os.getenv("ASSISTANT_OWNER_USERNAME")) or "").lstrip("@"),
    owner_wait=_env_float(os.getenv("ASSISTANT_OWNER_WAIT_SECONDS"), _A.owner_wait),
    allowed_chat_ids=_env_ids(os.getenv("ASSISTANT_ALLOWED_CHAT_IDS")),
    # The LLM: by default the same provider, key and model as Recap.
    model=_env_str(os.getenv("ASSISTANT_MODEL"), _env_str(os.getenv("RECAP_OPENAI_MODEL"), _A.model)),
    llm_url=_env_str(os.getenv("ASSISTANT_LLM_URL"), RECAP_LLM_URL),
    llm_token=_env_str(os.getenv("ASSISTANT_LLM_TOKEN"), OPENAI_TOKEN),
    llm_timeout=_env_float(os.getenv("ASSISTANT_LLM_TIMEOUT_SECONDS"), _A.llm_timeout),
    max_parallel=_env_int(os.getenv("ASSISTANT_MAX_PARALLEL_REQUESTS"), _A.max_parallel),
    max_input_tokens=_env_int(os.getenv("ASSISTANT_MAX_INPUT_TOKENS"), _A.max_input_tokens),
    max_output_tokens=_env_int(os.getenv("ASSISTANT_MAX_OUTPUT_TOKENS"), _A.max_output_tokens),
    system_prompt_path=_env_str(os.getenv("ASSISTANT_SYSTEM_PROMPT_PATH")),
    data_dir=_env_str(os.getenv("ASSISTANT_DATA_DIR"), _A.data_dir),
    style_import_paths=[p.strip() for p in (_env_str(os.getenv("ASSISTANT_STYLE_IMPORT_PATH")) or "").split(os.pathsep) if p.strip()],
    context_messages=_env_int(os.getenv("ASSISTANT_CONTEXT_MESSAGES"), _A.context_messages),
    style_top_k=_env_int(os.getenv("ASSISTANT_STYLE_TOP_K"), _A.style_top_k),
    search_top_k=_env_int(os.getenv("ASSISTANT_SEARCH_TOP_K"), _A.search_top_k),
    max_search_iterations=_env_int(os.getenv("ASSISTANT_MAX_SEARCH_ITERATIONS"), _A.max_search_iterations),
    dry_run=_env_bool(os.getenv("ASSISTANT_DRY_RUN"), _A.dry_run),
    dry_run_preview=_env_bool(os.getenv("ASSISTANT_DRY_RUN_PREVIEW"), _A.dry_run_preview),
    debounce=_env_float(os.getenv("ASSISTANT_DEBOUNCE_SECONDS"), _A.debounce),
    cooldown=_env_float(os.getenv("ASSISTANT_COOLDOWN_SECONDS"), _A.cooldown),
    max_batch_wait=_env_float(os.getenv("ASSISTANT_MAX_BATCH_WAIT_SECONDS"), _A.max_batch_wait),
    same_author_extension=_env_float(os.getenv("ASSISTANT_SAME_AUTHOR_EXTENSION_SECONDS"), _A.same_author_extension),
    max_messages_per_response=_env_int(os.getenv("ASSISTANT_MAX_MESSAGES_PER_RESPONSE"), _A.max_messages_per_response),
    max_pending=_env_int(os.getenv("ASSISTANT_MAX_PENDING_TRIGGERS"), _A.max_pending),
    trigger_ttl=_env_float(os.getenv("ASSISTANT_TRIGGER_TTL_SECONDS"), _A.trigger_ttl),
    max_message_chars=_env_int(os.getenv("ASSISTANT_MAX_MESSAGE_CHARS"), _A.max_message_chars),
    chars_per_second=_env_float(os.getenv("ASSISTANT_CHARS_PER_SECOND"), _A.chars_per_second),
    min_delay=_env_float(os.getenv("ASSISTANT_MIN_DELAY_SECONDS"), _A.min_delay),
    max_delay=_env_float(os.getenv("ASSISTANT_MAX_DELAY_SECONDS"), _A.max_delay),
    media_wait=_env_float(os.getenv("ASSISTANT_MEDIA_WAIT_SECONDS"), _A.media_wait),
    # Participants' consent (/assistant_consent): off by default.
    require_consent=_env_bool(os.getenv("ASSISTANT_REQUIRE_CONSENT"), _A.require_consent),
    cross_chat_style=_env_bool(os.getenv("ASSISTANT_CROSS_CHAT_STYLE"), _A.cross_chat_style),
    notify_owner_on_defer=_env_bool(os.getenv("ASSISTANT_NOTIFY_OWNER_ON_DEFER"), _A.notify_owner_on_defer),
    log_content=_env_bool(os.getenv("ASSISTANT_LOG_CONTENT"), _A.log_content),
    known_bot_ids=_env_ids(os.getenv("ASSISTANT_KNOWN_BOT_IDS")),
    extra_secrets=[s for s in (TELEGRAM_BOT_TOKEN, OPENAI_TOKEN, TRANSCRIPTION_TOKEN, PG_PASSWORD) if s],
)
ASSISTANT_STYLE_GROUP_SECONDS = _env_float(os.getenv("ASSISTANT_STYLE_GROUP_SECONDS"), recap_assistant_style.GROUP_SECONDS)


def _configure_modules() -> None:
  """Push the configuration into the modules (they never read the environment)."""
  for name, value in dict(
      PG_HOST=PG_HOST, PG_PORT=PG_PORT, PG_DATABASE=PG_DATABASE, PG_USERNAME=PG_USERNAME,
      PG_PASSWORD=PG_PASSWORD, EMBEDDING_DIM=EMBEDDING_DIM,
  ).items():
    setattr(recap_db, name, value)
  for module in (recap_index, recap_search):
    module.RECAP_MODEL = RECAP_MODEL
    module.RECAP_LLM_URL = RECAP_LLM_URL
    module.OPENAI_TOKEN = OPENAI_TOKEN
    module.EMBEDDING_MODEL = EMBEDDING_MODEL
    module.LLM_TIMEOUT = RECAP_LLM_TIMEOUT
  recap_index.INDEX_INTERVAL = INDEX_INTERVAL
  recap_index.INDEX_BATCH = INDEX_BATCH
  recap_assistant_style.GROUP_SECONDS = ASSISTANT_STYLE_GROUP_SECONDS


_configure_modules()

HISTORY_RETENTION = timedelta(days=1)
MAX_MESSAGES_FOR_SUMMARY = 250
MAX_TRANSCRIPT_REPLY_LENGTH = 3600
MAX_IMAGES_PER_MESSAGE = 3
MEDIA_GROUP_DEBOUNCE_SECONDS = 2.0

IMAGE_PROMPT = (
  "Кратко опиши изображение или набор изображений на русском языке. "
  "Передай только суть: что изображено и в чём основной смысл. "
  "Для нескольких изображений кратко опиши каждое и затем укажи их общую связь. "
  "Не переписывай текст целиком, не перечисляй интерфейсные элементы, метрики и незначительные детали. "
  "Для мема или шутки кратко объясни смысл без подробного разбора. "
  "Если есть подпись автора — используй её как контекст, но не повторяй дословно. "
  "Ответ — один короткий абзац, не более 2 предложений и 250 символов. "
  "Не используй заголовки и списки. Не выдумывай детали."
)

client: Optional[OpenAI] = None

history_lock = asyncio.Lock()
chat_history: Dict[int, List["ChatMessage"]] = {}

media_group_lock = asyncio.Lock()
media_group_buffer: Dict[str, List] = {}
media_group_tasks: Dict[str, asyncio.Task] = {}

# ==========================
# Data model
# ==========================


@dataclass
class ChatMessage:
  chat_id: int
  chat_username: Optional[str]
  message_id: int
  user_id: Optional[int]
  user_name: str
  text: str
  content_kind: str
  date: datetime
  is_bot: bool
  reply_to_message_id: Optional[int]
  reply_to_user_name: Optional[str]
  reply_to_text: Optional[str]

  # Forward metadata
  is_forwarded: bool
  forward_from_name: Optional[str]
  forward_from_chat_title: Optional[str]
  forward_from_chat_username: Optional[str]
  forward_from_message_id: Optional[int]

  # For voice/video-note transcripts: the original media message id.
  # In-memory /recap ignores this field.
  # In DB the row is stored under this id so links point at the media message.
  media_source_message_id: Optional[int] = field(default=None)

  # Forum topic (None for the General topic and non-forum chats).
  message_thread_id: Optional[int] = field(default=None)
  # Author's own caption of an image; for image_description rows the text is
  # "caption\ndescription", this keeps the user-written part distinguishable.
  media_caption: Optional[str] = field(default=None)
  # Sent by the personal AI assistant (never an authentic owner message).
  ai_generated: bool = field(default=False)


# ==========================
# Helpers
# ==========================


def _cm_to_db_row(cm: "ChatMessage") -> dict:
  """
  Convert a ChatMessage to the dict shape expected by recap_db.upsert_message.
  For transcripts, the DB row is stored under media_source_message_id so that
  Telegram links point at the original media message.
  """
  db_message_id = cm.media_source_message_id if cm.media_source_message_id else cm.message_id
  return {
      "chat_id": cm.chat_id,
      "message_id": db_message_id,
      "chat_username": cm.chat_username,
      "user_id": cm.user_id,
      "user_name": cm.user_name,
      "text": cm.text,
      "content_kind": cm.content_kind,
      "date": cm.date,
      "is_bot": cm.is_bot,
      "reply_to_message_id": cm.reply_to_message_id,
      "reply_to_user_name": cm.reply_to_user_name,
      "reply_to_text": cm.reply_to_text,
      "is_forwarded": cm.is_forwarded,
      "forward_from_name": cm.forward_from_name,
      "forward_from_chat_title": cm.forward_from_chat_title,
      "forward_from_chat_username": cm.forward_from_chat_username,
      "forward_from_message_id": cm.forward_from_message_id,
      "media_source_message_id": cm.media_source_message_id,
      "message_thread_id": cm.message_thread_id,
  }


def _get_openai_client() -> OpenAI:
  """Create the API client lazily so utilities and tests can import the module."""
  global client
  if client is None:
    if not OPENAI_TOKEN:
      raise RuntimeError("OPENAI_TOKEN is not set in environment.")
    client = OpenAI(api_key=OPENAI_TOKEN, base_url=RECAP_LLM_URL)
  return client


def _transcription_endpoint() -> str:
  """Accept either an ASR base URL or its full transcription endpoint."""
  if not TRANSCRIPTION_URL or not TRANSCRIPTION_TOKEN:
    # Never forward the general LLM credential to a different endpoint.
    raise RuntimeError("RECAP_TRANSCRIPTION_URL and RECAP_TRANSCRIPTION_TOKEN must be configured together.")
  url = TRANSCRIPTION_URL.rstrip("/")
  if url.endswith("/audio/transcriptions"):
    return url
  return url + "/audio/transcriptions"


def _safe_trim(s: str, limit: int) -> str:
  s = (s or "").strip()
  if limit <= 0:
    return ""
  if len(s) <= limit:
    return s
  if limit == 1:
    return "…"
  return s[: limit - 1] + "…"


def _display_name_from_message(msg: Message) -> str:
  u = msg.from_user
  if not u:
    return "Unknown"
  if u.full_name:
    return u.full_name
  if u.username:
    return u.username
  return str(u.id)


def _link_prefix(chat_id: int, chat_username: Optional[str]) -> Optional[str]:
  """
  Returns message link prefix ending with '/' if possible:
    - Public chats: https://t.me/<username>/
    - Private supergroups/channels: https://t.me/c/<internal_id>/
  Otherwise: None (no stable permalinks for basic groups)
  """
  if chat_username:
    return f"https://t.me/{chat_username}/"

  s = str(chat_id)
  if s.startswith("-100"):
    internal_id = s[4:]
    return f"https://t.me/c/{internal_id}/"

  return None


def _extract_forward_info(msg: Message) -> Tuple[bool, Optional[str], Optional[str], Optional[str], Optional[int]]:
  """
  Returns:
    (is_forwarded, forward_from_name, forward_from_chat_title, forward_from_chat_username, forward_from_message_id)
  """
  fwd_from_user = getattr(msg, "forward_from", None)
  fwd_from_chat = getattr(msg, "forward_from_chat", None)
  fwd_sender_name = getattr(msg, "forward_sender_name", None)
  fwd_msg_id = getattr(msg, "forward_from_message_id", None)
  fwd_origin = getattr(msg, "forward_origin", None)

  is_forwarded = bool(
      getattr(msg, "forward_date", None)
      or fwd_from_user
      or fwd_from_chat
      or fwd_sender_name
      or fwd_origin
  )

  forward_from_name: Optional[str] = None
  forward_from_chat_title: Optional[str] = None
  forward_from_chat_username: Optional[str] = None

  if fwd_from_user:
    forward_from_name = (
        getattr(fwd_from_user, "full_name", None)
        or getattr(fwd_from_user, "username", None)
        or str(getattr(fwd_from_user, "id", ""))
    )
  elif fwd_sender_name:
    forward_from_name = fwd_sender_name
  elif fwd_origin:
    sender_user = getattr(fwd_origin, "sender_user", None)
    if sender_user:
      forward_from_name = (
          getattr(sender_user, "full_name", None)
          or getattr(sender_user, "username", None)
          or str(getattr(sender_user, "id", ""))
      )
    else:
      forward_from_name = (
          getattr(fwd_origin, "sender_user_name", None)
          or getattr(fwd_origin, "sender_name", None)
      )

    origin_chat = getattr(fwd_origin, "chat", None) or getattr(fwd_origin, "sender_chat", None)
    if origin_chat:
      forward_from_chat_title = getattr(origin_chat, "title", None)
      forward_from_chat_username = getattr(origin_chat, "username", None)

  if fwd_from_chat:
    forward_from_chat_title = getattr(fwd_from_chat, "title", None)
    forward_from_chat_username = getattr(fwd_from_chat, "username", None)
    if not forward_from_name:
      forward_from_name = (
          forward_from_chat_title
          or forward_from_chat_username
          or str(getattr(fwd_from_chat, "id", ""))
      )

  return is_forwarded, forward_from_name, forward_from_chat_title, forward_from_chat_username, fwd_msg_id


def _media_kind_label(content_kind: str) -> Optional[str]:
  if content_kind == "voice_transcript":
    return "voice transcript"
  if content_kind == "video_note_transcript":
    return "video note transcript"
  if content_kind == "image_description":
    return "image description"
  return None


async def _add_to_history(
    msg: Message,
    text_override: Optional[str] = None,
    content_kind: str = "text",
    author_msg: Optional[Message] = None,
    media_source_message_id: Optional[int] = None,
    media_caption: Optional[str] = None,
    persist: bool = True,
    ai_generated: bool = False,
) -> None:
  """
  Store one message in global in-memory history (and enqueue to DB if enabled).
  persist=False keeps it in memory only (assistant replies are never indexed).
  """
  if not msg or not msg.chat:
    logger.info("Skip message without chat: %s", msg)
    return

  speaker_msg = author_msg or msg
  message_text = text_override if text_override is not None else (msg.text or msg.caption or "")
  message_text = (message_text or "").strip()

  if not message_text:
    logger.info("Skip message without text/caption or chat: %s", msg)
    return

  chat_id = msg.chat_id
  chat_username = getattr(msg.chat, "username", None)

  now = datetime.now(timezone.utc)
  msg_date = msg.date or now
  if msg_date.tzinfo is None:
    msg_date = msg_date.replace(tzinfo=timezone.utc)

  reply = msg.reply_to_message
  if reply is not None:
    reply_name = _display_name_from_message(reply)
    reply_text = reply.text or reply.caption or ""
    reply_id = reply.message_id
  else:
    reply_name = None
    reply_text = None
    reply_id = None

  is_fwd, fwd_from_name, fwd_chat_title, fwd_chat_username, fwd_msg_id = _extract_forward_info(speaker_msg)

  cm = ChatMessage(
      chat_id=chat_id,
      chat_username=chat_username,
      message_id=msg.message_id,
      user_id=speaker_msg.from_user.id if speaker_msg.from_user else None,
      user_name=_display_name_from_message(speaker_msg),
      text=message_text,
      content_kind=content_kind,
      date=msg_date,
      is_bot=bool(speaker_msg.from_user and speaker_msg.from_user.is_bot),
      reply_to_message_id=reply_id,
      reply_to_user_name=reply_name,
      reply_to_text=reply_text,
      is_forwarded=is_fwd,
      forward_from_name=fwd_from_name,
      forward_from_chat_title=fwd_chat_title,
      forward_from_chat_username=fwd_chat_username,
      forward_from_message_id=fwd_msg_id,
      media_source_message_id=media_source_message_id,
      message_thread_id=msg.message_thread_id if getattr(msg, "is_topic_message", False) else None,
      media_caption=media_caption,
      ai_generated=ai_generated,
  )

  async with history_lock:
    messages = chat_history.setdefault(chat_id, [])
    messages.append(cm)

    cutoff = now - HISTORY_RETENTION
    before_len = len(messages)
    messages = [m for m in messages if m.date >= cutoff]
    messages.sort(key=lambda m: (m.date, m.message_id))
    chat_history[chat_id] = messages

  logger.info(
      "Stored message chat_id=%s msg_id=%s by=%s; history size: %s (removed %s old)",
      chat_id,
      cm.message_id,
      cm.user_name,
      len(chat_history[chat_id]),
      before_len - len(chat_history[chat_id]),
      )

  # Persistent history is opt-in per chat. In-memory recap remains available.
  if persist and recap_db.is_enabled() and await recap_db.is_search_enabled(chat_id):
    q = recap_db.get_write_queue()
    if q is not None:
      try:
        q.put_nowait(_cm_to_db_row(cm))
      except asyncio.QueueFull:
        logger.warning("DB write queue is full; dropping message chat_id=%s msg_id=%s", chat_id, cm.message_id)
      except Exception as exc:
        logger.exception("Failed to enqueue message for DB: %s", exc)


def _telegram_media_suffix(msg: Message) -> str:
  media = msg.voice or msg.video_note
  mime_type = getattr(media, "mime_type", None)
  if mime_type == "audio/ogg":
    return ".ogg"
  if mime_type == "audio/mpeg":
    return ".mp3"
  if mime_type == "audio/wav":
    return ".wav"
  if mime_type == "video/mp4" or msg.video_note:
    return ".mp4"
  if msg.voice:
    return ".ogg"
  return ".bin"


async def _download_telegram_media_to_temp(msg: Message) -> str:
  media = msg.voice or msg.video_note
  if not media:
    raise ValueError("Message does not contain voice or video_note media.")

  tg_file = await media.get_file()

  fd, temp_path = tempfile.mkstemp(suffix=_telegram_media_suffix(msg), prefix="recap-audio-")
  os.close(fd)

  try:
    await tg_file.download_to_drive(custom_path=temp_path)
    return temp_path
  except Exception:
    try:
      os.remove(temp_path)
    except OSError:
      pass
    raise


def _asr_retry_after(response: httpx.Response) -> float:
  """Parse Retry-After seconds or an HTTP date without waiting indefinitely."""
  value = response.headers.get("Retry-After")
  if not value:
    return 0.0
  try:
    delay = float(value)
  except ValueError:
    try:
      delay = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError, OverflowError):
      return 0.0
  return max(0.0, delay) if math.isfinite(delay) else 0.0


def _post_dedicated_transcription(file_path: str, fields: dict) -> dict:
  """Retry only transient failures, with a fresh multipart file on each attempt."""
  endpoint = _transcription_endpoint()
  deadline = time.monotonic() + TRANSCRIPTION_TIMEOUT
  retryable_status = {408, 429, 500, 502, 503, 504}
  for attempt in range(1, TRANSCRIPTION_MAX_ATTEMPTS + 1):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      raise TimeoutError("ASR retry deadline exceeded")
    # Leave some of the overall retry window available after a slow first attempt.
    timeout = min(remaining, TRANSCRIPTION_TIMEOUT * 0.75) if attempt < TRANSCRIPTION_MAX_ATTEMPTS else remaining
    started = time.monotonic()
    try:
      with open(file_path, "rb") as audio_file:
        logger.info(
            "ASR HTTP POST host=%s model=%s bytes=%d attempt=%d/%d timeout=%.1fs",
            httpx.URL(endpoint).host, TRANSCRIPTION_MODEL,
            os.fstat(audio_file.fileno()).st_size, attempt, TRANSCRIPTION_MAX_ATTEMPTS, timeout,
        )
        response = httpx.post(
            endpoint,
            headers={"Authorization": "Bearer " + TRANSCRIPTION_TOKEN},
            data=fields,
            files={"file": (os.path.basename(file_path), audio_file)},
            timeout=httpx.Timeout(timeout, connect=min(15.0, timeout)),
            follow_redirects=False,
        )
      logger.info("ASR HTTP response status=%d attempt=%d elapsed=%.2fs",
                  response.status_code, attempt, time.monotonic() - started)
      response.raise_for_status()
      resp = response.json()
      if not isinstance(resp, dict) or not isinstance(resp.get("text"), str):
        raise ValueError("Invalid ASR response: expected a JSON object with a text field.")
      return resp
    except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.NetworkError,
            httpx.RemoteProtocolError, httpx.ProxyError) as exc:
      if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code not in retryable_status:
          raise
        retry_after = _asr_retry_after(exc.response)
        reason = str(exc.response.status_code)
      else:
        retry_after = 0.0
        reason = type(exc).__name__
      backoff = (2.0 if reason == "429" else 5.0) * 2.0 ** (attempt - 1)
      delay = max(backoff, retry_after)
      if attempt >= TRANSCRIPTION_MAX_ATTEMPTS or delay >= deadline - time.monotonic():
        logger.warning("ASR HTTP exhausted retries attempt=%d reason=%s", attempt, reason)
        raise
      logger.warning("ASR HTTP retry attempt=%d reason=%s delay=%.1fs", attempt, reason, delay)
      # This function is run via asyncio.to_thread; do not change Telegram handler ordering.
      time.sleep(delay)
  raise RuntimeError("ASR retry attempts exhausted")


def _transcribe_audio_file(file_path: str) -> str:
  kwargs = {"model": TRANSCRIPTION_MODEL}
  if TRANSCRIPTION_LANGUAGE:
    kwargs["language"] = TRANSCRIPTION_LANGUAGE

  if TRANSCRIPTION_URL or TRANSCRIPTION_TOKEN:
    resp = _post_dedicated_transcription(file_path, kwargs)
  else:
    with open(file_path, "rb") as audio_file:
      resp = _get_openai_client().audio.transcriptions.create(file=audio_file, **kwargs)

  if isinstance(resp, str):
    return resp.strip()
  if isinstance(resp, dict):
    return str(resp.get("text", "")).strip()
  return str(getattr(resp, "text", "") or "").strip()


async def _transcribe_telegram_media(msg: Message) -> str:
  temp_path = await _download_telegram_media_to_temp(msg)
  try:
    logger.info(
        "Transcribing media chat_id=%s msg_id=%s model=%s",
        msg.chat_id,
        msg.message_id,
        TRANSCRIPTION_MODEL,
    )
    return await asyncio.to_thread(_transcribe_audio_file, temp_path)
  finally:
    try:
      os.remove(temp_path)
    except OSError:
      logger.warning("Could not remove temp media file: %s", temp_path)


def _transcript_reply_text(msg: Message, transcript: str) -> str:
  return _safe_trim(transcript, MAX_TRANSCRIPT_REPLY_LENGTH)


async def _download_photo_data_uri(msg: Message) -> str:
  """Download the largest photo size from a message and return a base64 data URI."""
  photo = msg.photo[-1]
  tg_file = await photo.get_file()
  data = await tg_file.download_as_bytearray()
  encoded = base64.b64encode(bytes(data)).decode("ascii")
  return f"data:image/jpeg;base64,{encoded}"


def _chat_vision(
    model: str,
    system: str,
    prompt_text: str,
    image_data_uris: List[str],
    temperature: float = 0.3,
    max_tokens: int = 200,
):
  content: List[dict] = [{"type": "text", "text": prompt_text}]
  for uri in image_data_uris:
    content.append({"type": "image_url", "image_url": {"url": uri}})
  return _get_openai_client().chat.completions.create(
      model=model,
      messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": content},
      ],
      temperature=temperature,
      max_tokens=max_tokens,
  )


def _describe_images(data_uris: List[str], caption: Optional[str]) -> str:
  model = IMAGE_MODEL_BIG if len(data_uris) == 1 else IMAGE_MODEL_SIMPLE
  user_text = ""
  if caption:
    user_text = f"Подпись автора: {caption}\n\n"
  user_text += "Опиши изображение." if len(data_uris) == 1 else "Опиши набор изображений."

  logger.info("Describing %s image(s) with model=%s", len(data_uris), model)
  resp = _chat_vision(model, IMAGE_PROMPT, user_text, data_uris)
  return _safe_trim((resp.choices[0].message.content or "").strip(), 500)


def _select_slice_for_recap(chat_id: int, from_message_id: Optional[int]) -> List[ChatMessage]:
  """Return messages for recap: last 24h, optionally starting from given message_id."""
  now = datetime.now(timezone.utc)
  cutoff = now - HISTORY_RETENTION

  messages = chat_history.get(chat_id, [])
  messages = [m for m in messages if m.date >= cutoff]

  if from_message_id is not None:
    messages = [m for m in messages if m.message_id >= from_message_id]

  if len(messages) > MAX_MESSAGES_FOR_SUMMARY:
    messages = messages[-MAX_MESSAGES_FOR_SUMMARY:]

  logger.info(
      "Selected %s messages for recap in chat_id=%s starting_from_msg_id=%s",
      len(messages),
      chat_id,
      from_message_id,
  )
  return messages


def _build_conversation_text(messages: List[ChatMessage]) -> str:
  """Build a compact text representation to feed into LLM."""
  lines: List[str] = []
  for m in messages:
    base_text = _safe_trim(m.text, 240)
    user = m.user_name or f"User {m.user_id}"
    media_label = _media_kind_label(m.content_kind)

    if media_label:
      parts = [f"[id={m.message_id}] {user} [{media_label}]: {base_text}"]
    else:
      parts = [f"[id={m.message_id}] {user}: {base_text}"]

    if m.is_forwarded:
      origin = (
          m.forward_from_name
          or m.forward_from_chat_title
          or m.forward_from_chat_username
          or "Unknown"
      )
      parts.append(f"(FORWARDED from {origin})")

    if m.reply_to_message_id:
      parts.append(f"(reply_to_id={m.reply_to_message_id})")

    lines.append(" ".join(parts))
  return "\n".join(lines)


def _chat_text(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.4,
    max_tokens: int = 500,
):
  return _get_openai_client().chat.completions.create(
      model=model,
      messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": user},
      ],
      temperature=temperature,
      max_tokens=max_tokens,
  )


# ---- Recap links ----------------------------------------------------------
#
# The model never writes URLs: it marks a phrase as [фраза](id) and the
# application builds the link. Every id is validated; a wrong id is resolved
# to the message the phrase is actually about, and a paragraph (topic) the
# model left without a link gets one deterministically — so every topic of a
# recap carries a link, no matter how the model behaved this time.

# [фраза](123), also tolerating (id=123), (#123) and full t.me URLs.
_LINK_MARKER_RE = re.compile(r"\[([^\[\]\n]{1,200}?)\]\(\s*([^()\s]{0,200}?)\s*\)")
_ANCHOR_RE = re.compile(
    r"""<a\s[^>]*?href\s*=\s*["']([^"']*)["'][^>]*>(.*?)</a>""",
    flags=re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_STRAY_ID_RE = re.compile(r"\s*\[id=-?\d+\](?!\()")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_RECAP_WORD_RE = re.compile(r"[^\W\d_]{3,}")
# Words that carry no topic (compared by their 5-letter prefix, see _stem).
_RECAP_STOPWORDS = frozenset(
    w[:5] for w in """
    это эта эти этот того тому тем чем что чтобы как так также тоже там тут вот
    все всё всех был была были было быть будет его она они оно него неё них нее
    для или уже ещё еще про потом когда если есть нет только очень который
    которая которые может даже свой своя свои себя себе над под при без после
    через кто где куда зачем почему сказал сказала говорит написал написала
    просто сейчас тогда теперь ведь вообще также всего можно нужно надо чата
    """.split()
)
MAX_RECAP_LINK_SPAN_WORDS = 6
MIN_FALLBACK_LINK_OVERLAP = 2


def _stem(word: str) -> str:
  """Crude, dependency-free Russian stemming: lower-case, ё→е, 5-letter prefix."""
  return word.lower().replace("ё", "е")[:5]


def _stems(text: str) -> set:
  return {s for s in (_stem(w) for w in _RECAP_WORD_RE.findall(text or "")) if s not in _RECAP_STOPWORDS}


def _target_to_message_id(target: str) -> Optional[int]:
  """'123', 'id=123', '#123' or 'https://t.me/c/1/123' → 123."""
  m = re.search(r"(-?\d+)/?$", (target or "").strip())
  return int(m.group(1)) if m else None


def _best_message_for(text: str, messages: List[ChatMessage], ignored: set) -> Tuple[Optional[int], int]:
  """The message sharing the most topic words with *text*: (message_id, overlap)."""
  wanted = _stems(text) - ignored
  best_id, best_score = None, 0
  if not wanted:
    return None, 0
  for m in messages:
    score = len(wanted & _stems(m.text))
    if score > best_score:
      best_id, best_score = m.message_id, score
  return best_id, best_score


def _name_stems(messages: List[ChatMessage]) -> set:
  """Author names: the model must not link them, and they are no topic signal."""
  stems = set()
  for m in messages:
    stems |= _stems(m.user_name or "")
  return stems


def _link_span(paragraph: str, msg_stems: set) -> Optional[Tuple[int, int]]:
  """
  The short phrase (≤ MAX_RECAP_LINK_SPAN_WORDS words, inside one clause) of
  *paragraph* that shares the most words with a message: (start, end) offsets.
  """
  best = None  # (matched, -length, start, end)
  for clause in re.finditer(r"[^.,;:!?()«»\"—–\n]+", paragraph):
    words = list(re.finditer(r"\S+", clause.group(0)))
    hits = [i for i, w in enumerate(words) if _stems(w.group(0)) & msg_stems]
    for i in hits:
      for j in hits:
        if j < i or j - i >= MAX_RECAP_LINK_SPAN_WORDS:
          continue
        last = j
        # A lone matched word becomes a phrase with the following word.
        if i == j and j + 1 < len(words):
          last = j + 1
        matched = sum(1 for k in hits if i <= k <= j)
        key = (matched, -(last - i), clause.start() + words[i].start(), clause.start() + words[last].end())
        if best is None or key[:2] > best[:2]:
          best = key
  if not best:
    return None
  return best[2], best[3]


def _add_missing_paragraph_link(paragraph: str, messages: List[ChatMessage], ignored: set) -> str:
  """Link the best-matching phrase of a paragraph that has no link yet."""
  mid, score = _best_message_for(paragraph, messages, ignored)
  if mid is None or score < MIN_FALLBACK_LINK_OVERLAP:
    return paragraph
  msg = next(m for m in messages if m.message_id == mid)
  span = _link_span(paragraph, _stems(msg.text) - ignored)
  if not span:
    return paragraph
  start, end = span
  phrase = paragraph[start:end].strip(" -")
  if not phrase:
    return paragraph
  start = paragraph.index(phrase, start)
  end = start + len(phrase)
  return f"{paragraph[:start]}[{phrase}]({mid}){paragraph[end:]}"


def _normalize_recap_links(raw: str, link_prefix: Optional[str], messages: List[ChatMessage]) -> str:
  """
  Turn the model output into plain text with validated [фраза](id) markers.

  - <a href="…/123">…</a> written despite the instructions becomes a marker;
    other tags are dropped and entities decoded (the text is escaped later).
  - A marker whose id is not one of *messages* is pointed at the message the
    phrase is about; if none matches, only the phrase is kept.
  - Without a link prefix (no permalinks in this chat) markers become text.
  - Every paragraph left without a link gets one (see _add_missing_paragraph_link).
  """
  text = (raw or "").strip()
  text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
  text = re.sub(r"\n?```$", "", text).strip()
  text = _ANCHOR_RE.sub(
      lambda m: f"[{_TAG_RE.sub('', m.group(2)).strip()}]({m.group(1).strip()})", text
  )
  text = html.unescape(_TAG_RE.sub("", text))
  text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # stray markdown bold
  text = _STRAY_ID_RE.sub("", text)

  allowed = {m.message_id for m in messages}
  ignored = _name_stems(messages)

  def resolve(m: re.Match) -> str:
    phrase = m.group(1).strip()
    if not link_prefix or not phrase:
      return phrase
    mid = _target_to_message_id(m.group(2))
    if mid not in allowed:
      mid, _ = _best_message_for(phrase, messages, ignored)
    return f"[{phrase}]({mid})" if mid is not None else phrase

  text = _LINK_MARKER_RE.sub(resolve, text)
  if not link_prefix:
    return text

  paragraphs = _PARAGRAPH_SPLIT_RE.split(text)
  paragraphs = [
      p if _LINK_MARKER_RE.search(p) else _add_missing_paragraph_link(p, messages, ignored)
      for p in paragraphs
  ]
  return "\n\n".join(paragraphs)


def _render_recap_html(text: str, link_prefix: Optional[str]) -> str:
  """Escape the text and turn the (already validated) markers into links."""
  out: List[str] = []
  pos = 0
  for m in _LINK_MARKER_RE.finditer(text):
    out.append(html.escape(text[pos:m.start()], quote=False))
    phrase = html.escape(m.group(1), quote=False)
    mid = _target_to_message_id(m.group(2))
    if link_prefix and mid is not None:
      out.append(f'<a href="{html.escape(link_prefix, quote=True)}{mid}">{phrase}</a>')
    else:
      out.append(phrase)
    pos = m.end()
  out.append(html.escape(text[pos:], quote=False))
  return "".join(out)


def _fit_recap_html(text: str, link_prefix: Optional[str], limit: int = 3900) -> str:
  """Render, dropping whole trailing paragraphs so no link/tag is ever cut."""
  paragraphs = _PARAGRAPH_SPLIT_RE.split(text)
  while paragraphs:
    rendered = _render_recap_html("\n\n".join(paragraphs), link_prefix)
    if len(rendered) <= limit:
      return rendered
    if len(paragraphs) == 1:
      break
    paragraphs.pop()
  plain = _LINK_MARKER_RE.sub(lambda m: m.group(1), text)
  return html.escape(_safe_trim(plain, limit), quote=False)


async def _summarize_conversation_narrative(
    messages: List[ChatMessage],
    link_prefix: Optional[str],
) -> str:
  """LLM generates a lively story recap with inline links (HTML)."""
  if not messages:
    return "За выбранный период новых сообщений не найдено."

  conv_text = _build_conversation_text(messages)

  system = (
    "Ты Telegram-бот, который делает живой рекап чата по-русски, просто и без воды. "
    "Верни ТОЛЬКО текст рекапа: без HTML-тегов, без markdown-разметки и без заголовков "
    "(единственная разметка — ссылки вида [фраза](id), если они разрешены). "
    "Важно: если в чате обсуждали что-то потенциально незаконное/опасное — перескажи без инструкций и деталей, "
    "только общими словами."
  )

  if link_prefix:
    link_rules = (
      "Когда в рассказе упоминаешь важный момент/тему — вставляй ссылку на сообщение прямо в тексте так:\n"
      "[короткая фраза](123)\n"
      "Где 123 — это message id из строк вида [id=...]. Адрес ссылки не пиши — только число.\n"
      "Например: Стас рассказал, как [запилил новую фичу с нейронками](123) на своём проекте.\n"
      "Не делай списков/пунктов. В КАЖДОМ абзаце (у каждой новой темы) должна быть хотя бы одна ссылка; "
      "всего 4–8 ссылок, естественно по ходу рассказа. Ставь ссылки на смысловые фразы из 2–6 слов, не на имена авторов.\n"
      "id бери только из сообщений ниже — на то сообщение, где об этом говорили.\n"
    )
  else:
    link_rules = (
      "В этом чате нет стабильных публичных ссылок на сообщения (не супергруппа/нет username). "
      "Пиши рекап без ссылок.\n"
    )

  user_prompt = (
      "Ниже идут сообщения чата в хронологическом порядке.\n"
      "Сделай по ним короткий пересказ для человека, который пропустил разговор.\n"
      "Стиль: как в болтовне с друзьями, живо, с эмоциями, но без кринжа.\n"
      "Формат: 2–4 абзаца, цельный рассказ, без списков, добавляя ссылку на сообщение для каждого семантически нового топика.\n"
      "Не цитируй дословно.\n"
      "Строки [voice transcript] и [video note transcript] — это расшифровки голосовых сообщений и кружочков; считай, что это сказал автор строки, а не бот.\n"
      "Строки [image description] — это автоматическое описание картинок, которые отправил автор; включай их в рассказ как «автор поделился изображением: ...».\n"
      "Отмечай форварды как 'кто-то форварднул ...' если это важно (они помечены как FORWARDED).\n"
      "Укажи, остались ли открытые вопросы/что дальше.\n"
      "Длина: чтобы влезло в одно сообщение Telegram (ориентир до ~1500–1800 символов).\n\n"
      + link_rules
      + "\nСообщения:\n"
      + conv_text
  )

  try:
    logger.info("Sending narrative request to model=%s link_prefix=%s", RECAP_MODEL, link_prefix)
    resp = await asyncio.to_thread(
        _chat_text,
        RECAP_MODEL,
        system,
        user_prompt,
        0.4,
        1200,
    )
    raw = (resp.choices[0].message.content or "").strip()
    # Links are built and validated by the app; every topic gets one.
    text = _normalize_recap_links(raw, link_prefix, messages)
    return _fit_recap_html(text, link_prefix) or "Не удалось сделать осмысленный рекап."
  except Exception as e:
    logger.exception("OpenAI error: %s", e)
    return "Не получилось обратиться к LLM и сделать рекап."


async def _handle_image_group(msgs: List) -> None:
  """Parse a batch of photo messages (1 or more) and store the result in history."""
  msgs = sorted(msgs, key=lambda m: m.message_id)
  capped = msgs[:MAX_IMAGES_PER_MESSAGE]
  if len(msgs) > MAX_IMAGES_PER_MESSAGE:
    logger.info(
        "Image group capped from %s to %s images for msg_id=%s",
        len(msgs),
        MAX_IMAGES_PER_MESSAGE,
        msgs[0].message_id,
    )

  # Pick caption from whichever message has one
  caption: Optional[str] = None
  for m in capped:
    if m.caption:
      caption = m.caption.strip()
      break

  anchor_msg = capped[0]
  logger.info(
      "Handling image group: %s image(s), chat_id=%s anchor_msg_id=%s",
      len(capped),
      anchor_msg.chat_id,
      anchor_msg.message_id,
  )

  try:
    data_uris = []
    for m in capped:
      uri = await _download_photo_data_uri(m)
      data_uris.append(uri)

    description = await asyncio.to_thread(_describe_images, data_uris, caption)
  except Exception as e:
    logger.exception("Image description error: %s", e)
    return

  if not description:
    return

  stored_text = f"{caption}\n{description}" if caption else description
  await _add_to_history(
      anchor_msg, text_override=stored_text, content_kind="image_description", media_caption=caption
  )


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """Handle incoming photos: buffer album images with debounce, then describe them."""
  msg = update.effective_message
  if not msg or not msg.photo:
    return

  group_id = msg.media_group_id

  if not group_id:
    # Single photo — process immediately
    await _handle_image_group([msg])
    return

  # Album: buffer and debounce
  async with media_group_lock:
    media_group_buffer.setdefault(group_id, []).append(msg)

    existing_task = media_group_tasks.get(group_id)
    if existing_task and not existing_task.done():
      existing_task.cancel()

    async def _flush(gid: str) -> None:
      await asyncio.sleep(MEDIA_GROUP_DEBOUNCE_SECONDS)
      async with media_group_lock:
        buffered = media_group_buffer.pop(gid, [])
        media_group_tasks.pop(gid, None)
      if buffered:
        await _handle_image_group(buffered)

    task = asyncio.ensure_future(_flush(group_id))
    media_group_tasks[group_id] = task


# ==========================
# Handlers
# ==========================


def _is_reaction_update(update: Update) -> bool:
  """Return whether Telegram delivered a reaction-only update."""
  return (
      getattr(update, "message_reaction", None) is not None
      or getattr(update, "message_reaction_count", None) is not None
  )


async def debug_raw(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """
  Log incoming updates. Full payloads (with private message texts) only when
  RECAP_LOG_RAW_UPDATES=true; otherwise just ids at DEBUG level.
  """
  if LOG_RAW_UPDATES:
    try:
      data = update.to_dict()
    except Exception:
      data = str(update)
    logger.info("RAW UPDATE: %s", data)
    return
  msg = update.effective_message
  logger.debug(
      "Update id=%s chat_id=%s msg_id=%s",
      update.update_id,
      getattr(msg, "chat_id", None),
      getattr(msg, "message_id", None),
  )


async def on_regular_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """Store every non-command message in history if it has text/caption."""
  if _is_reaction_update(update):
    return
  msg = update.effective_message
  if not msg:
    return
  if not msg.text and not msg.caption:
    return

  logger.info(
      "Incoming message chat_id=%s msg_id=%s from=%s",
      msg.chat_id,
      msg.message_id,
      _display_name_from_message(msg),
  )
  await _add_to_history(msg)


async def on_voice_or_video_note(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """Transcribe new Telegram voice messages and video notes only."""
  # effective_message also includes edited messages: metadata changes can
  # redeliver the same media. Ignore those even after a restart/history expiry.
  msg = (
      getattr(update, "message", None)
      or getattr(update, "channel_post", None)
      or getattr(update, "business_message", None)
  )
  if not msg or not (msg.voice or msg.video_note):
    return

  logger.info(
      "Incoming media for transcription chat_id=%s msg_id=%s from=%s kind=%s",
      msg.chat_id,
      msg.message_id,
      _display_name_from_message(msg),
      "video_note" if msg.video_note else "voice",
  )

  try:
    transcript = await _transcribe_telegram_media(msg)
  except Exception as e:
    logger.exception("Transcription error: %s", e)
    await msg.reply_text("Не получилось расшифровать это сообщение.")
    return

  if not transcript:
    await msg.reply_text("Не получилось разобрать речь в этом сообщении.")
    return

  content_kind = "video_note_transcript" if msg.video_note else "voice_transcript"
  reply_msg = await msg.reply_text(_transcript_reply_text(msg, transcript))
  await _add_to_history(
      reply_msg,
      text_override=transcript,
      content_kind=content_kind,
      author_msg=msg,
      media_source_message_id=msg.message_id,
  )


async def _build_recap(msg: Message, chat) -> str:
  """
  Recap HTML for a /recap-style request: from the replied-to message when the
  command is a reply, otherwise everything kept in memory for the last day.
  Returns a plain notice when there is nothing to recap.
  """
  chat_id = chat.id
  prefix = _link_prefix(chat_id, getattr(chat, "username", None))
  reply = msg.reply_to_message
  start_id = reply.message_id if reply else None
  if start_id:
    logger.info("Recap starting from message_id=%s", start_id)

  async with history_lock:
    messages = _select_slice_for_recap(chat_id, from_message_id=start_id)

  if not messages:
    if start_id:
      return "Не нашёл сообщений начиная с этого реплая за последние сутки."
    return "В памяти за последние сутки нет сообщений для рекапа."

  return await _summarize_conversation_narrative(messages, prefix)


async def cmd_recap(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """Handle /recap command."""
  msg = update.effective_message
  chat = update.effective_chat

  if not chat or not msg:
    return

  logger.info(
      "Received /recap in chat_id=%s msg_id=%s is_reply=%s",
      chat.id,
      msg.message_id,
      bool(msg.reply_to_message),
  )

  recap_html = await _build_recap(msg, chat)
  await msg.reply_text(
      recap_html,
      parse_mode=ParseMode.HTML,
      disable_web_page_preview=True,
  )


async def cmd_private_recap(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  """
  Handle /privaterecap: the same recap as /recap, but delivered to the
  requester's direct messages, and the request itself is removed from the chat.
  """
  msg = update.effective_message
  chat = update.effective_chat
  user = update.effective_user

  if not chat or not msg or not user:
    return

  logger.info(
      "Received /privaterecap in chat_id=%s msg_id=%s from user_id=%s is_reply=%s",
      chat.id,
      msg.message_id,
      user.id,
      bool(msg.reply_to_message),
  )

  in_group = chat.type != "private"
  if in_group:
    # Remove the request right away so the chat does not see it. Needs the
    # "delete messages" admin right; without it the recap is still sent.
    try:
      await msg.delete()
    except TelegramError as exc:
      logger.warning(
          "Could not delete /privaterecap request chat_id=%s msg_id=%s: %s",
          chat.id, msg.message_id, exc,
      )

  recap_html = await _build_recap(msg, chat)
  if in_group:
    title = html.escape(chat.title or chat.username or str(chat.id), quote=False)
    recap_html = f"Рекап чата «{title}»:\n\n{recap_html}"

  try:
    await context.bot.send_message(
        chat_id=user.id,
        text=recap_html,
        parse_mode=ParseMode.HTML,
        disable_web_page_preview=True,
    )
  except TelegramError as exc:
    # Typically Forbidden: the user never opened a dialog with the bot.
    logger.warning("Could not send private recap to user_id=%s: %s", user.id, exc)
    if in_group:
      await context.bot.send_message(
          chat_id=chat.id,
          text=(
              f"{user.mention_html()}, не могу написать в личку: "
              "откройте диалог со мной, нажмите /start и повторите /privaterecap."
          ),
          parse_mode=ParseMode.HTML,
      )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
  text = (
    "Я делаю короткий рекап переписки.\n\n"
    "1) Пролистай чат до первого непрочитанного сообщения.\n"
    "2) Ответь на него реплаем с командой /recap.\n"
    "3) Я возьму сообщения с него за последние сутки и сделаю живой пересказ.\n\n"
    "/privaterecap — то же самое, но рекап придёт в личные сообщения, а сама "
    "команда удалится из чата (для этого откройте диалог с ботом и нажмите /start).\n\n"
    "Поиск по истории: администратор включает его командой /search_on и "
    "выключает командой /search_off. Затем доступны /search запрос, /s запрос, "
    "/п запрос или ? запрос. Под результатом: «OK» — убрать кнопки, "
    "«Ещё» — следующее найденное обсуждение (кнопки — только для автора поиска).\n\n"
    "Важно: для работы в группах у бота должен быть выключен privacy mode, "
    "и бот должен быть добавлен в группу после изменения настройки."
  )
  await update.effective_message.reply_text(text)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
  logger.exception("Unhandled error: %s", context.error)


# ==========================
# Lifecycle hooks
# ==========================


async def _history_snapshot(chat_id: int) -> List[ChatMessage]:
  """Copy of a chat's in-memory history (the lock is held only for the copy)."""
  async with history_lock:
    return list(chat_history.get(chat_id, []))


async def _add_assistant_message(sent: Message) -> None:
  """Assistant replies join the context (memory only, marked AI-generated)."""
  await _add_to_history(sent, persist=False, ai_generated=True)


ASSISTANT_HISTORY = recap_assistant.HistoryAccess(
    snapshot=_history_snapshot,
    add_assistant_message=_add_assistant_message,
)


async def _post_init(application) -> None:
  """Initialise PostgreSQL pool and start background tasks (if PG is configured)."""
  await recap_db.init_pool()
  await _start_background_tasks(application)
  await recap_assistant.startup(
      application,
      config=ASSISTANT_CONFIG,
      sender_request=application.bot_data.get("assistant_request"),
      history=ASSISTANT_HISTORY,
  )


async def _start_background_tasks(application) -> None:
  if recap_db.is_enabled():
    q = recap_db.get_write_queue()
    if q is not None:
      application.bot_data["writer_task"] = asyncio.create_task(
          recap_db.run_writer(q)
      )
      application.bot_data["indexer_task"] = asyncio.create_task(
          recap_index.run_indexer()
      )
      logger.info("DB writer and indexer tasks started")
  else:
    logger.info("PostgreSQL not configured — running without persistent storage")


async def _post_shutdown(application) -> None:
  """Stop background tasks and close the DB pool cleanly."""
  try:
    await recap_assistant.shutdown()
  except Exception as exc:
    logger.exception("Assistant shutdown error: %s", exc)

  indexer = application.bot_data.get("indexer_task")
  if indexer:
    indexer.cancel()
    try:
      await asyncio.wait_for(asyncio.shield(indexer), timeout=5.0)
    except (asyncio.CancelledError, asyncio.TimeoutError):
      pass

  writer = application.bot_data.get("writer_task")
  if writer:
    q = recap_db.get_write_queue()
    if q is not None:
      await q.put(None)  # sentinel: tell writer to stop
    try:
      await asyncio.wait_for(writer, timeout=10.0)
    except asyncio.TimeoutError:
      writer.cancel()

  await recap_db.close_pool()
  logger.info("DB pool closed")


# ==========================
# Entry point
# ==========================


def build_application(token: str, request=None, get_updates_request=None, assistant_request=None):
  """Create the Application with all handlers (custom requests are used by e2e tests)."""
  builder = (
      ApplicationBuilder()
      .token(token)
      .post_init(_post_init)
      .post_shutdown(_post_shutdown)
  )
  if request is not None:
    builder = builder.request(request)
  if get_updates_request is not None:
    builder = builder.get_updates_request(get_updates_request)
  application = builder.build()
  if assistant_request is not None:
    application.bot_data["assistant_request"] = assistant_request

  application.add_handler(
      MessageHandler(filters.ALL, debug_raw),
      group=-100,
  )

  application.add_handler(CommandHandler("start", cmd_help))
  application.add_handler(CommandHandler("recap", cmd_recap))
  application.add_handler(CommandHandler("privaterecap", cmd_private_recap))
  application.add_handler(CommandHandler("help", cmd_help))
  application.add_handler(CommandHandler("search_on", recap_search.cmd_search_on))
  application.add_handler(CommandHandler("search_off", recap_search.cmd_search_off))
  application.add_handler(CommandHandler(["search", "s"], recap_search.cmd_search))
  application.add_handler(CommandHandler("init", recap_import.cmd_init))
  application.add_handler(CommandHandler("init_status", recap_import.cmd_init_status))
  application.add_handler(CommandHandler("init_cancel", recap_import.cmd_init_cancel))

  application.add_handler(
      MessageHandler(
          filters.TEXT & filters.Regex(recap_search.SEARCH_TEXT_ALIAS_PATTERN),
          recap_search.cmd_search,
      )
  )
  application.add_handler(
      CallbackQueryHandler(
          recap_search.on_search_callback,
          pattern=rf"^{recap_search.CALLBACK_PREFIX}:",
      )
  )

  application.add_handler(MessageHandler(filters.VOICE | filters.VIDEO_NOTE, on_voice_or_video_note))
  application.add_handler(MessageHandler(filters.PHOTO, on_photo))
  application.add_handler(MessageHandler(filters.Document.ALL, recap_import.on_import_document))

  # Store all non-command messages (we'll keep only those with text/caption inside handler)
  application.add_handler(MessageHandler(~filters.COMMAND, on_regular_message))

  # Personal AI assistant: commands in group 0, trigger observer and file
  # upload in their own groups (see recap_assistant.install).
  recap_assistant.install(application, ASSISTANT_HISTORY)

  application.add_error_handler(error_handler)
  return application


def main() -> None:
  if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in environment.")
  if not OPENAI_TOKEN:
    raise RuntimeError("OPENAI_TOKEN is not set in environment.")

  logger.info("Starting recap bot")
  application = build_application(TELEGRAM_BOT_TOKEN)
  application.run_polling(allowed_updates=Update.ALL_TYPES)
  logger.info("Bot stopped")


if __name__ == "__main__":
  main()
