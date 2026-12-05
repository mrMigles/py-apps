# recap_assistant_style.py
# -*- coding: utf-8 -*-
"""
Style RAG for the personal AI assistant: datasets, storage and retrieval.

A *style example* is a real conversational situation (preceding messages)
followed by one or more consecutive original messages written by the owner.
Examples demonstrate HOW the owner talks; they are never used as facts.

Sources
  - Original Telegram Desktop export (JSON / JSON.GZ / ZIP, single- or
    multi-chat), stream-parsed with ijson: build_examples_from_export().
  - Preprocessed JSONL prepared by an external analysis agent:
    normalize_jsonl_example(). The format of the owner's analysis pipeline
    (example_id, context[].user_id, metadata.privacy_scope, retrieval_text)
    is accepted as is.

Storage (one interface, two backends)
  - PgStore: PostgreSQL + pgvector (assistant_style_examples, see recap_db),
    cosine search over the embedded *situation* (retrieval_text), with a
    full-text fallback when no embedding is available.
  - FileStore: used when PostgreSQL is not configured. Settings, consent and
    provenance live in a small JSON state file; examples in an append-only
    JSONL file under ASSISTANT_DATA_DIR with an in-memory BM25 index over the
    situation text (no embeddings, no extra dependencies).

Safety rules enforced here
  - Only messages authored by the configured numeric owner id become
    responses; forwards, via-bot messages, commands, bots, empty texts and
    messages the assistant itself sent (provenance) never do.
  - Original text is kept verbatim (no spelling/case/punctuation changes).
  - Examples are scoped to their verified source chat or an explicit mapping;
    personal-chat history is never mapped into a group.
  - Retrieval returns only examples of the current chat; other chats only
    when cross-chat use is enabled AND the example is marked privacy_scope
    "any_chat". With consent enforcement, every participant of an example
    must have consented in the current chat.

CLI (offline import, no upload to Telegram needed):
  python recap/recap_assistant_style.py import PATH [--chat ID] [--map SRC=DST]
  python recap/recap_assistant_style.py status --chat ID
  python recap/recap_assistant_style.py clear --chat ID --yes
  python recap/recap_assistant_style.py preview PATH [--limit N]
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import zipfile
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

logger = logging.getLogger("recap-bot.assistant.style")

SCHEMA_VERSION = 1
GROUP_SECONDS = 20.0  # overridden by recap.py (ASSISTANT_STYLE_GROUP_SECONDS)
CONTEXT_MESSAGES = 8
CONTEXT_SPAN_SECONDS = 3 * 3600
CONTEXT_TEXT_CHARS = 400
RETRIEVAL_LINES = 6
EMBED_BATCH = 64

GROUP_TYPES = {"private_group", "private_supergroup", "public_supergroup"}
SUPERGROUP_TYPES = {"private_supergroup", "public_supergroup", "private_channel", "public_channel"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def export_chat_id(raw_id: Any, chat_type: Optional[str]) -> Optional[int]:
    """Telegram Desktop chat id → Bot API chat id (-100… for supergroups)."""
    try:
        n = int(raw_id)
    except (TypeError, ValueError):
        return None
    if n < 0:
        return n
    if chat_type in SUPERGROUP_TYPES:
        return int(f"-100{n}")
    if chat_type == "private_group":
        return -n
    return n


def is_group_chat_id(chat_id: int) -> bool:
    return chat_id < 0


_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_LATIN_RE = re.compile(r"[a-zA-Z]")
_CYR_RE = re.compile(r"[а-яА-ЯёЁ]")
_TECH_RE = re.compile(
    r"(```|https?://|\b(api|sql|json|docker|kube|k8s|deploy|prod|бэкенд|бекенд|сервер|релиз|"
    r"деплой|кубер|логи|баг|код|промт|python|java|kafka|gpt|llm)\w*)",
    re.IGNORECASE,
)
_GREETING_RE = re.compile(r"^\W*(привет|хай|здаров|здорово|ку|добр\w+ (утро|день|вечер)|hello|hi)\b", re.IGNORECASE)
_ACK_RE = re.compile(r"^\W*(ага|угу|да+|ок|окей|понял|пон|норм|\+\+?|ясно|го|давай)\W*$", re.IGNORECASE)


def tokens(text: str) -> List[str]:
    """Crude, dependency-free normalisation for lexical retrieval (ё→е, 5-letter stems)."""
    return [w.lower().replace("ё", "е")[:5] for w in _WORD_RE.findall(text or "") if len(w) >= 2]


def _looks_like_question(text: str) -> bool:
    s = (text or "").strip().lower()
    return s.rstrip(")( .!").endswith("?") or bool(re.match(r"^(кто|что|где|когда|как|почему|зачем|какой|какая|сколько|а\s)", s))


def classify(context: List[dict], response: List[dict]) -> dict:
    """Heuristic intent/tone/language labels (boosts only, never hard filters)."""
    last_other = next((c for c in reversed(context) if c.get("speaker") != "owner"), None)
    first = (response[0]["text"] if response else "") or ""
    all_text = " ".join(r["text"] for r in response)
    if _GREETING_RE.match(first):
        intent = "greeting"
    elif last_other and _looks_like_question(last_other.get("text", "")):
        intent = "answer_question"
    elif _ACK_RE.match(first):
        intent = "acknowledgment"
    elif _looks_like_question(first):
        intent = "ask_clarification"
    else:
        intent = "comment"
    tech_text = all_text + " " + " ".join(c.get("text", "") for c in context[-3:])
    tone = "technical" if _TECH_RE.search(tech_text) else "casual"
    cyr, lat = len(_CYR_RE.findall(all_text)), len(_LATIN_RE.findall(all_text))
    language = "ru" if cyr >= lat else "en"
    return {"intent": intent, "tone": tone, "language": language}


def media_marker(media: Optional[dict]) -> str:
    """Explicit marker for media whose content is unknown (never invented)."""
    if not media:
        return ""
    if not isinstance(media, dict):
        text = str(media)
        return text if text.startswith("[") else f"[{text}]"
    kind = media.get("type") or "media"
    if kind == "sticker" and media.get("emoji"):
        return f"[sticker {media['emoji']}]"
    note = "" if media.get("available") else ", not in export"
    return f"[{kind}{note}]"


def build_retrieval_text(context: List[dict], lines: int = RETRIEVAL_LINES) -> str:
    """The embedded/indexed *situation*: last context lines as 'Name: text'."""
    out: List[str] = []
    for c in context[-lines:]:
        name = "me" if c.get("speaker") == "owner" else (c.get("name") or "other")
        text = " ".join(((c.get("text") or "") + " " + media_marker(c.get("media"))).split())
        if text:
            out.append(f"{name}: {text[:CONTEXT_TEXT_CHARS]}")
    return "\n".join(out)


def stable_example_id(scope_chat_id: int, source_chat_id: int, response_ids: List[int]) -> str:
    key = f"{scope_chat_id}:{source_chat_id}:{','.join(str(i) for i in response_ids)}"
    return "ex_" + hashlib.sha1(key.encode()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Telegram Desktop export parsing (streaming)
# ---------------------------------------------------------------------------

def _open_stream(path: str, name: str):
    import recap_import
    return recap_import._open_export_stream(path, name)


def iter_export(path: str, name: Optional[str] = None) -> Iterator[Tuple[dict, dict]]:
    """
    Yield (chat_meta, raw_message) for single-chat and multi-chat exports
    without loading the file into memory. chat_meta has name/type/id.
    """
    import ijson

    item_prefixes = ("messages.item", "chats.list.item.messages.item")
    meta_prefixes = {
        "name": "name", "type": "type", "id": "id",
        "chats.list.item.name": "name", "chats.list.item.type": "type", "chats.list.item.id": "id",
    }
    meta: dict = {}
    builder = None
    builder_prefix = None
    with _open_stream(path, name or os.path.basename(path)) as f:
        for prefix, event, value in ijson.parse(f):
            if builder is not None:
                builder.event(event, value)
                if prefix == builder_prefix and event == "end_map":
                    yield dict(meta), builder.value
                    builder = None
                continue
            if prefix in item_prefixes and event == "start_map":
                builder = ijson.ObjectBuilder()
                builder.event(event, value)
                builder_prefix = prefix
            elif prefix == "chats.list.item" and event == "start_map":
                meta = {}
            elif prefix in meta_prefixes and event in ("string", "number"):
                meta[meta_prefixes[prefix]] = value


@dataclass
class ExportMessage:
    message_id: int
    date_unix: int
    author_id: Optional[int]
    author_name: str
    text: str                       # verbatim
    reply_to: Optional[int] = None
    forwarded_from: Optional[str] = None
    via_bot: bool = False
    media: Optional[dict] = None
    is_command: bool = False


def normalize_export_message(raw: dict) -> Optional[ExportMessage]:
    """One raw export message → ExportMessage; None for service/unsupported rows."""
    import recap_import

    if raw.get("type") != "message" or not isinstance(raw.get("id"), int):
        return None
    unix = raw.get("date_unixtime")
    try:
        date_unix = int(unix)
    except (TypeError, ValueError):
        dt = recap_import._parse_export_date(raw.get("date"))
        if dt is None:
            return None
        date_unix = int(dt.timestamp())
    text = recap_import._parse_export_text(raw.get("text", ""))
    media = None
    media_type = raw.get("media_type")
    if raw.get("photo"):
        media = {"type": "photo", "available": not str(raw.get("photo")).startswith("(")}
    elif media_type or raw.get("file"):
        kind = {
            "voice_message": "voice", "video_message": "video_note", "sticker": "sticker",
            "animation": "gif", "video_file": "video", "audio_file": "audio",
        }.get(media_type, media_type or "file")
        media = {"type": kind, "available": not str(raw.get("file") or "(").startswith("(")}
        if raw.get("sticker_emoji"):
            media["emoji"] = raw.get("sticker_emoji")
    if not text.strip() and not media:
        return None
    return ExportMessage(
        message_id=raw["id"],
        date_unix=date_unix,
        author_id=recap_import._parse_from_id(raw.get("from_id")),
        author_name=str(raw.get("from") or "")[:100],
        text=text,
        reply_to=raw.get("reply_to_message_id") if isinstance(raw.get("reply_to_message_id"), int) else None,
        forwarded_from=raw.get("forwarded_from") or (raw.get("forwarded_from_id") and "unknown"),
        via_bot=bool(raw.get("via_bot")),
        media=media,
        is_command=text.lstrip().startswith("/"),
    )


class ExampleBuilder:
    """
    Turns the ordered messages of ONE chat into style examples, streaming.

    A response group = consecutive owner messages with no message from anyone
    else in between, each within *group_seconds* of the previous one and not
    switching to a different reply target. Context = up to CONTEXT_MESSAGES
    preceding messages within CONTEXT_SPAN_SECONDS, plus an older reply
    target. An example needs at least one human message by somebody else.
    """

    def __init__(
        self, owner_id: int, source_chat_id: int, scope_chat_id: int,
        bot_ids: Iterable[int] = (), excluded_ids: Iterable[int] = (),
        group_seconds: Optional[float] = None, dataset_version: str = "",
    ):
        self.owner_id = owner_id
        self.source_chat_id = source_chat_id
        self.scope_chat_id = scope_chat_id
        self.bot_ids = set(bot_ids)
        self.excluded_ids = set(excluded_ids)
        self.group_seconds = GROUP_SECONDS if group_seconds is None else group_seconds
        self.dataset_version = dataset_version
        self.recent: deque = deque(maxlen=60)
        self.by_id: "OrderedDict[int, ExportMessage]" = OrderedDict()
        self.seen: Set[int] = set()
        self.group: List[ExportMessage] = []
        self.group_context: List[ExportMessage] = []
        self.stats = {"messages": 0, "duplicates": 0, "examples": 0, "no_context": 0}

    def _is_response(self, m: ExportMessage) -> bool:
        return (
            m.author_id == self.owner_id
            and not m.forwarded_from
            and not m.via_bot
            and not m.is_command
            and m.message_id not in self.excluded_ids
            and bool(m.text.strip())
        )

    def _continues(self, m: ExportMessage) -> bool:
        if not self.group:
            return False
        last = self.group[-1]
        if m.date_unix - last.date_unix > self.group_seconds:
            return False
        ids = {g.message_id for g in self.group}
        first_target = self.group[0].reply_to
        return m.reply_to is None or m.reply_to == first_target or m.reply_to in ids

    def feed(self, m: ExportMessage) -> Iterator[dict]:
        if m.message_id in self.seen:
            self.stats["duplicates"] += 1
            return
        self.seen.add(m.message_id)
        self.stats["messages"] += 1
        if m.is_command:
            return
        if self._is_response(m):
            if self._continues(m):
                self.group.append(m)
            else:
                yield from self.flush()
                self.group = [m]
                self.group_context = self._context_for(m)
        else:
            yield from self.flush()
        self.recent.append(m)
        self.by_id[m.message_id] = m
        while len(self.by_id) > 20000:
            self.by_id.popitem(last=False)

    def _context_for(self, first: ExportMessage) -> List[ExportMessage]:
        window = [
            m for m in self.recent
            if first.date_unix - m.date_unix <= CONTEXT_SPAN_SECONDS
        ][-CONTEXT_MESSAGES:]
        if first.reply_to and first.reply_to not in {m.message_id for m in window}:
            target = self.by_id.get(first.reply_to)
            if target is not None:
                window = [target] + window
        return window

    def _ctx_item(self, m: ExportMessage, first_unix: int) -> dict:
        speaker = "owner" if m.author_id == self.owner_id else "other"
        item = {
            "message_id": m.message_id,
            "speaker": speaker,
            "name": m.author_name,
            "user_id": m.author_id,
            "is_bot": m.author_id in self.bot_ids,
            "text": m.text[:CONTEXT_TEXT_CHARS],
            "seconds_before_response": max(0, first_unix - m.date_unix),
        }
        if m.reply_to:
            item["reply_to"] = m.reply_to
        if m.forwarded_from:
            item["forwarded_from"] = str(m.forwarded_from)[:100]
        if m.media:
            item["media"] = m.media
        return item

    def flush(self) -> Iterator[dict]:
        group, context = self.group, self.group_context
        self.group, self.group_context = [], []
        if not group:
            return
        first_unix = group[0].date_unix
        ctx = [self._ctx_item(m, first_unix) for m in context]
        others = {
            c["user_id"] for c in ctx
            if c["speaker"] == "other" and not c["is_bot"] and c["user_id"] is not None
        }
        if not others:
            self.stats["no_context"] += 1
            return
        response = []
        prev = None
        for m in group:
            item = {
                "message_id": m.message_id,
                "text": m.text,
                "delivery": "reply" if m.reply_to else "plain",
            }
            if prev is not None:
                item["delay_from_previous_ms"] = (m.date_unix - prev.date_unix) * 1000
            if m.reply_to:
                item["reply_to"] = m.reply_to
            response.append(item)
            prev = m
        last_other = next(c for c in reversed(ctx) if c["speaker"] == "other" and not c["is_bot"])
        labels = classify(ctx, response)
        self.stats["examples"] += 1
        yield finalize_example({
            "schema_version": SCHEMA_VERSION,
            "example_id": stable_example_id(self.scope_chat_id, self.source_chat_id, [m.message_id for m in group]),
            "source_chat_id": self.source_chat_id,
            "scope_chat_id": self.scope_chat_id,
            "owner_user_id": self.owner_id,
            "date": datetime.fromtimestamp(first_unix, tz=timezone.utc).isoformat(),
            "context": ctx,
            "response": response,
            "metadata": {
                **labels,
                "privacy_scope": "same_chat_only",
                "response_message_count": len(response),
                "response_text_chars": sum(len(r["text"]) for r in response),
                "interlocutor_id": last_other["user_id"],
                "labels_are_heuristic": True,
            },
            "source": "export",
            "dataset_version": self.dataset_version,
        })


def finalize_example(ex: dict) -> dict:
    """Fill derived fields shared by both sources (participants, retrieval text)."""
    others = [c for c in ex["context"] if c.get("speaker") != "owner" and not c.get("is_bot")]
    ids = sorted({c["user_id"] for c in others if isinstance(c.get("user_id"), int)})
    ex["participant_ids"] = ids
    ex["participants_verified"] = all(isinstance(c.get("user_id"), int) for c in others)
    ex["source_message_ids"] = [r["message_id"] for r in ex["response"] if isinstance(r.get("message_id"), int)]
    if not ex.get("retrieval_text"):
        ex["retrieval_text"] = build_retrieval_text(ex["context"])
    meta = ex.setdefault("metadata", {})
    ex["privacy_scope"] = meta.get("privacy_scope") or "same_chat_only"
    ex["intent"] = meta.get("intent")
    ex["tone"] = meta.get("tone")
    return ex


@dataclass
class ImportReport:
    chats_seen: int = 0
    chats_imported: List[int] = field(default_factory=list)
    chats_skipped: Dict[str, str] = field(default_factory=dict)
    examples: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)
    messages: int = 0
    embedded: int = 0

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def summary(self) -> str:
        parts = [f"examples={self.examples}", f"messages={self.messages}", f"embedded={self.embedded}"]
        if self.chats_imported:
            parts.append(f"chats={self.chats_imported}")
        if self.chats_skipped:
            parts.append(f"skipped_chats={len(self.chats_skipped)}")
        if self.rejected:
            parts.append("rejected=" + ",".join(f"{k}:{v}" for k, v in sorted(self.rejected.items())))
        return " ".join(parts)


def resolve_scope(
    source_chat_id: int, source_type: Optional[str], target_chat_id: Optional[int],
    mapping: Dict[int, int],
) -> Tuple[Optional[int], str]:
    """
    Decide where examples of a source chat may be used.

    - an explicit mapping applies, except personal (positive id) history is
      never mapped into a group;
    - otherwise the verified source chat itself;
    - with a target chat (Telegram upload), only that chat is accepted.
    """
    scope = mapping.get(source_chat_id, source_chat_id)
    if scope != source_chat_id:
        personal = source_chat_id > 0 and source_type not in GROUP_TYPES | SUPERGROUP_TYPES
        if personal and is_group_chat_id(scope):
            return None, "private_to_group_mapping_refused"
    if target_chat_id is not None and scope != target_chat_id:
        return None, "different_chat"
    return scope, ""


def build_examples_from_export(
    path: str, owner_id: int, *, name: Optional[str] = None, target_chat_id: Optional[int] = None,
    mapping: Optional[Dict[int, int]] = None, bot_ids: Iterable[int] = (),
    excluded: Optional[Dict[int, Set[int]]] = None, dataset_version: str = "",
    report: Optional[ImportReport] = None, cancel: Optional[threading.Event] = None,
) -> Iterator[dict]:
    """Stream style examples from an original Telegram Desktop export."""
    mapping = mapping or {}
    report = report or ImportReport()
    excluded = excluded or {}
    current_key = None
    builder: Optional[ExampleBuilder] = None
    skip = False
    for i, (meta, raw) in enumerate(iter_export(path, name)):
        if cancel is not None and i % 1000 == 0 and cancel.is_set():
            break
        key = (meta.get("id"), meta.get("type"))
        if key != current_key:
            if builder is not None:
                yield from builder.flush()
                report.messages += builder.stats["messages"]
            current_key = key
            report.chats_seen += 1
            source = export_chat_id(meta.get("id"), meta.get("type"))
            builder = None
            skip = True
            if source is None:
                report.chats_skipped[str(meta.get("id"))] = "no_chat_id"
                continue
            scope, why = resolve_scope(source, meta.get("type"), target_chat_id, mapping)
            if scope is None:
                report.chats_skipped[str(source)] = why
                continue
            skip = False
            report.chats_imported.append(scope)
            builder = ExampleBuilder(
                owner_id, source, scope, bot_ids, excluded.get(scope, set()),
                dataset_version=dataset_version,
            )
        if skip or builder is None:
            continue
        m = normalize_export_message(raw)
        if m is None:
            continue
        for ex in builder.feed(m):
            report.examples += 1
            yield ex
    if builder is not None:
        for ex in builder.flush():
            report.examples += 1
            yield ex
        report.messages += builder.stats["messages"]


# ---------------------------------------------------------------------------
# Preprocessed JSONL (external analysis agent)
# ---------------------------------------------------------------------------

def normalize_jsonl_example(
    obj: Any, owner_id: int, *, target_chat_id: Optional[int] = None,
    mapping: Optional[Dict[int, int]] = None, excluded: Optional[Dict[int, Set[int]]] = None,
    dataset_version: str = "",
) -> Tuple[Optional[dict], str]:
    """Validate one JSONL record; returns (example, "") or (None, reason)."""
    if not isinstance(obj, dict):
        return None, "not_object"
    if obj.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        return None, "schema_version"
    if obj.get("owner_user_id") != owner_id:
        return None, "owner_mismatch"
    raw_source, source_type = obj.get("source_chat_id"), obj.get("source_chat_type")
    if not isinstance(raw_source, int) or isinstance(raw_source, bool):
        return None, "source_chat_id"
    # Export-style ids (positive, with a chat type) are converted to Bot API ids.
    source = export_chat_id(raw_source, source_type) if raw_source > 0 and source_type else raw_source
    scope, why = resolve_scope(source, obj.get("source_chat_type"), target_chat_id, mapping or {})
    if scope is None:
        return None, why

    context_raw, response_raw = obj.get("context"), obj.get("response")
    if not isinstance(context_raw, list) or not isinstance(response_raw, list) or not response_raw:
        return None, "shape"
    context: List[dict] = []
    for c in context_raw:
        if not isinstance(c, dict) or c.get("speaker") not in ("other", "owner") or not isinstance(c.get("text", ""), str):
            return None, "context_item"
        item = {
            "message_id": c.get("message_id") if isinstance(c.get("message_id"), int) else None,
            "speaker": c["speaker"],
            "name": str(c.get("name") or "")[:100],
            "user_id": c.get("user_id") if isinstance(c.get("user_id"), int) else None,
            "is_bot": bool(c.get("is_bot")),
            "text": c.get("text", "")[:CONTEXT_TEXT_CHARS],
        }
        if c["speaker"] == "owner":
            item["user_id"] = owner_id
        for k in ("reply_to", "seconds_before_response", "media", "forwarded_from"):
            if c.get(k) is not None:
                item[k] = c[k]
        context.append(item)
    if not any(c["speaker"] == "other" and not c["is_bot"] for c in context):
        return None, "no_context"

    sent = (excluded or {}).get(scope, set())
    response: List[dict] = []
    for r in response_raw:
        if not isinstance(r, dict) or not isinstance(r.get("text", ""), str):
            return None, "response_item"
        if not (r.get("text") or "").strip():
            continue  # media-only message inside the chain: no text to learn from
        if r.get("ai_generated") or (isinstance(r.get("message_id"), int) and r["message_id"] in sent):
            return None, "ai_generated"
        item = {
            "message_id": r.get("message_id") if isinstance(r.get("message_id"), int) else None,
            "text": r["text"],
            "delivery": r.get("delivery") if r.get("delivery") in ("reply", "plain") else "plain",
        }
        if isinstance(r.get("delay_from_previous_ms"), (int, float)):
            item["delay_from_previous_ms"] = int(r["delay_from_previous_ms"])
        response.append(item)
    if not response:
        return None, "no_response_text"

    meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    meta = {k: v for k, v in meta.items() if isinstance(k, str)}
    if not meta.get("intent"):
        meta.update({k: v for k, v in classify(context, response).items() if k not in meta})
    meta.setdefault("privacy_scope", "same_chat_only")
    if meta["privacy_scope"] not in ("same_chat_only", "any_chat"):
        meta["privacy_scope"] = "same_chat_only"
    meta.setdefault("response_message_count", len(response))
    meta.setdefault("response_text_chars", sum(len(r["text"]) for r in response))

    response_ids = [r["message_id"] for r in response if r["message_id"] is not None]
    example_id = obj.get("example_id") if isinstance(obj.get("example_id"), str) and obj["example_id"] else None
    if scope != source or example_id is None:
        example_id = stable_example_id(scope, source, response_ids or [hash(json.dumps(response, ensure_ascii=False))])
    return finalize_example({
        "schema_version": SCHEMA_VERSION,
        "example_id": example_id[:120],
        "source_chat_id": source,
        "scope_chat_id": scope,
        "owner_user_id": owner_id,
        "date": obj.get("date") if isinstance(obj.get("date"), str) else None,
        "context": context,
        "response": response,
        "metadata": meta,
        "retrieval_text": obj.get("retrieval_text") if isinstance(obj.get("retrieval_text"), str) else "",
        "source": "jsonl",
        "dataset_version": str(obj.get("dataset_version") or dataset_version or ""),
    }), ""


def _open_jsonl(path: str, name: str):
    lower = name.lower()
    if lower.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    if lower.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        entry = next((n for n in zf.namelist() if n.lower().endswith(".jsonl")), None)
        if entry is None:
            raise ValueError("no .jsonl inside ZIP")
        import io
        return io.TextIOWrapper(zf.open(entry), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_jsonl_examples(
    path: str, owner_id: int, *, name: Optional[str] = None, report: Optional[ImportReport] = None,
    cancel: Optional[threading.Event] = None, **kwargs,
) -> Iterator[dict]:
    report = report or ImportReport()
    with _open_jsonl(path, name or path) as f:
        for i, line in enumerate(f):
            if cancel is not None and i % 1000 == 0 and cancel.is_set():
                break
            line = line.strip()
            if not line:
                continue
            report.messages += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                report.reject("invalid_json")
                continue
            ex, reason = normalize_jsonl_example(obj, owner_id, **kwargs)
            if ex is None:
                report.reject(reason)
                continue
            report.examples += 1
            if ex["scope_chat_id"] not in report.chats_imported:
                report.chats_imported.append(ex["scope_chat_id"])
            yield ex


def detect_kind(name: str, path: Optional[str] = None) -> str:
    """'jsonl' for preprocessed datasets, 'export' for Telegram Desktop exports, '' otherwise."""
    lower = name.lower()
    if lower.endswith((".jsonl", ".jsonl.gz")):
        return "jsonl"
    if lower.endswith(".zip") and path:
        try:
            with zipfile.ZipFile(path) as zf:
                names = [n.lower() for n in zf.namelist()]
            if any(n.endswith(".jsonl") for n in names):
                return "jsonl"
        except zipfile.BadZipFile:
            return ""
        return "export"
    if lower.endswith((".json", ".json.gz", ".gz", ".zip")):
        return "export"
    return ""


def file_fingerprint(path: str) -> str:
    st = os.stat(path)
    h = hashlib.sha256(f"{st.st_size}".encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()[:32]


# ---------------------------------------------------------------------------
# Retrieval: ranking with diversity quotas
# ---------------------------------------------------------------------------

def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def select_diverse(
    candidates: List[Tuple[dict, float]], k: int, *, interlocutor_id: Optional[int] = None,
    technical: bool = False, current_chat: Optional[int] = None,
) -> List[dict]:
    """
    Pick k examples from scored candidates: boost the current interlocutor,
    the current chat and technical tone when relevant; skip near-duplicate
    responses; keep at least two short answers (brevity anchor), at most two
    long chains and at most two examples from the same day.
    """
    scored = []
    for ex, score in candidates:
        meta = ex.get("metadata") or {}
        s = float(score or 0.0)
        if interlocutor_id is not None and meta.get("interlocutor_id") == interlocutor_id:
            s *= 1.15
        if technical and (ex.get("tone") or meta.get("tone")) == "technical":
            s *= 1.1
        if current_chat is not None and ex.get("scope_chat_id") != current_chat:
            s *= 0.8
        scored.append((s, ex))
    scored.sort(key=lambda p: p[0], reverse=True)

    picked: List[dict] = []
    picked_words: List[Set[str]] = []
    per_day: Dict[str, int] = {}

    def is_short(ex):
        r = ex["response"]
        return len(r) == 1 and len(r[0]["text"]) <= 20

    def try_pick(ex) -> bool:
        words = set(tokens(" ".join(r["text"] for r in ex["response"])))
        if any(_jaccard(words, w) > 0.6 for w in picked_words):
            return False
        if len(ex["response"]) >= 4 and sum(1 for p in picked if len(p["response"]) >= 4) >= 2:
            return False
        day = str(ex.get("date") or "")[:10]
        if day and per_day.get(day, 0) >= 2:
            return False
        picked.append(ex)
        picked_words.append(words)
        if day:
            per_day[day] = per_day.get(day, 0) + 1
        return True

    shorts = [ex for _, ex in scored if is_short(ex)][:6]
    for ex in shorts:
        if sum(1 for p in picked if is_short(p)) >= 2:
            break
        try_pick(ex)
    for _, ex in scored:
        if len(picked) >= k:
            break
        if ex in picked:
            continue
        try_pick(ex)
    return picked[:k]


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------

class PgStore:
    """PostgreSQL + pgvector backend (tables are created by recap_db.init_pool)."""

    kind = "postgres"
    supports_embeddings = True

    def __init__(self, embed_fn: Optional[Callable] = None):
        self.embed_fn = embed_fn  # async (List[str]) -> List[List[float]]

    async def get_chat(self, chat_id: int) -> Optional[dict]:
        import recap_db
        row = await recap_db.assistant_get_chat(chat_id)
        return dict(row) if row else None

    async def update_chat(self, chat_id: int, **fields) -> None:
        import recap_db
        await recap_db.assistant_update_chat(chat_id, **fields)

    async def list_chats(self) -> List[dict]:
        import recap_db
        return [dict(r) for r in await recap_db.assistant_list_chats()]

    async def is_enabled(self, chat_id: int) -> bool:
        row = await self.get_chat(chat_id)
        return bool(row and row["enabled"])

    async def set_enabled(self, chat_id: int, enabled: bool, user_id: Optional[int]) -> None:
        await self.update_chat(chat_id, enabled=enabled, user_id=user_id)

    async def consented(self, chat_id: int) -> Set[int]:
        import recap_db
        return await recap_db.assistant_consented_users(chat_id)

    async def set_consent(self, chat_id: int, user_id: int, granted: bool) -> None:
        import recap_db
        await recap_db.assistant_set_consent(chat_id, user_id, granted)

    async def delete_participant_examples(self, chat_id: int, user_id: int) -> int:
        import recap_db
        return await recap_db.style_delete_participant(chat_id, user_id)

    async def upsert_examples(self, examples: List[dict]) -> int:
        import recap_db
        rows = []
        for ex in examples:
            date = None
            if ex.get("date"):
                try:
                    date = datetime.fromisoformat(ex["date"])
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=timezone.utc)
                except ValueError:
                    date = None
            rows.append({**ex, "example_date": date, "embedding": ex.get("embedding")})
        return await recap_db.style_upsert(rows)

    async def search(
        self, scope_chat_id: int, query_text: str, query_embedding: Optional[List[float]],
        allowed: Optional[Set[int]], cross_chat: bool, limit: int,
    ) -> List[Tuple[dict, float]]:
        import recap_db
        import recap_search
        allowed_list = sorted(allowed) if allowed is not None else None
        rows: List[dict] = []
        if query_embedding:
            rows = await recap_db.style_search_vector(scope_chat_id, query_embedding, allowed_list, cross_chat, limit)
        if not rows:
            frags = recap_search.build_term_queries(list(dict.fromkeys(query_text.split()))[:30], limit=20)
            rows = await recap_db.style_search_fts(
                scope_chat_id, recap_search.build_or_tsquery(frags), allowed_list, cross_chat, limit
            )
        out = []
        for r in rows:
            ex = dict(r)
            ex["date"] = r["example_date"].isoformat() if r.get("example_date") else None
            out.append((ex, float(r.get("score") or 0.0)))
        return out

    async def stats(self, scope_chat_id: int) -> dict:
        import recap_db
        return await recap_db.style_stats(scope_chat_id)

    async def clear(self, scope_chat_id: int) -> int:
        import recap_db
        return await recap_db.style_clear(scope_chat_id)

    async def record_sent(self, chat_id, message_id, batch_id, thread_id, reply_to) -> None:
        import recap_db
        await recap_db.assistant_record_sent(chat_id, message_id, batch_id, thread_id, reply_to)

    async def sent_ids(self, chat_id: int) -> Set[int]:
        import recap_db
        return await recap_db.assistant_sent_ids(chat_id)

    async def import_done(self, fingerprint: str) -> bool:
        import recap_db
        return await recap_db.assistant_import_done(fingerprint)

    async def mark_import(self, fingerprint: str, info: dict) -> None:
        import recap_db
        await recap_db.assistant_mark_import(fingerprint, info)

    async def embed_missing(self, batch: int = EMBED_BATCH) -> int:
        """Embed stored examples that have no embedding yet (resumable)."""
        import recap_db
        if self.embed_fn is None:
            return 0
        done = 0
        while True:
            rows = await recap_db.style_missing_embeddings(batch)
            if not rows:
                return done
            vectors = await self.embed_fn([r["retrieval_text"] or " " for r in rows])
            await recap_db.style_set_embeddings([(r["example_id"], v) for r, v in zip(rows, vectors)])
            done += len(rows)


def _content_hash(ex: dict) -> str:
    return hashlib.sha1(json.dumps(ex, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class FileStore:
    """
    Local fallback without PostgreSQL: a JSON state file plus an append-only
    examples JSONL with an in-memory BM25 index (situation text only).
    """

    kind = "file"
    supports_embeddings = False

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.state_path = os.path.join(data_dir, "assistant_state.json")
        self.examples_path = os.path.join(data_dir, "assistant_style_examples.jsonl")
        self._lock = asyncio.Lock()
        self.state = {"chats": {}, "consent": {}, "sent": {}, "imports": {}}
        self._docs: List[dict] = []          # per doc: offset + filter fields
        self._by_id: Dict[str, int] = {}
        self._postings: Dict[str, List[int]] = {}
        self._doc_len: List[int] = []
        self._loaded = False
        # Blocking file work runs in a thread; tests replace this with an inline call.
        self.run_blocking = asyncio.to_thread

    # -- persistence --------------------------------------------------------

    def _load(self) -> None:
        if self._loaded:
            return
        os.makedirs(self.data_dir, exist_ok=True)
        if os.path.exists(self.state_path):
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in self.state:
                self.state[k] = data.get(k, self.state[k])
        self._reindex()
        self._loaded = True

    def _save_state(self) -> None:
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False)
        os.replace(tmp, self.state_path)

    def _reindex(self) -> None:
        self._docs, self._by_id, self._postings, self._doc_len = [], {}, {}, []
        if not os.path.exists(self.examples_path):
            return
        latest: Dict[str, Tuple[int, dict]] = {}
        with open(self.examples_path, "rb") as f:
            offset = 0
            for raw in f:
                line_offset = offset
                offset += len(raw)
                try:
                    ex = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if ex.get("_deleted"):
                    latest.pop(ex.get("example_id"), None)
                    continue
                latest[ex["example_id"]] = (line_offset, ex)
        for eid, (off, ex) in latest.items():
            self._index_doc(off, ex)

    def _index_doc(self, offset: int, ex: dict) -> None:
        meta = ex.get("metadata") or {}
        idx = self._by_id.get(ex["example_id"])
        doc = {
            "offset": offset,
            "scope": ex["scope_chat_id"],
            "any_chat": ex.get("privacy_scope") == "any_chat",
            "participants": tuple(ex.get("participant_ids") or ()),
            "verified": bool(ex.get("participants_verified", True)),
            "source": ex.get("source"), "version": ex.get("dataset_version") or "",
            "count": meta.get("response_message_count"),
            "hash": _content_hash(ex),
        }
        if idx is not None:
            self._docs[idx] = doc  # postings of the old version stay; harmless
            return
        idx = len(self._docs)
        self._docs.append(doc)
        self._by_id[ex["example_id"]] = idx
        toks = tokens(ex.get("retrieval_text") or "")
        self._doc_len.append(len(toks))
        for t in set(toks):
            self._postings.setdefault(t, []).append(idx)

    def _read_doc(self, idx: int) -> dict:
        with open(self.examples_path, "rb") as f:
            f.seek(self._docs[idx]["offset"])
            return json.loads(f.readline())

    def _rewrite(self, keep: Callable[[dict], bool]) -> int:
        removed = 0
        tmp = self.examples_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as out:
            for idx in range(len(self._docs)):
                ex = self._read_doc(idx)
                if keep(ex):
                    out.write(json.dumps(ex, ensure_ascii=False) + "\n")
                else:
                    removed += 1
        os.replace(tmp, self.examples_path)
        self._reindex()
        return removed

    # -- interface ----------------------------------------------------------

    async def get_chat(self, chat_id: int) -> Optional[dict]:
        self._load()
        row = self.state["chats"].get(str(chat_id))
        return {"chat_id": chat_id, **row, "config": dict(row.get("config") or {})} if row else None

    async def update_chat(self, chat_id: int, *, enabled=None, title=None, member_status=None,
                          config=None, user_id=None) -> None:
        async with self._lock:
            self._load()
            row = self.state["chats"].setdefault(
                str(chat_id), {"enabled": False, "title": None, "member_status": None, "config": {}}
            )
            for key, value in (("enabled", enabled), ("title", title), ("member_status", member_status),
                               ("config", config), ("updated_by", user_id)):
                if value is not None:
                    row[key] = value
            self._save_state()

    async def list_chats(self) -> List[dict]:
        self._load()
        return [await self.get_chat(int(cid)) for cid in sorted(self.state["chats"], key=int)]

    async def is_enabled(self, chat_id: int) -> bool:
        row = await self.get_chat(chat_id)
        return bool(row and row["enabled"])

    async def set_enabled(self, chat_id: int, enabled: bool, user_id: Optional[int]) -> None:
        await self.update_chat(chat_id, enabled=enabled, user_id=user_id)

    async def consented(self, chat_id: int) -> Set[int]:
        self._load()
        return {int(u) for u, ok in self.state["consent"].get(str(chat_id), {}).items() if ok}

    async def set_consent(self, chat_id: int, user_id: int, granted: bool) -> None:
        async with self._lock:
            self._load()
            self.state["consent"].setdefault(str(chat_id), {})[str(user_id)] = granted
            self._save_state()

    async def delete_participant_examples(self, chat_id: int, user_id: int) -> int:
        async with self._lock:
            self._load()
            return await self.run_blocking(
                self._rewrite,
                lambda ex: not (ex["scope_chat_id"] == chat_id and user_id in (ex.get("participant_ids") or [])),
            )

    async def upsert_examples(self, examples: List[dict]) -> int:
        async with self._lock:
            self._load()
            with open(self.examples_path, "ab") as f:
                for ex in examples:
                    ex = {k: v for k, v in ex.items() if k != "embedding"}
                    idx = self._by_id.get(ex["example_id"])
                    if idx is not None and self._docs[idx]["hash"] == _content_hash(ex):
                        continue  # unchanged on re-import: nothing to append
                    offset = f.tell()
                    f.write((json.dumps(ex, ensure_ascii=False) + "\n").encode("utf-8"))
                    self._index_doc(offset, ex)
            return len(examples)

    async def search(
        self, scope_chat_id: int, query_text: str, query_embedding: Optional[List[float]],
        allowed: Optional[Set[int]], cross_chat: bool, limit: int,
    ) -> List[Tuple[dict, float]]:
        self._load()
        return await self.run_blocking(self._search_sync, scope_chat_id, query_text, allowed, cross_chat, limit)

    def _eligible(self, idx: int, scope_chat_id: int, allowed: Optional[Set[int]], cross_chat: bool) -> bool:
        d = self._docs[idx]
        if d["scope"] != scope_chat_id and not (cross_chat and d["any_chat"]):
            return False
        if allowed is not None and (not d["verified"] or not set(d["participants"]) <= allowed):
            return False
        return True

    def _search_sync(self, scope_chat_id, query_text, allowed, cross_chat, limit):
        n = len(self._docs)
        if not n:
            return []
        avg = (sum(self._doc_len) / n) or 1.0
        scores: Dict[int, float] = {}
        for t in set(tokens(query_text)):
            plist = self._postings.get(t)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for idx in plist:
                dl = self._doc_len[idx]
                scores[idx] = scores.get(idx, 0.0) + idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * dl / avg))
        ranked = sorted(scores.items(), key=lambda p: p[1], reverse=True)
        out: List[Tuple[dict, float]] = []
        for idx, score in ranked:
            if self._eligible(idx, scope_chat_id, allowed, cross_chat):
                out.append((self._read_doc(idx), score))
                if len(out) >= limit:
                    break
        if not out:
            # No lexical overlap at all: fall back to the latest eligible examples.
            for idx in range(n - 1, -1, -1):
                if self._eligible(idx, scope_chat_id, allowed, cross_chat):
                    out.append((self._read_doc(idx), 0.0))
                    if len(out) >= limit:
                        break
        return out

    async def stats(self, scope_chat_id: int) -> dict:
        self._load()
        docs = [d for d in self._docs if d["scope"] == scope_chat_id]
        return {
            "total": len(docs),
            "without_embedding": 0,
            "unverified": sum(1 for d in docs if not d["verified"]),
            "any_chat": sum(1 for d in docs if d["any_chat"]),
            "dataset_versions": sorted({d["version"] for d in docs}),
            "sources": sorted({d["source"] or "" for d in docs}),
        }

    async def clear(self, scope_chat_id: int) -> int:
        async with self._lock:
            self._load()
            return await self.run_blocking(self._rewrite, lambda ex: ex["scope_chat_id"] != scope_chat_id)

    async def record_sent(self, chat_id, message_id, batch_id, thread_id, reply_to) -> None:
        async with self._lock:
            self._load()
            sent = self.state["sent"].setdefault(str(chat_id), [])
            sent.append(message_id)
            del sent[:-5000]
            self._save_state()

    async def sent_ids(self, chat_id: int) -> Set[int]:
        self._load()
        return set(self.state["sent"].get(str(chat_id), []))

    async def import_done(self, fingerprint: str) -> bool:
        self._load()
        return fingerprint in self.state["imports"]

    async def mark_import(self, fingerprint: str, info: dict) -> None:
        async with self._lock:
            self._load()
            self.state["imports"][fingerprint] = info
            self._save_state()

    async def embed_missing(self, batch: int = EMBED_BATCH) -> int:
        return 0


# ---------------------------------------------------------------------------
# Import runner (shared by Telegram upload, startup auto-import and the CLI)
# ---------------------------------------------------------------------------

async def _iterate_in_thread(factory: Callable[[], Iterator[dict]], batch_size: int = 200):
    """Run a blocking generator in a thread, yielding batches with backpressure."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=4)
    done = object()

    def worker():
        batch: List[dict] = []
        try:
            for item in factory():
                batch.append(item)
                if len(batch) >= batch_size:
                    asyncio.run_coroutine_threadsafe(queue.put(batch), loop).result()
                    batch = []
            if batch:
                asyncio.run_coroutine_threadsafe(queue.put(batch), loop).result()
            asyncio.run_coroutine_threadsafe(queue.put(done), loop).result()
        except BaseException as exc:  # forwarded to the consumer
            asyncio.run_coroutine_threadsafe(queue.put(exc), loop).result()

    thread = threading.Thread(target=worker, name="assistant-import", daemon=True)
    thread.start()
    while True:
        item = await queue.get()
        if item is done:
            break
        if isinstance(item, BaseException):
            raise item
        yield item


async def import_file(
    store, path: str, *, owner_id: int, name: Optional[str] = None,
    target_chat_id: Optional[int] = None, mapping: Optional[Dict[int, int]] = None,
    bot_ids: Iterable[int] = (), dataset_version: str = "",
    embed_fn: Optional[Callable] = None, progress: Optional[Callable] = None,
    cancel: Optional[threading.Event] = None,
) -> ImportReport:
    """
    Import a Telegram Desktop export or a preprocessed JSONL into *store*.
    Idempotent: examples have stable ids and are upserted.
    """
    name = name or os.path.basename(path)
    kind = detect_kind(name, path)
    if not kind:
        raise ValueError("unsupported file: expected .json, .json.gz, .zip or .jsonl(.gz)")
    report = ImportReport()
    scopes = [target_chat_id] if target_chat_id is not None else list((mapping or {}).values())
    excluded = {s: await store.sent_ids(s) for s in scopes if s is not None}
    common = dict(name=name, target_chat_id=target_chat_id, mapping=mapping or {}, dataset_version=dataset_version)

    if kind == "jsonl":
        factory = lambda: iter_jsonl_examples(path, owner_id, report=report, cancel=cancel, excluded=excluded, **common)
    else:
        factory = lambda: build_examples_from_export(
            path, owner_id, bot_ids=bot_ids, excluded=excluded, report=report, cancel=cancel, **common
        )

    total = 0
    async for batch in _iterate_in_thread(factory):
        if embed_fn is not None and store.supports_embeddings:
            for i in range(0, len(batch), EMBED_BATCH):
                part = batch[i:i + EMBED_BATCH]
                try:
                    vectors = await embed_fn([ex["retrieval_text"] or " " for ex in part])
                    for ex, v in zip(part, vectors):
                        ex["embedding"] = v
                    report.embedded += len(part)
                except Exception as exc:  # stored without embedding; embed_missing() retries
                    logger.warning("assistant.style_embedding_failed count=%s: %s", len(part), exc)
        total += await store.upsert_examples(batch)
        if progress is not None:
            await progress(total)
    report.examples = total
    logger.info("assistant.style_import_done file_kind=%s %s", kind, report.summary())
    return report


def make_store(data_dir: str, embed_fn: Optional[Callable] = None):
    import recap_db
    if recap_db.is_enabled():
        return PgStore(embed_fn)
    return FileStore(data_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_mapping(values: List[str]) -> Dict[int, int]:
    mapping = {}
    for v in values or []:
        src, _, dst = v.partition("=")
        mapping[int(src)] = int(dst)
    return mapping


async def _cli(args) -> int:
    import recap  # the environment is read only there; importing it configures every module
    import recap_assistant
    import recap_db

    cfg = recap.ASSISTANT_CONFIG
    if not cfg.owner_user_id:
        print("ASSISTANT_OWNER_USER_ID is not set", file=sys.stderr)
        return 2
    if args.cmd == "preview":
        report = ImportReport()
        kind = detect_kind(args.path, args.path)
        gen = (
            iter_jsonl_examples(args.path, cfg.owner_user_id, report=report)
            if kind == "jsonl"
            else build_examples_from_export(args.path, cfg.owner_user_id, report=report)
        )
        shown = 0
        for ex in gen:
            if shown < args.limit:
                print(json.dumps(ex, ensure_ascii=False, indent=1)[:4000])
                shown += 1
        print(report.summary())
        return 0

    await recap_db.init_pool()
    try:
        store = make_store(cfg.data_dir, recap_assistant.embed_texts)
        if args.cmd == "import":
            async def progress(n):
                if n % 2000 < 200:
                    print(f"… {n} examples", flush=True)
            report = await import_file(
                store, args.path, owner_id=cfg.owner_user_id, target_chat_id=args.chat,
                mapping=_parse_mapping(args.map), bot_ids=cfg.known_bot_ids,
                dataset_version=args.dataset_version,
                embed_fn=None if args.no_embeddings else recap_assistant.embed_texts,
                progress=progress,
            )
            await store.mark_import(file_fingerprint(args.path), {"file": os.path.basename(args.path), "summary": report.summary()})
            print(f"[{store.kind}] {report.summary()}")
            for chat, why in report.chats_skipped.items():
                print(f"  skipped chat {chat}: {why}")
        elif args.cmd == "status":
            print(json.dumps(await store.stats(args.chat), ensure_ascii=False))
        elif args.cmd == "clear":
            if not args.yes:
                print("refusing without --yes", file=sys.stderr)
                return 2
            print(f"removed {await store.clear(args.chat)} examples")
        elif args.cmd == "embed-missing":
            print(f"embedded {await store.embed_missing()} examples")
    finally:
        await recap_db.close_pool()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="Style RAG import for the recap personal assistant")
    sub = p.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="import a Telegram export or a JSONL dataset")
    imp.add_argument("path")
    imp.add_argument("--chat", type=int, help="only accept examples of this Bot API chat id")
    imp.add_argument("--map", action="append", default=[], help="SRC=DST explicit chat mapping (Bot API ids)")
    imp.add_argument("--dataset-version", default="")
    imp.add_argument("--no-embeddings", action="store_true")
    st = sub.add_parser("status")
    st.add_argument("--chat", type=int, required=True)
    cl = sub.add_parser("clear")
    cl.add_argument("--chat", type=int, required=True)
    cl.add_argument("--yes", action="store_true")
    pv = sub.add_parser("preview", help="parse only, print a few examples (nothing is stored)")
    pv.add_argument("path")
    pv.add_argument("--limit", type=int, default=3)
    sub.add_parser("embed-missing")
    args = p.parse_args(argv)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_cli(args))


if __name__ == "__main__":
    sys.exit(main())
