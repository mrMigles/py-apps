# recap_search.py
# -*- coding: utf-8 -*-
"""
/search command for the recap bot.

Flow:
  1. Guard: persistence and per-chat search must be enabled.
  2. LLM normalises the natural-language query to JSON filters: concepts
     (parts of the question, each with spelling variants/synonyms),
     date_from, date_to, participants, exact_terms.
  3. Full-text search over individual messages (messages.fts, ё folded to е):
     every variant becomes a prefix term, all OR-ed together, so a message
     does not have to contain every word of the question. Search commands
     and bot messages are excluded — they only echo the question back.
  4. Hits are clustered into discussions (hits close in time, ≤ 3 h long).
     A discussion covering more concepts, with several authors, outranks a
     lone question or a long chat that merely shares one word.
  5. Hybrid: nearest indexed chunks by embedding are fused with the
     full-text discussions by reciprocal rank (agreement boosts a
     discussion; a semantic-only match becomes a candidate).
  6. Each candidate's focus (key messages and what follows) goes to ONE LLM
     call that drops the irrelevant ones, reranks the rest and writes a short
     grounded answer with [id=N] markers for each; an answer that says
     «нет ответа» drops the page — a "nothing here" page is never shown.
     A whole search costs two LLM calls and one embedding.
  7. Pages are rendered up front; the result carries inline buttons
     «Назад», «OK» (removes the buttons) and «Ещё», which edit the same
     message. Only the user who started the search may press them.

Legacy messages (negative ids from pre-supergroup history in Telegram
Desktop exports) are searchable but never linked: they have no permalink.

Pure helpers (parse_search_filters, build_term_queries, cluster_hits,
build_excerpt, convert_id_markers_to_links, …) have no I/O and can be
unit-tested without a database or LLM.
"""

import asyncio
import html
import json
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import recap_db

logger = logging.getLogger("recap-bot.search")

SEARCH_TEXT_ALIAS_PATTERN = re.compile(
    r"^(?:/п(?:@[A-Za-z0-9_]+)?|\?)(?:\s|$)",
    re.IGNORECASE,
)
_SEARCH_QUERY_PATTERN = re.compile(
    r"^(?:/(?:search|s|п)(?:@[A-Za-z0-9_]+)?|\?)(?:\s+(?P<query>.*))?$",
    re.IGNORECASE | re.DOTALL,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RECAP_MODEL = os.getenv("RECAP_OPENAI_MODEL", "google/gemini-2.5-flash-lite")
RECAP_LLM_URL = os.getenv("RECAP_LLM_URL", "https://api.openai.com/v1")
OPENAI_TOKEN = os.getenv("OPENAI_TOKEN")
EMBEDDING_MODEL = os.getenv("RECAP_EMBEDDING_MODEL", "openai/text-embedding-3-small")
LLM_TIMEOUT = float(os.getenv("RECAP_LLM_TIMEOUT_SECONDS", "120"))

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(
            api_key=OPENAI_TOKEN, base_url=RECAP_LLM_URL, timeout=LLM_TIMEOUT
        )
    return _client


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable)
# ---------------------------------------------------------------------------

def _link_prefix(chat_id: int, chat_username: Optional[str]) -> Optional[str]:
    if chat_username:
        return f"https://t.me/{chat_username}/"
    s = str(chat_id)
    if s.startswith("-100"):
        return f"https://t.me/c/{s[4:]}/"
    return None


def parse_search_filters(json_str: str) -> dict:
    """
    Parse the LLM-normalised search filter JSON into a plain dict.

    Returned keys (all optional except 'query'):
      query        str   — normalised query text
      date_from    datetime (UTC) — lower bound
      date_to      datetime (UTC) — upper bound
      participants list[str]
      exact_terms  list[str]

    On any parse error, returns {'query': original_input[:200]}.
    """
    text = json_str.strip()
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text.rstrip())
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"query": json_str.strip()[:200]}

    if not isinstance(data, dict):
        return {"query": json_str.strip()[:200]}

    result: dict = {"query": str(data.get("query", ""))[:500]}

    for field in ("date_from", "date_to"):
        val = data.get(field)
        if val and isinstance(val, str):
            for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
                try:
                    result[field] = datetime.strptime(val, fmt).replace(
                        tzinfo=timezone.utc
                    )
                    break
                except ValueError:
                    pass

    participants = data.get("participants")
    if isinstance(participants, list):
        result["participants"] = [str(p)[:100] for p in participants if p][:10]

    exact_terms = data.get("exact_terms")
    if isinstance(exact_terms, list):
        result["exact_terms"] = [str(t)[:100] for t in exact_terms if t][:10]

    keywords = data.get("keywords")
    if isinstance(keywords, list):
        result["keywords"] = [str(k)[:100] for k in keywords if k][:10]

    # Concepts: each is a list of interchangeable spellings/synonyms of one
    # part of the question. A plain string is a one-variant concept.
    concepts = data.get("concepts")
    if isinstance(concepts, list):
        parsed: List[List[str]] = []
        for c in concepts:
            variants = c if isinstance(c, list) else [c]
            variants = [str(v)[:100] for v in variants if isinstance(v, (str, int)) and str(v).strip()]
            if variants:
                parsed.append(variants[:8])
        if parsed:
            result["concepts"] = parsed[:5]

    return result


# Words that carry no topic: question words, "search verbs" and the most
# common function words. Used for the no-LLM keyword fallback and to keep
# them out of full-text terms (they would match nearly every message).
_STOPWORDS = frozenset("""
а без бы был была были было в вам вас ведь во вот все всё вы где да даже для
до его ее её если есть еще ещё же за и из или им их к как какая какие какой
когда кого кто ли либо мне мы на над не нет ни но ну о об обо он она они оно от
по под при про с со так там тебе то тоже только ты у уже чем что чтобы эта эти
это этот я
зачем почему сколько откуда куда чей чья чьё чьи каким какую каком
обсуждали обсуждал обсуждала обсуждение говорили говорил говорила писали писал
писала упоминали упоминал спрашивал спрашивали речь было найди найти покажи
вспомни напомни чате чат
""".split())

_QUESTION_WORDS = frozenset(
    "кто что где когда как почему зачем какой какая какие какое сколько "
    "куда откуда чей чья чьё чьи ли подскажите подскажи кто-нибудь "
    "кто-то посоветуйте посоветуй".split()
)

_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def extract_keywords(query: str, limit: int = 8) -> List[str]:
    """No-LLM fallback: the query's words minus stopwords/question words."""
    words: List[str] = []
    for w in _WORD_RE.findall(query.lower()):
        if len(w) < 2 or w in _STOPWORDS or w in words:
            continue
        words.append(w)
    return words[:limit]


def normalize_text(text: str) -> str:
    """Lower-case and ё→е — the same normalisation as the messages.fts column."""
    return str(text or "").lower().replace("ё", "е")


def _term_fragment(term: str) -> Optional[str]:
    tokens = [
        t for t in re.findall(r"[^\W_]+", normalize_text(term))
        if len(t) >= 2 and t not in _STOPWORDS
    ]
    if not tokens:
        return None
    # 4+ letters → prefix of the stem ("поездку" → 'поездк':*, every form);
    # shorter tokens stay exact, otherwise "кот" would match "котлета".
    return " & ".join(f"{t}:*" if len(t) >= 4 else t for t in tokens)


def build_term_queries(terms: List[str], limit: int = 10) -> List[str]:
    """
    Turn keywords/phrases into safe to_tsquery() fragments.

    Each term is reduced to plain word tokens (letters/digits only, so no
    tsquery operator or quote can ever reach PostgreSQL), lower-cased with
    ё→е. Words of 4+ chars become prefix terms; a multi-word phrase becomes
    an AND group. Duplicates and stopword-only terms are dropped.
    """
    fragments: List[str] = []
    for term in terms:
        frag = _term_fragment(term)
        if frag and frag not in fragments:
            fragments.append(frag)
    return fragments[:limit]


def build_concept_queries(
    concepts: List[List[str]], limit: int = 16
) -> tuple:
    """
    Fragments for every variant of every concept, plus ``concept_of`` — the
    concept index of each fragment. A discussion covers a concept when it
    matches ANY of its variants, so synonyms never dilute the coverage.
    """
    fragments: List[str] = []
    concept_of: List[int] = []
    for ci, variants in enumerate(concepts):
        for v in variants:
            frag = _term_fragment(v)
            if frag and frag not in fragments and len(fragments) < limit:
                fragments.append(frag)
                concept_of.append(ci)
    # Renumber so that concepts which produced no fragment leave no gap.
    remap = {c: i for i, c in enumerate(dict.fromkeys(concept_of))}
    return fragments, [remap[c] for c in concept_of]


def build_or_tsquery(fragments: List[str]) -> str:
    """OR the fragments together: a message needs only one of them to match."""
    return " | ".join(f"({f})" for f in fragments)


def is_search_command_text(text: Optional[str]) -> bool:
    """True for bot commands and search requests ("/…", "? …")."""
    s = (text or "").lstrip()
    return s.startswith("/") or s.startswith("?")


def looks_like_question(text: Optional[str]) -> bool:
    """Heuristic: the message asks something rather than discusses it."""
    s = (text or "").strip().lower()
    if not s:
        return False
    if s.rstrip(")( .!").endswith("?"):
        return True
    first = _WORD_RE.match(s)
    return bool(first and first.group(0) in _QUESTION_WORDS)


def _canonical_id(m: dict) -> int:
    return m.get("media_source_message_id") or m.get("message_id")


@dataclass
class Candidate:
    """One found discussion: a time range plus the messages that matched."""
    start: datetime
    end: datetime
    score: float = 0.0
    hits: List[dict] = field(default_factory=list)
    authors: List[str] = field(default_factory=list)
    source: str = "fts"  # "fts" | "vector"
    # Key messages of a semantic (chunk) candidate, which has no hits.
    focus_ids: List[int] = field(default_factory=list)

    @property
    def hit_ids(self) -> List[int]:
        """Hit ids, best first: discussion messages before questions, then rank."""
        ordered = sorted(
            self.hits,
            key=lambda h: (looks_like_question(h.get("text")), -(h.get("rank") or 0.0)),
        )
        return [_canonical_id(h) for h in ordered]

    @property
    def key_ids(self) -> List[int]:
        """Messages the discussion is centred on: hits, else the chunk's key ids."""
        return self.hit_ids or list(self.focus_ids)


QUESTION_PENALTY = 0.3


TOP_HITS_FOR_SCORE = 5


def cluster_hits(
    hits: List[dict],
    n_terms: int,
    gap: timedelta = timedelta(minutes=30),
    participants: Optional[List[str]] = None,
    concept_of: Optional[List[int]] = None,
    max_span: timedelta = timedelta(hours=3),
) -> List[Candidate]:
    """
    Group full-text hits into discussions and rank them.

    Hits closer than *gap* to the previous hit belong to the same discussion;
    a discussion never spans more than *max_span* (in a busy chat a common
    word would otherwise glue a whole day into one "discussion").
    With *concept_of* (fragment index → concept index) *n_terms* is the number
    of concepts and coverage is counted per concept.
    Score = Σ rank of the best TOP_HITS_FOR_SCORE hits
              (question-like hits count ×0.3)
            × coverage² (distinct matched concepts / n_terms)
            × (1 + 0.5 per extra author)
            × 0.3 if every hit is a question
            × 1.5 if a requested participant took part.
    So a real discussion of the whole question outranks a lone
    "а кто знает про X?" and a long chat that only shares one word.
    """
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: (h["date"], h["message_id"]))
    groups: List[List[dict]] = [[ordered[0]]]
    for h in ordered[1:]:
        if (
            h["date"] - groups[-1][-1]["date"] > gap
            or h["date"] - groups[-1][0]["date"] > max_span
        ):
            groups.append([h])
        else:
            groups[-1].append(h)

    def concepts_of(h: dict) -> set:
        terms = h.get("matched_terms") or []
        if concept_of is None:
            return set(terms)
        return {concept_of[t] for t in terms if 0 <= t < len(concept_of)}

    wanted = [p.lower() for p in (participants or []) if p]
    candidates: List[Candidate] = []
    for group in groups:
        questions = [looks_like_question(h.get("text")) for h in group]
        weighted = sorted(
            ((h.get("rank") or 0.0) * (QUESTION_PENALTY if q else 1.0)
             for h, q in zip(group, questions)),
            reverse=True,
        )
        rank_sum = sum(weighted[:TOP_HITS_FOR_SCORE])
        matched = set()
        for h in group:
            matched.update(concepts_of(h))
        coverage = len(matched) / n_terms if n_terms else 1.0
        coverage = max(coverage, 1.0 / max(n_terms, 1)) ** 2

        authors: List[str] = []
        for h in group:
            name = h.get("user_name") or str(h.get("user_id") or "?")
            if name not in authors:
                authors.append(name)

        score = rank_sum * coverage * (1.0 + 0.5 * (len(authors) - 1))
        if all(questions):
            score *= QUESTION_PENALTY
        if wanted and any(
            w in a.lower() for a in authors for w in wanted
        ):
            score *= 1.5

        candidates.append(Candidate(
            start=group[0]["date"],
            end=group[-1]["date"],
            score=score,
            hits=group,
            authors=authors,
        ))

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


# [id=N] citation marker. N can be negative: Telegram Desktop exports
# messages from before a basic group was upgraded to a supergroup with
# negative ids (id - 2^30). They are searchable, but have no permalink.
_ID_MARKER_RE = re.compile(r"\[id=(-?\d+)\]")


def is_linkable_id(mid: int) -> bool:
    """False for legacy (pre-supergroup) messages: no link, no reply possible."""
    return mid > 0


def _message_ref(mid: int, link_prefix: Optional[str]) -> str:
    if not is_linkable_id(mid):
        return ""
    if not link_prefix:
        return f"(#{mid})"
    return f'<a href="{link_prefix}{mid}">#{mid}</a>'


def build_excerpt(
    window: List[dict],
    hit_ids: List[int],
    cited_ids: List[int],
    link_prefix: Optional[str],
    n: int = 4,
    max_len: int = 200,
) -> str:
    """
    HTML excerpt of the key messages of a discussion, in chronological order.

    Picks cited messages first, then hits (discussion before questions, as
    ordered by the caller), then — if still short — other window messages
    after the first hit, i.e. the likely answers.
    """
    by_id = {_canonical_id(m): m for m in window}
    picked: List[int] = []
    for mid in list(cited_ids) + list(hit_ids):
        if mid in by_id and mid not in picked:
            picked.append(mid)
        if len(picked) >= n:
            break
    if len(picked) < n and picked:
        first = min(picked)
        for m in window:
            mid = _canonical_id(m)
            if mid > first and mid not in picked:
                picked.append(mid)
                if len(picked) >= n:
                    break
    picked = picked[:n]

    lines: List[str] = []
    for m in window:
        mid = _canonical_id(m)
        if mid not in picked:
            continue
        text = " ".join((m.get("text") or "").split())
        if len(text) > max_len:
            text = text[: max_len - 1] + "…"
        name = html.escape(m.get("user_name") or "?", quote=False)
        line = f"▫️ <b>{name}</b>: {html.escape(text, quote=False)}"
        ref = _message_ref(mid, link_prefix)
        lines.append(f"{line} {ref}" if ref else line)
    return "\n".join(lines)


def ensure_citation(
    answer: str,
    valid_ids: List[int],
) -> str:
    """
    Guarantee the answer carries at least one [id=N] citation marker.

    Some models produce a well-grounded answer but forget the [id=N] marker
    convention entirely — in that case convert_id_markers_to_links() has
    nothing to turn into a link, so the user gets an answer with no source
    at all. If *answer* has no marker already, append markers for the given
    *valid_ids* (already ordered by relevance/priority, most important first;
    at most 3 are appended) so a link always makes it into the final message.
    """
    if _ID_MARKER_RE.search(answer):
        return answer
    linkable = [mid for mid in valid_ids if is_linkable_id(mid)]
    if not linkable:
        return answer
    markers = " ".join(f"[id={mid}]" for mid in linkable[:3])
    return f"{answer} {markers}".strip()


def extract_cited_ids(text: str, valid_ids: set) -> List[int]:
    """
    Return the [id=N] message ids cited in *text*, in order of first
    appearance, deduplicated and restricted to valid_ids.

    Used to pick reply-to-message targets that the answer actually grounds
    itself in — more relevant than always using the chunk's chronologically
    first message, which may since have been deleted from the live chat.
    """
    seen = set()
    ids: List[int] = []
    for m in _ID_MARKER_RE.finditer(text):
        mid = int(m.group(1))
        if mid in valid_ids and mid not in seen:
            seen.add(mid)
            ids.append(mid)
    return ids


def convert_id_markers_to_links(
    text: str,
    link_prefix: Optional[str],
    valid_ids: set,
) -> str:
    """
    Replace [id=N] markers in *text* with HTML anchor tags.

    Rules:
    - ID must be in valid_ids, otherwise the marker is removed entirely.
    - If link_prefix is None (no stable permalink exists for this chat — e.g.
      a basic, non-super group has no t.me/c/... URL scheme at all), the
      marker becomes a plain-text "(#N)" reference instead of a link, so the
      answer still shows *something* traceable rather than silently losing
      every citation.
    - Legacy (negative) ids have no permalink: the marker is removed.
    - The generated href is: link_prefix + str(id)
    """
    def replace(m: re.Match) -> str:
        mid = int(m.group(1))
        if mid not in valid_ids:
            return ""
        return _message_ref(mid, link_prefix)

    text = _ID_MARKER_RE.sub(replace, text)

    # Some models ignore the [id=N] convention and instead dump a raw list of
    # message IDs like "[315950, 315957, ...]". Strip any leftover bracketed
    # groups that contain only digits, commas and whitespace — they are never
    # meaningful prose and only leak internal IDs to the user.
    text = re.sub(r"\[\s*-?\d[\d,\s-]*\]", "", text)

    # Collapse whitespace left behind by removed markers.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([.,;:!?])", r"\1", text)
    return text.strip()


NO_ANSWER = "НЕТ"

# Answers that only say the topic is not there. The answer prompt asks for a
# bare «НЕТ», but models still write "в этой переписке … не рассказывает".
_NO_ANSWER_HINTS = (
    "нет информации", "нет ответа", "нет данных", "ничего не", "не найден",
    "не нашл", "не упомина", "не содерж", "не обсужда", "не рассказыва",
    "не говор", "не сообща", "отсутству",
)


def is_no_answer(answer: str) -> bool:
    """True when the LLM says the discussion does not answer the question."""
    text = (answer or "").strip()
    if not text:
        return False
    if re.fullmatch(rf"\W*{NO_ANSWER}\W*", text, flags=re.IGNORECASE):
        return True
    first_sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].lower()
    return any(hint in first_sentence for hint in _NO_ANSWER_HINTS)


# Expansion order around each key message: answers follow questions, so the
# focus grows forward faster than backward.
_FOCUS_OFFSETS = (0, 1, 2, -1, 3, 4, -2, 5, 6, -3, 7, 8, -4, 9, 10, -5, 11, 12)
FOCUS_KEYS = 6           # key messages a focus is built around
FOCUS_MAX_CHARS = 1500   # per discussion in the LLM prompt
FOCUS_LINE_CHARS = 220


def _focus_line(m: dict, max_len: int = FOCUS_LINE_CHARS) -> str:
    text = " ".join((m.get("text") or "").split())
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return f"[id={_canonical_id(m)}] {m.get('user_name') or '?'}: {text}"


def select_focus(
    window: List[dict],
    key_ids: List[int],
    max_chars: int = FOCUS_MAX_CHARS,
) -> List[dict]:
    """
    The part of a discussion window worth showing to the LLM: the key
    messages (best hits) and their neighbourhoods — mostly what follows,
    where the answers are — within *max_chars*. Chronological order.

    A whole window is often 100+ messages of which a handful matter; sending
    only the focus keeps the prompt small without losing the answer.
    """
    if not window:
        return []
    pos = {_canonical_id(m): i for i, m in enumerate(window)}
    centers = [pos[k] for k in key_ids if k in pos][:FOCUS_KEYS] or [0]
    chosen: set = set()
    size = 0
    for offset in _FOCUS_OFFSETS:
        for c in centers:
            i = c + offset
            if i < 0 or i >= len(window) or i in chosen:
                continue
            cost = len(_focus_line(window[i])) + 1
            if size + cost > max_chars and chosen:
                continue
            chosen.add(i)
            size += cost
    return [window[i] for i in sorted(chosen)]


def build_focus_block(focus: List[dict], window: List[dict]) -> str:
    """Lines of the focus; «…» marks skipped messages between them."""
    pos = {id(m): i for i, m in enumerate(window)}
    lines: List[str] = []
    prev = None
    for m in focus:
        i = pos.get(id(m))
        if prev is not None and i is not None and i > prev + 1:
            lines.append("…")
        lines.append(_focus_line(m))
        prev = i
    return "\n".join(lines)


def _strip_fences(raw: str) -> str:
    text = re.sub(r"^```[a-z]*\n?", "", (raw or "").strip())
    return re.sub(r"\n?```$", "", text.rstrip()).strip()


def parse_judge_answers(raw: str, n: int) -> Optional[List[tuple]]:
    """
    Parse the judge's JSON array into [(0-based index, answer), …] in the
    judge's order, deduplicated. Items may be {"n": 2, "answer": "…"} or a
    bare number (accepted, no answer). None when unparseable.
    """
    text = _strip_fences(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if isinstance(data, dict):
        data = data.get("results", data.get("items"))
    if not isinstance(data, list):
        return None
    result: List[tuple] = []
    seen: set = set()
    for item in data:
        answer = ""
        if isinstance(item, dict):
            num = item.get("n", item.get("id"))
            answer = str(item.get("answer") or "").strip()
        else:
            num = item
        if isinstance(num, str) and num.strip().isdigit():
            num = int(num)
        if isinstance(num, int) and not isinstance(num, bool) and 1 <= num <= n and num not in seen:
            seen.add(num)
            result.append((num - 1, answer))
    return result


# ---------------------------------------------------------------------------
# LLM calls (synchronous, wrapped with asyncio.to_thread)
# ---------------------------------------------------------------------------

_NORMALISE_SYSTEM = (
    "Ты нормализуешь поисковые запросы по истории Telegram-чата. "
    "Верни ТОЛЬКО JSON-объект без markdown, без HTML, без пояснений."
)

_NORMALISE_USER = """Нормализуй запрос и извлеки фильтры. Верни JSON:
{{
  "query": "нормализованный запрос по-русски (обязательно)",
  "concepts": [["вариант", "вариант", ...], ...],
  "date_from": "YYYY-MM-DD или null",
  "date_to":   "YYYY-MM-DD или null",
  "participants": ["имена АВТОРОВ, если запрос про то, что кто-то писал или рассказывал; такие имена НЕ клади в keywords"] или null,
  "exact_terms": ["точная фраза"] или null
}}

concepts — 1–4 смысловые части запроса, без которых ответ будет не про то. \
Для каждой части — 1–6 вариантов, как это могли написать в чате: само слово, \
синонимы, разговорные и сленговые формы, англ. написание или транслит. \
Пример: «где брали билеты в Тбилиси» → [["билеты", "авиабилеты", "tickets"], \
["Тбилиси", "Грузия", "Tbilisi"]]. НЕ клади в concepts вопросительные и \
служебные слова («когда», «где», «кто», «обсуждали», «говорили»), имена \
авторов и даты.

Сегодня: {today}
Запрос пользователя: {query}"""


def _normalise_query_sync(query_text: str) -> str:
    resp = _get_client().chat.completions.create(
        model=RECAP_MODEL,
        messages=[
            {"role": "system", "content": _NORMALISE_SYSTEM},
            {"role": "user", "content": _NORMALISE_USER.format(
                query=query_text,
                today=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            )},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    return (resp.choices[0].message.content or "").strip()


def _embed_sync(text: str) -> List[float]:
    resp = _get_client().embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


# One call both judges every candidate and answers from the relevant ones:
# the old "judge, then one answer call per page" flow sent every discussion to
# the LLM twice and cost several times more tokens.
_JUDGE_SYSTEM = (
    "Ты проверяешь результаты поиска по истории Telegram-чата и отвечаешь на "
    "вопрос по найденной переписке. "
    "Верни ТОЛЬКО JSON-массив без markdown и пояснений."
)

_JUDGE_USER = """\
Вопрос: {query}

Ниже найденные поиском фрагменты переписки (### номер · дата). Строки: \
[id=N] Автор: текст; «…» — пропущенные сообщения.
Подходит только фрагмент, где тему вопроса ОБСУЖДАЮТ по существу или дают \
ответ. Не подходит фрагмент, где тему упомянули вскользь, только задали \
вопрос без ответа, или речь о другом (совпало лишь похожее слово).

Верни JSON-массив подходящих фрагментов, самые полезные первыми, не больше {limit}:
[{{"n": номер фрагмента, "answer": "ответ"}}]
answer — по-русски, 1–3 коротких предложения прямо по сути вопроса, только \
по сообщениям этого фрагмента; после каждого факта маркер [id=N] (N — id \
одного сообщения этого фрагмента, не перечисляй id списком). Опирайся на \
сообщения, где тему обсуждали или дали ответ, а не где вопрос только задали. \
Не упоминай «фрагмент» и сам поиск, не выдумывай, без HTML и ссылок.
Если не подходит ни один — верни [].

{blocks}"""


def _judge_sync(query_text: str, blocks: List[str], limit: int) -> str:
    joined = "\n\n".join(f"### {i} · {block}" for i, block in enumerate(blocks, start=1))
    resp = _get_client().chat.completions.create(
        model=RECAP_MODEL,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _JUDGE_USER.format(
                query=query_text, limit=limit, blocks=joined,
            )},
        ],
        temperature=0.0,
        max_tokens=250 * limit + 100,
    )
    return (resp.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Search on/off commands
# ---------------------------------------------------------------------------

async def _can_manage_search(update, context) -> bool:
    """Allow private-chat users and group administrators/owners."""
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not msg or not chat:
        return False
    if chat.type == "private":
        return True
    if not user:
        await msg.reply_text("Не удалось определить пользователя.")
        return False
    try:
        member = await context.bot.get_chat_member(chat.id, user.id)
    except Exception as exc:
        logger.warning("get_chat_member failed: %s", exc)
        await msg.reply_text("Не удалось проверить права. Попробуй позже.")
        return False
    if member.status not in ("administrator", "creator"):
        await msg.reply_text("Эта команда доступна только администраторам чата.")
        return False
    return True


async def _set_search_enabled(update, context, enabled: bool) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return
    if not recap_db.is_enabled():
        await msg.reply_text(
            "Постоянная история не настроена — PostgreSQL не подключён. "
            "Задайте PG_DATABASE и перезапустите бот."
        )
        return
    if not await _can_manage_search(update, context):
        return

    try:
        await recap_db.set_search_enabled(chat.id, enabled)
    except Exception as exc:
        logger.exception("Failed to update search setting for chat_id=%s: %s", chat.id, exc)
        await msg.reply_text("Не удалось сохранить настройку поиска. Попробуй позже.")
        return
    if enabled:
        await msg.reply_text(
            "Индексация и поиск включены. Новые сообщения этого чата будут "
            "сохраняться; поиск доступен через /search."
        )
    else:
        await msg.reply_text(
            "Индексация и поиск выключены. Новые сообщения не сохраняются. "
            "Уже сохранённая история не удалена."
        )


async def cmd_search_on(update, context) -> None:
    """Enable persistent history indexing and search for the current chat."""
    await _set_search_enabled(update, context, True)


async def cmd_search_off(update, context) -> None:
    """Disable persistent history indexing and search for the current chat."""
    await _set_search_enabled(update, context, False)

def extract_search_query(text: str) -> Optional[str]:
    """Return the query from any supported search command spelling."""
    match = _SEARCH_QUERY_PATTERN.match(text.strip())
    if not match:
        return None
    return (match.group("query") or "").strip()


# ---------------------------------------------------------------------------
# Retrieval and rendering
# ---------------------------------------------------------------------------

MAX_RESULTS = 8   # candidates checked by the relevance judge (one LLM call)
MAX_SHOWN = 5     # pages the user can flip through
MAX_ANSWER_CHARS = 1800
MAX_FTS_CANDIDATES = 20
MAX_VECTOR_CHUNKS = 10
# Cosine distance above which a chunk is not "semantically close" at all.
MAX_VECTOR_DISTANCE = 0.75
# Reciprocal rank fusion: score = Σ weight / (RRF_K + rank).
RRF_K = 10
VECTOR_WEIGHT = 0.7


def _query_concepts(filters: dict, query_text: str) -> List[List[str]]:
    """Concepts from the normalised query, else keywords, else the raw words."""
    concepts = [list(c) for c in (filters.get("concepts") or [])]
    if not concepts:
        concepts = [[k] for k in (filters.get("keywords") or [])]
    concepts += [[t] for t in (filters.get("exact_terms") or [])]
    if not any(_term_fragment(v) for c in concepts for v in c):
        words = extract_keywords(filters.get("query") or query_text) or extract_keywords(query_text)
        concepts = [[w] for w in words]
    return concepts


def fuse_candidates(
    fts: List[Candidate],
    chunks: List[dict],
) -> List[Candidate]:
    """
    Merge full-text discussions and semantic chunks by reciprocal rank fusion.

    A chunk overlapping a full-text discussion boosts it (both retrievers
    agree); a chunk overlapping none becomes a candidate of its own. Chunks
    farther than MAX_VECTOR_DISTANCE are ignored.
    """
    scores = {id(c): 1.0 / (RRF_K + rank) for rank, c in enumerate(fts)}
    merged = list(fts)
    for rank, ch in enumerate(chunks):
        start, end = ch.get("start_date"), ch.get("end_date")
        if not start or not end:
            continue
        distance = ch.get("distance")
        if distance is not None and distance > MAX_VECTOR_DISTANCE:
            continue
        bonus = VECTOR_WEIGHT / (RRF_K + rank)
        overlapping = [c for c in merged if start <= c.end and end >= c.start]
        if overlapping:
            for c in overlapping:
                scores[id(c)] += bonus
            continue
        focus = list(ch.get("important_message_ids") or []) or list(ch.get("message_ids") or [])
        cand = Candidate(start=start, end=end, source="vector", focus_ids=focus)
        merged.append(cand)
        scores[id(cand)] = bonus
    merged.sort(key=lambda c: scores[id(c)], reverse=True)
    return merged


async def find_discussions(
    chat_id: int,
    filters: dict,
    query_text: str,
    bot_id: Optional[int] = None,
) -> List[Candidate]:
    """
    Hybrid retrieval: full-text search over messages → discussion clusters,
    plus semantic search over indexed chunks, fused by rank. Returns at most
    MAX_RESULTS candidates, best first.
    """
    norm_query = filters.get("query") or query_text
    concepts = _query_concepts(filters, query_text)
    fragments, concept_of = build_concept_queries(concepts)

    date_from: Optional[datetime] = filters.get("date_from")
    date_to: Optional[datetime] = filters.get("date_to")

    fts: List[Candidate] = []
    if fragments:
        hits = await recap_db.search_messages(
            chat_id=chat_id,
            tsquery=build_or_tsquery(fragments),
            term_queries=fragments,
            date_from=date_from,
            date_to=date_to,
            exclude_user_id=bot_id,
        )
        fts = cluster_hits(
            hits,
            len(set(concept_of)),
            participants=filters.get("participants"),
            concept_of=concept_of,
        )[:MAX_FTS_CANDIDATES]

    try:
        embedding = await asyncio.to_thread(_embed_sync, norm_query)
        chunks = await recap_db.vector_search_chunks(
            chat_id, embedding, date_from=date_from, date_to=date_to,
            limit=MAX_VECTOR_CHUNKS,
        )
    except Exception as exc:
        logger.warning("Semantic search failed (%s); full-text results only", exc)
        chunks = []

    return fuse_candidates(fts, chunks)[:MAX_RESULTS]


async def load_candidate_focus(
    chat_id: int,
    candidate: Candidate,
    bot_id: Optional[int] = None,
    max_chars: int = FOCUS_MAX_CHARS,
) -> Optional[tuple]:
    """(window, focus) of one discussion candidate, or None when nothing is stored."""
    window = await recap_db.get_context_window(
        chat_id, candidate.start, candidate.end, exclude_user_id=bot_id
    )
    if not window:
        return None
    return window, select_focus(window, candidate.key_ids, max_chars)


async def retrieve_evidence(
    chat_id: int,
    query_text: str,
    limit: int = 5,
    bot_id: Optional[int] = None,
    max_chars: int = FOCUS_MAX_CHARS,
) -> List[dict]:
    """
    Structured evidence for non-UI callers (the personal assistant): the same
    hybrid retrieval as /search, restricted to *chat_id*, without the query
    normalisation and judge LLM calls and without any Telegram output.
    Returns [{"start", "end", "source", "messages": [raw message rows]}].
    """
    if not query_text.strip():
        return []
    candidates = await find_discussions(chat_id, {"query": query_text}, query_text, bot_id=bot_id)
    evidence: List[dict] = []
    for candidate in candidates[:limit]:
        loaded = await load_candidate_focus(chat_id, candidate, bot_id, max_chars)
        if loaded is None:
            continue
        _, focus = loaded
        evidence.append({
            "start": candidate.start,
            "end": candidate.end,
            "source": candidate.source,
            "messages": focus,
        })
    return evidence


@dataclass
class SearchResult:
    """One page of search output (the header is added when it is shown)."""
    start: datetime
    authors: List[str]
    body: str


def render_result(
    candidate: Candidate,
    window: List[dict],
    raw_answer: str,
    link_prefix: Optional[str],
) -> Optional[SearchResult]:
    """
    Build the page for one discussion, or None when the answer says it does
    not answer the question — such a page is never shown.
    """
    if is_no_answer(raw_answer):
        return None
    valid_ids = {_canonical_id(m) for m in window}
    hit_ids = [mid for mid in candidate.key_ids if mid in valid_ids]
    if not hit_ids:
        # No hits inside the window: prefer the window's non-questions.
        hit_ids = [
            _canonical_id(m) for m in sorted(
                window, key=lambda m: looks_like_question(m.get("text"))
            )
        ]

    raw_answer = (raw_answer or "")[:MAX_ANSWER_CHARS]
    if raw_answer:
        raw_answer = ensure_citation(raw_answer, hit_ids)
    cited_ids = extract_cited_ids(raw_answer, valid_ids)
    answer_html = convert_id_markers_to_links(
        html.escape(raw_answer, quote=False), link_prefix, valid_ids
    )

    authors = list(candidate.authors)
    if not authors:
        for m in window:
            name = m.get("user_name") or "?"
            if name not in authors:
                authors.append(name)

    parts = []
    if answer_html:
        parts.append(answer_html)
    excerpt = build_excerpt(window, hit_ids, cited_ids, link_prefix)
    if excerpt:
        parts.append(excerpt)
    if not parts:
        return None
    return SearchResult(start=candidate.start, authors=authors, body="\n\n".join(parts))


def format_page(result: SearchResult, position: int, total: int) -> str:
    header = (
        f"🔎 <b>Результат {position}/{total}</b> · "
        f"{result.start.strftime('%d.%m.%Y')} · "
        f"{html.escape(', '.join(result.authors[:3]), quote=False)}"
    )
    return f"{header}\n\n{result.body}"


async def build_results(
    chat_id: int,
    candidates: List[Candidate],
    query_text: str,
    link_prefix: Optional[str],
    bot_id: Optional[int] = None,
) -> List[SearchResult]:
    """
    Turn raw candidates into the pages the user will see:
      1. load each discussion window and cut its focus (key messages and
         what follows them);
      2. ONE LLM call judges all candidates — drops the ones that only share
         a word with the query (or only ask the question), reranks the rest
         (at most MAX_SHOWN) and writes a grounded answer for each;
      3. a page whose answer says «нет ответа» is dropped too.
    Everything is rendered up front, so «Ещё»/«Назад» are instant and the
    «k/N» counter is exact.
    """
    loaded: List[tuple] = []
    for candidate in candidates:
        found = await load_candidate_focus(chat_id, candidate, bot_id)
        if found:
            loaded.append((candidate, *found))
    if not loaded:
        return []

    blocks = [
        f"{c.start.strftime('%d.%m.%Y')}\n{build_focus_block(focus, window)}"
        for c, window, focus in loaded
    ]
    picked: Optional[List[tuple]] = None
    try:
        raw = await asyncio.to_thread(_judge_sync, query_text, blocks, MAX_SHOWN)
        picked = parse_judge_answers(raw, len(loaded))
    except Exception as exc:
        logger.warning("Relevance judge failed (%s); keeping search order", exc)
    if picked is None:
        # Judge unavailable: show the best candidates as excerpts only.
        picked = [(i, "") for i in range(len(loaded))]

    results: List[SearchResult] = []
    for i, answer in picked[:MAX_SHOWN]:
        candidate, _, focus = loaded[i]
        # Only what the LLM actually saw can be cited or excerpted.
        page = render_result(candidate, focus, answer, link_prefix)
        if page is not None:
            results.append(page)
    return results


# ---------------------------------------------------------------------------
# Result sessions (pagination state behind the inline buttons)
# ---------------------------------------------------------------------------

SESSION_TTL_SECONDS = 24 * 3600
MAX_SESSIONS = 200
CALLBACK_PREFIX = "srch"


@dataclass
class SearchSession:
    token: str
    chat_id: int
    user_id: Optional[int]
    results: List[SearchResult]
    index: int = 0
    created: float = field(default_factory=time.monotonic)

    def page(self) -> str:
        return format_page(self.results[self.index], self.index + 1, len(self.results))


# In memory only: after a restart the buttons answer «Поиск устарел».
_SESSIONS: "OrderedDict[str, SearchSession]" = OrderedDict()


def _new_session(**kwargs) -> SearchSession:
    now = time.monotonic()
    for token in [t for t, s in _SESSIONS.items() if now - s.created > SESSION_TTL_SECONDS]:
        _SESSIONS.pop(token, None)
    while len(_SESSIONS) >= MAX_SESSIONS:
        _SESSIONS.popitem(last=False)
    token = secrets.token_urlsafe(6)
    while token in _SESSIONS:
        token = secrets.token_urlsafe(6)
    session = SearchSession(token=token, **kwargs)
    _SESSIONS[token] = session
    return session


def _get_session(token: str) -> Optional[SearchSession]:
    session = _SESSIONS.get(token)
    if session and time.monotonic() - session.created > SESSION_TTL_SECONDS:
        _SESSIONS.pop(token, None)
        return None
    return session


def _keyboard(session: SearchSession):
    """[◀️ Назад] [👌 OK] [Ещё ▶️] — arrows only where there is somewhere to go."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    def button(text: str, action: str):
        return InlineKeyboardButton(
            text, callback_data=f"{CALLBACK_PREFIX}:{session.token}:{action}"
        )

    buttons = []
    if session.index > 0:
        buttons.append(button("◀️ Назад", "prev"))
    buttons.append(button("👌 OK", "ok"))
    if session.index < len(session.results) - 1:
        buttons.append(button("Ещё ▶️", "more"))
    return InlineKeyboardMarkup([buttons])


def _nothing_found(query_text: str) -> str:
    return (
        f"Не нашёл, где обсуждали «{query_text}». "
        "Попробуй сформулировать иначе или добавить слова, которые могли "
        "звучать в переписке."
    )


# ---------------------------------------------------------------------------
# Telegram handlers
# ---------------------------------------------------------------------------

async def cmd_search(update, context) -> None:
    """Handle /search, /s, /п and ? search requests."""
    from telegram.constants import ParseMode

    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return

    if not recap_db.is_enabled():
        await msg.reply_text(
            "Постоянная история не настроена — PostgreSQL не подключён. "
            "Задайте PG_DATABASE и перезапустите бот."
        )
        return

    if not await recap_db.is_search_enabled(chat.id):
        await msg.reply_text(
            "Поиск и индексация в этом чате выключены. "
            "Администратор может включить их командой /search_on."
        )
        return

    message_text = getattr(msg, "text", None)
    query_text = (
        extract_search_query(message_text)
        if isinstance(message_text, str)
        else None
    )
    if query_text is None:
        query_text = " ".join(getattr(context, "args", None) or []).strip()

    if not query_text:
        await msg.reply_text(
            "Использование: /search <запрос> (также /s, /п и ?)"
        )
        return
    chat_id = chat.id
    prefix = _link_prefix(chat_id, getattr(chat, "username", None))
    user_id = getattr(getattr(update, "effective_user", None), "id", None)
    bot_id = getattr(context.bot, "id", None)
    bot_id = bot_id if isinstance(bot_id, int) else None

    processing_msg = await msg.reply_text("Ищу…")

    try:
        try:
            raw_filters = await asyncio.to_thread(_normalise_query_sync, query_text)
            filters = parse_search_filters(raw_filters)
        except Exception as exc:
            logger.warning("Query normalisation failed (%s), using raw query", exc)
            filters = {"query": query_text}

        candidates = await find_discussions(chat_id, filters, query_text, bot_id=bot_id)
        results: List[SearchResult] = []
        if candidates:
            try:
                await processing_msg.edit_text(
                    f"Ищу… проверяю найденные обсуждения ({len(candidates)})"
                )
            except Exception as exc:
                logger.debug("Could not update search status: %s", exc)
            results = await build_results(
                chat_id, candidates, query_text, prefix, bot_id=bot_id
            )
        if not results:
            await processing_msg.edit_text(_nothing_found(query_text))
            return

        session = _new_session(
            chat_id=chat_id,
            user_id=user_id if isinstance(user_id, int) else None,
            results=results,
        )
        await processing_msg.edit_text(
            session.page(),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
            reply_markup=_keyboard(session),
        )

    except Exception as exc:
        logger.exception("Search error: %s", exc)
        try:
            await processing_msg.edit_text("Произошла ошибка при поиске.")
        except Exception:
            pass


async def on_search_callback(update, context) -> None:
    """Handle the «Назад» / «OK» / «Ещё» buttons under a search result."""
    from telegram.constants import ParseMode

    query = update.callback_query
    if not query:
        return
    parts = (query.data or "").split(":")
    if len(parts) != 3 or parts[0] != CALLBACK_PREFIX:
        await query.answer()
        return
    _, token, action = parts

    session = _get_session(token)
    message = getattr(query, "message", None)
    if session is None or (
        message is not None and getattr(message, "chat_id", None) != session.chat_id
    ):
        await query.answer("Поиск устарел, повторите запрос.", show_alert=True)
        return

    from_user = getattr(query, "from_user", None)
    if session.user_id is not None and getattr(from_user, "id", None) != session.user_id:
        await query.answer("Кнопки доступны только автору поиска.", show_alert=True)
        return

    if action == "ok":
        await query.answer()
        _SESSIONS.pop(token, None)
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except Exception as exc:
            logger.debug("Could not remove search keyboard: %s", exc)
        return

    step = {"more": 1, "prev": -1}.get(action)
    if step is None:
        await query.answer()
        return
    new_index = session.index + step
    if not 0 <= new_index < len(session.results):
        await query.answer("Больше результатов нет." if step > 0 else "Это первый результат.")
        return

    await query.answer()
    session.index = new_index
    try:
        await query.edit_message_text(
            session.page(),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
            reply_markup=_keyboard(session),
        )
    except Exception as exc:
        logger.exception("Search pagination error: %s", exc)
