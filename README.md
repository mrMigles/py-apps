# Python Bots

A small collection of independent, Russian-language Telegram bots. Each application lives in its own directory and includes its own documentation, dependencies, and test suite.

## Applications

- [`vkthief`](vkthief/) — downloads short videos from VK, YouTube Shorts, TikTok, and Rutube and sends them to a Telegram chat.
- [`recap`](recap/) — keeps a rolling in-memory chat history, transcribes voice messages, and creates Russian-language chat recaps through an OpenAI-compatible API. Optionally stores full message history in PostgreSQL/pgvector, indexes it into semantically coherent chunks, and provides `/search`: message-level full-text search that finds the discussion (not just the question), with a semantic fallback and «OK»/«Ещё» result paging. `/privaterecap` sends the recap to direct messages and removes the request. Includes `/init` to import Telegram Desktop JSON exports. Optionally runs the owner's personal AI assistant (starts once its bot token and owner id are set, never affects recaps, writes nothing but its replies to groups): a separate bot that answers mentions and replies in the owner's style using a persona prompt, Style RAG built from the owner's Telegram history, recent chat context and Recap's hybrid search.

## Quick start

Use Python 3.10 or newer. Install and run each bot independently:

```bash
pip install -r vkthief/requirements.txt
python vkthief/vkthief.py
```

```bash
pip install -r recap/requirements.txt
python recap/recap.py
```

The required environment variables and operational notes are documented in each application's Russian README.

## Tests

After installing both requirement files, run all unit tests from the repository root:

```bash
pytest
```

The test suites mock external integrations and do not require Telegram or OpenAI credentials.