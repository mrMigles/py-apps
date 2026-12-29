"""Regression tests for the optional dedicated transcription provider."""
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import recap


@pytest.fixture(autouse=True)
def reset_transcription(monkeypatch):
    monkeypatch.setattr(recap, "transcription_client", None)
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", None)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", None)


def test_default_provider_preserved(monkeypatch):
    old_client = MagicMock()
    old = MagicMock(return_value=old_client)
    monkeypatch.setattr(recap, "_get_openai_client", old)
    assert recap._get_transcription_client() is old_client
    old.assert_called_once_with()


def test_dedicated_provider_does_not_change_llm(monkeypatch):
    old = MagicMock(side_effect=AssertionError("must not call old provider"))
    new_client = MagicMock()
    openai = MagicMock(return_value=new_client)
    monkeypatch.setattr(recap, "_get_openai_client", old)
    monkeypatch.setattr(recap, "OpenAI", openai)
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "http://tinyasr:8000/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "test-asr-token")
    assert recap._get_transcription_client() is new_client
    assert recap._get_transcription_client() is new_client
    openai.assert_called_once_with(api_key="test-asr-token", base_url="http://tinyasr:8000/v1",
                                   timeout=recap.RECAP_LLM_TIMEOUT)
    old.assert_not_called()


@pytest.mark.parametrize("url,token", [("http://tinyasr:8000/v1", None), (None, "test-asr-token")])
def test_partial_configuration_fails_closed(monkeypatch, url, token):
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", url)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", token)
    old = MagicMock(side_effect=AssertionError("must not forward old key"))
    new = MagicMock(side_effect=AssertionError("must not open client"))
    monkeypatch.setattr(recap, "_get_openai_client", old)
    monkeypatch.setattr(recap, "OpenAI", new)
    with pytest.raises(RuntimeError, match="must be configured together"):
        recap._get_transcription_client()
    old.assert_not_called()
    new.assert_not_called()


@pytest.mark.parametrize("language", ["ru", None])
def test_voice_upload_uses_transcription_client(monkeypatch, tmp_path, language):
    path = tmp_path / "voice.ogg"
    path.write_bytes(b"audio")
    provider = MagicMock()
    def create(**kwargs):
        assert kwargs["model"] == "tinyasr"
        assert kwargs["file"].read() == b"audio"
        if language:
            assert kwargs["language"] == language
        else:
            assert "language" not in kwargs
        return SimpleNamespace(text="  Привет!  ")
    provider.audio.transcriptions.create.side_effect = create
    monkeypatch.setattr(recap, "_get_transcription_client", lambda: provider)
    monkeypatch.setattr(recap, "TRANSCRIPTION_MODEL", "tinyasr")
    monkeypatch.setattr(recap, "TRANSCRIPTION_LANGUAGE", language)
    assert recap._transcribe_audio_file(str(path)) == "Привет!"
