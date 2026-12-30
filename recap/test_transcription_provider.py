"""Regression tests for the optional dedicated transcription provider."""
import pathlib
import sys
import time
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import recap


@pytest.fixture(autouse=True)
def reset_transcription(monkeypatch):
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", None)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", None)
    monkeypatch.setattr(recap, "TRANSCRIPTION_MODEL", "tinyasr")
    monkeypatch.setattr(recap, "TRANSCRIPTION_LANGUAGE", None)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TIMEOUT", 240.0)
    monkeypatch.setattr(recap, "TRANSCRIPTION_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(recap, "time", SimpleNamespace(monotonic=time.monotonic, sleep=MagicMock()))


def test_default_provider_preserved(monkeypatch, tmp_path):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    provider = MagicMock()

    def create(**kwargs):
        assert kwargs["model"] == "tinyasr"
        assert kwargs["file"].read() == b"audio"
        assert kwargs["language"] == "ru"
        return SimpleNamespace(text="  Привет!  ")

    provider.audio.transcriptions.create.side_effect = create
    old = MagicMock(return_value=provider)
    monkeypatch.setattr(recap, "_get_openai_client", old)
    monkeypatch.setattr(recap, "TRANSCRIPTION_LANGUAGE", "ru")
    monkeypatch.setattr(recap.httpx, "post", MagicMock(side_effect=AssertionError("must use legacy SDK")))
    assert recap._transcribe_audio_file(str(audio)) == "Привет!"
    old.assert_called_once_with()


@pytest.mark.parametrize("url", [
    "https://asr.example/v1",
    "https://asr.example/v1/",
    "https://asr.example/v1/audio/transcriptions",
])
@pytest.mark.parametrize("filename,language", [("voice.ogg", None), ("video.mp4", "ru")])
def test_dedicated_provider_sends_multipart(monkeypatch, tmp_path, url, filename, language):
    audio = tmp_path / filename
    audio.write_bytes(b"audio\x00data")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", url)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "test-asr-token")
    monkeypatch.setattr(recap, "TRANSCRIPTION_LANGUAGE", language)
    old = MagicMock(side_effect=AssertionError("must not call old provider"))
    monkeypatch.setattr(recap, "_get_openai_client", old)

    requests = []

    def handle(request):
        requests.append(request)
        body = request.read()
        assert str(request.url) == "https://asr.example/v1/audio/transcriptions"
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer test-asr-token"
        assert int(request.headers["content-length"]) == len(body)
        assert "transfer-encoding" not in request.headers
        content_type = request.headers["content-type"]
        assert content_type.startswith("multipart/form-data;")
        message = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
        )
        fields = {part.get_param("name", header="content-disposition"): part
                  for part in message.iter_parts()}
        assert fields["model"].get_payload(decode=True) == b"tinyasr"
        assert fields["file"].get_filename() == filename
        assert fields["file"].get_payload(decode=True) == b"audio\x00data"
        if language:
            assert fields["language"].get_payload(decode=True) == language.encode()
        else:
            assert "language" not in fields
        return httpx.Response(200, json={"text": "  Привет!  "})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        assert recap._transcribe_audio_file(str(audio)) == "Привет!"
    assert len(requests) == 1
    old.assert_not_called()


@pytest.mark.parametrize("url,token", [("https://asr.example/v1", None), (None, "token")])
def test_partial_configuration_fails_closed(monkeypatch, tmp_path, url, token):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", url)
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", token)
    old = MagicMock(side_effect=AssertionError("must not forward old key"))
    post = MagicMock(side_effect=AssertionError("must not send request"))
    monkeypatch.setattr(recap, "_get_openai_client", old)
    monkeypatch.setattr(recap.httpx, "post", post)
    with pytest.raises(RuntimeError, match="must be configured together"):
        recap._transcribe_audio_file(str(audio))
    old.assert_not_called()
    post.assert_not_called()


@pytest.mark.parametrize("status", [400, 401, 403, 413, 415, 422])
def test_http_error_is_not_retried(monkeypatch, tmp_path, status):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "https://asr.example/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "token")
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json={"error": {"message": "error"}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        with pytest.raises(httpx.HTTPStatusError):
            recap._transcribe_audio_file(str(audio))
    assert len(calls) == 1


@pytest.mark.parametrize("failure", [408, 429, 500, 502, 503, 504,
                                      httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError])
def test_transient_failure_retries_with_fresh_file(monkeypatch, tmp_path, failure):
    audio = tmp_path / "video.mp4"
    payload = b"complete-audio\x00data"
    audio.write_bytes(payload)
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "https://asr.example/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "token")
    calls = []

    def handle(request):
        body = request.read()
        assert payload in body
        calls.append(body)
        if len(calls) == 1:
            if isinstance(failure, int):
                return httpx.Response(failure, headers={"Retry-After": "7"})
            raise failure("temporary error", request=request)
        return httpx.Response(200, json={"text": "recovered"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        assert recap._transcribe_audio_file(str(audio)) == "recovered"
    assert len(calls) == 2
    recap.time.sleep.assert_called_once_with(7.0 if isinstance(failure, int) else 5.0)


def test_attempts_exhausted(monkeypatch, tmp_path):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "https://asr.example/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "token")
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        with pytest.raises(httpx.HTTPStatusError):
            recap._transcribe_audio_file(str(audio))
    assert len(calls) == 3
    assert [c.args[0] for c in recap.time.sleep.call_args_list] == [5.0, 10.0]


def test_retry_after_beyond_deadline_is_not_ignored(monkeypatch, tmp_path):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "https://asr.example/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "token")
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "300"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        with pytest.raises(httpx.HTTPStatusError):
            recap._transcribe_audio_file(str(audio))
    assert len(calls) == 1
    recap.time.sleep.assert_not_called()


def test_empty_success_is_not_retried(monkeypatch, tmp_path):
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(recap, "TRANSCRIPTION_URL", "https://asr.example/v1")
    monkeypatch.setattr(recap, "TRANSCRIPTION_TOKEN", "token")
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"text": ""})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(recap.httpx, "post", http.post)
        assert recap._transcribe_audio_file(str(audio)) == ""
    assert len(calls) == 1
    recap.time.sleep.assert_not_called()
