import io
import wave

import api
import pytest
from fastapi.testclient import TestClient
from worker import guard


def test_cuda_retry(monkeypatch):
    import subprocess
    import worker
    from unittest.mock import Mock

    run = Mock(side_effect=[subprocess.CalledProcessError(worker.CUDA_FAILURE, "asr"), None])
    monkeypatch.setattr(worker, "inference", run)
    worker.recognize("id", "am")
    assert run.call_count == 2
    run.assert_called_with("worker.py", "--recognize", "id", "am", "--cpu")
    run.reset_mock()
    run.side_effect = subprocess.CalledProcessError(1, "asr")
    with pytest.raises(subprocess.CalledProcessError):
        worker.recognize("id", "am")
    assert run.call_count == 1


@pytest.mark.parametrize("change", ["Call 123.", "Call 124", "Call", ""])
def test_cleanup(change):
    assert guard("Call 123", change) == (change == "Call 123.")


def test_bad_upload():
    client = TestClient(api.app)
    for name, lang, code in [("a.txt", "am", 415), ("a.wav", "xx", 422)]:
        response = client.post(
            "/jobs", files={"file": (name, b"x")}, data={"language": lang}
        )
        assert response.status_code == code


def test_recording_and_draft():
    """Run explicitly inside a disposable Compose API with no worker."""
    import os

    if not os.getenv("ASRUF_INTEGRATION"):
        pytest.skip("requires Compose")
    client = TestClient(api.app)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(32000))
    result = client.post(
        "/jobs",
        files={"file": ("test.wav", buffer.getvalue())},
        data={"language": "am"},
    )
    assert result.status_code == 202
    uid = result.json()["id"]
    path = f"/jobs/{uid}"
    try:
        assert client.get(path).json()["status"] == "Queued"
        turn = {
            "start": 0,
            "speaker": "Speaker 1",
            "raw": "test",
            "html": "<p>test</p>",
        }
        api.put(f"{uid}/draft-0", [turn])
        with api.db() as conn:
            conn.execute("UPDATE jobs SET status='Ready' WHERE id=%s", (uid,))
        edit = {
            "version": 0,
            "turns": [dict(turn, raw="changed", html="<p>edited</p>")],
        }
        assert client.put(path, json=edit).json()["version"] == 1
        assert client.put(path, json=edit).status_code == 409
        assert client.get(path).json()["turns"] == [
            {"start": 0, "speaker": "Speaker 1", "html": "<p>edited</p>"}
        ]
        assert api.get(f"{uid}/draft-1")[0]["raw"] == "test"
    finally:
        with api.db() as conn:
            conn.execute("DELETE FROM jobs WHERE id=%s", (uid,))
        for name in ["original", "draft-0", "draft-1"]:
            api.storage().remove_object(api.BUCKET, f"{uid}/{name}")


def test_translation_order_and_limits():
    from translation import validate, chunks

    batch = [{"id": 3}, {"id": 4}]
    out = [{"id": 4, "text": "second"}, {"id": 3, "text": "first"}]
    assert validate(batch, out) == ["first", "second"]
    for invalid in [out[:1], [out[0], out[0]], [{"id": 3, "text": ""}, out[0]]]:
        with pytest.raises((ValueError, KeyError)):
            validate(batch, invalid)
    text = "word. " * 240 + "x" * 920
    parts = list(chunks(text, type('Tokenizer', (), {'encode': staticmethod(list)})))
    assert all(len(part) <= 400 for part in parts)
    assert "".join(parts).replace(" ", "") == text.replace(" ", "")


def test_multilingual_edits_preserve_audio_alignment():
    turns = [dict(start=4, speaker="A", html="original", translations={"en": "saved"})]
    api.apply_edits(turns, [dict(start=9, speaker="B", html="fixed", translations={"am": "edit"})])
    assert turns == [dict(start=4, speaker="B", html="fixed", translations={"en": "saved", "am": "edit"})]
    with pytest.raises(api.HTTPException):
        api.apply_edits(turns, [dict(speaker="B", html="fixed", translations={"en": 42})])


def test_language_routing_and_protected_text(monkeypatch):
    import translation as tr
    from unittest.mock import Mock

    detector = Mock()
    detector.predict.return_value = (["__label__eng_Latn"], [0.99])
    example = "Visit ArabicWithAmina.com for courses on how to learn Arabic."
    assert tr.detect(example, "ar", detector) == "en"
    assert tr.detect("\u0625\u0644\u0649", "en", detector) == "ar"
    detector.predict.return_value = (["__label__tir_Ethi"], [0.91])
    assert tr.detect("\u1260\u1230\u120b\u121d", "am", detector) == "ti"
    detector.predict.return_value = (["__label__som_Latn"], [0.31])
    assert tr.detect("OK", "om", detector) == "om"
    item = {"id": 20, "source": "en", "original": example}
    assert tr.drafts([item], "en", None, None) is None
    assert tr.postedit([item], "en", []) == ({20: example}, True)

    def translate(batch, tokenizer, model, target):
        assert tokenizer.src_lang == "eng_Latn"
        for part in batch:
            part["draft"] = "translated"

    monkeypatch.setattr(tr, "translate_batch", translate)
    tr.drafts([item], "am", Mock(), Mock())
    assert item["draft"] == "translated ArabicWithAmina.com translated"
    with pytest.raises(ValueError):
        tr.validate([item], [{"id": 20, "text": "com"}])
    editor = Mock(side_effect=[ValueError(), ["corrected ArabicWithAmina.com"]])
    monkeypatch.setattr(tr, "refine", editor)
    assert tr.postedit([item], "am", []) == ({20: "corrected ArabicWithAmina.com"}, True)


def test_inference_lock_and_child_exit(monkeypatch):
    import store
    from unittest.mock import MagicMock
    import subprocess
    conn = MagicMock()
    monkeypatch.setattr(store, "db", lambda: conn)
    monkeypatch.setattr(store, "available_gib", lambda: 16)
    child = MagicMock(side_effect=subprocess.CalledProcessError(1, "child"))
    monkeypatch.setattr(subprocess, "run", child)
    with pytest.raises(subprocess.CalledProcessError):
        store.inference("worker.py", "--recognize")
    conn.__enter__.return_value.execute.assert_called_once()
    conn.__exit__.assert_called_once()
