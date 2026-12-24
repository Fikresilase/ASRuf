import io
import wave

import api
import pytest
from fastapi.testclient import TestClient
from worker import guard


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setattr(api.access, "session_owner", lambda token: "web")
    monkeypatch.setattr(api.access, "key_owner", lambda key: None)
    return TestClient(api.app)


def test_recognition_batches():
    from worker import recognition_batches
    clips = [(i*320000, (i%10+1)*16000, "A") for i in range(67)]
    batches = list(recognition_batches(clips, [(320000, 325000)]))
    assert batches[0] == [0, 2, 3, 4, 5, 6]
    assert sorted(i for batch in batches for i in batch) == list(range(len(clips)))
    for batch in batches:
        assert len(batch) <= 6
        assert sum(clips[i][1] for i in batch) <= 32*16000


def test_proofreading_batches_and_preserves_fragments(monkeypatch):
    import worker
    from unittest.mock import Mock
    turns = [{"raw": "Hi"}] + [{"raw": f"This is call {n}"} for n in range(14)]
    monkeypatch.setenv("GEMMA_KEY", "test")
    monkeypatch.setattr(worker, "get", lambda _: turns)
    monkeypatch.setattr(worker, "put", Mock())
    monkeypatch.setattr(worker, "status", Mock())
    cleanup = Mock(side_effect=lambda batch, _: [s["original"]+"." for s in batch])
    monkeypatch.setattr(worker, "cleanup", cleanup)
    worker.proofread("job", "am")
    assert sorted(len(c.args[0]) for c in cleanup.call_args_list) == [2, 12]
    assert turns[0]["html"] == "<p>Hi</p>"
    assert turns[-1]["html"] == "<p>This is call 13.</p>"
    cleanup.side_effect = ValueError("malformed response")
    worker.proofread("job", "am")
    assert turns[-1]["html"] == "<p>This is call 13</p>"
    worker.status.assert_called_with("job", "Ready", False)


def test_cache_never_copies_manually_edited_versions(monkeypatch):
    import worker
    from unittest.mock import MagicMock
    conn, client = MagicMock(), MagicMock()
    monkeypatch.setattr(worker, "storage", lambda: client)
    conn.execute.return_value.fetchone.return_value = {"id": "old", "cleaned": True, "language": "am"}
    conn.execute.return_value.fetchall.return_value = [{"target": "en", "refined": True}]
    job = {"id": "new", "language": "am", "fingerprint": "audio-v2:123", "owner": "key"}
    assert worker.reuse(conn, job)
    assert [c.args[2].object_name for c in client.copy_object.call_args_list] == [
        "old/playback.mp3", "old/enhanced.mp3", "old/raw", "old/draft-0",
        "old/translations/0/en/0",
    ]
    query, values = conn.execute.call_args_list[0].args
    assert "owner=%s" in query and values[1] == "key"
    assert not worker.reuse(conn, {})


def test_progress_is_preview_only(monkeypatch):
    from uuid import uuid4
    from unittest.mock import MagicMock
    uid = uuid4()
    db = MagicMock()
    db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {
        "status": "Transcribing", "fingerprint": "internal"
    }
    monkeypatch.setattr(api, "db", db)
    preview = [{"speaker": "Speaker 1", "start": 0, "text": "Hello"}]
    monkeypatch.setattr(api, "get", lambda key: preview if key == f"{uid}/preview" else None)
    assert api.document(uid, "web") == {"status": "Transcribing", "preview": preview}


def test_memory_pressure_serializes_inference(monkeypatch):
    import store
    import subprocess
    from unittest.mock import MagicMock
    conn = MagicMock()
    monkeypatch.setattr(store, "db", lambda: conn)
    monkeypatch.setattr(subprocess, "run", MagicMock())
    for gib, lock in [(10, "pg_advisory_xact_lock"), (24, "pg_advisory_xact_lock_shared")]:
        monkeypatch.setattr(store, "available_gib", lambda: gib)
        store.inference("worker.py", "--recognize")
        conn.__enter__.return_value.execute.assert_called_with(f"SELECT {lock}(17053)")


def test_cuda_retry(monkeypatch):
    import worker
    from unittest.mock import Mock

    child = Mock()
    monkeypatch.setattr(worker, "inference", child)
    monkeypatch.setattr(worker, "run_job", Mock(side_effect=RuntimeError("CUDA out of memory")))
    with pytest.raises(SystemExit):
        worker.recognize("id", "am")
    child.assert_called_once_with("worker.py", "--recognize", "id", "am", "--cpu")
    child.reset_mock()
    worker.run_job.side_effect = RuntimeError("bad audio")
    with pytest.raises(RuntimeError):
        worker.recognize("id", "am")
    child.assert_not_called()


@pytest.mark.parametrize("change", ["Call 123.", "Call 124", "Call", ""])
def test_cleanup(change):
    assert guard("Call 123", change) == (change == "Call 123.")


def test_upload_notifies_worker(monkeypatch, web):
    import worker
    from unittest.mock import MagicMock, Mock

    db = MagicMock()
    conn = db.return_value.__enter__.return_value
    conn.execute.return_value.fetchone.return_value = {"fingerprint": "x", "n": 0, "size": 0}
    monkeypatch.setattr(api, "db", db)
    monkeypatch.setattr(api, "storage", MagicMock())
    response = web.post(
        "/jobs", files={"file": ("test.wav", b"x")}, data={"language": "am"}
    )
    assert response.is_success
    assert "INSERT INTO jobs" in conn.execute.call_args_list[-2].args[0]
    conn.execute.assert_called_with("NOTIFY asruf_jobs")

    conn.reset_mock()
    conn.execute.return_value.fetchone.side_effect = [None, {"id": "test", "language": "am"}]
    conn.notifies.return_value = iter(["notification"])
    monkeypatch.setattr(worker, "db", db)
    monkeypatch.setattr(worker, "warm", Mock())
    monkeypatch.setattr(worker, "trim_decoders", Mock())
    monkeypatch.setattr(worker, "status", Mock())
    monkeypatch.setattr(worker, "recognize", Mock(side_effect=SystemExit))
    with pytest.raises(SystemExit):
        worker.main()
    assert conn.execute.call_args_list[1].args == ("LISTEN asruf_jobs",)
    conn.notifies.assert_called_once_with(timeout=15, stop_after=1)
    worker.trim_decoders.assert_not_called()
    worker.recognize.assert_called_once_with("test", "am")


def test_language_is_optional(monkeypatch, web):
    from unittest.mock import MagicMock

    db = MagicMock()
    conn = db.return_value.__enter__.return_value
    conn.execute.return_value.fetchone.side_effect = lambda: {"fingerprint": "x", "n": 0, "size": 0}
    monkeypatch.setattr(api, "db", db)
    monkeypatch.setattr(api, "storage", MagicMock())
    client = web
    for data in ({}, {"language": ""}, {"language": "auto"}):
        assert client.post("/jobs", files={"file": ("a.wav", b"x")}, data=data).is_success
        assert conn.execute.call_args_list[-2].args[1][2] == "auto"
    path = "/jobs/00000000-0000-0000-0000-000000000000/language"
    assert client.put(path, json={"language": "om"}).json() == {"n": 0}
    assert client.put(path, json={"language": "auto"}).status_code == 422
    conn.execute.return_value.fetchone.side_effect = [{"id": "x"}, {"n": 0, "size": 0}, None, None]
    assert client.put(path, json={"language": "om"}).status_code == 409
    assert client.put(path, json={"language": "om"}).status_code == 404


def test_detection_updates_job_or_asks(monkeypatch):
    import identify
    import worker
    from unittest.mock import MagicMock, Mock

    conn = MagicMock()
    monkeypatch.setattr(worker, "db", conn)
    monkeypatch.setattr(worker, "status", Mock())
    monkeypatch.setattr(worker, "model_path", Mock())
    monkeypatch.setattr(identify, "identify", Mock(return_value="ti"))
    assert worker.detect_language("id", "wav", [(0, 1, "A")], "cpu") == "ti"
    conn.return_value.__enter__.return_value.execute.assert_called_once()
    for outcome in ({"return_value": None}, {"side_effect": OSError("missing model")}):
        monkeypatch.setattr(identify, "identify", Mock(**outcome))
        assert worker.detect_language("id", "wav", [(0, 1, "A")], "cpu") is None
        worker.status.assert_called_with("id", "Needs language")


def test_decoder_pressure(monkeypatch):
    import worker
    from unittest.mock import Mock

    monkeypatch.setattr(worker, "decoders", worker.OrderedDict())
    monkeypatch.setattr(worker, "build_decoder", Mock(side_effect=lambda _: object()))
    monkeypatch.setattr(worker, "release_unused", Mock())
    for lang in ("am", "ar", "om", "am"):
        worker.load_decoder(lang)
    assert worker.build_decoder.call_count == 3
    free = 20
    monkeypatch.setattr(worker, "decoder_headroom", lambda: free)
    worker.trim_decoders()
    worker.release_unused.assert_not_called()
    free = 5
    worker.release_unused.side_effect = lambda: None
    monkeypatch.setattr(worker, "decoder_headroom", lambda: 20 if len(worker.decoders) <= 2 else free)
    worker.trim_decoders()
    assert list(worker.decoders) == ["om", "am"]
    monkeypatch.setattr(worker, "decoder_headroom", lambda: free)
    worker.trim_decoders(keep="om")
    assert list(worker.decoders) == ["om"]
    worker.release_unused.reset_mock()
    worker.trim_decoders()
    worker.release_unused.assert_not_called()
    free = 2
    import sys
    torch = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(worker, "decoder_headroom", Mock(side_effect=[2, 5]))
    worker.trim_decoders()
    torch.cuda.empty_cache.assert_called_once()
    assert list(worker.decoders) == ["om"]
    monkeypatch.setattr(worker, "decoder_headroom", lambda: free)
    worker.trim_decoders()
    assert not worker.decoders


def test_bad_upload(web):
    client = web
    for name, lang, code in [("a.txt", "am", 415), ("a.wav", "xx", 422)]:
        response = client.post(
            "/jobs", files={"file": (name, b"x")}, data={"language": lang}
        )
        assert response.status_code == code


def test_recording_and_draft(web):
    """Run explicitly inside a disposable Compose API with no worker."""
    import os

    if not os.getenv("ASRUF_INTEGRATION"):
        pytest.skip("requires Compose")
    client = web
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


def test_isolation_limits_and_deletion():
    """Real database and storage. Run like the test above."""
    import os
    import access
    import worker

    if not os.getenv("ASRUF_INTEGRATION"):
        pytest.skip("requires Compose")
    with api.db() as conn:
        for name in ("one", "two"):
            conn.execute("DELETE FROM api_keys WHERE name=%s", (name,))
            conn.execute("INSERT INTO api_keys(name,digest) VALUES (%s,%s)",
                         (name, access.digest("asruf_" + name)))
        conn.execute("DELETE FROM web_login")
        conn.execute("INSERT INTO web_login(username,password) VALUES ('tester',%s)",
                     (access.hash_password("throwaway password"),))
    client = TestClient(api.app)
    one, two = {"X-API-Key": "asruf_one"}, {"X-API-Key": "asruf_two"}

    # Web login
    assert client.post("/session", json={"username": "tester", "password": "no"}).status_code == 401
    assert client.post("/session", json={"username": "x", "password": "throwaway password"}).status_code == 401
    answer = client.post("/session", json={"username": "tester", "password": "throwaway password"},
                         headers={"x-https": "1"})
    cookie = answer.headers["set-cookie"].lower()
    assert all(part in cookie for part in ("httponly", "secure", "samesite=strict"))
    session = {"cookie": answer.headers["set-cookie"].split(";")[0]}
    client.cookies.clear()
    assert client.get("/jobs", headers=session).status_code == 200
    with api.db() as conn:
        raw = session["cookie"].split("=", 1)[1]
        assert not conn.execute("SELECT 1 FROM sessions WHERE token=%s", (raw,)).fetchone()

    def send(key, data=b"same audio"):
        return client.post("/v1/transcriptions", headers=key, files={"file": ("a.wav", data)})

    # One key's recording is invisible to the other key and to the website.
    first = send(one).json()
    uid, path = first["id"], f"/v1/transcriptions/{first['id']}"
    assert first["status"] == "Queued" and first["language"] == "auto" and "owner" not in first
    assert client.get(path, headers=one).status_code == 200
    for method, body in (("GET", None), ("DELETE", None)):
        assert client.request(method, path, headers=two).status_code == 404
    assert client.put(path + "/language", json={"language": "am"}, headers=two).status_code == 404
    turns = {"version": 0, "turns": [{"start": 0, "speaker": "A", "html": "<p>x</p>"}]}
    for method, suffix, body in (("GET", "", None), ("GET", "/audio", None), ("PUT", "", turns),
                                 ("PUT", "/language", {"language": "am"}),
                                 ("POST", "/translations/en?source=0", None),
                                 ("PUT", "/translations/en?source=0", turns),
                                 ("PATCH", "", {"name": "stolen"}), ("DELETE", "", None)):
        assert client.request(method, f"/jobs/{uid}{suffix}", json=body, headers=session).status_code == 404, suffix
    assert uid not in client.get("/jobs", headers=session).text

    # The website can rename and delete its own recordings.
    with api.db() as conn:
        own = conn.execute("INSERT INTO jobs(id,name,language) VALUES (gen_random_uuid(),'old','am') "
                           "RETURNING id").fetchone()["id"]
    assert client.patch(f"/jobs/{own}", json={"name": "  "}, headers=session).status_code == 422
    assert client.patch(f"/jobs/{own}", json={"name": "x" * 201}, headers=session).status_code == 422
    assert client.patch(f"/jobs/{own}", json={"name": " New "}, headers=session).json() == {"name": "New"}
    assert client.get(f"/jobs/{own}", headers=session).json()["name"] == "New"
    api.put(f"{own}/raw", [])
    assert client.delete(f"/jobs/{own}", headers=session).status_code == 204
    assert client.get(f"/jobs/{own}", headers=session).status_code == 404
    assert not list(api.storage().list_objects(api.BUCKET, prefix=f"{own}/", recursive=True))

    # Results are reused inside one key's workspace only.
    for name in ("raw", "draft-0"):
        api.put(f"{uid}/{name}", [{"start": 0, "speaker": "A", "html": "<p>hi</p>", "raw": "hi"}])
    for name in ("playback.mp3", "enhanced.mp3"):
        api.storage().put_object(api.BUCKET, f"{uid}/{name}", io.BytesIO(b"x"), 1)
    with api.db() as conn:
        conn.execute("""UPDATE jobs SET status='Ready',enhanced=true,cleaned=true,language='am',
                     detected=true WHERE id=%s""", (uid,))
    assert client.get(path, headers=one).json()["segments"][0]["text"] == "hi"
    copies = [(two, False), (one, True)]
    for key, expected in copies:
        other = send(key).json()["id"]
        with api.db() as conn:
            conn.autocommit = True
            job = conn.execute("SELECT * FROM jobs WHERE id=%s", (other,)).fetchone()
            assert bool(worker.reuse(conn, job)) is expected
            conn.execute("UPDATE jobs SET status='Ready' WHERE id=%s", (other,))

    # Waiting limit, also when uploads arrive together.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        codes = sorted(r.status_code for r in pool.map(lambda n: send(two, b"%d" % n), range(8)))
    assert codes == [202] * 5 + [429] * 3
    # Jobs parked without a language cannot be used to get around it.
    with api.db() as conn:
        parked = conn.execute("""INSERT INTO jobs(id,name,language,status,owner)
            SELECT gen_random_uuid(),'p','auto','Needs language',id::text FROM api_keys
            WHERE name='two' RETURNING id""").fetchone()["id"]
    choose = f"/v1/transcriptions/{parked}/language"
    assert client.put(choose, json={"language": "am"}, headers=two).status_code == 429
    with api.db() as conn:
        conn.execute("UPDATE jobs SET size=%s WHERE id=%s", (6 * 1024**3, uid))
    assert "daily limit" in send(one).json()["detail"]

    # Deleting removes the files, including any a worker writes afterwards.
    files = lambda job: list(api.storage().list_objects(api.BUCKET, prefix=f"{job}/", recursive=True))
    assert files(uid)
    assert client.delete(path, headers=one).status_code == 204
    assert client.get(path, headers=one).status_code == 404 and not files(uid)
    api.put(f"{uid}/raw", [])
    with api.db() as conn:
        assert conn.execute("SELECT 1 FROM deleted WHERE job=%s", (uid,)).fetchone()
        conn.execute("UPDATE deleted SET at = now() - interval '11 minutes'")
        conn.execute("UPDATE jobs SET created = now() - interval '25 hours'")
        kept = conn.execute("INSERT INTO jobs(id,name,language,created) VALUES (gen_random_uuid(),'web','am',"
                            "now() - interval '9 days') RETURNING id").fetchone()["id"]
    api.clean()
    assert not files(uid)
    with api.db() as conn:
        assert [r["id"] for r in conn.execute("SELECT id FROM jobs").fetchall()] == [kept]
        conn.execute("DELETE FROM jobs")
        # Revoked keys and signed-out sessions stop working at once.
        conn.execute("UPDATE api_keys SET revoked=now() WHERE name='one'")
    assert send(one).status_code == 401
    assert client.delete("/session", headers=session).status_code == 200
    assert client.get("/jobs", headers=session).status_code == 401


def test_every_route_is_closed_without_credentials(monkeypatch):
    from unittest.mock import Mock

    # Any database access would mean the gate let a request through.
    monkeypatch.setattr(api, "db", Mock(side_effect=AssertionError))
    monkeypatch.setattr(api.access, "db", Mock(side_effect=AssertionError))
    client = TestClient(api.app)
    checked = 0
    for route in api.app.routes:
        path = route.path.replace("{uid}", "00000000-0000-0000-0000-000000000000").replace("{target}", "en")
        for method in route.methods:
            if route.path in ("/health", "/session"):
                continue
            assert client.request(method, path).status_code == 401, (method, path)
            checked += 1
    assert checked >= 12
    for path in ("/docs", "/openapi.json", "/redoc", "/jobsx", "/v1", "//jobs", "/JOBS"):
        assert client.get(path).status_code == 404


def test_credentials_open_only_their_own_side(monkeypatch):
    monkeypatch.setattr(api.access, "session_owner", lambda token: "web" if token == "good" else None)
    monkeypatch.setattr(api.access, "key_owner", lambda key: "k1" if key == "asruf_k" else None)
    client = TestClient(api.app)
    cookie, key = {"cookie": "asruf_session=good"}, {"x-api-key": "asruf_k"}
    uid = "00000000-0000-0000-0000-000000000000"
    assert client.get("/jobs", headers=key).status_code == 401
    assert client.get(f"/v1/transcriptions/{uid}", headers=cookie).status_code == 401
    assert client.get("/jobs", headers={"cookie": "asruf_session=bad"}).status_code == 401
    assert client.get("/jobs/not-a-uuid", headers=cookie).status_code == 422


def test_password_hashing():
    import access

    stored = access.hash_password("correct horse battery")
    assert "correct" not in stored and stored != access.hash_password("correct horse battery")
    assert access.verify("correct horse battery", stored)
    assert not access.verify("wrong", stored) and not access.verify("", access.UNUSABLE)


def test_api_result_is_plain_text(monkeypatch):
    monkeypatch.setattr(api, "get", lambda key: [
        {"start": 1, "speaker": "A", "html": "<p>Tom &amp; <b>Ann</b></p>", "raw": "internal"}])
    row = dict(id="x", name="a.wav", status="Ready", language="am", detected=True,
               created=None, version=0, owner="k1", fingerprint="f", error=None)
    out = api.result(row, [{"target": "en", "status": "Queued", "version": 0}])
    assert out["segments"] == [{"start": 1, "speaker": "A", "text": "Tom & Ann"}]
    assert out["translations"] == {"en": {"status": "Queued"}}
    assert not {"owner", "fingerprint"} & set(out)
    assert api.result({**row, "status": "Failed"})["error"] == "Processing failed."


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
