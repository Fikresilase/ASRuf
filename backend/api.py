import hashlib
import html
import logging
import re
import threading
from minio.error import S3Error
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import access
from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from store import BUCKET, FINISHED, LANGUAGES, WEB, db, get, put, storage

MAX_WAITING = 5  # Unfinished recordings per API key.
MAX_WAITING_WEB = 50
MAX_DAILY_GB = 5  # Stored in the last 24 hours per API key.
MAX_DAILY_GB_WEB = 20
RETENTION_HOURS = 24  # Recordings sent through the API.


@asynccontextmanager
async def lifespan(app):
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id uuid PRIMARY KEY, name text NOT NULL, language text NOT NULL,
            status text DEFAULT 'Queued', created timestamptz DEFAULT now(),
            version int DEFAULT 0, cleaned boolean DEFAULT false)""")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS enhanced boolean DEFAULT false")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS fingerprint text")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS detected boolean DEFAULT false")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS owner text NOT NULL DEFAULT 'web'")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS error text")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS size bigint NOT NULL DEFAULT 0")
        conn.execute("""CREATE TABLE IF NOT EXISTS deleted (
            job uuid PRIMARY KEY, at timestamptz DEFAULT now())""")
        access.schema(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS jobs_audio ON jobs(fingerprint,language)")
        conn.execute("""CREATE TABLE IF NOT EXISTS translations (
            job uuid REFERENCES jobs(id) ON DELETE CASCADE, source int, target text,
            status text DEFAULT 'Queued', version int DEFAULT 0, refined boolean DEFAULT false,
            created timestamptz DEFAULT now(), PRIMARY KEY(job,source,target))""")
    client = storage()
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
    stop = threading.Event()
    threading.Thread(target=sweep, args=(stop,), daemon=True).start()
    yield
    stop.set()


def purge(uid):
    client = storage()
    for item in list(client.list_objects(BUCKET, prefix=f"{uid}/", recursive=True)):
        client.remove_object(BUCKET, item.object_name)


def erase(conn, uid, owner):
    """Delete a job now and its files right after commit. Return whether it existed."""
    if not conn.execute("DELETE FROM jobs WHERE id=%s AND owner=%s", (uid, owner)).rowcount:
        return False
    # A worker may still write files for this job. sweep() removes those later.
    conn.execute("INSERT INTO deleted(job) VALUES (%s) ON CONFLICT DO NOTHING", (uid,))
    return True


def clean():
    with db() as conn:
        for row in conn.execute("""SELECT id,owner FROM jobs WHERE owner<>%s
                AND created < now() - make_interval(hours => %s)""", (WEB, RETENTION_HOURS)).fetchall():
            erase(conn, row["id"], row["owner"])
        conn.execute("DELETE FROM sessions WHERE expires < now()")
    with db() as conn:
        gone = conn.execute("""SELECT job, at < now() - interval '1 day' AS old FROM deleted
            WHERE at < now() - interval '10 minutes'""").fetchall()
    for row in gone:
        purge(row["job"])
        if row["old"]:
            with db() as conn:
                conn.execute("DELETE FROM deleted WHERE job=%s", (row["job"],))


def sweep(stop):
    while not stop.wait(600):
        try:
            clean()
        except Exception:
            logging.exception("Cleanup failed, retrying in 10 minutes")


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
              redirect_slashes=False)
app.add_middleware(access.Gate)


def owner_of(request: Request):
    return request.state.owner


Owner = Annotated[str, Depends(owner_of)]


class Login(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=200)


@app.get("/session")
def session(request: Request):
    return {"signed": bool(access.session_owner(request.cookies.get(access.COOKIE)))}


@app.post("/session")
def sign_in(login: Login, request: Request, response: Response):
    token = access.sign_in(login.username, login.password)
    if not token:
        raise HTTPException(401, "Wrong username or password.")
    # The gateway marks requests that arrived over HTTPS.
    response.set_cookie(access.COOKIE, token, max_age=access.SESSION_HOURS * 3600, httponly=True,
                        samesite="strict", secure=request.headers.get("x-https") == "1")
    return {"signed": True}


@app.delete("/session")
def sign_out(request: Request, response: Response):
    access.sign_out(request.cookies.get(access.COOKIE) or "")
    response.delete_cookie(access.COOKIE, httponly=True, samesite="strict")
    return {"signed": False}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/jobs", status_code=202)
def upload(owner: Owner, file: UploadFile, language: Annotated[str, Form()] = "auto"):
    language = language or "auto"
    if language != "auto" and language not in LANGUAGES:
        raise HTTPException(422, "Choose a supported language.")
    if Path(file.filename or "").suffix.lower() not in {
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".m4a",
        ".aac",
        ".opus",
    }:
        raise HTTPException(415, "Unsupported audio format.")
    if not file.size or file.size > 90 * 1024**2:
        raise HTTPException(413, "Choose a nonempty recording up to 90 MB.")
    uid = uuid4()
    with db() as conn:
        check_queue(conn, owner)
        # Lets clean() remove the file if this process dies before the job is saved.
        conn.execute("INSERT INTO deleted(job) VALUES (%s)", (uid,))
    fingerprint = "audio-v5:" + hashlib.file_digest(file.file, "sha256").hexdigest()
    file.file.seek(0)
    storage().put_object(BUCKET, f"{uid}/original", file.file, file.size)
    try:
        row = enqueue(uid, owner, file.filename, language, fingerprint, file.size)
    except Exception:
        purge(uid)
        raise
    return public(row)


def public(row):
    return {key: value for key, value in row.items() if key not in ("fingerprint", "owner", "size")}


def check_queue(conn, owner):
    waiting, gigabytes = ((MAX_WAITING_WEB, MAX_DAILY_GB_WEB) if owner == WEB
                          else (MAX_WAITING, MAX_DAILY_GB))
    used = conn.execute("""SELECT count(*) FILTER (WHERE NOT status = ANY(%s)) AS n,
        coalesce(sum(size) FILTER (WHERE created > now() - interval '1 day'), 0) AS size
        FROM jobs WHERE owner=%s""", (list(FINISHED), owner)).fetchone()
    if used["n"] >= waiting:
        raise HTTPException(429, f"{waiting} recordings are still processing. Wait for one to finish.")
    if used["size"] >= gigabytes * 1024**3:
        raise HTTPException(429, f"The daily limit of {gigabytes} GB is used up. Try again tomorrow.")


def reserve(conn, owner):
    """Check the limits one request at a time, so parallel ones cannot pass them."""
    conn.execute("SELECT pg_advisory_xact_lock(17054, hashtext(%s))", (owner,))
    check_queue(conn, owner)


def enqueue(uid, owner, name, language, fingerprint, size):
    with db() as conn:
        reserve(conn, owner)
        conn.execute("DELETE FROM deleted WHERE job=%s", (uid,))
        row = conn.execute(
            """INSERT INTO jobs(id,name,language,fingerprint,owner,size)
            VALUES(%s,%s,%s,%s,%s,%s) RETURNING *""",
            (uid, name[:200], language, fingerprint, owner, size),
        ).fetchone()
        # PostgreSQL delivers this only after the job transaction commits.
        conn.execute("NOTIFY asruf_jobs")
        return row


@app.get("/jobs")
def jobs(owner: Owner):
    with db() as conn:
        return conn.execute("SELECT id,name,language,status,created,version,cleaned,enhanced,detected FROM jobs WHERE owner=%s ORDER BY created DESC", (owner,)).fetchall()


def find(conn, uid, owner):
    row = conn.execute("SELECT * FROM jobs WHERE id=%s AND owner=%s", (uid, owner)).fetchone()
    if not row:
        # Same answer whether it never existed or belongs to someone else.
        raise HTTPException(404, "Recording missing.")
    return row


@app.get("/jobs/{uid}")
def document(uid: UUID, owner: Owner):
    with db() as conn:
        row = public(find(conn, uid, owner))
    if row["status"] in ("Transcribing", "Proofreading"):
        try:
            row["preview"] = get(f"{uid}/preview")
        except S3Error as exc:
            if exc.code != "NoSuchKey":
                raise
    if row["status"] == "Ready":
        row["turns"] = [
            {key: turn[key] for key in ("start", "speaker", "html", "translations") if key in turn}
            for turn in get(f"{uid}/draft-{row['version']}")
        ]
    return row


class Choice(BaseModel):
    language: Literal[*LANGUAGES]


@app.put("/jobs/{uid}/language")
def choose_language(uid: UUID, choice: Choice, owner: Owner):
    """Resume a call whose language could not be detected reliably."""
    with db() as conn:
        find(conn, uid, owner)
        reserve(conn, owner)
        row = conn.execute("""UPDATE jobs SET language=%s, status='Queued'
            WHERE id=%s AND owner=%s AND status='Needs language' RETURNING *""",
            (choice.language, uid, owner)).fetchone()
        if not row:
            raise HTTPException(409, "This recording is not waiting for a language.")
        conn.execute("NOTIFY asruf_jobs")
        return public(row)


class Rename(BaseModel):
    name: str = Field(max_length=200)


@app.patch("/jobs/{uid}")
def rename(uid: UUID, change: Rename, owner: Owner):
    name = change.name.strip()
    if not name:
        raise HTTPException(422, "Enter a title.")
    with db() as conn:
        find(conn, uid, owner)
        conn.execute("UPDATE jobs SET name=%s WHERE id=%s AND owner=%s", (name, uid, owner))
    return {"name": name}


@app.delete("/jobs/{uid}", status_code=204)
def remove(uid: UUID, owner: Owner):
    with db() as conn:
        if not erase(conn, uid, owner):
            raise HTTPException(404, "Recording missing.")
    try:
        purge(uid)
    except Exception:
        logging.exception("Files of %s will be removed by the next cleanup", uid)


@app.get("/jobs/{uid}/audio")
def audio(uid: UUID, owner: Owner, enhanced: bool = False):
    with db() as conn:
        find(conn, uid, owner)
    track = "enhanced" if enhanced else "playback"
    response = storage().get_object(BUCKET, f"{uid}/{track}.mp3")

    def chunks():
        try:
            yield from response.stream(65536)
        finally:
            response.close()
            response.release_conn()

    return StreamingResponse(chunks(), media_type="audio/mpeg")


class Draft(BaseModel):
    version: int
    turns: list[dict] = Field(min_length=1, max_length=20000)


@app.put("/jobs/{uid}")
def save(uid: UUID, draft: Draft, owner: Owner):
    with db() as conn:
        find(conn, uid, owner)
        row = conn.execute(
            """UPDATE jobs SET version=version+1
            WHERE id=%s AND status='Ready' AND version=%s RETURNING version""",
            (uid, draft.version),
        ).fetchone()
        if not row:
            raise HTTPException(409, "Draft has changed in another window.")
        previous = get(f"{uid}/draft-{draft.version}")
        apply_edits(previous, draft.turns)
        put(f"{uid}/draft-{row['version']}", previous)
        return row


def apply_edits(previous, edits):
    if len(previous) != len(edits):
        raise HTTPException(422, "Missing turns.")
    for turn, edit in zip(previous, edits):
        if not isinstance(edit.get("speaker"), str) or not isinstance(
            edit.get("html"), str
        ):
            raise HTTPException(422, "Invalid edit.")
        translations = edit.get("translations", {})
        if not isinstance(translations, dict) or any(
            lang not in ("am", "en") or not isinstance(text, str)
            for lang, text in translations.items()
        ):
            raise HTTPException(422, "Invalid translation.")
        if translations:
            turn.setdefault("translations", {}).update(translations)
        turn.update(speaker=edit["speaker"][:80], html=edit["html"])


Target = Literal["am", "en"]


@app.post("/jobs/{uid}/translations/{target}")
def translation(uid: UUID, target: Target, source: int, owner: Owner, retry: bool = False):
    with db() as conn:
        job = find(conn, uid, owner)
        if job["status"] != "Ready" or job["version"] != source:
            raise HTTPException(409, "Original changed. Reload the transcript.")
        if job["language"] == target:
            return document(uid, owner)
        key = (uid, source, target)
        conn.execute("""INSERT INTO translations(job,source,target) VALUES (%s,%s,%s)
            ON CONFLICT DO NOTHING""", key)
        if retry:
            conn.execute("""UPDATE translations SET status='Queued'
                WHERE job=%s AND source=%s AND target=%s AND status='Failed'""", key)
        row = conn.execute("""SELECT status,version,refined FROM translations
            WHERE job=%s AND source=%s AND target=%s""", key).fetchone()
    if row["status"] == "Ready":
        row["turns"] = get(f"{uid}/translations/{source}/{target}/{row['version']}")
    return row


@app.put("/jobs/{uid}/translations/{target}")
def save_translation(uid: UUID, target: Target, source: int, draft: Draft, owner: Owner):
    with db() as conn:
        find(conn, uid, owner)
        row = conn.execute("""UPDATE translations SET version=version+1
            WHERE job=%s AND source=%s AND target=%s AND version=%s AND status='Ready'
            AND EXISTS (SELECT 1 FROM jobs WHERE id=%s AND version=%s)
            RETURNING version""", (uid, source, target, draft.version, uid, source)).fetchone()
        if not row:
            raise HTTPException(409, "Original or translation changed. Reload the transcript.")
        prefix = f"{uid}/translations/{source}/{target}"
        previous = get(f"{prefix}/{draft.version}")
        apply_edits(previous, draft.turns)
        put(f"{prefix}/{row['version']}", previous)
        return row


# Public API. The gate sets the owner from the X-API-Key header.
def plain(turns):
    return [{"start": turn["start"], "speaker": turn["speaker"],
             "text": html.unescape(re.sub(r"<[^>]+>", "", turn["html"]))} for turn in turns]


def result(row, translations=()):
    out = {key: row[key] for key in ("id", "name", "status", "language", "detected", "created")}
    if row["status"] == "Failed":
        out["error"] = row["error"] or "Processing failed."
    if row["status"] == "Ready":
        uid, source = row["id"], row["version"]
        out["segments"] = plain(get(f"{uid}/draft-{source}"))
        out["translations"] = {}
        for item in translations:
            entry = out["translations"][item["target"]] = {"status": item["status"]}
            if item["status"] == "Ready":
                entry["segments"] = plain(
                    get(f"{uid}/translations/{source}/{item['target']}/{item['version']}"))
    return out


@app.post("/v1/transcriptions", status_code=202)
def create_transcription(owner: Owner, file: UploadFile, language: Annotated[str, Form()] = "auto"):
    return result(upload(owner, file, language))


@app.get("/v1/transcriptions/{uid}")
def read_transcription(uid: UUID, owner: Owner):
    with db() as conn:
        row = find(conn, uid, owner)
        translations = conn.execute("""SELECT target,status,version FROM translations
            WHERE job=%s AND source=%s""", (uid, row["version"])).fetchall()
    return result(row, translations)


@app.put("/v1/transcriptions/{uid}/language")
def set_transcription_language(uid: UUID, choice: Choice, owner: Owner):
    return result(choose_language(uid, choice, owner))


@app.delete("/v1/transcriptions/{uid}", status_code=204)
def delete_transcription(uid: UUID, owner: Owner):
    remove(uid, owner)
