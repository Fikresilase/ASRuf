import os
import hashlib
from minio.error import S3Error
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from store import BUCKET, LANGUAGES, db, get, put, storage


@asynccontextmanager
async def lifespan(app):
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id uuid PRIMARY KEY, name text NOT NULL, language text NOT NULL,
            status text DEFAULT 'Queued', created timestamptz DEFAULT now(),
            version int DEFAULT 0, cleaned boolean DEFAULT false)""")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS enhanced boolean DEFAULT false")
        conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS fingerprint text")
        conn.execute("CREATE INDEX IF NOT EXISTS jobs_audio ON jobs(fingerprint,language)")
        conn.execute("""CREATE TABLE IF NOT EXISTS translations (
            job uuid REFERENCES jobs(id) ON DELETE CASCADE, source int, target text,
            status text DEFAULT 'Queued', version int DEFAULT 0, refined boolean DEFAULT false,
            created timestamptz DEFAULT now(), PRIMARY KEY(job,source,target))""")
    client = storage()
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("WEB_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/jobs", status_code=202)
def upload(language: Annotated[str, Form()], file: UploadFile):
    if language not in LANGUAGES:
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
    fingerprint = "audio-v5:" + hashlib.file_digest(file.file, "sha256").hexdigest()
    file.file.seek(0)
    storage().put_object(BUCKET, f"{uid}/original", file.file, file.size)
    with db() as conn:
        row = conn.execute(
            "INSERT INTO jobs(id,name,language,fingerprint) VALUES(%s,%s,%s,%s) RETURNING *",
            (uid, file.filename, language, fingerprint),
        ).fetchone()
        # PostgreSQL delivers this only after the job transaction commits.
        conn.execute("NOTIFY asruf_jobs")
        row.pop("fingerprint")
        return row


@app.get("/jobs")
def jobs():
    with db() as conn:
        return conn.execute("SELECT id,name,language,status,created,version,cleaned,enhanced FROM jobs ORDER BY created DESC").fetchall()


@app.get("/jobs/{uid}")
def document(uid: UUID):
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=%s", (uid,)).fetchone()
    if not row:
        raise HTTPException(404, "Recording missing.")
    row.pop("fingerprint", None)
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


@app.get("/jobs/{uid}/audio")
def audio(uid: UUID, enhanced: bool = False):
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
def save(uid: UUID, draft: Draft):
    with db() as conn:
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
def translation(uid: UUID, target: Target, source: int, retry: bool = False):
    with db() as conn:
        job = conn.execute("SELECT * FROM jobs WHERE id=%s", (uid,)).fetchone()
        if not job or job["status"] != "Ready" or job["version"] != source:
            raise HTTPException(409, "Original changed. Reload the transcript.")
        if job["language"] == target:
            return document(uid)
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
def save_translation(uid: UUID, target: Target, source: int, draft: Draft):
    with db() as conn:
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
