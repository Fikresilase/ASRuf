import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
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
    storage().put_object(BUCKET, f"{uid}/original", file.file, file.size)
    with db() as conn:
        return conn.execute(
            "INSERT INTO jobs(id,name,language) VALUES(%s,%s,%s) RETURNING *",
            (uid, file.filename, language),
        ).fetchone()


@app.get("/jobs")
def jobs():
    with db() as conn:
        return conn.execute("SELECT * FROM jobs ORDER BY created DESC").fetchall()


@app.get("/jobs/{uid}")
def document(uid: UUID):
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=%s", (uid,)).fetchone()
    if not row:
        raise HTTPException(404, "Recording missing.")
    if row["status"] == "Ready":
        row["turns"] = [
            {key: turn[key] for key in ("start", "speaker", "html")}
            for turn in get(f"{uid}/draft-{row['version']}")
        ]
    return row


@app.get("/jobs/{uid}/audio")
def audio(uid: UUID):
    response = storage().get_object(BUCKET, f"{uid}/playback.mp3")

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
        if len(previous) != len(draft.turns):
            raise HTTPException(422, "Missing turns.")
        for turn, edit in zip(previous, draft.turns):
            if not isinstance(edit.get("speaker"), str) or not isinstance(
                edit.get("html"), str
            ):
                raise HTTPException(422, "Invalid edit.")
            turn.update(speaker=edit["speaker"][:80], html=edit["html"])
        put(f"{uid}/draft-{row['version']}", previous)
        return row
