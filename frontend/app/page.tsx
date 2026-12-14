"use client";
import { useEffect, useState } from "react";
import {
  AudioLines,
  ArrowRight,
  UploadCloud,
  FileAudio,
  LogOut,
  ChevronRight,
} from "lucide-react";
import Review from "./review";
import { request, languages, sample, type Job } from "./api";

export default function Home() {
  const [signed, login] = useState(false),
    [rows, list] = useState<Job[]>([]),
    [doc, open] = useState<Job>();
  const [file, select] = useState<File>(),
    [online, connected] = useState<boolean>(),
    [lang, language] = useState("am"),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  useEffect(() => login(sessionStorage.getItem("demo") === "yes"), []);
  useEffect(() => {
    if (!signed || doc) return;
    let live = true;
    const refresh = () =>
      request("")
        .then((r) => {
          if (live) {
            list(r);
            connected(true);
          }
        })
        .catch(() => {
          if (live) connected(false);
        });
    refresh();
    const timer = setInterval(refresh, 3500);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [signed, doc]);
  async function submit() {
    if (!file) return;
    const data = new FormData();
    data.append("file", file);
    data.append("language", lang);
    wait(true);
    warn("");
    try {
      const row = await request("", { method: "POST", body: data });
      list((old) => [row, ...old.filter((r) => r.id !== row.id)]);
      select(undefined);
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <header>
        <div className="brand">
          <AudioLines size={30} />
          ASRuf
        </div>
        <span className="divider" />
        Call transcription
        {signed && !doc && (
          <button
            className="right"
            onClick={() => {
              sessionStorage.removeItem("demo");
              login(false);
              list([]);
              select(undefined);
            }}
          >
            Sign out <LogOut />
          </button>
        )}
      </header>
      {!signed ? (
        <main className="login">
          <div className="signal">
            {Array.from({ length: 86 }, (_, i) => (
              <i
                key={i}
                style={{
                  height:
                    Math.round(
                      7 +
                        Math.abs(Math.sin(i * 0.23) * Math.cos(i * 0.93)) *
                          Math.sin((i / 86) * Math.PI) *
                          108,
                    ) + "%",
                }}
              />
            ))}
          </div>
          <small>TRANSCRIPTION WORKSPACE</small>
          <h1>Welcome to ASRuf</h1>
          <p>
            Turn call recordings into editable transcripts in five languages.
          </p>
          <button
            className="primary"
            onClick={() => {
              sessionStorage.setItem("demo", "yes");
              login(true);
            }}
          >
            Continue as demo transcriber <ArrowRight />
          </button>
        </main>
      ) : doc ? (
        <Review job={doc} back={() => open(undefined)} />
      ) : (
        <main>
          <small>WORKSPACE</small>
          <h1>New transcription</h1>
          <section>
            <label
              className="drop"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                select(e.dataTransfer.files[0]);
              }}
            >
              <input
                key={file?.name}
                type="file"
                accept=".wav,.mp3,.m4a,.ogg,.flac,.aac,.opus"
                onChange={(e) => select(e.target.files?.[0])}
              />
              {file ? <FileAudio /> : <UploadCloud />}
              <b>{file?.name || "Drop a recording here or browse files"}</b>
              <span>
                {file
                  ? "Choose another file"
                  : "WAV, MP3, M4A, OGG, FLAC, AAC or OPUS · Up to 90 MB"}
              </span>
            </label>
            <div className="row">
              <label>
                Spoken language{" "}
                <select value={lang} onChange={(e) => language(e.target.value)}>
                  {Object.entries(languages).map(([id, l]) => (
                    <option key={id} value={id}>
                      {l}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="primary right"
                disabled={!file || busy || !online}
                onClick={submit}
              >
                {busy ? "Uploading…" : "Transcribe"}
                <ArrowRight />
              </button>
            </div>
          </section>
          {online === false && (
            <p role="status">
              The private transcription server is offline. You can still review
              the sample call.
            </p>
          )}
          {error && (
            <p role="alert">
              {error} <button onClick={() => warn("")}>Dismiss</button>
            </p>
          )}
          <h2>Recordings</h2>
          <button className="record" onClick={() => open(sample())}>
            <FileAudio />
            <b>Sample call</b>
            <span>Two speakers · 0:12</span>
            <strong className="right">Try editor</strong>
            <ChevronRight />
          </button>
          {rows.map((r) => (
            <button
              className="record"
              key={r.id}
              disabled={r.status !== "Ready"}
              onClick={() =>
                request("/" + r.id)
                  .then(open)
                  .catch((e) => warn(String(e)))
              }
            >
              <FileAudio />
              <b>{r.name}</b>
              <span>
                {r.language === "en" ? "English" : languages[r.language]}
              </span>
              <strong className="right">{r.status}</strong>
              {r.status === "Ready" && <ChevronRight />}
            </button>
          ))}
        </main>
      )}
    </>
  );
}
