"use client";
import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import {
  AudioLines,
  ArrowRight,
  UploadCloud,
  FileAudio,
  LogOut,
  PanelLeft,
  Plus,
  X,
} from "lucide-react";
import Review from "./review";
import { appHost, request, session, languages, sample, type Job } from "./api";

export default function Home() {
  const path = usePathname();
  const [drawer, toggle] = useState(false);
  const [compact, collapse] = useState(false);
  const sidebarLabel = compact ? "Expand sidebar" : "Collapse sidebar";
  useEffect(() => {
    collapse(localStorage.getItem("asruf.compact") === "true");
  }, []);
  const [dirty, lock] = useState(false);
  const [loading, fetching] = useState(false);
  const [preview, setPreview] = useState("");
  const [uploadId, setUploadId] = useState<string>();
  // Undefined until the server says whether this browser is signed in.
  const [signed, login] = useState<boolean>(),
    [rows, list] = useState<Job[]>([]),
    [doc, open] = useState<Job>();
  const [file, setFile] = useState<File>(),
    [online, connected] = useState<boolean>(),
    [lang, language] = useState("auto"),
    [busy, wait] = useState(false),
    [error, warn] = useState(""),
    [asking, ask] = useState(false);
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function select(next?: File) {
    setFile(next);
    language("auto");
  }
  const blocked = dirty || loading || busy;
  function navigate(id?: string) {
    if (blocked) return;
    setUploadId(undefined);
    warn("");
    select(undefined);
    toggle(false);
    const url = id ? "/t/" + encodeURIComponent(id) : "/";
    if (location.pathname !== url) history.pushState(null, "", url);
  }
  useEffect(() => {
    if (!signed || dirty) return;
    const id = path.match(/^\/t\/([\w-]+)\/?$/)?.[1];
    if (id && id === doc?.id) return;
    if (uploadId && uploadId !== id) {
      setUploadId(undefined);
      select(undefined);
    }
    if (id) select(undefined);
    toggle(false);
    warn("");
    window.scrollTo(0, 0);
    if (!id || id === "example") {
      open(id ? sample() : undefined);
      fetching(false);
      return;
    }
    const controller = new AbortController();
    fetching(true);
    open(undefined);
    request("/" + id, { signal: controller.signal })
      .then((job: Job) => {
        if (controller.signal.aborted) return;

        open(job);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          warn(
            "This transcript is unavailable. Choose another from the sidebar.",
          );
      })
      .finally(() => {
        if (!controller.signal.aborted) fetching(false);
      });
    return () => controller.abort();
  }, [path, signed, dirty]);
  useEffect(() => {
    if (!doc || doc.status === "Ready" || doc.status === "Failed" || doc.status === "Needs language") return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      request("/" + doc.id, { signal: controller.signal })
        .then((job) => {
          if (!controller.signal.aborted) {
            open(job);
            warn("");
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            warn("Connection lost. Retrying…");
            open({ ...doc });
          }
        });
    }, 2000);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [doc]);
  useEffect(() => {
    const local = ["localhost", "127.0.0.1"].includes(location.hostname);
    if (appHost && !local && location.hostname !== appHost) {
      location.replace("https://" + appHost + location.pathname + location.search + location.hash);
      return;
    }
    session()
      .then(login)
      .catch(() => {
        login(false);
        warn("Cannot reach the server. Try again shortly.");
      });
  }, []);
  useEffect(() => {
    const expired = () => {
      // Keep unsaved edits on screen instead of replacing them with the login.
      if (dirty) warn("Your session expired. Copy your unsaved edits, then reload to sign in.");
      else leave();
    };
    window.addEventListener("signed-out", expired);
    return () => window.removeEventListener("signed-out", expired);
  }, [dirty]);
  function leave() {
    open(undefined);
    setUploadId(undefined);
    ask(false);
    login(false);
    list([]);
    toggle(false);
    select(undefined);
    warn("");
  }
  async function enter(form: FormData) {
    wait(true);
    warn("");
    try {
      login(await session("POST", Object.fromEntries(form)));
    } catch (e) {
      warn(e instanceof Error ? e.message : String(e));
    } finally {
      wait(false);
    }
  }
  useEffect(() => {
    if (!signed) return;
    let live = true;
    const refresh = () =>
      request("")
        .then((r) => {
          if (live) {
            list(r);
            const current = r.find((item: Job) => item.id === doc?.id);
            if (current?.enhanced && !doc?.enhanced) {
              open(prev => prev && prev.id === current.id ? { ...prev, enhanced: true } : prev);
            }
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
  }, [signed, doc?.id, doc?.enhanced]);
  async function submit() {
    if (!file) return;
    const data = new FormData();
    data.append("file", file);
    data.append("language", lang);
    window.scrollTo(0, 0);
    wait(true);
    warn("");
    try {
      const row = await request("", { method: "POST", body: data });
      list((old) => [row, ...old.filter((r) => r.id !== row.id)]);
      setUploadId(row.id);
      open(row);
      history.pushState(null, "", "/t/" + row.id);
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <div className={signed ? (compact ? "shell compact" : "shell") : ""}>
      {signed && (
        <>
          {drawer && (
            <button
              className="shade"
              aria-label="Close sidebar"
              onClick={() => toggle(false)}
            />
          )}
          <aside id="sidebar" className={drawer ? "shown" : ""}>
            <button
              className="new"
              aria-label="New transcription"
              title="New transcription"
              disabled={blocked}
              onClick={() => navigate()}
            >
              <Plus />
              <span>New transcription</span>
            </button>
            <nav aria-label="Transcription history">
              <h2>History</h2>
              {rows.map((r) => (
                <button
                  className="entry"
                  key={r.id}
                  title={r.name}
                  aria-current={doc?.id === r.id ? "page" : undefined}
                  disabled={blocked}
                  onClick={() => navigate(r.id)}
                >
                  <span>{r.name}</span>
                  {r.status !== "Ready" && <small>{r.status}</small>}
                </button>
              ))}
              <button
                className="entry"
                disabled={blocked}
                aria-current={doc?.id === "example" ? "page" : undefined}
                onClick={() => navigate("example")}
              >
                <FileAudio />
                Sample call
              </button>
            </nav>
            <button
              aria-label="Sign out"
              title="Sign out"
              disabled={blocked}
              onClick={() => {
                session("DELETE")
                  .then(() => {
                    history.replaceState(null, "", "/");
                    leave();
                  })
                  .catch(() => warn("Could not sign out. Try again."));
              }}
            >
              <LogOut />
              <span>Sign out</span>
            </button>
          </aside>
        </>
      )}
      <header>
        {signed && (
          <button
            className="menu"
            aria-label="Open sidebar"
            aria-expanded={drawer}
            onClick={() => toggle(true)}
          >
            <PanelLeft />
          </button>
        )}
        <div className="brand">
          <AudioLines size={26} />
          ASRuf
        </div>
        {signed && (
          <button
            className="sidebar-toggle"
            title={sidebarLabel}
            aria-label={sidebarLabel}
            aria-controls="sidebar"
            aria-expanded={!compact}
            onClick={() => {
              localStorage.setItem("asruf.compact", String(!compact));
              collapse(!compact);
            }}
          >
            <PanelLeft />
          </button>
        )}
      </header>
      {error && !asking && (
        <p role="alert">
          {error} <button onClick={() => warn("")}>Dismiss</button>
        </p>
      )}
      {signed === undefined ? (
        <main role="status">Loading…</main>
      ) : !signed ? (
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
          <button className="primary" aria-haspopup="dialog" onClick={() => ask(true)}>
            Log in <ArrowRight />
          </button>
          {asking && (
            <dialog
              className="modal"
              aria-labelledby="signin-title"
              ref={(d) => {
                if (d && !d.open) {
                  d.showModal();
                  d.querySelector("input")?.focus();
                }
              }}
              onClose={() => {
                ask(false);
                warn("");
              }}
              // Only the backdrop: clicks inside land on the form, which fills the dialog.
              onClick={(e) => e.target === e.currentTarget && e.currentTarget.close()}
            >
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  enter(new FormData(e.currentTarget));
                }}
              >
                <button
                  type="button"
                  className="close"
                  aria-label="Close"
                  onClick={(e) => e.currentTarget.closest("dialog")?.close()}
                >
                  <X />
                </button>
                <AudioLines size={30} />
                <h2 id="signin-title">Sign in to ASRuf</h2>
                <label>
                  Username
                  <input name="username" autoComplete="username" required maxLength={200} />
                </label>
                <label>
                  Password
                  <input name="password" type="password" autoComplete="current-password" required maxLength={200} />
                </label>
                {error && <p role="alert">{error}</p>}
                <button className="primary" disabled={busy}>
                  {busy ? "Signing in…" : "Sign in"} <ArrowRight />
                </button>
              </form>
            </dialog>
          )}
        </main>
      ) : loading ? (
        <main role="status">Opening transcript…</main>
      ) : doc || busy ? (
        <Review
          key={busy || uploadId === doc?.id ? preview : doc?.id}
          job={doc}
          lock={lock}
          update={open}
          upload={busy || uploadId === doc?.id ? preview : undefined}
          filename={file?.name}
        />
      ) : (
        <main>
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
            {preview && (
              <audio
                key={preview}
                aria-label="Preview recording"
                controls
                preload="metadata"
                src={preview}
              />
            )}
            <div className="row">
              <label>
                Spoken language{" "}
                <select disabled={!file} value={lang} onChange={(e) => language(e.target.value)}>
                  <option value="auto">Auto-detect</option>
                  {Object.entries(languages).map(([id, l]) => (
                    <option key={id} value={id}>
                      {l}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="primary right"
                disabled={!file || !preview || busy || !online}
                onClick={submit}
              >
                {busy ? "Uploading…" : "Transcribe"}
                <ArrowRight />
              </button>
            </div>
          </section>
          {online === false && (
            <p role="status">
              Cannot reach the server. Retrying automatically.
            </p>
          )}
        </main>
      )}
    </div>
  );
}
