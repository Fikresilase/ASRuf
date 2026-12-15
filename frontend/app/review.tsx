import { useEffect, useRef, useState } from "react";
import { EditorContent, useEditor, type Editor } from "@tiptap/react";
import StarterKit from "@tiptap/starter-kit";
import WaveSurfer from "wavesurfer.js";
import {
  Play,
  Pause,
  Bold,
  Italic,
  Underline,
  List,
  Download,
} from "lucide-react";
import { api, request, type Job, type Turn } from "./api";

function Text({
  turn,
  focus,
  edit,
}: {
  turn: Turn;
  focus: (e: Editor) => void;
  edit: (html: string) => void;
}) {
  const editor = useEditor({
    immediatelyRender: false,
    extensions: [StarterKit.configure({ link: false })],
    content: turn.html,
    onFocus: ({ editor }) => focus(editor),
    onUpdate: ({ editor }) => edit(editor.getHTML()),
  });
  return <EditorContent editor={editor} />;
}
const stamp = (s: number) =>
  Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");

export default function Review({
  job,
  upload,
  filename,
  lock,
}: {
  job?: Job;
  upload?: string;
  filename?: string;
  lock: (dirty: boolean) => void;
}) {
  const ready = job?.status === "Ready";
  const stage = job?.status ?? "Uploading";
  const source =
    upload ||
    (job?.id === "example"
      ? "/example.mp3"
      : job && !["Queued", "Preparing audio", "Failed"].includes(stage)
        ? api + "/jobs/" + job.id + "/audio"
        : "");
  const [playing, play] = useState(false),
    [time, tick] = useState(0),
    [failed, fail] = useState(false);
  const container = useRef<HTMLDivElement>(null),
    wave = useRef<WaveSurfer | null>(null);
  useEffect(() => {
    if (!source) return;
    const player = WaveSurfer.create({
      container: container.current!,
      height: 34,
      barWidth: 2,
      barGap: 2,
      waveColor: "#9eb9b6",
      progressColor: "#007969",
      url: source,
    });
    if (upload)
      player.once("ready", () => {
        player.play().catch(() => play(false));
      });
    wave.current = player;
    player.on("play", () => play(true));
    player.on("pause", () => play(false));
    player.on("timeupdate", tick);
    player.on("error", () => fail(true));
    function keys(e: KeyboardEvent) {
      if (e.altKey && e.code === "Space") {
        e.preventDefault();
        player.playPause();
      }
    }
    window.addEventListener("keydown", keys);
    return () => {
      window.removeEventListener("keydown", keys);
      player.destroy();
    };
  }, [source, upload]);
  const name = job?.name ?? filename;
  return (
    <main className="review">
      <div className="row title">
        <h1 title={name}>{name}</h1>
      </div>
      {source && (
        <>
          {" "}
          {failed && <p role="alert">Audio unavailable</p>}
          <section className="controls">
            <button onClick={() => wave.current?.skip(-5)}>−5s</button>
            <button
              aria-label={playing ? "Pause" : "Play"}
              className="primary"
              onClick={() => wave.current?.playPause()}
            >
              {playing ? <Pause /> : <Play />}
            </button>
            <button onClick={() => wave.current?.skip(5)}>+5s</button>
            <span>{stamp(time)}</span>
            <div className="wave" ref={container} />
            <select
              aria-label="Speed"
              defaultValue="1"
              onChange={(e) => wave.current?.setPlaybackRate(+e.target.value)}
            >
              {[0.5, 0.75, 1, 1.25, 1.5, 2].map((n) => (
                <option value={n} key={n}>
                  {n}×
                </option>
              ))}
            </select>
          </section>
        </>
      )}
      {ready && job ? (
        <Translations job={job} lock={lock} wave={wave} time={time} />
      ) : (
        <section className="document processing" role="status">
          {stage === "Failed" ? (
            <p role="alert">
              Transcription failed. Start a new transcription to try again.
            </p>
          ) : (
            <>
              <div className="progress-label">
                <span aria-hidden="true" />
                {stage}…
              </div>
              <div aria-hidden="true" className="skeleton">
                {[0, 1, 2].map((i) => (
                  <div key={i}>
                    <i />
                    <i />
                    <i />
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      )}
    </main>
  );
}
type EditorProps = {
  job: Job;
  lock: (dirty: boolean) => void;
  wave: React.RefObject<WaveSurfer | null>;
  time: number;
};

type View = "original" | "en" | "am";

function Translations(props: EditorProps) {
  const [original, update] = useState(props.job);
  const [view, select] = useState<View>("original");
  const [translated, show] = useState<Job & { refined?: boolean }>();
  const [error, warn] = useState("");
  const [attempt, retry] = useState(0);
  const [dirty, editing] = useState(false);
  const sample = original.id === "example";
  const same = view === "original" || view === original.language;
  const path = "/" + original.id;
  const endpoint = same ? path : path + "/translations/" + view + "?source=" + original.version;
  useEffect(() => {
    if (same) return;
    if (sample) {
      const lines = [
        "ሰላም። ይህ የድጋፍ ማዕከል ነው። ዛሬ ስለ ስልክዎ እንዴት ልርዳዎት?",
        "ስልኬ ዛሬ ጠዋት መሥራት አቆመ። ቁጥሬ አምስት አራት ሦስት ሁለት አንድ ነው።",
      ];
      const turns = JSON.parse(sessionStorage.getItem(endpoint) || "null") ??
        original.turns.map((turn, i) => ({ ...turn, html: "<p>" + lines[i] + "</p>" }));
      show({ ...original, language: "am", turns });
      return;
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function load(restart = false) {
      try {
        const result = await request(endpoint + (restart ? "&retry=true" : ""), {
          method: "POST", signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (result.status === "Failed") throw Error("Translation failed.");
        if (result.status !== "Ready") {
          timer = setTimeout(load, 2000);
          return;
        }
        show({ ...original, ...result, language: view, name: original.name + "-" + view });
      } catch (e) {
        if (!controller.signal.aborted) warn(String(e));
      }
    }
    load(attempt > 0);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [endpoint, attempt, same, sample, original, view]);

  const job = same ? original : translated;
  return (
    <>
      <div className="languages" role="group" aria-label="Document language">
        {(["original", "en", "am"] as const).map((lang) => (
          <button key={lang} disabled={dirty} aria-pressed={view === lang}
            onClick={() => {
              if (view === lang) return;
              warn("");
              show(undefined);
              retry(0);
              select(lang);
            }}>
            {{ original: "Original", en: "English", am: "Amharic" }[lang]}
          </button>
        ))}
      </div>
      {job ? (
        <>
          {!same && translated?.refined === false && (
            <p role="status">Some passages use the NLLB draft. Gemma could not refine them.</p>
          )}
          <DocumentEditor {...props} key={same ? path : endpoint} job={job}
            endpoint={endpoint} onSaved={(next) => { if (same) update(next); }}
            lock={(value) => { editing(value); props.lock(value); }} />
        </>
      ) : (
        <section className="document processing" role="status">
          {error ? <div>{error}<button onClick={() => { warn(""); retry(attempt + 1); }}>Retry</button></div> :
            <div className="progress-label"><span aria-hidden="true" />Translating into {view === "am" ? "Amharic" : "English"}…</div>}
        </section>
      )}
    </>
  );
}

function DocumentEditor({
  job,
  lock,
  wave,
  time,
  endpoint,
  onSaved,
}: EditorProps & { endpoint: string; onSaved: (job: Job) => void }) {
  const [turns, set] = useState(job.turns),
    [editor, focus] = useState<Editor>(),
    [saved, status] = useState("Saved");
  const rename = useRef<HTMLDialogElement>(null);
  const [speaker, chooseSpeaker] = useState("");
  const [draft, setDraft] = useState("");
  const current = useRef(turns),
    persisted = useRef(turns),
    version = useRef(job.version),
    saving = useRef(false);
  async function save() {
    if (saving.current) return;
    saving.current = true;
    try {
      while (persisted.current !== current.current) {
        const snapshot = current.current;
        if (job.id === "example") {
          sessionStorage.setItem(endpoint === "/example" ? "example" : endpoint, JSON.stringify(snapshot));
          version.current++;
          persisted.current = snapshot;
          continue;
        }
        const result = await request(endpoint, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ version: version.current, turns: snapshot }),
        });
        version.current = result.version;
        persisted.current = snapshot;
      }
      onSaved({ ...job, version: version.current, turns: persisted.current });
      status("Saved");
      lock(false);
    } catch (e) {
      status(String(e));
    } finally {
      saving.current = false;
    }
  }
  useEffect(() => {
    if (turns === persisted.current) return;
    const timer = setTimeout(save, 800);
    function prevent(e: BeforeUnloadEvent) {
      if (current.current !== persisted.current) e.preventDefault();
    }
    window.addEventListener("beforeunload", prevent);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("beforeunload", prevent);
    };
  }, [turns]);
  function change(next: Turn[]) {
    lock(true);
    current.current = next;
    set(next);
    status("Saving…");
  }
  const active = turns.findLastIndex((t) => t.start <= time);
  async function download() {
    const { Document, Paragraph, TextRun, Packer } = await import("docx");
    const children = turns.flatMap((t) => {
      const dom = new DOMParser().parseFromString(t.html, "text/html");
      return [
        new Paragraph({
          children: [
            new TextRun({
              text: t.speaker + "   " + stamp(t.start),
              bold: true,
            }),
          ],
        }),
        ...Array.from(dom.querySelectorAll("p,h1,h2,h3,h4,h5,h6,pre"), (p) => {
          const walker = dom.createTreeWalker(p, NodeFilter.SHOW_TEXT),
            runs = [];
          while (walker.nextNode()) {
            const node = walker.currentNode,
              el = node.parentElement!;
            runs.push(
              new TextRun({
                text: node.textContent || "",
                bold: !!el.closest("strong,b"),
                italics: !!el.closest("em,i"),
                underline: el.closest("u") ? {} : undefined,
              }),
            );
          }
          return new Paragraph({
            children: runs,
            bidirectional: job.language === "ar",
            bullet: p.closest("li") ? { level: 0 } : undefined,
          });
        }),
      ];
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      await Packer.toBlob(new Document({ sections: [{ children }] })),
    );
    a.download = job.name + ".docx";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }
  return (
    <>
      <button
        className="export"
        aria-label="Download as Word"
        title="Download as Word"
        onClick={download}
      >
        <Download />
      </button>

      {saved !== "Saved" && saved !== "Saving…" && (
        <p role="alert">
          {saved}
          <button onClick={save}>Retry</button>
        </p>
      )}
      <dialog ref={rename} className="rename" aria-labelledby="rename-title">
        <form method="dialog" onSubmit={(event) => {
          const name = draft.trim();
          if (!name) return event.preventDefault();
          if (name !== speaker)
            change(turns.map((turn) =>
              turn.speaker === speaker ? { ...turn, speaker: name } : turn,
            ));
        }}>
          <h2 id="rename-title">Rename speaker</h2>
          <p>This updates every turn by this speaker in this call.</p>
          <label>
            Speaker name
            <input dir="auto" value={draft} required
              onChange={(event) => setDraft(event.target.value)}
              onFocus={(event) => event.target.select()} />
          </label>
          <div className="row">
            <button type="button" className="right" onClick={() => rename.current?.close()}>Cancel</button>
            <button className="primary" disabled={!draft.trim()}>Rename</button>
          </div>
        </form>
      </dialog>
      <section className="document">
        <div
          className="row tools"
          role="toolbar"
          aria-label="Text formatting"
          onMouseDown={(e) => e.preventDefault()}
        >
          <button
            aria-label="Bold"
            onClick={() => editor?.chain().focus().toggleBold().run()}
          >
            <Bold />
          </button>
          <button
            aria-label="Italic"
            onClick={() => editor?.chain().focus().toggleItalic().run()}
          >
            <Italic />
          </button>
          <button
            aria-label="Underline"
            onClick={() => editor?.chain().focus().toggleUnderline().run()}
          >
            <Underline />
          </button>
          <button
            aria-label="Bullets"
            onClick={() => editor?.chain().focus().toggleBulletList().run()}
          >
            <List />
          </button>
        </div>
        {job.id === "example" ? (
          <p className="notice">Scripted sample � Edits stay in this tab</p>
        ) : (
          !job.cleaned && (
            <p className="notice">
              Cleanup unavailable or incomplete. Check the recording.
            </p>
          )
        )}
        {turns.map((t, i) => (
          <article key={i} className={active === i ? "active" : ""}>
            <div className="row">
              <button
                onClick={() => {
                  wave.current?.setTime(t.start);
                  wave.current?.play();
                }}
              >
                {stamp(t.start)}
              </button>
              <button
                title="Rename speaker"
                onClick={() => {
                  chooseSpeaker(t.speaker);
                  setDraft(t.speaker);
                  rename.current?.showModal();
                }}
              >
                {t.speaker}
              </button>
            </div>
            <div dir={job.language === "ar" ? "rtl" : "auto"}>
              <Text
                turn={t}
                focus={focus}
                edit={(html) =>
                  change(
                    current.current.map((v, k) =>
                      i === k ? { ...v, html } : v,
                    ),
                  )
                }
              />
            </div>
          </article>
        ))}
      </section>
    </>
  );
}
