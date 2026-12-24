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
import { api, languages, request, type Job, type Turn } from "./api";

function Text({
  html,
  focus,
  edit,
}: {
  html: string;
  focus: (e: Editor) => void;
  edit: (html: string) => void;
}) {
  const editor = useEditor({
    immediatelyRender: false,
    extensions: [StarterKit.configure({ link: false })],
    content: html,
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
  update,
}: {
  job?: Job;
  upload?: string;
  filename?: string;
  lock: (dirty: boolean) => void;
  update: (job: Job) => void;
}) {
  const ready = job?.status === "Ready";
  const stage = job?.status ?? "Uploading";
  const [enhanced, setEnhanced] = useState(false);
  const position = useRef({ time: 0, rate: 1, playing: false });
  const source =
    (enhanced && job?.enhanced && api + "/jobs/" + job.id + "/audio?enhanced=true") ||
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
    fail(false);
    player.once("ready", () => {
      const saved = position.current;
      player.setTime(saved.time);
      player.setPlaybackRate(saved.rate);
      if (saved.playing || (upload && !saved.time))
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
      position.current = { time: player.getCurrentTime(), rate: player.getPlaybackRate(), playing: player.isPlaying() };
      window.removeEventListener("keydown", keys);
      player.destroy();
    };
  }, [source, upload]);
  const name = job?.name ?? filename;
  const [problem, report] = useState("");
  async function choose(language: string) {
    report("");
    try {
      update(await request("/" + job!.id + "/language", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language }),
      }));
    } catch (e) {
      report(String(e));
    }
  }
  return (
    <main className="review">
      <div className="row title">
        <h1 title={name}>{name}</h1>
        {job?.detected && <span>Detected language: {names[job.language]}</span>}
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
            {job?.enhanced && (
              <select aria-label="Audio version" value={enhanced ? "enhanced" : "original"}
                onChange={e => setEnhanced(e.target.value === "enhanced")}>
                <option value="original">Original</option>
                <option value="enhanced">Enhanced</option>
              </select>
            )}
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
        <DocumentEditor job={job} lock={lock} wave={wave} time={time} playing={playing} />
      ) : (
        <section className="document processing" role="status">
          {stage === "Failed" ? (
            <p role="alert">
              Transcription failed. Start a new transcription to try again.
            </p>
          ) : stage === "Needs language" ? (
            <label>
              We could not identify the language reliably. Choose it to continue.{" "}
              <select value="" onChange={(e) => choose(e.target.value)}>
                <option value="" disabled>Choose language</option>
                {Object.entries(languages).map(([id, label]) => (
                  <option key={id} value={id}>{label}</option>
                ))}
              </select>
              {problem && <p role="alert">{problem}</p>}
            </label>
          ) : (
            <>
              <div className="progress-label">
                <span aria-hidden="true" />
                {stage}…
              </div>
              {job?.preview?.length ? (
                <div aria-label="Preliminary transcript">
                  {job.preview.map((turn, index) => (
                    <section key={index}>
                      <button onClick={() => wave.current?.setTime(turn.start)}>
                        {stamp(turn.start)} · {turn.speaker}
                      </button>
                      <p dir="auto">{turn.text}</p>
                    </section>
                  ))}
                </div>
              ) : <div aria-hidden="true" className="skeleton">
                {[0, 1, 2].map((i) => (
                  <div key={i}>
                    <i />
                    <i />
                    <i />
                  </div>
                ))}
              </div>}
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
  playing: boolean;
};

const names = { ...languages, en: "English", auto: "Auto-detect" };
const targets = ["am", "en"] as const;
type Target = typeof targets[number];
type Translation = { turns: Turn[]; refined: boolean };

function DocumentEditor({ job, lock, wave, time, playing }: EditorProps) {
  const [source, revision] = useState(job.version);
  const [results, receive] = useState<Partial<Record<Target, Translation>>>({});
  const [failed, fail] = useState<Partial<Record<Target, boolean>>>({});
  const [attempt, retry] = useState(0);
  const needed = targets.filter((lang) => lang !== job.language);
  const order = [job.language, ...needed];

  useEffect(() => {
    const controller = new AbortController();
    const timers: ReturnType<typeof setTimeout>[] = [];
    async function load(lang: Target, restart = false) {
      if (job.language === lang || results[lang] ||
          job.turns.every((t) => t.translations?.[lang] !== undefined)) return;
      if (job.id === "example") {
        const lines = [
        "ሰላም። ይህ የድጋፍ ማዕከል ነው። ዛሬ ስለ ስልክዎ እንዴት ልርዳዎት?",
        "ስልኬ ዛሬ ጠዋት መሥራት አቆመ። ቁጥሬ አምስት አራት ሦስት ሁለት አንድ ነው።",
      ];
        const turns = JSON.parse(sessionStorage.getItem("/example/translations/am?source=0") || "null") ??
          job.turns.map((turn, i) => ({ ...turn, html: "<p>" + lines[i] + "</p>" }));
        receive((old) => ({ ...old, am: { turns, refined: true } }));
        return;
      }
      try {
        const path = "/" + job.id + "/translations/" + lang + "?source=" + source;
        const result = await request(path + (restart ? "&retry=true" : ""), {
          method: "POST", signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (result.status === "Failed") throw Error();
        if (result.status !== "Ready") {
          timers.push(setTimeout(() => load(lang), 2000));
          return;
        }
        if (result.turns.length !== job.turns.length) throw Error();
        receive((old) => ({ ...old, [lang]: result }));
      } catch {
        if (!controller.signal.aborted) fail((old) => ({ ...old, [lang]: true }));
      }
    }
    fail({});
    for (const lang of targets) load(lang, attempt > 0);
    return () => {
      controller.abort();
      timers.forEach(clearTimeout);
    };
  }, [source, attempt, job]);

  function content(turn: Turn, index: number, lang: Job["language"]) {
    if (lang === job.language) return turn.html;
    if (lang === "en" || lang === "am")
      return turn.translations?.[lang] ?? results[lang]?.turns[index]?.html;
  }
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
  const available = useRef(results);
  useEffect(() => { available.current = results; }, [results]);
  async function save() {
    if (saving.current) return;
    saving.current = true;
    try {
      while (persisted.current !== current.current) {
        const snapshot = current.current;
        const combined = snapshot.map((turn, i) => {
          const translations = { ...turn.translations };
          for (const lang of needed) {
            const result = available.current[lang];
            if (result?.turns[i]) translations[lang] ??= result.turns[i].html;
          }
          return { ...turn, translations };
        });
        if (job.id === "example") {
          sessionStorage.setItem("example", JSON.stringify(combined));
          version.current++;
          persisted.current = snapshot;
          continue;
        }
        const result = await request("/" + job.id, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ version: version.current, turns: combined }),
        });
        version.current = result.version;
        persisted.current = snapshot;
      }
      revision(version.current);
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
  const activeTurn = useRef<HTMLElement>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState(false);
  useEffect(() => {
    const turn = activeTurn.current;
    if (!playing || !turn || rename.current?.open) return;
    // Leave the cursor and selection alone while following playback.
    const { top, bottom } = turn.getBoundingClientRect();
    const inset = 124;
    if (top >= inset && (bottom <= window.innerHeight - 24 || bottom - top > window.innerHeight - inset)) return;
    turn.scrollIntoView({
      block: "start",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }, [active, playing, results]);

  async function download() {
    setExporting(true);
    setExportError(false);
    try {
      const { transcriptFile } = await import("./word");
      const file = await transcriptFile(job.name, wave.current?.getDuration(), turns.map((turn, i) => ({
        speaker: turn.speaker,
        timestamp: stamp(turn.start),
        lines: order.flatMap((lang) => {
          const html = content(turn, i, lang);
          return html === undefined ? [] : [{ lang, html }];
        }),
      })));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(file);
      a.download = job.name + ".docx";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    } catch {
      setExportError(true);
    } finally {
      setExporting(false);
    }
  }
  return (
    <>
      <button
        className="primary export"
        disabled={exporting}
        title="Download as Word"
        onClick={download}
      >
        <Download aria-hidden="true" />{exporting ? "Preparing…" : "Download Word"}
      </button>
      {exportError && <p role="alert">Could not create the Word file. Please try again.</p>}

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
        {needed.map((lang) => {
          if (results[lang]?.refined === false)
            return <p key={lang} className="notice">{names[lang]} includes unrefined NLLB passages.</p>;
          if (turns.every((turn, i) => content(turn, i, lang) !== undefined)) return null;
          return failed[lang] ? (
            <div className="row notice" key={lang} role="alert">
              {names[lang]} translation unavailable.
              <button onClick={() => retry(attempt + 1)}>Retry</button>
            </div>
          ) : <p className="notice" key={lang} role="status">Translating into {names[lang]}…</p>;
        })}
        {turns.map((t, i) => (
          <article key={i} ref={active === i ? activeTurn : null}
            aria-current={active === i ? "time" : undefined}
            className={active === i ? "active" : ""}>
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
            {order.map((lang) => {
              const html = content(t, i, lang);
              if (html === undefined) return null;
              return (
                <div className="language-line" key={lang}>
                  <span>{names[lang]}</span>
                  <div lang={lang} dir={lang === "ar" ? "rtl" : "ltr"}>
                    <Text html={html} focus={focus} edit={(value) =>
                      change(current.current.map((turn, k) => {
                        if (i !== k) return turn;
                        if (lang === job.language) return { ...turn, html: value };
                        return { ...turn, translations: { ...turn.translations, [lang]: value } };
                      }))
                    } />
                  </div>
                </div>
              );
            })}
          </article>
        ))}
      </section>
    </>
  );
}
