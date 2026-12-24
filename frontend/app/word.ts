import {
  AlignmentType, BorderStyle, Document, Footer, Header, HeadingLevel,
  PageNumber, Packer, Paragraph, Tab, TabStopType, TextRun,
} from "docx";
import { languages, type Job } from "./api";

type Line = { lang: Job["language"]; html: string };
type Entry = { speaker: string; timestamp: string; lines: Line[] };
const names = { ...languages, en: "English", auto: "Auto-detect" };
const ink = "163437", teal = "006D5D", muted = "496367";
const tabStops = [{ type: TabStopType.RIGHT, position: 9360 }];
const rule = { style: BorderStyle.SINGLE, size: 6, color: "BDD5D0", space: 6 };
const small = (text: string, color = muted) =>
  new TextRun({ text, size: 19, color, bold: true, font: "Calibri" });

function paragraphs({ lang, html }: Line, keepTogether: boolean) {
  const doc = new DOMParser().parseFromString(html, "text/html");
  const rtl = lang === "ar";
  const font = rtl ? "Arial" : ["am", "ti"].includes(lang) ? "Nyala" : "Calibri";
  const size = rtl || font === "Nyala" ? 28 : 24;
  return Array.from(doc.querySelectorAll("p,h1,h2,h3,h4,h5,h6,pre"), (block) => {
    const runs = [];
    const walker = doc.createTreeWalker(block, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (node.nodeName === "BR") runs.push(new TextRun({ break: 1 }));
      if (node.nodeType !== Node.TEXT_NODE) continue;
      const el = node.parentElement!;
      const bold = !!el.closest("strong,b,h1,h2,h3,h4,h5,h6");
      const italics = !!el.closest("em,i");
      runs.push(new TextRun({
        text: node.textContent ?? "", font, size, sizeComplexScript: size,
        bold, boldComplexScript: bold, italics, italicsComplexScript: italics,
        underline: el.closest("u") ? {} : undefined,
        rightToLeft: rtl, color: "192F31",
      }));
    }
    return new Paragraph({
      children: runs, keepNext: keepTogether, bidirectional: rtl,
      alignment: rtl ? AlignmentType.RIGHT : AlignmentType.LEFT,
      spacing: { after: 75, line: 280 }, widowControl: true,
      bullet: block.closest("li") ? { level: 0 } : undefined,
    });
  });
}

export function transcriptFile(name: string, seconds: number | undefined, turns: Entry[]) {
  const title = name.replace(/\.(mp3|wav|m4a|aac|flac|ogg|opus)$/i, "").replace(/_/g, " ");
  const speakers = new Set(turns.map((turn) => turn.speaker)).size;
  const source = turns[0]!.lines[0]!.lang;
  const duration = seconds && Number.isFinite(seconds)
    ? Math.floor(seconds / 60) + " min " + Math.floor(seconds % 60) + " sec" : "";
  const details = [
    names[source] + " original", duration,
    speakers + (speakers === 1 ? " speaker" : " speakers"),
    turns.length + (turns.length === 1 ? " turn" : " turns"),
  ].filter(Boolean).join("     /     ");
  const date = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium" }).format(new Date());
  const children = [
    new Paragraph({
      heading: HeadingLevel.TITLE, keepNext: true, spacing: { after: 110 },
      children: [new TextRun({ text: title, font: "Cambria", size: 40, bold: true, color: ink })],
    }),
    new Paragraph({ keepNext: true, spacing: { after: 220 }, children: [small(details)] }),
  ];
  for (const turn of turns) {
    children.push(new Paragraph({
      heading: HeadingLevel.HEADING_2, keepNext: true, keepLines: true,
      spacing: { before: 290, after: 105 }, tabStops,
      border: { top: { ...rule, color: "DCE7E5", size: 4 } },
      children: [
        new TextRun({ text: turn.speaker, font: "Calibri", size: 29, bold: true, color: ink }),
        new TextRun({ children: [new Tab(), turn.timestamp], size: 22, color: teal, bold: true, font: "Calibri" }),
      ],
    }));
    const compact = turn.lines.reduce((n, line) => n + line.html.length, 0) < 520;
    for (const line of turn.lines) {
      children.push(new Paragraph({
        keepNext: true, spacing: { before: 55, after: 20 },
        alignment: line.lang === "ar" ? AlignmentType.RIGHT : AlignmentType.LEFT,
        children: [small(names[line.lang].toUpperCase(), teal)],
      }), ...paragraphs(line, compact && line !== turn.lines.at(-1)));
    }
  }
  return Packer.toBlob(new Document({
    title, creator: "ASRuf",
    styles: { default: { document: { run: { font: "Calibri", size: 24, color: ink } } } },
    sections: [{
      properties: { page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 720, footer: 720 },
      } },
      headers: { default: new Header({ children: [new Paragraph({
        tabStops, border: { bottom: rule },
        children: [small("ASRuf", teal), new TextRun({ children: [new Tab(), "CALL TRANSCRIPT"], bold: true, size: 19, color: muted })],
      })] }) },
      footers: { default: new Footer({ children: [new Paragraph({
        tabStops, border: { top: rule },
        children: [small("Exported " + date), new TextRun({
          children: [new Tab(), "Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES],
          color: muted, size: 19,
        })],
      })] }) },
      children,
    }],
  }));
}
