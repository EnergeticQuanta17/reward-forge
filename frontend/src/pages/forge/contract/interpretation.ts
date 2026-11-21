export type InterpretationTone = "goal" | "success" | "exploit" | "constraint" | "note";

export type InterpretationBullet = {
  /** Short label shown as a tag, e.g. "Goal" or "Exploit". */
  label?: string;
  tone?: InterpretationTone;
  text: string;
};

const BULLET_RE = /^\s*(?:[-•*·–]|\d+[.)])\s+/;
const LABEL_RE = /^([A-Za-z][A-Za-z /-]{1,24}):\s+(.+)$/;

const TONE_BY_LABEL: Array<[RegExp, InterpretationTone]> = [
  [/^(goal|objective|task|target)$/i, "goal"],
  [/^(success|win|done when)$/i, "success"],
  [/^(exploit|hack|avoid|anti-?exploit|does not count|not counted)$/i, "exploit"],
  [/^(constraint|limit|rule|must)$/i, "constraint"],
  [/^(note|assumption|env|environment|dynamics|context)$/i, "note"],
];

// Abbreviations that end in "." but do not end a sentence.
const ABBREV_RE = /\b(e\.g|i\.e|vs|etc|approx|incl|resp|cf|min|max|deg|rad|Mr|Dr|No)\.$/i;

function labelled(raw: string): InterpretationBullet {
  const text = raw.trim().replace(/\s+/g, " ");
  const m = text.match(LABEL_RE);
  if (m && m[1].trim().split(/\s+/).length <= 3) {
    const label = m[1].trim();
    const tone = TONE_BY_LABEL.find(([re]) => re.test(label))?.[1];
    return { label: label.charAt(0).toUpperCase() + label.slice(1), tone, text: m[2].trim() };
  }
  return { text };
}

function splitSentences(prose: string): string[] {
  const words = prose.replace(/\s+/g, " ").trim().split(" ");
  const out: string[] = [];
  let current: string[] = [];
  let depth = 0;
  for (const w of words) {
    current.push(w);
    depth += (w.match(/\(/g) || []).length - (w.match(/\)/g) || []).length;
    if (depth <= 0 && /[.!?]["')\]]?$/.test(w) && !ABBREV_RE.test(w)) {
      out.push(current.join(" "));
      current = [];
      depth = 0;
    }
  }
  if (current.length) out.push(current.join(" "));
  return out.filter((s) => s.trim().length > 0);
}

/**
 * Turn a contract interpretation into short bullets. Handles both the bullet format
 * ("- Goal: …" one per line) and legacy prose (split into sentences).
 */
export function parseInterpretation(raw: string | null | undefined): InterpretationBullet[] {
  const text = (raw ?? "").trim();
  if (!text) return [];

  const lines = text.split(/\r?\n/).map((l) => l.trimEnd()).filter((l) => l.trim().length > 0);
  if (lines.some((l) => BULLET_RE.test(l))) {
    const items: string[] = [];
    for (const line of lines) {
      if (BULLET_RE.test(line)) items.push(line.replace(BULLET_RE, ""));
      else if (items.length) items[items.length - 1] += ` ${line.trim()}`;
      else items.push(line.trim());
    }
    return items.map(labelled).filter((b) => b.text.length > 0);
  }

  return splitSentences(lines.join(" ")).map((s) => {
    const b = labelled(s.replace(/\.$/, ""));
    if (!b.label && /\bexploit|reward hack/i.test(b.text)) return { ...b, label: "Exploit", tone: "exploit" as const };
    return b;
  });
}

/** Split text into plain and parenthetical segments so asides can be rendered muted. */
export function splitParentheticals(text: string): Array<{ text: string; aside: boolean }> {
  const parts: Array<{ text: string; aside: boolean }> = [];
  const re = /\s*\([^()]*\)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (m.index > last) parts.push({ text: text.slice(last, m.index), aside: false });
    parts.push({ text: m[0], aside: true });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last), aside: false });
  return parts;
}
