import type { ReactNode } from "react";

// Tiny safe markdown: paragraphs, "-"/"*" lists, **bold**, `code`. No raw HTML.
function inline(str: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(str)) !== null) {
    if (m.index > last) out.push(str.slice(last, m.index));
    const t = m[0];
    out.push(
      t.startsWith("`") ? (
        <code key={m.index} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.72rem] text-foreground">
          {t.slice(1, -1)}
        </code>
      ) : (
        <strong key={m.index} className="font-semibold text-foreground">
          {t.slice(2, -2)}
        </strong>
      ),
    );
    last = re.lastIndex;
  }
  if (last < str.length) out.push(str.slice(last));
  return out;
}

export function MiniMarkdown({ text, className = "" }: { text: string; className?: string }) {
  const blocks: ReactNode[] = [];
  let list: string[] = [];
  const flush = () => {
    if (!list.length) return;
    blocks.push(
      <ul key={`ul-${blocks.length}`} className="list-disc space-y-1 pl-5">
        {list.map((it, i) => (
          <li key={i}>{inline(it)}</li>
        ))}
      </ul>,
    );
    list = [];
  };
  text.split("\n").forEach((line) => {
    const t = line.trim();
    if (!t) return flush();
    if (/^[-*] /.test(t)) {
      list.push(t.slice(2));
      return;
    }
    flush();
    blocks.push(<p key={`p-${blocks.length}`}>{inline(t.replace(/^#{1,6}\s+/, ""))}</p>);
  });
  flush();
  return <div className={`space-y-2 leading-relaxed ${className}`}>{blocks}</div>;
}
