import type { ReactNode } from "react";

/**
 * Safely parse markdown text into React elements without raw HTML or dangerouslySetInnerHTML.
 */
export function renderSafeMarkdown(text: string): ReactNode[] {
  if (!text) return [];

  const lines = text.split("\n");
  const elements: ReactNode[] = [];
  let currentList: string[] = [];

  const flushList = () => {
    if (currentList.length > 0) {
      elements.push(
        <ul key={`list-${elements.length}`} className="list-disc list-inside space-y-1 my-1.5 pl-1 text-muted-foreground">
          {currentList.map((item, idx) => (
            <li key={idx} className="leading-relaxed">
              {renderInline(item)}
            </li>
          ))}
        </ul>
      );
      currentList = [];
    }
  };

  const renderInline = (str: string): ReactNode[] => {
    // Regex splits by code blocks `...` and bold **...**
    const parts: ReactNode[] = [];
    const regex = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let lastIdx = 0;
    let match;

    while ((match = regex.exec(str)) !== null) {
      if (match.index > lastIdx) {
        parts.push(str.slice(lastIdx, match.index));
      }
      const token = match[0];
      if (token.startsWith("`") && token.endsWith("`")) {
        parts.push(
          <code key={`code-${lastIdx}`} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.72rem] text-foreground">
            {token.slice(1, -1)}
          </code>
        );
      } else if (token.startsWith("**") && token.endsWith("**")) {
        parts.push(
          <strong key={`bold-${lastIdx}`} className="font-semibold text-foreground">
            {token.slice(2, -2)}
          </strong>
        );
      }
      lastIdx = regex.lastIndex;
    }

    if (lastIdx < str.length) {
      parts.push(str.slice(lastIdx));
    }
    return parts;
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      flushList();
      continue;
    }

    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      currentList.push(trimmed.slice(2));
      continue;
    }

    flushList();

    if (trimmed.startsWith("### ")) {
      elements.push(
        <h5 key={`h5-${i}`} className="font-heading font-semibold text-xs text-foreground mt-2 mb-1">
          {renderInline(trimmed.slice(4))}
        </h5>
      );
    } else if (trimmed.startsWith("## ")) {
      elements.push(
        <h4 key={`h4-${i}`} className="font-heading font-semibold text-sm text-foreground mt-2 mb-1">
          {renderInline(trimmed.slice(3))}
        </h4>
      );
    } else if (trimmed.startsWith("# ")) {
      elements.push(
        <h3 key={`h3-${i}`} className="font-heading font-bold text-sm text-foreground mt-3 mb-1.5">
          {renderInline(trimmed.slice(2))}
        </h3>
      );
    } else if (trimmed.startsWith("> ")) {
      elements.push(
        <blockquote key={`quote-${i}`} className="border-l-2 border-primary/50 pl-2.5 py-0.5 text-xs italic text-muted-foreground my-1.5">
          {renderInline(trimmed.slice(2))}
        </blockquote>
      );
    } else {
      elements.push(
        <p key={`p-${i}`} className="text-xs text-muted-foreground leading-relaxed my-1">
          {renderInline(trimmed)}
        </p>
      );
    }
  }

  flushList();
  return elements;
}

/** First meaningful sentence(s) of the analysis, stripped of markdown, for a 1-2 line summary. */
export function summarize(text: string): string {
  const plain = (text || "")
    .split("\n")
    .map((l) => l.trim().replace(/^(#{1,3}|>|[-*])\s+/, "").replace(/\*\*|`/g, ""))
    .filter(Boolean)
    .join(" ");
  const m = plain.match(/^(.{1,220}?[.!?])(\s|$)/);
  return m ? m[1] : plain.length > 220 ? `${plain.slice(0, 217)}…` : plain;
}

