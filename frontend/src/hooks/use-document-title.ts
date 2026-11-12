import { useEffect } from "react";

const APP_TITLE = "RL Studio";

/** Set a per-page <title>; restores the previous title on unmount. */
export function useDocumentTitle(title?: string | null) {
  useEffect(() => {
    if (!title) return;
    const previous = document.title;
    document.title = `${title} · ${APP_TITLE}`;
    return () => {
      document.title = previous;
    };
  }, [title]);
}
