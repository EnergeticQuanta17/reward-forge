import { useEffect, useState } from "react";
import { normalizeShowcase, reportUrl, type ShowcaseData } from "./showcase-data";

async function load(slug: string): Promise<ShowcaseData | null> {
  try {
    const res = await fetch(reportUrl(slug));
    if (!res.ok) return null;
    return normalizeShowcase(await res.json());
  } catch {
    return null;
  }
}

/** Loads one static showcase bundle. `loading` is true until the first response. */
export function useShowcase(slug: string) {
  const [state, setState] = useState<{ slug: string; data: ShowcaseData | null } | null>(null);
  useEffect(() => {
    let active = true;
    load(slug).then((data) => active && setState({ slug, data }));
    return () => {
      active = false;
    };
  }, [slug]);
  const ready = state?.slug === slug;
  return { data: ready ? state.data : null, loading: !ready };
}

/** Loads several bundles in order; failed bundles are skipped. */
export function useShowcases(slugs: string[]) {
  const key = slugs.join("|");
  const [items, setItems] = useState<{ slug: string; data: ShowcaseData }[] | null>(null);
  useEffect(() => {
    let active = true;
    Promise.all(slugs.map(async (slug) => ({ slug, data: await load(slug) }))).then((all) => {
      if (active) setItems(all.filter((x): x is { slug: string; data: ShowcaseData } => !!x.data));
    });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return items;
}

export function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}
