import { Link } from "react-router-dom";
import { IS_SHOWCASE_ONLY, REPO_URL } from "@/config/public-mode";

const linkCls =
  "inline-flex min-h-8 items-center underline-offset-4 transition-colors hover:text-foreground hover:underline";

/** Footer for the public pages (Landing, Showcase). */
export function SiteFooter() {
  return (
    <footer className="border-t border-border/60 px-4 py-8 text-sm text-muted-foreground sm:px-8">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <p>
          <span className="font-semibold text-foreground">RL Studio</span> · Built by Preetham
        </p>
        <nav aria-label="Footer" className="flex flex-wrap items-center gap-x-5 gap-y-1">
          <Link to="/showcase" className={linkCls}>
            Recorded runs
          </Link>
          <Link to="/results" className={linkCls}>
            Results
          </Link>
          <Link to="/about" className={linkCls}>
            How it works
          </Link>
          <Link to="/about#method" className={linkCls}>
            Method
          </Link>
          {!IS_SHOWCASE_ONLY && (
            <Link to="/forge" className={linkCls}>
              Studio
            </Link>
          )}
          {REPO_URL && (
            <a href={REPO_URL} target="_blank" rel="noreferrer" className={linkCls}>
              Source on GitHub
            </a>
          )}
        </nav>
      </div>
    </footer>
  );
}
