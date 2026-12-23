import { Atom, Github } from "lucide-react";
import { Link, NavLink } from "react-router-dom";
import { ThemeToggle } from "@/components/studio/ThemeToggle";
import { IS_SHOWCASE_ONLY, REPO_URL } from "@/config/public-mode";
import { OfflineBanner } from "@/components/site/OfflineBanner";

const linkCls = ({ isActive }: { isActive: boolean }) =>
  `inline-flex min-h-10 items-center rounded-md px-2.5 text-sm font-medium transition-colors hover:text-foreground sm:px-3 ${
    isActive ? "text-foreground" : "text-muted-foreground"
  }`;

/** Top bar for the public pages (Landing, Showcase). */
export function SiteHeader() {
  return (
    <>
    <OfflineBanner />
    <header className="sticky top-0 z-50 border-b border-border/70 bg-background/85 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-2 px-4 sm:px-8">
        <Link to="/" className="flex items-center gap-2.5" aria-label="RL Studio home">
          <span className="grid size-9 place-items-center rounded-lg bg-primary text-primary-foreground shadow-md shadow-primary/15">
            <Atom className="size-[18px]" aria-hidden />
          </span>
          <span className="whitespace-nowrap font-heading text-sm font-semibold tracking-tight">RL Studio</span>
        </Link>

        <nav aria-label="Site" className="flex items-center gap-0.5">
          <NavLink to="/showcase" className={linkCls}>
            Showcase
          </NavLink>
          <NavLink to="/results" className={linkCls}>
            Results
          </NavLink>
          <NavLink to="/about" className={(s) => `${linkCls(s)} max-sm:hidden`}>
            How it works
          </NavLink>
          {!IS_SHOWCASE_ONLY && (
            <NavLink to="/forge" className={linkCls}>
              Live Studio
            </NavLink>
          )}
          {REPO_URL && (
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-10 items-center gap-1.5 rounded-md px-2.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground sm:px-3"
              aria-label="GitHub repository"
            >
              <Github className="size-4" aria-hidden />
              <span className="hidden sm:inline">GitHub</span>
            </a>
          )}
          <ThemeToggle />
        </nav>
      </div>
    </header>
    </>
  );
}
