import {
  ArrowRight,
  Atom,
  Bot,
  Check,
  Crown,
  FileCode2,
  Github,
  Layers,
  Sparkles,
  TrendingUp,
  Workflow,
} from "lucide-react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ThemeToggle } from "@/components/studio/ThemeToggle";
import { ShowcasePlayer } from "@/pages/showcase/ShowcasePlayer";

/** Public repository URL; set VITE_REPO_URL to show GitHub links. */
const REPO_URL: string | undefined = import.meta.env.VITE_REPO_URL || undefined;

const steps = [
  {
    num: "01",
    title: "Goal",
    subtitle: "Describe in Natural Language",
    description:
      "State desired behaviors, constraints, and target environments. Forge drafts a verifiable fitness contract in sandboxed reward DSL.",
    icon: Bot,
  },
  {
    num: "02",
    title: "Rewards",
    subtitle: "Evolve & Catch Hacking",
    description:
      "Candidates train in parallel on Redis/RQ workers. Diagnostics flag reward-fitness divergence, single-term dominance, early-termination exploits, stalling and action jitter.",
    icon: Sparkles,
  },
  {
    num: "03",
    title: "Policy",
    subtitle: "Multi-Seed Validation",
    description:
      "The winner is checked against the default environment reward on independent training seeds (3 on Quick, 5 on Standard/Thorough) with bootstrap confidence intervals before promotion.",
    icon: Crown,
  },
];

export default function Landing() {
  return (
    <div className="min-h-screen overflow-hidden bg-background text-foreground flex flex-col justify-between">
      {/* Navigation Header */}
      <header className="fixed inset-x-0 top-0 z-50 border-b border-border/70 bg-background/80 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between px-5 sm:px-8">
          <Link to="/" className="flex items-center gap-2.5" aria-label="RL Studio home">
            <span className="grid size-9 place-items-center rounded-lg bg-primary text-primary-foreground shadow-md shadow-primary/15">
              <Atom className="size-4.5" />
            </span>
            <span>
              <span className="block font-heading text-sm font-semibold tracking-tight">RL Studio</span>
              <span className="block font-mono text-[0.58rem] uppercase tracking-[0.15em] text-muted-foreground">Reward Forge</span>
            </span>
          </Link>

          <div className="flex items-center gap-2">
            {REPO_URL && (
              <Button asChild variant="ghost" size="sm" className="hidden sm:inline-flex">
                <a href={REPO_URL} target="_blank" rel="noreferrer" className="gap-1.5">
                  <Github className="size-4" /> View on GitHub
                </a>
              </Button>
            )}
            <ThemeToggle />
            <Button asChild size="sm">
              <Link to="/forge" className="gap-1.5">
                Open Studio <ArrowRight className="size-4" />
              </Link>
            </Button>
          </div>
        </div>
      </header>

      {/* Hero Section: Headline + Pitch + Embedded Showcase */}
      <main className="flex-1 pt-24 sm:pt-28">
        <section className="relative px-5 pb-16 pt-8 sm:px-8 sm:pt-12 lg:pb-20">
          <div className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(circle_at_70%_20%,hsl(var(--primary)/0.12),transparent_32rem)]" />
          
          <div className="mx-auto grid max-w-[1440px] items-center gap-12 lg:grid-cols-[1fr_1.1fr]">
            {/* Left Hero Content */}
            <div className="max-w-2xl space-y-6">
              <Badge variant="outline" className="gap-2 border-primary/20 bg-primary/5 px-3 py-1 text-primary">
                <span className="size-1.5 rounded-full bg-emerald-500 animate-pulse" />
                Goal → Reward → Policy
              </Badge>

              <h1 className="font-heading text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight leading-[1.08] text-foreground">
                Describe a behavior. <br />
                <span className="text-primary">Get a policy.</span>
              </h1>
              <h2 className="sr-only">RL research, finally in one place</h2>

              <p className="text-base sm:text-lg leading-relaxed text-muted-foreground">
                Describe a behavior in plain English. An LLM (or your own coding agent over MCP) writes sandboxed reward functions, candidates train in parallel, reward hacking gets flagged, and the winner is checked against the default reward over multiple seeds. Bring your own AI agent: works with Claude Code and other MCP clients.
              </p>

              <div className="flex flex-col sm:flex-row gap-3 pt-2">
                <Button asChild size="lg" className="h-12 px-7 text-sm font-semibold shadow-lg shadow-primary/20">
                  <Link to="/forge" className="gap-2">
                    <Sparkles className="size-4" /> Open Studio
                  </Link>
                </Button>
                {REPO_URL && (
                  <Button asChild variant="outline" size="lg" className="h-12 px-6 text-sm">
                    <a href={REPO_URL} target="_blank" rel="noreferrer" className="gap-2 text-muted-foreground hover:text-foreground">
                      <Github className="size-4" /> View on GitHub
                    </a>
                  </Button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-x-6 gap-y-2 pt-2 text-xs text-muted-foreground font-mono">
                <span className="flex items-center gap-1.5">
                  <Check className="size-3.5 text-emerald-600 dark:text-emerald-400" /> Sandboxed Reward DSL
                </span>
                <span className="flex items-center gap-1.5">
                  <Check className="size-3.5 text-emerald-600 dark:text-emerald-400" /> Automated Hacking Audit
                </span>
                <span className="flex items-center gap-1.5">
                  <Check className="size-3.5 text-emerald-600 dark:text-emerald-400" /> Multi-Seed Bootstrap CIs
                </span>
              </div>
            </div>

            {/* Right Hero Content: Embedded Showcase Player */}
            <div className="relative">
              <div className="absolute -inset-4 -z-10 rounded-3xl bg-primary/10 blur-2xl opacity-60" />
              <ShowcasePlayer compact autoPlay />
            </div>
          </div>
        </section>

        {/* 3-Step Visual: Goal → Rewards → Policy */}
        <section className="border-t border-border/60 bg-muted/20 px-5 py-16 sm:px-8 lg:py-20">
          <div className="mx-auto max-w-[1440px] space-y-12">
            <div className="text-center max-w-xl mx-auto space-y-2">
              <Badge variant="outline" className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
                The Autonomous Loop
              </Badge>
              <h2 className="font-heading text-2xl sm:text-3xl font-bold text-foreground">
                From Prompt to Verified Checkpoint
              </h2>
            </div>

            <div className="grid gap-6 md:grid-cols-3">
              {steps.map((st, i) => {
                const Icon = st.icon;
                return (
                  <div
                    key={i}
                    className="group relative rounded-2xl border border-border bg-card p-6 shadow-xs hover:border-primary/50 transition-all duration-200 space-y-4"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-primary/70">
                        {st.num}
                      </span>
                      <div className="flex size-10 items-center justify-center rounded-xl bg-primary/10 text-primary group-hover:scale-105 transition-transform">
                        <Icon className="size-5" />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <h3 className="font-heading text-lg font-bold text-foreground">
                        {st.title}
                      </h3>
                      <h4 className="text-xs font-semibold text-primary font-mono">
                        {st.subtitle}
                      </h4>
                    </div>

                    <p className="text-xs text-muted-foreground leading-relaxed">
                      {st.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-border/60 bg-background/80 py-6 px-5 sm:px-8 text-center text-xs text-muted-foreground font-mono">
        <div className="mx-auto max-w-[1440px] flex flex-col sm:flex-row items-center justify-between gap-3">
          <span>RL Studio — Autonomous Reward Discovery & Policy Evolution</span>
          <div className="flex items-center gap-4">
            <Link to="/forge" className="hover:text-foreground">
              Studio
            </Link>
            <Link to="/policies" className="hover:text-foreground">
              Policy Library
            </Link>
            {REPO_URL && (
              <a href={REPO_URL} target="_blank" rel="noreferrer" className="hover:text-foreground">
                GitHub
              </a>
            )}
          </div>
        </div>
      </footer>
    </div>
  );
}
