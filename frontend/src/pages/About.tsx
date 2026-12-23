import { Link } from "react-router-dom";
import { ExternalLink } from "lucide-react";
import { SiteFooter } from "@/components/site/SiteFooter";
import { SiteHeader } from "@/components/site/SiteHeader";
import { Button } from "@/components/ui/button";
import { useDocumentTitle } from "@/hooks/use-document-title";
import { REPO_URL } from "@/config/public-mode";
import { EVIDENCE_COPY, SCORE_ROLE_COPY } from "@/lib/evidence";

const STEPS: { title: string; body: string }[] = [
  { title: "You state a goal", body: "Describe the behaviour you want in plain language, for example \"make the cheetah run forward without flipping over\"." },
  { title: "An LLM proposes reward functions", body: "A language model drafts several candidate reward functions, each a small piece of code that scores what the agent does." },
  { title: "Each candidate trains with PPO", body: "Every candidate trains its own agent with Proximal Policy Optimization in a physics simulation." },
  { title: "Scoring and reward-hacking checks", body: "Trained agents are scored on the goal and inspected for reward hacking, where an agent finds a loophole in the reward instead of doing the task." },
  { title: "Evolution", body: "The strongest and most informative candidates are reflected on and mutated into the next generation of reward functions." },
  { title: "Independent validation", body: "The winner is retrained from scratch on separate seeds and compared against the environment's own reward and against training directly on the score." },
];

const STACK = [
  { name: "Frontend", value: "React, TypeScript, Vite, Tailwind and shadcn/ui" },
  { name: "Backend", value: "Python, FastAPI and WebSockets" },
  { name: "Training", value: "Stable-Baselines3 PPO on Gymnasium and MuJoCo environments, plus GPU PPO (Brax) on MuJoCo MJX and Playground environments" },
  { name: "Jobs and storage", value: "Redis with RQ workers, and SQLite" },
  { name: "Reward design", value: "A large language model drafts and reflects on reward functions" },
];

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section aria-labelledby={id} className="space-y-3">
      <h2 id={id} className="font-heading text-lg font-semibold tracking-tight text-foreground">{title}</h2>
      {children}
    </section>
  );
}

export default function About({ standalone = false }: { standalone?: boolean }) {
  useDocumentTitle("How it works");

  const page = (
    <main>
      <div className="mx-auto w-full max-w-3xl space-y-10 px-4 py-8 sm:px-6 sm:py-12">
        <header className="space-y-3">
          <h1 className="font-heading text-2xl font-semibold tracking-tight text-foreground sm:text-[1.75rem]">
            How RL Studio and Reward Forge work
          </h1>
          <p className="max-w-[65ch] text-base leading-7 text-muted-foreground">
            Reinforcement learning agents learn from a reward function, and writing a good one is slow, fiddly work.
            Reward Forge automates it. You describe a goal, a language model proposes reward functions, and the studio
            trains, scores, filters and evolves them until one is worth keeping.
          </p>
        </header>

        <Section id="how" title="How it works">
          <ol className="space-y-3">
            {STEPS.map((step, i) => (
              <li key={step.title} className="flex gap-3">
                <span aria-hidden="true" className="mt-0.5 grid size-6 shrink-0 place-items-center rounded-full bg-accent text-xs font-semibold tabular-nums text-accent-foreground">{i + 1}</span>
                <div className="max-w-[65ch]">
                  <h3 className="text-sm font-semibold text-foreground">{step.title}</h3>
                  <p className="text-sm leading-6 text-muted-foreground">{step.body}</p>
                </div>
              </li>
            ))}
          </ol>
        </Section>

        <Section id="honesty" title="How to read the numbers">
          <p className="max-w-[65ch] text-sm leading-6 text-muted-foreground">
            Every result is a real measured run, and we label how much weight each number can carry.
            Two distinctions matter.
          </p>
          <dl className="grid gap-3 sm:grid-cols-2">
            {[SCORE_ROLE_COPY.search, SCORE_ROLE_COPY.validated].map((item) => (
              <div key={item.label} className="rounded-lg border border-border bg-card p-4">
                <dt className="text-sm font-semibold text-foreground">{item.label}</dt>
                <dd className="mt-1 text-sm leading-6 text-muted-foreground">{item.tooltip}</dd>
              </div>
            ))}
            {[EVIDENCE_COPY.exploratory, EVIDENCE_COPY.validated].map((item) => (
              <div key={item.label} className="rounded-lg border border-border bg-card p-4">
                <dt className="text-sm font-semibold text-foreground">{item.label}</dt>
                <dd className="mt-1 text-sm leading-6 text-muted-foreground">{item.tooltip}</dd>
              </div>
            ))}
          </dl>
          <p className="max-w-[65ch] text-sm leading-6 text-muted-foreground">
            A Search score is useful for ranking candidates against each other. A Validated result needs independent
            seeds and a fair control; the default reward often optimises a different objective, so treat comparisons
            against it as reference only.
          </p>
        </Section>

        <Section id="stack" title="Built with">
          <dl className="divide-y divide-border rounded-lg border border-border bg-card">
            {STACK.map((row) => (
              <div key={row.name} className="grid gap-1 px-4 py-3 sm:grid-cols-[10rem_1fr] sm:gap-4">
                <dt className="text-sm font-medium text-foreground">{row.name}</dt>
                <dd className="text-sm text-muted-foreground">{row.value}</dd>
              </div>
            ))}
          </dl>
        </Section>

        <div className="flex flex-wrap items-center gap-3 border-t border-border pt-6">
          <Button asChild>
            <Link to="/showcase">Watch a recorded run</Link>
          </Button>
          {REPO_URL && (
            <Button asChild variant="outline">
              <a href={REPO_URL} target="_blank" rel="noreferrer">
                Source on GitHub
                <ExternalLink className="size-4" aria-hidden="true" />
              </a>
            </Button>
          )}
        </div>
      </div>
    </main>
  );
  if (!standalone) return page;
  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <SiteHeader />
      <div className="flex-1">{page}</div>
      <SiteFooter />
    </div>
  );
}
