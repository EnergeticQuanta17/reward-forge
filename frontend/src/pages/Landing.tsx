import {
  Activity,
  ArrowRight,
  Atom,
  BarChart3,
  Bot,
  BrainCircuit,
  Check,
  FlaskConical,
  Gamepad2,
  Github,
  Layers3,
  Play,
  SearchCode,
  Sparkles,
  TerminalSquare,
  Workflow,
} from "lucide-react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ThemeToggle } from "@/components/studio/ThemeToggle";

const lifecycle = [
  { step: "01", title: "Build", description: "Choose an environment, algorithm, and reward objective.", icon: Layers3 },
  { step: "02", title: "Run", description: "Train locally and monitor every learning signal live.", icon: Play },
  { step: "03", title: "Analyze", description: "Replay decisions, compare runs, and understand behavior.", icon: SearchCode },
];

const capabilities = [
  "20+ Gymnasium and MuJoCo environments",
  "DQN, PPO, A2C, SAC, TD3, and DDPG",
  "Live training, replay, and explainability",
  "Queued and hyperparameter-search experiments",
];

export default function Landing() {
  return (
    <div className="min-h-screen overflow-hidden bg-background text-foreground">
      <header className="fixed inset-x-0 top-0 z-50 border-b border-border/70 bg-background/86 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center px-5 sm:px-8">
          <Link to="/" className="flex items-center gap-2.5" aria-label="RL Studio home">
            <span className="grid size-9 place-items-center rounded-lg bg-primary text-primary-foreground shadow-md shadow-primary/15">
              <Atom className="size-4.5" />
            </span>
            <span>
              <span className="block font-heading text-sm font-semibold tracking-tight">RL Studio</span>
              <span className="block font-mono text-[0.58rem] uppercase tracking-[0.15em] text-muted-foreground">Open research workspace</span>
            </span>
          </Link>
          <nav className="ml-auto hidden items-center gap-1 md:flex" aria-label="Landing navigation">
            <Button asChild variant="ghost" size="sm"><a href="#workflow">Workflow</a></Button>
            <Button asChild variant="ghost" size="sm"><a href="#capabilities">Capabilities</a></Button>
            <Button asChild variant="ghost" size="sm"><a href="https://github.com" target="_blank" rel="noreferrer"><Github /> GitHub</a></Button>
          </nav>
          <div className="ml-2 flex items-center gap-1.5">
            <ThemeToggle />
            <Button asChild size="sm"><Link to="/overview">Open Studio <ArrowRight /></Link></Button>
          </div>
        </div>
      </header>

      <main>
        <section className="relative px-5 pb-20 pt-32 sm:px-8 sm:pt-40 lg:pb-28">
          <div className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(circle_at_75%_20%,hsl(var(--primary)/0.12),transparent_28rem)]" />
          <div className="mx-auto grid max-w-[1440px] items-center gap-14 lg:grid-cols-[0.86fr_1.14fr]">
            <div className="max-w-2xl">
              <Badge variant="outline" className="mb-6 gap-2 border-primary/20 bg-primary/5 px-3 py-1 text-primary">
                <span className="size-1.5 rounded-full bg-success" />
                Local-first reinforcement learning
              </Badge>
              <h1 className="text-hero max-w-4xl">RL research, finally in one place.</h1>
              <p className="mt-6 max-w-xl text-base leading-7 text-muted-foreground sm:text-lg">
                Build environments, train agents, inspect decisions, and reproduce experiments in a focused workspace made for reinforcement-learning research.
              </p>
              <div className="mt-8 flex flex-col gap-3 sm:flex-row">
                <Button asChild size="lg" className="h-12 px-6">
                  <Link to="/overview"><FlaskConical /> Enter research home <ArrowRight /></Link>
                </Button>
                <Button asChild variant="outline" size="lg" className="h-12 px-6">
                  <Link to="/dashboard"><Play /> Open Training Studio</Link>
                </Button>
              </div>
              <div className="mt-8 flex flex-wrap gap-x-6 gap-y-2 text-xs text-muted-foreground">
                <span className="flex items-center gap-1.5"><Check className="size-3.5 text-success" /> No cloud account required</span>
                <span className="flex items-center gap-1.5"><Check className="size-3.5 text-success" /> Your runs stay local</span>
                <span className="flex items-center gap-1.5"><Check className="size-3.5 text-success" /> Built for reproducibility</span>
              </div>
            </div>

            <div className="relative lg:pl-8">
              <div className="absolute -inset-8 -z-10 rounded-[3rem] bg-primary/5 blur-3xl" />
              <div className="overflow-hidden rounded-2xl border border-border bg-card shadow-[0_28px_90px_hsl(224_24%_12%/0.16)]">
                <div className="flex h-11 items-center gap-2 border-b bg-muted/35 px-4">
                  <span className="size-2.5 rounded-full bg-destructive/60" />
                  <span className="size-2.5 rounded-full bg-warning/70" />
                  <span className="size-2.5 rounded-full bg-success/70" />
                  <span className="ml-3 font-mono text-[0.65rem] text-muted-foreground">training-studio / CartPole-v1 / DQN</span>
                  <Badge variant="success" className="ml-auto">Live</Badge>
                </div>
                <div className="grid min-h-[420px] md:grid-cols-[170px_1fr]">
                  <div className="hidden border-r bg-[hsl(var(--studio-sidebar))] p-3 text-[hsl(var(--sidebar-foreground))] md:block">
                    <div className="mb-5 flex items-center gap-2 px-2 py-1.5">
                      <span className="grid size-7 place-items-center rounded-md bg-sidebar-primary text-sidebar-primary-foreground"><Atom className="size-3.5" /></span>
                      <span className="font-heading text-xs font-semibold">RL Studio</span>
                    </div>
                    {[
                      [BarChart3, "Overview"],
                      [Gamepad2, "Environments"],
                      [BrainCircuit, "Algorithms"],
                      [Bot, "Training Studio"],
                      [SearchCode, "Explainability"],
                    ].map(([Icon, label], index) => {
                      const ItemIcon = Icon as typeof BarChart3;
                      return (
                        <div key={label as string} className={`mb-1 flex items-center gap-2 rounded-md px-2 py-2 text-[0.68rem] ${index === 3 ? "bg-sidebar-accent text-white" : "text-sidebar-foreground/60"}`}>
                          <ItemIcon className="size-3.5" /><span>{label as string}</span>
                        </div>
                      );
                    })}
                  </div>
                  <div className="p-4 sm:p-5">
                    <div className="flex items-center justify-between">
                      <div>
                        <p className="studio-kicker">Active experiment</p>
                        <h2 className="mt-1 font-heading text-xl font-semibold">Agent training</h2>
                      </div>
                      <Button size="sm" variant="success"><Activity className="animate-pulse" /> Running</Button>
                    </div>
                    <div className="mt-5 grid grid-cols-3 gap-2">
                      {[
                        ["Episode", "68 / 100"],
                        ["Reward", "186.4"],
                        ["Throughput", "12.8 ep/s"],
                      ].map(([label, value]) => (
                        <div key={label} className="rounded-lg border bg-muted/25 p-3">
                          <p className="text-[0.62rem] text-muted-foreground">{label}</p>
                          <p className="mt-1 font-mono text-sm font-semibold sm:text-base">{value}</p>
                        </div>
                      ))}
                    </div>
                    <div className="mt-3 overflow-hidden rounded-xl border bg-[hsl(var(--studio-sidebar))] p-4 text-[hsl(var(--sidebar-foreground))]">
                      <div className="flex h-36 items-end gap-1.5" aria-label="Illustrative reward chart">
                        {[28, 34, 32, 46, 41, 58, 64, 60, 76, 71, 84, 90, 86, 96].map((height, index) => (
                          <span key={index} className="flex-1 rounded-t-sm bg-gradient-to-t from-primary/50 to-primary" style={{ height: `${height}%` }} />
                        ))}
                      </div>
                      <div className="mt-3 flex items-center justify-between border-t border-white/10 pt-3 font-mono text-[0.6rem] text-sidebar-foreground/50">
                        <span>mean reward / 10 episode window</span>
                        <span className="text-success">+41.8%</span>
                      </div>
                    </div>
                    <div className="mt-3 flex items-center gap-2 rounded-lg border bg-muted/25 p-3">
                      <span className="grid size-8 place-items-center rounded-md bg-primary/10 text-primary"><TerminalSquare className="size-4" /></span>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium">Policy checkpoint saved</p>
                        <p className="truncate font-mono text-[0.6rem] text-muted-foreground">runs/cartpole-dqn/checkpoint-0068.zip</p>
                      </div>
                      <span className="font-mono text-[0.6rem] text-success">just now</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section id="workflow" className="border-y border-border/70 bg-card/65 px-5 py-20 sm:px-8">
          <div className="mx-auto max-w-[1200px]">
            <div className="max-w-2xl">
              <p className="studio-kicker">One connected workflow</p>
              <h2 className="mt-3 font-heading text-3xl font-semibold tracking-tight sm:text-4xl">From hypothesis to evidence.</h2>
              <p className="mt-3 text-muted-foreground">No disconnected notebooks, dashboards, or mystery configurations. Every step carries the same experiment context forward.</p>
            </div>
            <div className="mt-10 grid gap-4 md:grid-cols-3">
              {lifecycle.map(({ step, title, description, icon: Icon }) => (
                <article key={title} className="studio-panel relative overflow-hidden p-6">
                  <span className="absolute right-5 top-4 font-mono text-4xl font-semibold text-muted/80">{step}</span>
                  <span className="grid size-10 place-items-center rounded-lg bg-primary/10 text-primary"><Icon className="size-5" /></span>
                  <h3 className="mt-8 text-xl font-semibold">{title}</h3>
                  <p className="mt-2 text-sm leading-6 text-muted-foreground">{description}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section id="capabilities" className="px-5 py-20 sm:px-8">
          <div className="mx-auto grid max-w-[1200px] gap-10 lg:grid-cols-2 lg:items-center">
            <div>
              <p className="studio-kicker">Made for RL experimentation</p>
              <h2 className="mt-3 font-heading text-3xl font-semibold tracking-tight sm:text-4xl">Serious tools, approachable workflow.</h2>
              <p className="mt-4 max-w-xl leading-7 text-muted-foreground">Use familiar research primitives while the studio keeps compatibility, sessions, metrics, queues, and replay organized.</p>
              <div className="mt-7 grid gap-3 sm:grid-cols-2">
                {capabilities.map((capability) => (
                  <div key={capability} className="flex items-start gap-2.5 text-sm">
                    <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-full bg-success/10 text-success"><Check className="size-3" /></span>
                    <span>{capability}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="studio-panel p-6 sm:p-8">
              <div className="grid gap-4 sm:grid-cols-2">
                {[
                  [Workflow, "Reproducible sessions", "Selections, metrics, and run identity stay connected."],
                  [BarChart3, "Live monitoring", "Reward, loss, throughput, and progress update in real time."],
                  [SearchCode, "Decision inspection", "Replay timesteps with observations, actions, and confidence."],
                  [Sparkles, "Reward shaping", "Build policies with environment-aware observations and templates."],
                ].map(([Icon, title, description]) => {
                  const FeatureIcon = Icon as typeof Workflow;
                  return (
                    <div key={title as string} className="rounded-lg border bg-muted/25 p-4">
                      <FeatureIcon className="size-5 text-primary" />
                      <h3 className="mt-4 text-sm font-semibold">{title as string}</h3>
                      <p className="mt-1 text-xs leading-5 text-muted-foreground">{description as string}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        <section className="px-5 pb-20 sm:px-8">
          <div className="mx-auto flex max-w-[1200px] flex-col items-start justify-between gap-6 overflow-hidden rounded-2xl border border-primary/20 bg-primary px-6 py-9 text-primary-foreground shadow-lg shadow-primary/15 sm:px-10 md:flex-row md:items-center">
            <div>
              <p className="font-mono text-[0.68rem] uppercase tracking-[0.16em] text-primary-foreground/70">Ready when you are</p>
              <h2 className="mt-2 font-heading text-2xl font-semibold sm:text-3xl">Start your next experiment.</h2>
              <p className="mt-2 text-sm text-primary-foreground/75">Open the workspace with a reproducible draft already waiting.</p>
            </div>
            <Button asChild variant="secondary" size="lg" className="shrink-0 bg-white text-primary hover:bg-white/90">
              <Link to="/overview">Open RL Studio <ArrowRight /></Link>
            </Button>
          </div>
        </section>
      </main>

      <footer className="border-t border-border/70 px-5 py-7 sm:px-8">
        <div className="mx-auto flex max-w-[1200px] flex-col gap-3 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2"><Atom className="size-3.5 text-primary" /> RL Studio · reinforcement-learning research workspace</div>
          <div className="font-mono">Build · Run · Analyze · Reproduce</div>
        </div>
      </footer>
    </div>
  );
}
