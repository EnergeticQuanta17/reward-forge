import { ArrowRight, Github, MessageSquareText, PlayCircle, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { SiteHeader } from "@/components/site/SiteHeader";
import { GpuEnvSection } from "@/components/site/GpuEnvSection";
import { SiteFooter } from "@/components/site/SiteFooter";
import { IS_SHOWCASE_ONLY, REPO_URL } from "@/config/public-mode";
import { SCORE_ROLE_COPY, seedsLabel } from "@/lib/evidence";
import { BeforeAfter } from "@/pages/showcase/BeforeAfter";
import { EvidenceBadge } from "@/pages/showcase/EvidenceBadge";
import { useShowcase, useShowcases } from "@/pages/showcase/useShowcase";
import {
  HERO_SHOWCASE_SLUG,
  SHOWCASE_RUNS,
  fmtSigned,
  mediaUrl,
  metricLabel,
  midFrame,
  showcaseTitle,
  summarizeResult,
} from "@/pages/showcase/showcase-data";

const steps = [
  {
    num: "1",
    title: "Describe it",
    description: "“Stand up tall on the hind legs like a meerkat.” Plain English is enough.",
    icon: MessageSquareText,
  },
  {
    num: "2",
    title: "Forge experiments",
    description: "It writes reward ideas, trains each one, and flags the ones that cheat.",
    icon: Sparkles,
  },
  {
    num: "3",
    title: "Watch the winner",
    description: "See the video and the measured score, with the caveats next to it.",
    icon: PlayCircle,
  },
];

function Gallery() {
  const items = useShowcases(SHOWCASE_RUNS.map((r) => r.slug));
  if (!items?.length) return null;
  return (
    <section aria-labelledby="gallery" className="px-4 py-16 sm:px-8 lg:py-20">
      <div className="mx-auto max-w-[1440px] space-y-8">
        <div className="max-w-2xl space-y-2">
          <h2 id="gallery" className="font-heading text-3xl font-extrabold tracking-tight sm:text-4xl">
            Recorded runs, start to finish
          </h2>
          <p className="text-muted-foreground">
            Each one began as a sentence. Open a run to see every reward Forge tried, what it caught, and the measured comparison at the end (exploratory, not a proof).
          </p>
        </div>
        <ul className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
          {items.map(({ slug, data }) => {
            const frame = midFrame(data, slug);
            const result = summarizeResult(data);
            return (
              <li key={slug}>
                <Link
                  to={`/showcase/${slug}`}
                  className="group flex h-full flex-col overflow-hidden rounded-2xl border border-border bg-card transition-all duration-200 hover:-translate-y-0.5 hover:border-primary/50 hover:shadow-xl hover:shadow-primary/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <div className="aspect-video overflow-hidden bg-muted">
                    {frame && (
                      <img
                        src={mediaUrl(slug, frame)}
                        alt={`${showcaseTitle(data)}, mid-episode frame`}
                        loading="lazy"
                        className="size-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
                      />
                    )}
                  </div>
                  <div className="flex flex-1 flex-col gap-3 p-5">
                    <h3 className="font-heading text-xl font-bold leading-snug text-balance">{showcaseTitle(data)}</h3>
                    {result && (
                      <div className="space-y-1.5">
                        <p className="font-heading text-2xl font-extrabold tabular-nums">
                          <span className="text-muted-foreground">{fmtSigned(result.baseline)}</span>
                          <span className="mx-2 text-muted-foreground/60" aria-label="became">
                            →
                          </span>
                          <span className="text-primary">{fmtSigned(result.winner)}</span>
                        </p>
                        <p className="text-sm text-muted-foreground">
                          {metricLabel(data)}. {result.baselineLabel} → Forge reward.
                          {result.direct != null
                            ? ` Training directly on the score: ${fmtSigned(result.direct)}.`
                            : " Reference only: the built-in reward targets a different goal."}
                        </p>
                      </div>
                    )}
                    <div className="mt-auto flex flex-wrap items-center gap-2 pt-1 text-xs text-muted-foreground">
                      <span className="font-semibold text-foreground">{SCORE_ROLE_COPY.validated.label}</span>
                      {result?.seeds != null && <span>· {seedsLabel(result.seeds)}</span>}
                      {result && <EvidenceBadge claimReady={result.claimReady} />}
                    </div>
                  </div>
                </Link>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}

export default function Landing() {
  const { data: hero } = useShowcase(HERO_SHOWCASE_SLUG);
  const heroResult = hero ? summarizeResult(hero) : null;

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <SiteHeader />

      <main className="flex-1 overflow-x-clip">
        <section className="relative px-4 pb-16 pt-10 sm:px-8 sm:pt-16 lg:pb-24">
          <div className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(circle_at_75%_25%,hsl(var(--primary)/0.14),transparent_36rem)]" />

          <div className="mx-auto grid max-w-[1440px] items-center gap-10 lg:grid-cols-[0.9fr_1.1fr] lg:gap-14">
            <div className="max-w-2xl space-y-7">
              <h1 className="font-heading text-5xl font-extrabold leading-[1.02] tracking-tight text-foreground sm:text-6xl lg:text-7xl">
                Describe a behavior. <span className="block text-primary">Get a policy.</span>
              </h1>

              <p className="max-w-lg text-lg leading-relaxed text-muted-foreground">
                Tell a simulated robot what to do. Forge figures out how to train it, and shows you whether it worked.
              </p>

              <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap">
                <Button asChild size="lg" className="h-12 px-7 text-sm font-semibold shadow-lg shadow-primary/20">
                  <Link to="/showcase" className="gap-2">
                    <PlayCircle className="size-4" aria-hidden /> Watch a recorded run
                  </Link>
                </Button>
                {IS_SHOWCASE_ONLY
                  ? REPO_URL && (
                      <Button asChild variant="outline" size="lg" className="h-12 px-6 text-sm">
                        <a href={REPO_URL} target="_blank" rel="noreferrer" className="gap-2">
                          <Github className="size-4" aria-hidden /> Run it locally
                        </a>
                      </Button>
                    )
                  : (
                      <Button asChild variant="outline" size="lg" className="h-12 px-6 text-sm">
                        <Link to="/forge" className="gap-2">
                          Open Studio <ArrowRight className="size-4" aria-hidden />
                        </Link>
                      </Button>
                    )}
              </div>
            </div>

            <div className="relative min-w-0">
              <div className="absolute -inset-4 -z-10 rounded-3xl bg-primary/10 opacity-60 blur-2xl" />
              <div className="space-y-4 rounded-2xl border border-border bg-card/80 p-4 shadow-xl sm:p-5">
                {hero ? (
                  <>
                    <blockquote className="line-clamp-2 font-heading text-base font-bold leading-snug text-foreground sm:text-lg">
                      “{hero.goal}”
                    </blockquote>
                    <BeforeAfter slug={HERO_SHOWCASE_SLUG} data={hero} autoPlay />
                    {heroResult && (
                      <p className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-sm text-muted-foreground">
                        <span className="font-semibold text-foreground">{SCORE_ROLE_COPY.validated.label}</span>
                        {heroResult.seeds != null && <span>· {seedsLabel(heroResult.seeds)}</span>}
                        <EvidenceBadge claimReady={heroResult.claimReady} />
                        <Link
                          to={`/showcase/${HERO_SHOWCASE_SLUG}`}
                          className="ml-auto inline-flex min-h-10 items-center gap-1 font-medium text-primary underline-offset-4 hover:underline"
                        >
                          See how it got there <ArrowRight className="size-4" aria-hidden />
                        </Link>
                      </p>
                    )}
                  </>
                ) : (
                  <div className="aspect-[2/1] w-full animate-pulse rounded-xl bg-muted/50" aria-hidden />
                )}
              </div>
            </div>
          </div>
        </section>

        <section aria-labelledby="how-it-works" className="border-t border-border/60 bg-muted/20 px-4 py-14 sm:px-8 lg:py-16">
          <div className="mx-auto max-w-[1440px] space-y-8">
            <h2 id="how-it-works" className="font-heading text-2xl font-bold text-foreground sm:text-3xl">
              How it works
            </h2>
            <ol className="grid gap-4 md:grid-cols-3">
              {steps.map((st) => {
                const Icon = st.icon;
                return (
                  <li key={st.num} className="flex gap-4 rounded-2xl border border-border bg-card p-5">
                    <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-primary/10 text-primary">
                      <Icon className="size-5" aria-hidden />
                    </span>
                    <div className="space-y-1">
                      <h3 className="font-heading text-base font-bold text-foreground">
                        <span className="sr-only">Step {st.num}: </span>
                        {st.title}
                      </h3>
                      <p className="text-sm leading-relaxed text-muted-foreground">{st.description}</p>
                    </div>
                  </li>
                );
              })}
            </ol>
          </div>
        </section>

        <Gallery />
        <GpuEnvSection />
      </main>

      <SiteFooter />
    </div>
  );
}
