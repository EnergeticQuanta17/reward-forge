import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { RewardCandidate } from "./forge-data";
import { fmtValue } from "./forge-verdict";

/*
 * Small, dependency-free SVG charts for the Forge report. Every mark is drawn from API data
 * (candidate scores, diagnostics.train_curve, validation estimates); nothing is interpolated
 * or smoothed. Colors come from theme tokens so light and dark mode each use their own steps.
 */

const C = {
  primary: "hsl(var(--primary))",
  other: "hsl(var(--muted-foreground))",
  warn: "hsl(var(--warning))",
  good: "hsl(var(--success))",
  grid: "hsl(var(--border))",
  axis: "hsl(var(--muted-foreground))",
  surface: "hsl(var(--card))",
};

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    setWidth(Math.round(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** ~count "nice" ticks covering [min, max]. */
function niceTicks(min: number, max: number, count = 4): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

function fmtTick(v: number, span: number): string {
  const digits = span < 2 ? 2 : span < 20 ? 1 : 0;
  return fmtValue(v, null, digits);
}

function Tooltip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  // Flip to the left of the pointer near the right edge.
  const left = x > width - 200 ? undefined : x + 12;
  const right = x > width - 200 ? width - x + 12 : undefined;
  return (
    <div
      role="status"
      className="pointer-events-none absolute z-10 w-max max-w-[240px] rounded-md border border-border bg-popover px-2.5 py-2 text-xs text-popover-foreground shadow-md"
      style={{ left, right, top: Math.max(0, y - 12) }}
    >
      {children}
    </div>
  );
}

function LegendItem({ swatch, label }: { swatch: ReactNode; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <svg width="18" height="10" aria-hidden className="shrink-0">
        {swatch}
      </svg>
      {label}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* 1. Progress across generations: every candidate + best-so-far line  */
/* ------------------------------------------------------------------ */

export interface GenerationProgressProps {
  candidates: RewardCandidate[];
  direction: "maximize" | "minimize";
  winnerId: string | null;
  unit: string | null;
  threshold: number | null;
  /** Default-reward estimate from the final re-test (validation baseline). */
  defaultReward: number | null;
  controlLabel?: string;
  /** settings.random_baseline_fitness: fitness of a random-action policy. */
  randomBaseline: number | null;
}

export function GenerationProgressChart({
  candidates,
  direction,
  winnerId,
  unit,
  threshold,
  defaultReward,
  controlLabel = "Default reward",
  randomBaseline,
}: GenerationProgressProps) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ c: RewardCandidate; x: number; y: number } | null>(null);
  const [showRefs, setShowRefs] = useState(false);

  const scored = useMemo(
    () => candidates.filter((c) => c.status === "evaluated" && typeof c.score === "number"),
    [candidates],
  );
  const gens = useMemo(() => Array.from(new Set(scored.map((c) => c.generation))).sort((a, b) => a - b), [scored]);
  const better = (a: number, b: number) => (direction === "maximize" ? a > b : a < b);

  // Best per generation and best-so-far, over all scored candidates.
  const perGen = gens.map((g) => {
    const cs = scored.filter((c) => c.generation === g);
    const best = cs.reduce((acc, c) => (acc == null || better(c.score as number, acc) ? (c.score as number) : acc), null as number | null);
    return { g, cs, best };
  });
  let running: number | null = null;
  const bestSoFar = perGen.map(({ g, best }) => {
    if (best != null && (running == null || better(best, running))) running = best;
    return { g, value: running };
  });

  if (scored.length === 0) return null;

  const refs = showRefs
    ? [
        defaultReward != null ? { key: "default", value: defaultReward, label: controlLabel, color: C.other, dash: "5 4" } : null,
        randomBaseline != null ? { key: "random", value: randomBaseline, label: "Random actions", color: C.other, dash: "1.5 3" } : null,
      ].filter(Boolean) as { key: string; value: number; label: string; color: string; dash: string }[]
    : [];
  const targetRef = threshold != null ? { value: threshold, label: "Target" } : null;

  const values = [
    ...scored.map((c) => c.score as number),
    ...refs.map((r) => r.value),
    ...(targetRef ? [targetRef.value] : []),
  ];
  let yMin = Math.min(...values);
  let yMax = Math.max(...values);
  const pad = (yMax - yMin || Math.abs(yMax) || 1) * 0.1;
  yMin -= pad;
  yMax += pad;
  const ticks = niceTicks(yMin, yMax, 4);
  yMin = Math.min(yMin, ticks[0]);
  yMax = Math.max(yMax, ticks[ticks.length - 1]);

  const H = 240;
  const M = { top: 14, right: 14, bottom: 30, left: 44 };
  const innerW = Math.max(0, width - M.left - M.right);
  const innerH = H - M.top - M.bottom;
  const band = gens.length ? innerW / gens.length : innerW;
  const xOf = (g: number) => M.left + band * gens.indexOf(g) + band / 2;
  const yOf = (v: number) => M.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH;
  const span = yMax - yMin;

  const steps = bestSoFar.filter((p) => p.value != null) as { g: number; value: number }[];
  const stepPath = steps.length
    ? steps
        .map((p, i) => (i === 0 ? `M${xOf(p.g) - band * 0.32},${yOf(p.value)} H${xOf(p.g)}` : `H${xOf(p.g)} V${yOf(p.value)}`))
        .join(" ") + ` H${xOf(steps[steps.length - 1].g) + band * 0.32}`
    : "";

  const firstBest = perGen[0]?.best ?? null;
  const finalBest = bestSoFar[bestSoFar.length - 1]?.value ?? null;
  const flaggedCount = scored.filter((c) => (c.flags || []).length > 0).length;

  return (
    <figure className="space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <figcaption className="text-sm text-muted-foreground">
          {gens.length > 1 && firstBest != null && finalBest != null ? (
            <>
              Best search score went from <strong className="font-semibold text-foreground">{fmtValue(firstBest, unit)}</strong> in generation{" "}
              {gens[0] + 1} to <strong className="font-semibold text-foreground">{fmtValue(finalBest, unit)}</strong> by generation{" "}
              {gens[gens.length - 1] + 1}.
            </>
          ) : (
            <>Each dot is one reward Forge tried (search score on the goal metric).</>
          )}
        </figcaption>
        {defaultReward != null || randomBaseline != null ? (
          <label className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={showRefs}
              onChange={(e) => setShowRefs(e.target.checked)}
              className="size-3.5 accent-[hsl(var(--primary))]"
            />
            Show control &amp; random baselines
          </label>
        ) : null}
      </div>

      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[0.6875rem] text-muted-foreground">
        <LegendItem swatch={<circle cx="9" cy="5" r="4" fill={C.other} fillOpacity={0.55} />} label="Reward tried" />
        <LegendItem swatch={<circle cx="9" cy="5" r="4.5" fill={C.primary} />} label="Winner" />
        {flaggedCount > 0 && <LegendItem swatch={<circle cx="9" cy="5" r="3.5" fill="none" stroke={C.warn} strokeWidth="2" />} label="Flagged (possible cheating)" />}
        <LegendItem swatch={<line x1="1" x2="17" y1="5" y2="5" stroke={C.primary} strokeWidth="2" />} label="Best so far" />
        {targetRef && <LegendItem swatch={<line x1="1" x2="17" y1="5" y2="5" stroke={C.good} strokeWidth="1.5" strokeDasharray="4 3" />} label="Target" />}
      </div>

      <div ref={wrapRef} className="relative w-full" onMouseLeave={() => setHover(null)}>
        {width > 0 && (
          <svg width={width} height={H} role="img" aria-label={`Goal metric for each reward across ${gens.length} generations`}>
            {/* grid + y axis */}
            {ticks.map((t) => (
              <g key={t}>
                <line x1={M.left} x2={width - M.right} y1={yOf(t)} y2={yOf(t)} stroke={C.grid} strokeWidth={1} />
                <text x={M.left - 6} y={yOf(t)} dy="0.32em" textAnchor="end" fontSize="10" fill={C.axis} className="font-mono">
                  {fmtTick(t, span)}
                </text>
              </g>
            ))}
            {/* x axis labels */}
            {gens.map((g) => (
              <text key={g} x={xOf(g)} y={H - 10} textAnchor="middle" fontSize="11" fill={C.axis}>
                Gen {g + 1}
              </text>
            ))}
            {/* reference lines */}
            {refs.map((r) => (
              <g key={r.key}>
                <line x1={M.left} x2={width - M.right} y1={yOf(r.value)} y2={yOf(r.value)} stroke={r.color} strokeWidth={1.5} strokeDasharray={r.dash} />
                <text x={width - M.right - 2} y={yOf(r.value) - 4} textAnchor="end" fontSize="10" fill={C.axis}>
                  {r.label} {fmtValue(r.value, unit)}
                </text>
              </g>
            ))}
            {targetRef && (
              <g>
                <line x1={M.left} x2={width - M.right} y1={yOf(targetRef.value)} y2={yOf(targetRef.value)} stroke={C.good} strokeWidth={1.5} strokeDasharray="4 3" />
                <text x={M.left + 4} y={yOf(targetRef.value) - 4} fontSize="10" fill={C.good}>
                  Target {fmtValue(targetRef.value, unit)}
                </text>
              </g>
            )}
            {/* best-so-far step line */}
            <path d={stepPath} fill="none" stroke={C.primary} strokeWidth={2} strokeLinejoin="round" />
            {/* candidate dots */}
            {perGen.map(({ g, cs }) =>
              cs.map((c, i) => {
                const n = cs.length;
                const spread = Math.min(16, band / (n + 1));
                const x = xOf(g) + (i - (n - 1) / 2) * spread;
                const y = yOf(c.score as number);
                const isWinner = c.id === winnerId;
                const flagged = (c.flags || []).length > 0;
                const label = `${c.label}: ${fmtValue(c.score, unit)}${isWinner ? ", winner" : ""}${flagged ? ", flagged" : ""}`;
                return (
                  <g key={c.id}>
                    {flagged && !isWinner ? (
                      <circle cx={x} cy={y} r={4.5} fill={C.surface} stroke={C.warn} strokeWidth={2} />
                    ) : (
                      <circle
                        cx={x}
                        cy={y}
                        r={isWinner ? 6.5 : 5}
                        fill={isWinner ? C.primary : C.other}
                        fillOpacity={isWinner ? 1 : 0.55}
                        stroke={C.surface}
                        strokeWidth={2}
                      />
                    )}
                    <circle
                      cx={x}
                      cy={y}
                      r={12}
                      fill="transparent"
                      tabIndex={0}
                      role="button"
                      aria-label={label}
                      className="cursor-pointer outline-none focus-visible:stroke-ring"
                      stroke="transparent"
                      strokeWidth={2}
                      onMouseEnter={() => setHover({ c, x, y })}
                      onFocus={() => setHover({ c, x, y })}
                      onBlur={() => setHover(null)}
                    />
                  </g>
                );
              }),
            )}
          </svg>
        )}
        {hover && (
          <Tooltip x={hover.x} y={hover.y} width={width}>
            <div className="font-semibold text-foreground">{hover.c.label}</div>
            <div className="text-muted-foreground">Generation {hover.c.generation + 1}{hover.c.id === winnerId ? " · winner" : ""}</div>
            <div className="mt-1 font-mono tabular-nums">
              {fmtValue(hover.c.score, unit)}
              {hover.c.diagnostics?.fitness_std != null && <span className="text-muted-foreground"> ± {fmtValue(hover.c.diagnostics.fitness_std)}</span>}
            </div>
            {hover.c.judge && !hover.c.judge.skipped && (
              <div className="text-muted-foreground">Video judge: {hover.c.judge.alignment}/10 aligned</div>
            )}
            {(hover.c.flags || []).length > 0 && (
              <div className="mt-0.5 text-amber-700 dark:text-amber-300">⚠ {(hover.c.flags || []).map((f) => f.code.replace(/_/g, " ")).join(", ")}</div>
            )}
          </Tooltip>
        )}
      </div>

      <details className="text-xs">
        <summary className="cursor-pointer text-primary hover:underline">Show as table</summary>
        <div className="mt-2 overflow-x-auto rounded-lg border border-border">
          <table className="w-full text-left">
            <thead className="border-b border-border bg-muted/60 text-[0.6875rem] text-muted-foreground">
              <tr>
                <th className="px-3 py-1.5">Gen</th>
                <th className="px-3 py-1.5">Reward</th>
                <th className="px-3 py-1.5 text-right">Score</th>
                <th className="px-3 py-1.5 text-right">Judge</th>
                <th className="px-3 py-1.5">Flags</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {scored.map((c) => (
                <tr key={c.id}>
                  <td className="px-3 py-1.5 font-mono">{c.generation + 1}</td>
                  <td className="px-3 py-1.5">{c.label}{c.id === winnerId ? " (winner)" : ""}</td>
                  <td className="px-3 py-1.5 text-right font-mono tabular-nums">{fmtValue(c.score)}</td>
                  <td className="px-3 py-1.5 text-right font-mono">{c.judge && !c.judge.skipped ? `${c.judge.alignment}/10` : "—"}</td>
                  <td className="px-3 py-1.5 text-muted-foreground">{(c.flags || []).map((f) => f.code.replace(/_/g, " ")).join(", ") || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

/* ------------------------------------------------------------------ */
/* 2. Training curves: goal metric during training, winner highlighted */
/* ------------------------------------------------------------------ */

export function TrainingCurvesChart({
  candidates,
  winnerId,
  unit,
  threshold,
}: {
  candidates: RewardCandidate[];
  winnerId: string | null;
  unit: string | null;
  threshold: number | null;
}) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const [hoverEp, setHoverEp] = useState<number | null>(null);

  const series = useMemo(
    () =>
      candidates
        .map((c) => ({
          c,
          pts: (c.diagnostics?.train_curve || [])
            .filter((p) => typeof p.fitness === "number")
            .map((p) => ({ x: p.episode, y: p.fitness as number })),
        }))
        .filter((s) => s.pts.length > 1)
        // Winner drawn last so it sits on top.
        .sort((a, b) => Number(a.c.id === winnerId) - Number(b.c.id === winnerId)),
    [candidates, winnerId],
  );
  if (series.length === 0) return null;

  const xs = series.flatMap((s) => s.pts.map((p) => p.x));
  const ys = series.flatMap((s) => s.pts.map((p) => p.y)).concat(threshold != null ? [threshold] : []);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const pad = (yMax - yMin || 1) * 0.08;
  yMin -= pad;
  yMax += pad;
  const yTicks = niceTicks(yMin, yMax, 4);
  yMin = Math.min(yMin, yTicks[0]);
  yMax = Math.max(yMax, yTicks[yTicks.length - 1]);

  const H = 220;
  const M = { top: 12, right: 14, bottom: 30, left: 44 };
  const innerW = Math.max(0, width - M.left - M.right);
  const innerH = H - M.top - M.bottom;
  const xOf = (v: number) => M.left + ((v - xMin) / (xMax - xMin || 1)) * innerW;
  const yOf = (v: number) => M.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH;
  const xTicks = niceTicks(xMin, xMax, Math.max(2, Math.min(5, Math.floor(innerW / 90))));
  const winner = series.find((s) => s.c.id === winnerId);

  const nearest = (pts: { x: number; y: number }[], x: number) =>
    pts.reduce((best, p) => (Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best), pts[0]);

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const px = e.clientX - rect.left;
    const ep = xMin + ((px - M.left) / (innerW || 1)) * (xMax - xMin);
    setHoverEp(Math.max(xMin, Math.min(xMax, ep)));
  };

  const hoverRows =
    hoverEp != null
      ? series
          .map((s) => ({ s, p: nearest(s.pts, hoverEp) }))
          .sort((a, b) => b.p.y - a.p.y)
      : [];

  return (
    <figure className="space-y-3">
      <figcaption className="text-sm text-muted-foreground">
        How each reward's goal metric moved while the agent was training. Noisy by nature; final scores come from separate test episodes.
      </figcaption>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[0.6875rem] text-muted-foreground">
        {winner && <LegendItem swatch={<line x1="1" x2="17" y1="5" y2="5" stroke={C.primary} strokeWidth="2" />} label={`Winner · ${winner.c.label}`} />}
        <LegendItem swatch={<line x1="1" x2="17" y1="5" y2="5" stroke={C.other} strokeOpacity={0.5} strokeWidth="1.5" />} label="Other rewards" />
        {threshold != null && <LegendItem swatch={<line x1="1" x2="17" y1="5" y2="5" stroke={C.good} strokeWidth="1.5" strokeDasharray="4 3" />} label="Target" />}
      </div>
      <div ref={wrapRef} className="relative w-full">
        {width > 0 && (
          <svg width={width} height={H} role="img" aria-label="Goal metric during training for each reward">
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={M.left} x2={width - M.right} y1={yOf(t)} y2={yOf(t)} stroke={C.grid} />
                <text x={M.left - 6} y={yOf(t)} dy="0.32em" textAnchor="end" fontSize="10" fill={C.axis} className="font-mono">
                  {fmtTick(t, yMax - yMin)}
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <text key={t} x={xOf(t)} y={H - 10} textAnchor="middle" fontSize="10" fill={C.axis} className="font-mono">
                {t.toLocaleString()}
              </text>
            ))}
            <text x={width - M.right} y={H - 10} dy="-1.2em" textAnchor="end" fontSize="10" fill={C.axis}>
              training episode →
            </text>
            {threshold != null && (
              <line x1={M.left} x2={width - M.right} y1={yOf(threshold)} y2={yOf(threshold)} stroke={C.good} strokeWidth={1.5} strokeDasharray="4 3" />
            )}
            {series.map(({ c, pts }) => {
              const isWinner = c.id === winnerId;
              return (
                <path
                  key={c.id}
                  d={pts.map((p, i) => `${i ? "L" : "M"}${xOf(p.x).toFixed(1)},${yOf(p.y).toFixed(1)}`).join(" ")}
                  fill="none"
                  stroke={isWinner ? C.primary : C.other}
                  strokeOpacity={isWinner ? 1 : 0.4}
                  strokeWidth={isWinner ? 2 : 1.5}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              );
            })}
            {hoverEp != null && (
              <>
                <line x1={xOf(hoverEp)} x2={xOf(hoverEp)} y1={M.top} y2={M.top + innerH} stroke={C.axis} strokeOpacity={0.5} />
                {winner && (() => {
                  const p = nearest(winner.pts, hoverEp);
                  return <circle cx={xOf(p.x)} cy={yOf(p.y)} r={4.5} fill={C.primary} stroke={C.surface} strokeWidth={2} />;
                })()}
              </>
            )}
            <rect
              x={M.left}
              y={M.top}
              width={innerW}
              height={innerH}
              fill="transparent"
              onMouseMove={onMove}
              onMouseLeave={() => setHoverEp(null)}
            />
          </svg>
        )}
        {hoverEp != null && (
          <Tooltip x={xOf(hoverEp)} y={M.top} width={width}>
            <div className="mb-1 font-mono text-muted-foreground">episode ≈ {Math.round(hoverRows[0]?.p.x ?? hoverEp).toLocaleString()}</div>
            {hoverRows.map(({ s, p }) => (
              <div key={s.c.id} className={`flex justify-between gap-3 ${s.c.id === winnerId ? "font-semibold text-foreground" : "text-muted-foreground"}`}>
                <span className="min-w-0 truncate">{s.c.label}</span>
                <span className="shrink-0 whitespace-nowrap font-mono tabular-nums">{fmtValue(p.y, unit)}</span>
              </div>
            ))}
          </Tooltip>
        )}
      </div>
    </figure>
  );
}
