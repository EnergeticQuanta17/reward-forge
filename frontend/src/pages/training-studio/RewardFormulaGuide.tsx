import { useState } from "react";
import { ArrowDownToLine, ExternalLink, Search } from "lucide-react";
import catalog from "@/config/environment-reference.json";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

type Variable = { index: number; end?: number; name: string; description: string; unit: string; range: string };
type Reference = { source: { version: string; url: string; status: string }; documentationPath: string; observation: { variables: Variable[] }; action: { variables: Variable[] }; reward: { description: string }; layoutNotes: string; examples: { name: string; expression: string; description: string }[] };
const environmentReference = (environment: string) => (catalog.environments as unknown as Record<string, Reference>)[environment];

export function FormulaInputs({ environment, disabled, onInsert }: { environment: string; disabled: boolean; onInsert: (text: string) => void }) {
  const reference = environmentReference(environment);
  const [tab, setTab] = useState<"observation" | "action" | "reward">("observation");
  const [previous, setPrevious] = useState(false);
  const [query, setQuery] = useState("");
  const [indices, setIndices] = useState<Record<string, number>>({});
  if (!reference) return <p className="cycle-help">This environment has no verified input reference yet. Consult its implementation before using raw indices.</p>;
  const variables = tab === "reward" ? [] : reference[tab].variables;
  const filtered = variables.filter((v) => `${v.name} ${v.description} ${v.index} ${v.end ?? ""}`.toLowerCase().includes(query.toLowerCase()));
  const prefix = tab === "action" ? "action" : previous ? "prev_obs" : "obs";
  return <section className="formula-inputs" aria-label={`Input guide for ${environment}`}>
    <div className="formula-inputs__heading"><strong>Understand your inputs</strong><span>{environment}</span></div>
    <div className="formula-inputs__tabs" role="tablist" aria-label="Formula input types">{([['observation','Observations'],['action','Actions'],['reward','Base reward']] as const).map(([value,label]) => <button type="button" key={value} role="tab" aria-selected={tab === value} onClick={() => { setTab(value); setQuery(""); }}>{label}</button>)}</div>
    <div className="formula-inputs__body">
      {tab === "observation" && <><label className="formula-inputs__timing">Observation timing<select aria-label="Observation timing" value={previous ? "previous" : "current"} onChange={(e) => setPrevious(e.target.value === "previous")}><option value="current">Current step · obs</option><option value="previous">Before this action · prev_obs</option></select></label><p className="cycle-help">{previous ? "The observation before the current action. On the first step, this is the reset observation." : "The observation returned after the current action. Insert an input below to use it in your formula."}</p></>}
      {tab === "action" && <p className="cycle-help">The action just applied to the environment. A discrete action is one ID in <code>action[0]</code>.</p>}
      {variables.length > 6 && <div className="formula-inputs__search"><Search size={14} /><Input aria-label="Search formula inputs" placeholder="Search names or indices…" value={query} onChange={(e) => setQuery(e.target.value)} /></div>}
      {tab === "reward" ? <div className="formula-input-card"><div className="formula-input-card__title"><strong>Original environment reward</strong><button type="button" disabled={disabled} aria-label="Insert original_reward" onClick={() => onInsert('original_reward')}><ArrowDownToLine size={13} /><code>original_reward</code></button></div><p>The reward from this step, before your shaping terms are added. Your formula result × scale is added to this reward.</p><details><summary>How this environment rewards the agent</summary><pre>{reference.reward.description}</pre></details></div> : <div className="formula-inputs__list">{filtered.map((v) => {
        const key = `${tab}-${v.index}`;
        const index = indices[key] ?? v.index;
        const code = `${prefix}[${index}]`;
        const validIndex = Number.isInteger(index) && index >= v.index && index <= (v.end ?? v.index);
        return <article className="formula-input-card" key={key}><div className="formula-input-card__title"><strong>{v.name}</strong><button type="button" disabled={disabled || !validIndex} aria-label={`Insert ${code}`} onClick={() => onInsert(code)}><ArrowDownToLine size={13} /><code>{code}</code></button></div><p>{v.description}</p><span className="formula-input-card__range">{v.unit} · {v.range}</span>{v.end !== undefined && <label>Choose index ({v.index}–{v.end})<Input type="number" min={v.index} max={v.end} aria-label={`Index for ${v.name}`} value={Number.isFinite(index) ? index : ""} onChange={(e) => setIndices((old) => ({ ...old, [key]: e.target.value === "" ? NaN : Number(e.target.value) }))} /></label>}</article>;
      })}{!filtered.length && <p className="cycle-help">No inputs match your search.</p>}</div>}
    </div>
    <details className="formula-inputs__source"><summary>Layout and documentation</summary><p>{reference.layoutNotes}</p><p>Source version: {reference.source.version} · {reference.source.status}</p><a href={reference.documentationPath} target="_blank" rel="noreferrer">Full stored environment reference <ExternalLink size={12} /></a><a href={reference.source.url} target="_blank" rel="noreferrer">Official documentation <ExternalLink size={12} /></a></details>
  </section>;
}

export function FormulaMeaning({ environment, expression }: { environment: string; expression: string }) {
  const reference = environmentReference(environment);
  if (!expression.trim()) return null;
  const tokens = [...new Set(expression.match(/(?:prev_obs|obs|action)\[\s*\d+\s*\]|\boriginal_reward\b/g) ?? [])];
  if (!tokens.length) return null;
  return <div className="formula-meaning" aria-label="Inputs in this formula"><strong>Inputs in this formula</strong>{tokens.map((token) => {
    const index = Number(token.match(/\d+/)?.[0]);
    const variables = token.startsWith('action') ? reference?.action.variables : reference?.observation.variables;
    const variable = variables?.find((v) => index >= v.index && index <= (v.end ?? v.index));
    return <p key={token}><code>{token}</code><span>{token === 'original_reward' ? 'Base task reward' : `${token.startsWith('prev_obs') ? 'Previous: ' : ''}${variable?.name ?? 'Index not documented for this layout'}`}</span></p>;
  })}</div>;
}

export function FormulaExamples({ environment, disabled, onChoose }: { environment: string; disabled: boolean; onChoose: (name: string, expression: string) => void }) {
  const examples = environmentReference(environment)?.examples ?? [];
  if (!examples.length) return null;
  return <details className="formula-examples"><summary>Start from an explained example</summary>{examples.map((example) => <article key={example.name}><strong>{example.name}</strong><p className="cycle-help">{example.description}</p><code>{example.expression}</code><Button type="button" variant="outline" size="sm" disabled={disabled} onClick={() => onChoose(example.name, example.expression)}>Use {example.name.toLowerCase()}</Button></article>)}</details>;
}
