import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Plus, Target, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { useWebSocket } from "@/context/WebSocketContext";
import observationCatalog from "@/config/reward-observation-catalog.json";
import { FormulaInputs, FormulaMeaning, FormulaExamples } from "./RewardFormulaGuide";
import type { WebSocketMessage } from "@/types/websocket";

type Rule = { id: string; observation: string; condition: string; threshold?: number; reward: number; name?: string; expression?: string };
type Signal = { name: string; description: string; index?: number | string };
const conditionHelp: Record<string, string> = {
  Increases: "Triggers when the signal is higher than on the previous step.",
  Decreases: "Triggers when the signal is lower than on the previous step.",
  "Goes Above": "Triggers on each step where the signal exceeds your threshold.",
  "Goes Below": "Triggers on each step where the signal is below your threshold.",
  "Stays Stable": "Triggers when the change is below 1% of the previous magnitude, or 0.01.",
};
const needsThreshold = (condition: string) => ["Goes Above", "Goes Below"].includes(condition);
const conditions = ["Increases", "Decreases", "Goes Above", "Goes Below", "Stays Stable"];

export function LoopRewardEditor({ environment, locked, onApplied, onOpenLibrary }: { environment: string; locked: boolean; onApplied?: (id: string, name: string) => void; onOpenLibrary: () => void }) {
  const { connectionState, sendMessage, onMessage, offMessage } = useWebSocket();
  const [signals, setSignals] = useState<Signal[]>((observationCatalog as Record<string, Signal[]>)[environment] ?? []);
  const [rules, setRules] = useState<Rule[]>(() => {
    try { const saved = JSON.parse(sessionStorage.getItem(`loop-reward-${environment}`) ?? "null"); if (Array.isArray(saved)) return saved; } catch { /* Start with a new draft. */ }
    if (environment.startsWith("BipedalWalker")) return [{ id: crypto.randomUUID(), observation: "Horizontal speed", condition: "Increases", reward: 1 }, { id: crypto.randomUUID(), observation: "Hull angle speed", condition: "Stays Stable", reward: .5 }, { id: crypto.randomUUID(), observation: "Angular velocity", condition: "Increases", reward: -.05 }];
    return ((observationCatalog as Record<string, Signal[]>)[environment] ?? []).slice(0, 3).map((signal, i) => ({ id: crypto.randomUUID(), observation: signal.name, condition: i === 0 ? "Stays Stable" : "Increases", reward: [1, .5, -.05][i] }));
  });
  const expressionRef = useRef<HTMLTextAreaElement>(null);
  const insertionCursor = useRef<number | null>(null);
  const signalSelectRef = useRef<HTMLSelectElement>(null);
  const [adding, setAdding] = useState(false);
  const [draftMode, setDraftMode] = useState<"signal" | "formula">("signal");
  const [draftName, setDraftName] = useState("");
  const [draftExpression, setDraftExpression] = useState("");
  const [draftSignal, setDraftSignal] = useState("");
  const [draftCondition, setDraftCondition] = useState("Increases");
  const [draftThreshold, setDraftThreshold] = useState("");
  const [draftReward, setDraftReward] = useState("0.5");
  const [pending, setPending] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  useLayoutEffect(() => {
    if (insertionCursor.current === null) return;
    expressionRef.current?.focus({ preventScroll: true });
    expressionRef.current?.setSelectionRange(insertionCursor.current, insertionCursor.current);
    expressionRef.current?.scrollIntoView({ block: "nearest" });
    insertionCursor.current = null;
  }, [draftExpression]);
  useEffect(() => {
    if (adding) {
      signalSelectRef.current?.scrollIntoView({ block: "nearest" });
      signalSelectRef.current?.focus({ preventScroll: true });
    }
  }, [adding]);
  const appliedRef = useRef(onApplied);
  appliedRef.current = onApplied;
  const pendingRef = useRef<string | null>(null);
  useEffect(() => { try { sessionStorage.setItem(`loop-reward-${environment}`, JSON.stringify(rules)); } catch { /* Keep the in-memory draft when storage is unavailable. */ } }, [rules, environment]);
  useEffect(() => {
    const listener = (message: WebSocketMessage) => {
      if (message.type === "environment_details" && message.data.environment?.id === environment) setSignals(message.data.environment.observation_space?.observations ?? []);
      if (!pendingRef.current) return;
      if (message.type === "reward_policy_saved" && message.data.policy_id === pendingRef.current && message.data.environment_id === environment) {
        appliedRef.current?.(message.data.policy_id, message.data.policy_name);
        setStatus("Reward applied to your next run."); setPending(null); pendingRef.current = null;
      } else if (message.type === "reward_policy_validation_error") {
        setError((message.data.errors ?? ["Reward validation failed."]).join(" ")); setPending(null); pendingRef.current = null;
      } else if (message.type === "error" && /reward|policy/i.test(message.data.message ?? "")) {
        setError(message.data.message); setPending(null); pendingRef.current = null;
      }
    };
    onMessage(listener);
    if (connectionState.isConnected) sendMessage({ type: "get_environment_details", data: { environment_id: environment } });
    return () => offMessage(listener);
  }, [environment, connectionState.isConnected, sendMessage, onMessage, offMessage]);
  useEffect(() => {
    if (!pending) return;
    const timer = setTimeout(() => { setError("Saving timed out. Reconnect and try again."); setPending(null); pendingRef.current = null; }, 15000);
    return () => clearTimeout(timer);
  }, [pending]);
  const patch = (id: string, update: Partial<Rule>) => { setRules((previous) => previous.map((rule) => rule.id === id ? { ...rule, ...update } : rule)); setStatus(""); setError(""); };
  const valid = rules.length > 0 && rules.every((rule) => rule.condition === "Expression" ? Boolean(rule.name?.trim() && rule.expression?.trim()) && Number.isFinite(rule.reward) : signals.some((signal) => signal.name === rule.observation) && conditions.includes(rule.condition) && Number.isFinite(rule.reward) && (!needsThreshold(rule.condition) || Number.isFinite(rule.threshold)));
  const disabled = locked || Boolean(pending);
  const selectedSignal = signals.find((signal) => signal.name === draftSignal);
  const draftValid = draftMode === "formula" ? Boolean(draftName.trim() && draftExpression.trim()) && draftReward.trim() !== "" && Number.isFinite(Number(draftReward)) : Boolean(selectedSignal) && conditions.includes(draftCondition) && draftReward.trim() !== "" && Number.isFinite(Number(draftReward)) && (!needsThreshold(draftCondition) || (draftThreshold.trim() !== "" && Number.isFinite(Number(draftThreshold))));
  const add = () => {
    if (disabled || !draftValid) return;
    setRules((previous) => [...previous, {
      id: crypto.randomUUID(), reward: Number(draftReward),
      ...(draftMode === "formula" ? { observation: "", condition: "Expression", name: draftName.trim(), expression: draftExpression.trim() }
        : { observation: draftSignal, condition: draftCondition, ...(needsThreshold(draftCondition) ? { threshold: Number(draftThreshold) } : {}) }),
    }]);
    setAdding(false); setStatus(""); setError("");
  };
  const insertInput = (text: string) => {
    const field = expressionRef.current;
    const start = field?.selectionStart ?? draftExpression.length;
    const end = field?.selectionEnd ?? start;
    insertionCursor.current = start + text.length;
    setDraftExpression(draftExpression.slice(0, start) + text + draftExpression.slice(end));
  };
  const apply = () => {
    const id = `loop_${crypto.randomUUID()}`;
    const name = `${environment.replace(/-v\d+$/, "")} loop reward`;
    pendingRef.current = id; setPending(id); setError(""); setStatus("");
    if (!sendMessage({ type: "save_reward_policy", data: { policy: { id, name, environment_id: environment, rules, description: "Observation-based shaping configured in the learning loop." } } })) {
      pendingRef.current = null; setPending(null); setError("Connect to the backend to apply this reward.");
    }
  };
  return <div className="loop-reward-editor"><p className="cycle-help">Encourage the behaviours you want. These rules add shaping rewards to the environment's own reward.</p>

    <h4>Reward components</h4>
    {rules.map((rule, index) => <div className="loop-reward-component" key={rule.id}><div className="loop-reward-component__title"><Target size={19} /><strong>{rule.name || (environment.startsWith("BipedalWalker") ? ({ "Horizontal speed": "Forward progress", "Hull angle speed": "Stay upright", "Angular velocity": "Angular motion" } as Record<string, string>)[rule.observation] ?? rule.observation : rule.observation)}</strong><button type="button" disabled={disabled} aria-label={`Remove reward component ${index + 1}`} onClick={() => setRules((previous) => previous.filter((item) => item.id !== rule.id))}><Trash2 size={14} /></button></div><p className="loop-reward-condition-summary">{rule.condition === "Expression" ? "Custom formula" : rule.condition}{needsThreshold(rule.condition) ? ` ${rule.threshold ?? "…"}` : ""} · {rule.condition === "Expression" ? "Scale" : rule.reward < 0 ? "Penalty" : "Bonus"}</p><div className="loop-reward-weight"><input type="range" min={Math.min(-2, Number.isFinite(rule.reward) ? rule.reward : 0)} max={Math.max(2, Number.isFinite(rule.reward) ? rule.reward : 0)} step={.05} aria-label={`Reward weight ${index + 1}`} disabled={disabled} value={Number.isFinite(rule.reward) ? rule.reward : 0} onChange={(event) => patch(rule.id, { reward: Number(event.target.value) })} /><Input type="number" step={.05} aria-label={`Reward value ${index + 1}`} disabled={disabled} value={Number.isFinite(rule.reward) ? rule.reward : ""} onChange={(event) => patch(rule.id, { reward: event.target.value === "" ? NaN : Number(event.target.value) })} /></div>{rule.condition === "Expression" ? <details><summary>Edit formula</summary><label>Name<Input aria-label={`Custom reward name ${index + 1}`} disabled={disabled} value={rule.name ?? ""} onChange={(event) => patch(rule.id, { name: event.target.value })} /></label><Textarea aria-label={`Custom reward formula ${index + 1}`} disabled={disabled} value={rule.expression ?? ""} onChange={(event) => patch(rule.id, { expression: event.target.value })} /><FormulaMeaning environment={environment} expression={rule.expression ?? ""} /></details> : <details><summary>Edit condition</summary><label>Signal<select aria-label={`Reward signal ${index + 1}`} disabled={disabled} value={rule.observation} onChange={(event) => patch(rule.id, { observation: event.target.value })}>{signals.map((signal) => <option key={signal.name}>{signal.name}</option>)}</select></label><label>When<select aria-label={`Reward condition ${index + 1}`} disabled={disabled} value={rule.condition} onChange={(event) => patch(rule.id, { condition: event.target.value, threshold: rule.threshold ?? 0 })}>{conditions.map((condition) => <option key={condition}>{condition}</option>)}</select></label>{["Goes Above", "Goes Below"].includes(rule.condition) && <Input type="number" step="any" disabled={disabled} aria-label={`Reward threshold ${index + 1}`} value={rule.threshold ?? ""} onChange={(event) => patch(rule.id, { threshold: event.target.value === "" ? NaN : Number(event.target.value) })} />}</details>}</div>)}
    {signals.length === 0 && <p className="cycle-help">No named signals are available. Define a custom formula using the environment's raw observations.</p>}
    {adding && <form className="loop-reward-composer" aria-label="New reward component" onSubmit={(event) => { event.preventDefault(); add(); }}>
      <h4>Add a reward component</h4>
      <label htmlFor="loop-new-mode">Component type</label><select id="loop-new-mode" value={draftMode} disabled={disabled} onChange={(event) => { const mode = event.target.value as "signal" | "formula"; setDraftMode(mode); setDraftReward(mode === "formula" ? "1" : "0.5"); }}><option value="signal" disabled={!signals.length}>Signal condition</option><option value="formula">Custom formula</option></select>
      {draftMode === "formula" ? <>
        <label htmlFor="loop-new-name">Reward name</label><Input id="loop-new-name" placeholder="e.g. Smooth upright balance" disabled={disabled} value={draftName} onChange={(event) => setDraftName(event.target.value)} />
        <label htmlFor="loop-new-expression">Reward formula</label><Textarea ref={expressionRef} id="loop-new-expression" rows={4} placeholder="Build a formula with the inputs above…" disabled={disabled} value={draftExpression} onChange={(event) => setDraftExpression(event.target.value)} />
        <FormulaMeaning environment={environment} expression={draftExpression} />
        <FormulaInputs environment={environment} disabled={disabled} onInsert={insertInput} />
        <FormulaExamples environment={environment} disabled={disabled} onChoose={(name, expression) => { if (!draftName.trim()) setDraftName(name); setDraftExpression(expression); }} />
        <details className="loop-formula-reference"><summary>Formula syntax</summary><p>Combine numeric inputs using +, −, *, / and **. Available functions: abs, min, max, clip, sqrt, sin, cos. Conditions: <code>1 if obs[0] &gt; 0 else -1</code>. Use the guide to check what an index means for this environment.</p></details>
      </> : <><p className="cycle-help">Choose a signal from {environment}. You can use the same signal with different conditions.</p>
      <label htmlFor="loop-new-signal">Environment signal</label>
      <select ref={signalSelectRef} id="loop-new-signal" value={draftSignal} disabled={disabled} onChange={(event) => setDraftSignal(event.target.value)}>
        <option value="" disabled>Choose a signal…</option>
        {signals.map((signal) => <option key={signal.name} value={signal.name}>{signal.name}</option>)}
      </select>
      {selectedSignal && <p className="cycle-help">{selectedSignal.description}</p>}
      <label htmlFor="loop-new-condition">When to trigger</label>
      <select id="loop-new-condition" value={draftCondition} disabled={disabled} onChange={(event) => setDraftCondition(event.target.value)}>{conditions.map((condition) => <option key={condition}>{condition}</option>)}</select>
      <p className="cycle-help">{conditionHelp[draftCondition]}</p>
      {needsThreshold(draftCondition) && <><label htmlFor="loop-new-threshold">Threshold</label><Input id="loop-new-threshold" type="number" step="any" placeholder="Enter a threshold" disabled={disabled} value={draftThreshold} onChange={(event) => setDraftThreshold(event.target.value)} /></>}
      </>}
      <label htmlFor="loop-new-reward">{draftMode === "formula" ? "Formula scale" : "Bonus or penalty"}</label><Input id="loop-new-reward" type="number" step="any" disabled={disabled} value={draftReward} onChange={(event) => setDraftReward(event.target.value)} />
      <p className="cycle-help">{draftMode === "formula" ? "The formula result × scale is added to the original environment reward each step. Apply reward validates your formula on the backend." : "A positive value adds a bonus; a negative value applies a penalty whenever this condition matches."}</p>
      <div className="loop-reward-composer__actions"><Button type="button" variant="outline" disabled={disabled} onClick={() => setAdding(false)}>Cancel</Button><Button type="submit" disabled={disabled || !draftValid}>Add reward component</Button></div>
    </form>}
    {!adding && <Button variant="outline" disabled={disabled} onClick={() => { setDraftMode(signals.length ? "signal" : "formula"); setDraftName(""); setDraftExpression(""); setDraftSignal(""); setDraftCondition("Increases"); setDraftThreshold(""); setDraftReward(signals.length ? "0.5" : "1"); setAdding(true); }}><Plus size={16} />Add component</Button>}
    <Button className="loop-reward-apply" disabled={disabled || adding || !connectionState.isConnected || !valid} onClick={apply}>{pending ? "Applying…" : "Apply reward"}</Button>
    {error && <p role="alert" className="text-destructive text-xs">{error}</p>}{status && <p role="status" className="cycle-help">{status}</p>}
    <p className="loop-reward-tip">Tip: start with small weights. Larger shaping rewards can outweigh your task's original objective.{!connectionState.isConnected && " Connect to the backend to apply your draft."}</p><Button variant="ghost" disabled={locked} onClick={onOpenLibrary}>Open reward library</Button>
  </div>;
}
