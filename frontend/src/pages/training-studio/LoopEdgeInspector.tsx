import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { Pin, X, ChevronLeft, ChevronRight } from 'lucide-react';
import { API_BASE } from '@/lib/backend';
import observationCatalog from '@/config/reward-observation-catalog.json';

export type EdgeInspection = { id: string; x: number; y: number; pinned: boolean };
type Run = { session_id: string; run_id: string; environment_id: string; algorithm_name: string; live: boolean; trace_available: boolean };
type Tensor = { dtype: string; shape: number[]; values: (number | null)[]; preview: boolean };
type Payload = Tensor | Record<string, Tensor> | null;
type Sample = { episode: number; step: number; observation: Payload; next_observation: Payload; action: Payload; reward: number | null; terminated: boolean; truncated: boolean; update: Record<string, number | null>; update_note?: string };
type Trace = { samples: Sample[]; sampling: string; source: string };
const flows: Record<string, { title: string; route: string; description: string }> = {
  action: { title: 'Action', route: 'Policy → Environment', description: 'The action applied to the environment, after clipping or scaling by the learner.' },
  'next-observation': { title: 'Next observation', route: 'Environment → Observation', description: 'The observation returned by this environment step. A terminal state is shown before auto-reset.' },
  perception: { title: 'Policy input', route: 'Observation → Policy', description: 'The observation used by the policy to choose this step’s action.' },
  feedback: { title: 'Step reward', route: 'Environment → Reward', description: 'The scalar reward returned for this transition; this is not the episode total.' },
  experience: { title: 'Learning reward', route: 'Reward → Learn', description: 'The reward supplied to the learner for this transition.' },
  transition: { title: 'Experience', route: 'Observation → Learn', description: 'One sampled transition: observation, action, reward, next observation, and episode-end flags. Algorithms assemble these into batches or rollouts.' },
  update: { title: 'Policy update', route: 'Learn → Policy', description: 'The learner changes policy parameters. These are the most recently logged update statistics, not a parameter tensor or proof of an update at this step.' },
};
function TensorView({ value, names = [] }: { value: Payload; names?: string[] }) {
  if (!value) return <p className="edge-data-empty">Not captured for this step.</p>;
  if (!('values' in value)) return <>{Object.entries(value).map(([key, item]) => <div key={key}><strong>{key}</strong><TensorView value={item} /></div>)}</>;
  const tensor = value as Tensor;
  return <div><div className="edge-data-type">{tensor.dtype} · shape [{tensor.shape.join(', ')}]{tensor.preview ? ' · first 64 values (preview)' : ''}</div>
    {names.length === tensor.values.length && tensor.shape.length === 1 ? <dl className="edge-data-values">{tensor.values.map((number, i) => <div key={i}><dt>{names[i]}</dt><dd>{number === null ? 'Non-finite' : Number(number.toPrecision(7))}</dd></div>)}</dl> : <pre>{JSON.stringify(tensor.values, null, 2)}</pre>}</div>;
}
export function LoopEdgeInspector({ inspection, environment, sessionId, onClose, onPin, onEnter, onLeave }: {
  inspection: EdgeInspection | null; environment: string; sessionId?: string | null;
  onClose: () => void; onPin: () => void; onEnter: () => void; onLeave: () => void;
}) {
  const [viewport, setViewport] = useState({ width: window.innerWidth, height: window.innerHeight });
  useEffect(() => {
    const resize = () => setViewport({ width: window.innerWidth, height: window.innerHeight });
    window.addEventListener('resize', resize);
    return () => window.removeEventListener('resize', resize);
  }, []);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState('');
  const [trace, setTrace] = useState<Trace | null>(null);
  const [index, setIndex] = useState(0);
  const [status, setStatus] = useState('');
  const open = Boolean(inspection);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setStatus('Loading runs…');
    fetch(`${API_BASE}/loop-traces`, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error();
      return response.json();
    }).then(data => {
      const sources: Run[] = data.runs ?? [];
      setRuns(sources);
      setSelected(previous => sources.some(run => `${run.session_id}/${run.run_id}` === previous) ? previous : (() => {
        const run = sources.find(run => run.session_id === sessionId && run.trace_available) ?? sources.find(run => run.environment_id === environment && run.trace_available) ?? sources.find(run => run.trace_available) ?? sources[0];
        return run ? `${run.session_id}/${run.run_id}` : '';
      })());
      setStatus(sources.length ? '' : 'No recorded runs yet. Step samples appear when a supported training run starts.');
    }).catch(() => { if (!controller.signal.aborted) setStatus('Run data unavailable. Connect the backend to inspect recorded samples.'); });
    return () => controller.abort();
  }, [open, environment, sessionId]);
  const run = runs.find(run => `${run.session_id}/${run.run_id}` === selected);
  useEffect(() => {
    setTrace(null);
    setIndex(0);
    if (!open || !run) return;
    if (!run.trace_available) { setStatus('Step data unavailable for this run. Older runs and unsupported trainers have no recorded trace.'); return; }
    const controller = new AbortController();
    setStatus('Loading step samples…');
    const load = () => fetch(`${API_BASE}/sessions/${encodeURIComponent(run.session_id)}/runs/${encodeURIComponent(run.run_id)}/trace`, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error();
      return response.json();
    }).then(data => { setTrace(data); setStatus(data.samples.length ? '' : 'No sampled steps yet. Waiting for the learner…'); }).catch(() => {
      if (!controller.signal.aborted) { setTrace(null); setStatus('Step data unavailable. The run trace could not be loaded.'); }
    });
    void load();
    const timer = run.live ? window.setInterval(load, 2500) : undefined;
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [open, run]);
  useEffect(() => {
    if (!open) return;
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose(); };
    window.addEventListener('keydown', escape);
    return () => window.removeEventListener('keydown', escape);
  }, [open, onClose]);
  if (!inspection) return null;
  const flow = flows[inspection.id];
  if (!flow) return null;
  const sample = trace?.samples[Math.min(index, trace.samples.length - 1)];
  const names = ((observationCatalog as Record<string, { name: string }[]>)[run?.environment_id ?? ''] ?? []).map(signal => signal.name);
  const width = Math.min(380, viewport.width - 24);
  const left = Math.max(12, Math.min(inspection.x + 12, viewport.width - width - 12));
  const top = Math.max(12, Math.min(inspection.y + 12, viewport.height - 540));
  return createPortal(<section role="dialog" aria-label="Edge data inspector" className="loop-edge-inspector" style={{ left, top, width, maxHeight: `calc(100dvh - ${top + 12}px)` }} onMouseEnter={onEnter} onMouseLeave={onLeave}>
    <header><div><span className="cycle-eyebrow">FLOW DATA</span><h3>{flow.title}</h3></div><button type="button" aria-label={inspection.pinned ? 'Inspector pinned' : 'Pin inspector'} aria-pressed={inspection.pinned} onClick={onPin}><Pin size={16} /></button><button type="button" aria-label="Close edge inspector" onClick={onClose}><X size={16} /></button></header>
    <div className="edge-data-content"><strong className="edge-data-route">{flow.route}</strong><p>{flow.description}</p>
      <label className="edge-data-source">Source run<select aria-label="Source run" value={selected} onChange={event => setSelected(event.target.value)}>{runs.length ? runs.map(run => <option key={`${run.session_id}/${run.run_id}`} value={`${run.session_id}/${run.run_id}`}>{run.environment_id} · {run.algorithm_name} · {run.run_id.slice(0, 12)}{run.live ? ' · live' : ''}{!run.trace_available ? ' · no trace' : ''}</option>) : <option value="">No runs available</option>}</select></label>
      {run && <><span className="edge-data-provenance">{run.live ? 'Live training' : 'Recorded training'} · {run.environment_id}</span><small className="edge-data-run-id">Run {run.run_id} · Session {run.session_id}</small></>}
      {run && run.environment_id !== environment && <p className="edge-data-empty">This source uses {run.environment_id}; the loop is configured for {environment}.</p>}
      {status && <p role="status" className="edge-data-empty">{status}</p>}
      {sample && <><div className="edge-data-step"><button type="button" aria-label="Previous sampled step" disabled={index === 0} onClick={() => setIndex(index - 1)}><ChevronLeft size={16} /></button><strong>Episode {sample.episode} · Step {sample.step}</strong><button type="button" aria-label="Next sampled step" disabled={index >= (trace?.samples.length ?? 0) - 1} onClick={() => setIndex(index + 1)}><ChevronRight size={16} /></button></div>
        <input aria-label="Sampled step" type="range" min={0} max={Math.max(0, (trace?.samples.length ?? 1) - 1)} value={index} onChange={event => setIndex(Number(event.target.value))} />
        <div className="edge-data-payload" aria-label="Flow payload">
          {inspection.id === 'action' ? <TensorView value={sample.action} /> : inspection.id === 'next-observation' ? <TensorView value={sample.next_observation} names={names} /> : inspection.id === 'perception' ? <TensorView value={sample.observation} names={names} /> : ['feedback', 'experience'].includes(inspection.id) ? <><div className="edge-data-type">scalar · step reward</div><pre>{sample.reward ?? 'Non-finite reward'}</pre></> : inspection.id === 'update' ? <>{Object.keys(sample.update).length ? <pre>{JSON.stringify(sample.update, null, 2)}</pre> : <p>No learner update statistics recorded at this sample.</p>}<small>{sample.update_note ?? 'Latest logged learner statistics; updates are not aligned with every environment step.'}</small></> : <><h4>Observation</h4><TensorView value={sample.observation} names={names} /><h4>Action</h4><TensorView value={sample.action} /><h4>Reward</h4><pre>{sample.reward ?? 'Non-finite reward'}</pre><h4>Next observation</h4><TensorView value={sample.next_observation} names={names} /><small>Terminated: {String(sample.terminated)} · Truncated: {String(sample.truncated)}</small></>}
        </div><small className="edge-data-sampling">{trace?.sampling} Values are from the learner’s environment interface; wrappers may transform observations or rewards.</small></>}
    </div>
  </section>, document.body);
}
