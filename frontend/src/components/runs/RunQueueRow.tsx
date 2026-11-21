import { useState } from 'react';
import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { formatDistanceToNowStrict, isValid, parseISO } from 'date-fns';
import { Activity, ChevronRight, Check, CircleAlert, GripVertical, Pause, Play, Square } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { jobEpisodeLabel, jobProgressPercent, type Job } from '@/types/job';

interface Props {
  job: Job;
  position: number;
  disabled: boolean;
  onInspect: () => void;
  onWatch: () => void;
  onPause: () => Promise<void>;
  onResume: () => Promise<void>;
  onStop: () => Promise<void>;
}

export default function RunQueueRow({ job, position, disabled, onInspect, onWatch, onPause, onResume, onStop }: Props) {
  const [pending, setPending] = useState(false);
  const { attributes, listeners, setNodeRef, setActivatorNodeRef, transform, transition, isDragging } = useSortable({ id: job.id, disabled: job.status !== 'queued' || disabled });
  // null = not measurable (step-budget job without an ETA); never show a made-up percentage.
  const measured = jobProgressPercent(job);
  const progress = measured ?? 0;
  const budgetLabel = job.totalTimesteps ? `${job.totalTimesteps.toLocaleString()}-step budget` : `${job.episodes.toLocaleString()} episodes`;
  const date = parseISO(job.createdAt);
  const age = isValid(date) ? formatDistanceToNowStrict(date, { addSuffix: true }) : 'Date unavailable';
  const hasMetrics = job.currentEpisode > 0;
  const Icon = job.status === 'failed' ? CircleAlert : job.status === 'completed' ? Check : job.status === 'paused' ? Pause : Activity;
  const action = async (handler: () => Promise<void>) => { setPending(true); try { await handler(); } finally { setPending(false); } };

  return <article ref={setNodeRef} style={{ transform: CSS.Transform.toString(transform), transition }} className={`queue-run-row queue-run-row--${job.status} ${isDragging ? 'is-dragging' : ''}`}>
    <div className="queue-run-row-identity">
      {job.status === 'queued' ? <button ref={setActivatorNodeRef} className="queue-run-drag" disabled={disabled} {...attributes} {...listeners} aria-label={`Reorder ${job.name}`}><GripVertical size={16} /></button> : <span className="queue-run-state-icon"><Icon size={16} /></span>}
      <div><div className="queue-run-name-line">{job.status === 'queued' && <span className="queue-run-position">{String(position).padStart(2, '0')}</span>}<button onClick={onInspect} className="queue-run-name">{job.name}</button>{job.priority !== 'normal' && <span className={`queue-run-priority queue-run-priority--${job.priority}`}>{job.priority}</span>}</div><span className="queue-run-config"><b>{job.algorithm}</b><span>/</span>{job.environment}</span><span className="queue-run-age" title={`${job.id} · ${job.createdAt}`}>{job.id.slice(0, 8)} · {age}</span></div>
    </div>
    <div className="queue-run-progress"><div><strong>{job.status === 'queued' ? 'Not started' : measured === null ? '—' : `${progress.toFixed(0)}%`} </strong><span>{job.status === 'queued' ? budgetLabel : jobEpisodeLabel(job)}</span></div><div className="queue-run-progress-track"><span style={{ width: `${progress}%` }} /></div><small>{job.status === 'queued' ? 'Waiting for scheduler' : job.status === 'failed' ? 'Failed' : job.status === 'completed' ? 'Training finished' : job.status === 'paused' ? 'Paused' : 'Training in progress'}</small></div>
    <div className="queue-run-reward"><strong>{hasMetrics && Number.isFinite(job.averageReward) ? job.averageReward.toFixed(2) : '—'}</strong><span>{hasMetrics ? 'avg. reward' : 'No samples yet'}</span></div>
    <div className="queue-run-actions">{job.status === 'running' && <><Button variant="ghost" size="icon" title="Pause learner" aria-label={`Pause ${job.name}`} disabled={disabled || pending} onClick={() => action(onPause)}><Pause size={15} /></Button><Button variant="ghost" size="icon" title="Stop learner" aria-label={`Stop ${job.name}`} disabled={disabled || pending} onClick={() => action(onStop)}><Square size={14} /></Button></>}{job.status === 'paused' && <Button variant="ghost" size="icon" title="Resume run" aria-label={`Resume ${job.name}`} disabled={disabled || pending} onClick={() => action(onResume)}><Play size={15} /></Button>}{job.sessionId && <Button variant="ghost" size="icon" title="Open Training Studio" aria-label={`Watch ${job.name}`} onClick={onWatch}><Activity size={15} /></Button>}<Button variant="ghost" size="icon" title="Inspect run" aria-label={`Inspect ${job.name}`} onClick={onInspect}><ChevronRight size={16} /></Button></div>
    {job.errorMessage && <div className="queue-run-error"><CircleAlert size={13} /><span>{job.errorMessage}</span></div>}
  </article>;
}
