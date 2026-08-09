import { useState, useEffect, useCallback } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
import { useToast } from '@/hooks/use-toast';
import PerformanceCharts from '@/components/PerformanceCharts';
import {
  Clock, ArrowLeft, FlaskConical, Cpu, CheckCircle, XCircle, Pause, Play, AlertCircle, Plus
} from 'lucide-react';
import { EmptyState, PageHeader } from '@/components/studio';

interface SessionSummary {
  session_id: string;
  environment_id: string;
  algorithm_name: string;
  status: string;
  state?: string;
  created_at: string;
  started_at?: string;
  completed_at?: string;
  final_reward?: number;
  final_success_rate?: number;
  duration_seconds?: number;
  episodes_completed?: number;
  total_timesteps?: number;
  metrics_snapshot?: {
    episode_rewards?: number[];
    losses?: number[];
    episode_lengths?: number[];
  } | null;
  error_message?: string;
}

const API_BASE = 'http://localhost:8000';

function formatDuration(seconds?: number): string {
  if (!seconds) return '—';
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function statusBadge(status: string) {
  const map: Record<string, { variant: 'default' | 'secondary' | 'destructive' | 'outline'; label: string; Icon: React.ElementType }> = {
    completed: { variant: 'default', label: 'Completed', Icon: CheckCircle },
    training: { variant: 'default', label: 'Training', Icon: Play },
    initializing: { variant: 'secondary', label: 'Initializing', Icon: Play },
    paused: { variant: 'secondary', label: 'Paused', Icon: Pause },
    failed: { variant: 'destructive', label: 'Failed', Icon: XCircle },
    stopped: { variant: 'outline', label: 'Stopped', Icon: AlertCircle },
    idle: { variant: 'outline', label: 'Idle', Icon: Clock },
  };
  const info = map[status] || { variant: 'outline' as const, label: status, Icon: Clock };
  return (
    <Badge variant={info.variant} className="gap-1">
      <info.Icon className="h-3 w-3" />
      {info.label}
    </Badge>
  );
}

// ---------------------------------------------------------------------------
// List view
// ---------------------------------------------------------------------------
const PastExperimentsList: React.FC = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchSessions = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/sessions`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSessions(data.sessions || []);
    } catch (err: any) {
      toast({ title: 'Failed to load sessions', description: err.message, variant: 'destructive' });
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => { fetchSessions(); }, [fetchSessions]);

  if (loading) return (
    <div className="studio-page space-y-4">
      <Skeleton className="h-8 w-48" />
      {Array.from({ length: 3 }).map((_, i) => <Skeleton key={i} className="h-16 w-full" />)}
    </div>
  );

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Analyze / Library"
        title="Past experiments"
        description="Review outcomes, recover provenance, and reopen previous reinforcement-learning sessions."
        meta={<Badge variant="outline" className="font-mono">{sessions.length} recorded sessions</Badge>}
        actions={<Button onClick={() => navigate('/dashboard')}><Plus /> New experiment</Button>}
      />

      {sessions.length === 0 ? (
        <EmptyState icon={FlaskConical} title="No experiments yet" description="Train an agent or submit a queued run to build a reproducible experiment history." action={<Button onClick={() => navigate('/dashboard')}>Open Training Studio</Button>} />
      ) : (
        <div className="space-y-3">
          {sessions.map(s => (
            <Card
              key={s.session_id}
              className="cursor-pointer hover:border-primary/25 hover:shadow-md"
              onClick={() => navigate(`/past-experiments/${s.session_id}`)}
            >
              <CardContent className="py-4 flex items-center justify-between">
                <div className="flex items-center gap-6">
                  <div>
                    <div className="flex items-center gap-2">
                      <FlaskConical className="h-4 w-4 text-primary" />
                      <span className="font-medium text-foreground">{s.environment_id}</span>
                    </div>
                    <div className="mt-1 flex items-center gap-1 font-mono text-xs text-muted-foreground">
                      <Cpu className="h-3 w-3" />
                      {s.algorithm_name}
                    </div>
                  </div>
                  <div className="font-mono text-xs text-muted-foreground">
                    {s.created_at ? new Date(s.created_at).toLocaleDateString() : '—'}
                  </div>
                  {statusBadge(s.state || s.status || 'unknown')}
                </div>
                <div className="text-right text-sm space-y-1">
                  {s.final_reward != null && (
                    <div className="font-mono text-success">Reward: {s.final_reward?.toFixed(2)}</div>
                  )}
                  {s.final_success_rate != null && (
                    <div className="font-mono text-info">Success: {(s.final_success_rate * 100).toFixed(0)}%</div>
                  )}
                  <div className="font-mono text-muted-foreground">{formatDuration(s.duration_seconds)}</div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Detail view
// ---------------------------------------------------------------------------
const PastExperimentDetail: React.FC = () => {
  const { sessionId } = useParams<{ sessionId: string }>();
  const navigate = useNavigate();
  const { toast } = useToast();
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!sessionId) return;
    fetch(`${API_BASE}/sessions/${sessionId}`)
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(setSession)
      .catch(err => toast({ title: 'Error', description: err.message, variant: 'destructive' }))
      .finally(() => setLoading(false));
  }, [sessionId, toast]);

  if (loading) return (
    <div className="studio-page space-y-4">
      <Skeleton className="h-8 w-48" />
      <Skeleton className="h-64 w-full" />
    </div>
  );

  if (!session) return (
    <div className="studio-page">
      <EmptyState icon={AlertCircle} title="Experiment not found" description="This session may have been removed or is no longer available from the backend." action={<Button onClick={() => navigate('/past-experiments')}><ArrowLeft /> Back to experiments</Button>} />
    </div>
  );

  const status = session.state || session.status || 'unknown';
  const activeStates = ['training', 'paused', 'initializing', 'idle'];
  const isInMemory = activeStates.includes(status);
  const snapshot = session.metrics_snapshot;
  const hasMetrics = snapshot && (snapshot.episode_rewards?.length || snapshot.losses?.length);

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Analyze / Experiment"
        title={`${session.environment_id} · ${session.algorithm_name}`}
        description="Read-only provenance, outcome metrics, and replay tools for this training session."
        meta={<>{statusBadge(status)}<span className="font-mono text-[0.68rem] text-muted-foreground">{session.session_id}</span></>}
        actions={<>
          <Button variant="outline" onClick={() => navigate('/past-experiments')}><ArrowLeft /> All experiments</Button>
          {isInMemory && (
          <Button variant="outline" onClick={() => navigate(`/explainable-rl?session_id=${session.session_id}&readonly=1`)}>
            Open Explainability (read-only)
          </Button>
          )}
        </>}
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Environment</CardDescription></CardHeader>
          <CardContent><div className="font-mono text-lg font-semibold">{session.environment_id}</div></CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Algorithm</CardDescription></CardHeader>
          <CardContent><div className="font-mono text-lg font-semibold">{session.algorithm_name}</div></CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Status</CardDescription></CardHeader>
          <CardContent>{statusBadge(status)}</CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Duration</CardDescription></CardHeader>
          <CardContent><div className="font-mono text-lg font-semibold">{formatDuration(session.duration_seconds)}</div></CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Final reward</CardDescription></CardHeader>
          <CardContent>
            <div className="font-mono text-lg font-semibold text-success">
              {session.final_reward != null ? session.final_reward.toFixed(2) : '—'}
            </div>
          </CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Success rate</CardDescription></CardHeader>
          <CardContent>
            <div className="font-mono text-lg font-semibold text-info">
              {session.final_success_rate != null ? `${(session.final_success_rate * 100).toFixed(0)}%` : '—'}
            </div>
          </CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Episodes</CardDescription></CardHeader>
          <CardContent><div className="font-mono text-lg font-semibold">{session.episodes_completed ?? '—'}</div></CardContent>
        </Card>
        <Card className="bg-muted/20">
          <CardHeader className="pb-2"><CardDescription>Created</CardDescription></CardHeader>
          <CardContent><div className="font-mono text-xs">{session.created_at ? new Date(session.created_at).toLocaleString() : '—'}</div></CardContent>
        </Card>
      </div>

      {session.error_message && (
        <Card className="border-destructive/20 bg-destructive/5">
          <CardHeader className="pb-2"><CardDescription className="text-destructive">Error</CardDescription></CardHeader>
          <CardContent><p className="text-sm text-destructive">{session.error_message}</p></CardContent>
        </Card>
      )}

      {hasMetrics ? (
        <Card>
          <CardHeader>
            <CardTitle>Performance charts</CardTitle>
            <CardDescription>Historical metrics from this training run. Read-only.</CardDescription>
          </CardHeader>
          <CardContent>
            <PerformanceCharts
              episodeRewards={snapshot!.episode_rewards || []}
              losses={snapshot!.losses || []}
              episodeLengths={snapshot!.episode_lengths || []}
              currentEpisode={snapshot!.episode_rewards?.length || 0}
              isTraining={false}
              algorithm={session.algorithm_name}
              environment={session.environment_id}
            />
          </CardContent>
        </Card>
      ) : (
        <Card className="bg-muted/20">
          <CardContent className="py-8 text-center text-muted-foreground">
            No metrics available for this session.
          </CardContent>
        </Card>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Page router
// ---------------------------------------------------------------------------
const PastExperiments: React.FC = () => {
  const { sessionId } = useParams<{ sessionId?: string }>();
  return sessionId ? <PastExperimentDetail /> : <PastExperimentsList />;
};

export default PastExperiments;
