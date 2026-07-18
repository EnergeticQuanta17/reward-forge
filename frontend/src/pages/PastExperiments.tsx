import { useState, useEffect, useCallback } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
import { useToast } from '@/hooks/use-toast';
import PerformanceCharts from '@/components/PerformanceCharts';
import {
  Clock, ArrowLeft, FlaskConical, Cpu, CheckCircle, XCircle, Pause, Play, AlertCircle
} from 'lucide-react';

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
    <div className="p-8 max-w-5xl mx-auto space-y-4 min-h-screen bg-white">
      <Skeleton className="h-8 w-48" />
      {Array.from({ length: 3 }).map((_, i) => <Skeleton key={i} className="h-16 w-full" />)}
    </div>
  );

  return (
    <div className="p-8 max-w-5xl mx-auto space-y-6 min-h-screen bg-white text-gray-900">
      <div className="flex items-center gap-4">
        <Button variant="ghost" size="sm" onClick={() => navigate('/dashboard')}>
          <ArrowLeft className="h-4 w-4 mr-2" /> Dashboard
        </Button>
        <h1 className="text-2xl font-bold text-gray-900">Past Experiments</h1>
      </div>

      {sessions.length === 0 ? (
        <Card className="border-gray-200 bg-gray-50">
          <CardContent className="py-12 text-center text-gray-500">
            No experiments yet. Start training an agent to see results here.
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-3">
          {sessions.map(s => (
            <Card
              key={s.session_id}
              className="border-gray-200 bg-white hover:border-gray-400 hover:shadow-sm cursor-pointer transition-all"
              onClick={() => navigate(`/past-experiments/${s.session_id}`)}
            >
              <CardContent className="py-4 flex items-center justify-between">
                <div className="flex items-center gap-6">
                  <div>
                    <div className="flex items-center gap-2">
                      <FlaskConical className="h-4 w-4 text-gray-400" />
                      <span className="font-medium text-gray-900">{s.environment_id}</span>
                    </div>
                    <div className="flex items-center gap-1 text-sm text-gray-500 mt-1">
                      <Cpu className="h-3 w-3" />
                      {s.algorithm_name}
                    </div>
                  </div>
                  <div className="text-sm text-gray-400">
                    {s.created_at ? new Date(s.created_at).toLocaleDateString() : '—'}
                  </div>
                  {statusBadge(s.state || s.status || 'unknown')}
                </div>
                <div className="text-right text-sm space-y-1">
                  {s.final_reward != null && (
                    <div className="text-green-600">Reward: {s.final_reward?.toFixed(2)}</div>
                  )}
                  {s.final_success_rate != null && (
                    <div className="text-blue-600">Success: {(s.final_success_rate * 100).toFixed(0)}%</div>
                  )}
                  <div className="text-gray-400">{formatDuration(s.duration_seconds)}</div>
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
    <div className="p-8 max-w-6xl mx-auto space-y-4 min-h-screen bg-white">
      <Skeleton className="h-8 w-48" />
      <Skeleton className="h-64 w-full" />
    </div>
  );

  if (!session) return (
    <div className="p-8 max-w-6xl mx-auto min-h-screen bg-white">
      <Button variant="ghost" onClick={() => navigate('/past-experiments')}>
        <ArrowLeft className="h-4 w-4 mr-2" /> Back
      </Button>
      <p className="text-gray-500 mt-4">Session not found.</p>
    </div>
  );

  const status = session.state || session.status || 'unknown';
  const activeStates = ['training', 'paused', 'initializing', 'idle'];
  const isInMemory = activeStates.includes(status);
  const snapshot = session.metrics_snapshot;
  const hasMetrics = snapshot && (snapshot.episode_rewards?.length || snapshot.losses?.length);

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-6 min-h-screen bg-white text-gray-900">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <Button variant="ghost" size="sm" onClick={() => navigate('/past-experiments')}>
            <ArrowLeft className="h-4 w-4 mr-2" /> Back
          </Button>
          <h1 className="text-2xl font-bold text-gray-900">Experiment Detail</h1>
        </div>
        {isInMemory && (
          <Button variant="outline" onClick={() => navigate(`/explainable-rl?session_id=${session.session_id}&readonly=1`)}>
            Open Explainability (read-only)
          </Button>
        )}
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Environment</CardDescription></CardHeader>
          <CardContent><div className="text-lg font-semibold text-gray-900">{session.environment_id}</div></CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Algorithm</CardDescription></CardHeader>
          <CardContent><div className="text-lg font-semibold text-gray-900">{session.algorithm_name}</div></CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Status</CardDescription></CardHeader>
          <CardContent>{statusBadge(status)}</CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Duration</CardDescription></CardHeader>
          <CardContent><div className="text-lg font-semibold text-gray-900">{formatDuration(session.duration_seconds)}</div></CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Final Reward</CardDescription></CardHeader>
          <CardContent>
            <div className="text-lg font-semibold text-green-600">
              {session.final_reward != null ? session.final_reward.toFixed(2) : '—'}
            </div>
          </CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Success Rate</CardDescription></CardHeader>
          <CardContent>
            <div className="text-lg font-semibold text-blue-600">
              {session.final_success_rate != null ? `${(session.final_success_rate * 100).toFixed(0)}%` : '—'}
            </div>
          </CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Episodes</CardDescription></CardHeader>
          <CardContent><div className="text-lg font-semibold text-gray-900">{session.episodes_completed ?? '—'}</div></CardContent>
        </Card>
        <Card className="border-gray-200 bg-gray-50">
          <CardHeader className="pb-2"><CardDescription className="text-gray-500">Created</CardDescription></CardHeader>
          <CardContent><div className="text-sm text-gray-700">{session.created_at ? new Date(session.created_at).toLocaleString() : '—'}</div></CardContent>
        </Card>
      </div>

      {session.error_message && (
        <Card className="border-red-200 bg-red-50">
          <CardHeader className="pb-2"><CardDescription className="text-red-500">Error</CardDescription></CardHeader>
          <CardContent><p className="text-red-700 text-sm">{session.error_message}</p></CardContent>
        </Card>
      )}

      {hasMetrics ? (
        <Card className="border-gray-200 bg-white">
          <CardHeader>
            <CardTitle className="text-gray-900">Performance Charts (read-only)</CardTitle>
            <CardDescription className="text-gray-500">Historical metrics from this training run.</CardDescription>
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
        <Card className="border-gray-200 bg-gray-50">
          <CardContent className="py-8 text-center text-gray-500">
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
