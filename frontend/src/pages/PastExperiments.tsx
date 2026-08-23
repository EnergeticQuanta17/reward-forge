import { useState, useEffect, useCallback } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import { useToast } from '@/hooks/use-toast';
import PerformanceCharts from '@/components/PerformanceCharts';
import {
  Clock, ArrowLeft, FlaskConical, Cpu, CheckCircle, XCircle, Pause, Play, AlertCircle, Plus, Pencil, Trash2, Loader2
} from 'lucide-react';
import { EmptyState, PageHeader } from '@/components/studio';
import { API_BASE } from '@/lib/backend';

interface SessionSummary {
  session_id: string;
  name?: string;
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

  // Rename state
  const [renameTarget, setRenameTarget] = useState<SessionSummary | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const [isRenaming, setIsRenaming] = useState(false);

  // Delete state
  const [deleteTarget, setDeleteTarget] = useState<SessionSummary | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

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

  const handleOpenRename = (s: SessionSummary, e: React.MouseEvent) => {
    e.stopPropagation();
    setRenameTarget(s);
    setRenameValue(s.name || `${s.environment_id} · ${s.algorithm_name}`);
  };

  const handleSaveRename = async () => {
    if (!renameTarget || !renameValue.trim()) return;
    setIsRenaming(true);
    try {
      const res = await fetch(`${API_BASE}/sessions/${renameTarget.session_id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: renameValue.trim() }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSessions(prev =>
        prev.map(s => s.session_id === renameTarget.session_id ? { ...s, name: renameValue.trim() } : s)
      );
      toast({ title: 'Experiment renamed', description: `Saved as "${renameValue.trim()}"` });
      setRenameTarget(null);
    } catch (err: any) {
      toast({ title: 'Rename failed', description: err.message, variant: 'destructive' });
    } finally {
      setIsRenaming(false);
    }
  };

  const handleOpenDelete = (s: SessionSummary, e: React.MouseEvent) => {
    e.stopPropagation();
    setDeleteTarget(s);
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setIsDeleting(true);
    try {
      const res = await fetch(`${API_BASE}/sessions/${deleteTarget.session_id}`, {
        method: 'DELETE',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setSessions(prev => prev.filter(s => s.session_id !== deleteTarget.session_id));
      toast({ title: 'Experiment deleted', description: `Session ${deleteTarget.session_id} was removed` });
      setDeleteTarget(null);
    } catch (err: any) {
      toast({ title: 'Delete failed', description: err.message, variant: 'destructive' });
    } finally {
      setIsDeleting(false);
    }
  };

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
        description="Review outcomes, recover provenance, rename, or manage previous reinforcement-learning sessions."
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
              className="group cursor-pointer transition-all hover:border-primary/30 hover:shadow-md"
              onClick={() => navigate(`/past-experiments/${s.session_id}`)}
            >
              <CardContent className="flex flex-col gap-4 py-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex flex-wrap items-center gap-4 sm:gap-6">
                  <div>
                    <div className="flex items-center gap-2">
                      <FlaskConical className="h-4 w-4 text-primary" />
                      <span className="font-semibold text-foreground">
                        {s.name ? s.name : `${s.environment_id} · ${s.algorithm_name}`}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-xs text-muted-foreground">
                      <span className="flex items-center gap-1">
                        <Cpu className="h-3 w-3" />
                        {s.algorithm_name}
                      </span>
                      <span>•</span>
                      <span>{s.environment_id}</span>
                    </div>
                  </div>
                  <div className="font-mono text-xs text-muted-foreground">
                    {s.created_at ? new Date(s.created_at).toLocaleDateString() : '—'}
                  </div>
                  {statusBadge(s.state || s.status || 'unknown')}
                </div>

                <div className="flex items-center justify-between gap-4 sm:justify-end">
                  <div className="text-right text-xs sm:text-sm space-y-0.5">
                    {s.final_reward != null && (
                      <div className="font-mono font-medium text-success">Reward: {s.final_reward?.toFixed(2)}</div>
                    )}
                    {s.final_success_rate != null && (
                      <div className="font-mono text-info">Success: {(s.final_success_rate * 100).toFixed(0)}%</div>
                    )}
                    <div className="font-mono text-muted-foreground">{formatDuration(s.duration_seconds)}</div>
                  </div>

                  {/* Actions (Rename & Delete) */}
                  <div className="flex items-center gap-1">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8 text-muted-foreground hover:text-foreground"
                      onClick={(e) => handleOpenRename(s, e)}
                      title="Rename experiment"
                    >
                      <Pencil className="h-4 w-4" />
                      <span className="sr-only">Rename</span>
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                      onClick={(e) => handleOpenDelete(s, e)}
                      title="Delete experiment"
                    >
                      <Trash2 className="h-4 w-4" />
                      <span className="sr-only">Delete</span>
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {/* Rename Dialog */}
      <Dialog open={!!renameTarget} onOpenChange={(open) => !open && setRenameTarget(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Rename Experiment</DialogTitle>
            <DialogDescription>
              Provide a descriptive custom name for this experiment session.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4 py-2">
            <div className="space-y-2">
              <Label htmlFor="experiment-name">Experiment Name</Label>
              <Input
                id="experiment-name"
                value={renameValue}
                onChange={(e) => setRenameValue(e.target.value)}
                placeholder="e.g. DQN CartPole Baseline v2"
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleSaveRename();
                }}
              />
            </div>
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRenameTarget(null)} disabled={isRenaming}>
              Cancel
            </Button>
            <Button onClick={handleSaveRename} disabled={isRenaming || !renameValue.trim()}>
              {isRenaming && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Save Name
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Delete Confirmation Alert Dialog */}
      <AlertDialog open={!!deleteTarget} onOpenChange={(open) => !open && setDeleteTarget(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle className="text-destructive flex items-center gap-2">
              <AlertCircle className="h-5 w-5" />
              Delete Experiment
            </AlertDialogTitle>
            <AlertDialogDescription>
              Are you sure you want to permanently delete{' '}
              <strong className="text-foreground">
                {deleteTarget?.name || deleteTarget?.environment_id || deleteTarget?.session_id}
              </strong>
              ? This action cannot be undone. All model checkpoints, telemetry metrics, and logs for this session will be permanently deleted.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={isDeleting}>Cancel</AlertDialogCancel>
            <Button
              variant="destructive"
              onClick={handleConfirmDelete}
              disabled={isDeleting}
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
            >
              {isDeleting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Delete Experiment
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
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

  // Rename state
  const [isRenameOpen, setIsRenameOpen] = useState(false);
  const [renameValue, setRenameValue] = useState('');
  const [isRenaming, setIsRenaming] = useState(false);

  // Delete state
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  useEffect(() => {
    if (!sessionId) return;
    fetch(`${API_BASE}/sessions/${sessionId}`)
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(data => {
        setSession(data);
        setRenameValue(data.name || `${data.environment_id} · ${data.algorithm_name}`);
      })
      .catch(err => toast({ title: 'Error', description: err.message, variant: 'destructive' }))
      .finally(() => setLoading(false));
  }, [sessionId, toast]);

  const handleSaveRename = async () => {
    if (!session || !renameValue.trim()) return;
    setIsRenaming(true);
    try {
      const res = await fetch(`${API_BASE}/sessions/${session.session_id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: renameValue.trim() }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setSession(prev => prev ? { ...prev, name: renameValue.trim() } : null);
      toast({ title: 'Experiment renamed', description: `Saved as "${renameValue.trim()}"` });
      setIsRenameOpen(false);
    } catch (err: any) {
      toast({ title: 'Rename failed', description: err.message, variant: 'destructive' });
    } finally {
      setIsRenaming(false);
    }
  };

  const handleConfirmDelete = async () => {
    if (!session) return;
    setIsDeleting(true);
    try {
      const res = await fetch(`${API_BASE}/sessions/${session.session_id}`, {
        method: 'DELETE',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      toast({ title: 'Experiment deleted', description: `Session ${session.session_id} was removed` });
      navigate('/past-experiments');
    } catch (err: any) {
      toast({ title: 'Delete failed', description: err.message, variant: 'destructive' });
      setIsDeleting(false);
      setIsDeleteOpen(false);
    }
  };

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
  const displayName = session.name || `${session.environment_id} · ${session.algorithm_name}`;

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Analyze / Experiment"
        title={displayName}
        description={`Read-only provenance, outcome metrics, and replay tools for ${session.environment_id} trained with ${session.algorithm_name}.`}
        meta={
          <div className="flex flex-wrap items-center gap-2">
            {statusBadge(status)}
            <span className="font-mono text-[0.68rem] text-muted-foreground">{session.session_id}</span>
          </div>
        }
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="outline" onClick={() => navigate('/past-experiments')}>
              <ArrowLeft className="h-4 w-4 mr-1.5" /> All experiments
            </Button>
            <Button variant="outline" onClick={() => setIsRenameOpen(true)}>
              <Pencil className="h-4 w-4 mr-1.5" /> Rename
            </Button>
            <Button
              variant="outline"
              className="text-destructive border-destructive/30 hover:bg-destructive/10"
              onClick={() => setIsDeleteOpen(true)}
            >
              <Trash2 className="h-4 w-4 mr-1.5" /> Delete
            </Button>
            {isInMemory && (
              <Button variant="outline" onClick={() => navigate(`/explainable-rl?session_id=${session.session_id}&readonly=1`)}>
                Open Explainability (read-only)
              </Button>
            )}
          </div>
        }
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

      {/* Rename Dialog */}
      <Dialog open={isRenameOpen} onOpenChange={setIsRenameOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Rename Experiment</DialogTitle>
            <DialogDescription>
              Provide a descriptive custom name for this experiment session.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4 py-2">
            <div className="space-y-2">
              <Label htmlFor="detail-experiment-name">Experiment Name</Label>
              <Input
                id="detail-experiment-name"
                value={renameValue}
                onChange={(e) => setRenameValue(e.target.value)}
                placeholder="e.g. DQN CartPole Baseline v2"
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleSaveRename();
                }}
              />
            </div>
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setIsRenameOpen(false)} disabled={isRenaming}>
              Cancel
            </Button>
            <Button onClick={handleSaveRename} disabled={isRenaming || !renameValue.trim()}>
              {isRenaming && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Save Name
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Delete Confirmation Alert Dialog */}
      <AlertDialog open={isDeleteOpen} onOpenChange={setIsDeleteOpen}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle className="text-destructive flex items-center gap-2">
              <AlertCircle className="h-5 w-5" />
              Delete Experiment
            </AlertDialogTitle>
            <AlertDialogDescription>
              Are you sure you want to permanently delete{' '}
              <strong className="text-foreground">{displayName}</strong>? This action cannot be undone. All model checkpoints, telemetry metrics, and logs for session <code className="font-mono text-xs">{session.session_id}</code> will be permanently deleted.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={isDeleting}>Cancel</AlertDialogCancel>
            <Button
              variant="destructive"
              onClick={handleConfirmDelete}
              disabled={isDeleting}
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
            >
              {isDeleting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Delete Experiment
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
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

