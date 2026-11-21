import { StudyEvidence } from "@/components/runs/StudyEvidence";
import type { RunArtifacts } from "./training-studio/run-artifacts";
import { useState, useEffect, useCallback, useMemo } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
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
  Clock, ArrowLeft, FlaskConical, Cpu, CheckCircle, XCircle, Pause, Play, AlertCircle, Plus, Pencil, Trash2, Loader2, Network, GitBranch, Search, ChevronLeft, ChevronRight
} from 'lucide-react';
import { EmptyState, PageHeader } from '@/components/studio';
import { API_BASE, backendAsset } from '@/lib/backend';
import { getLineageTree, type LineageNode } from './experiment-lineage-data';

const PAGE_SIZE = 25;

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
  artifacts?: RunArtifacts | null;
  error_message?: string;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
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
  const [lineageNodes, setLineageNodes] = useState<LineageNode[]>([]);
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [page, setPage] = useState(1);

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
    } catch (err: unknown) {
      toast({ title: 'Failed to load sessions', description: errorMessage(err), variant: 'destructive' });
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => { fetchSessions(); }, [fetchSessions]);
  useEffect(() => {
    const controller = new AbortController();
    getLineageTree(controller.signal).then((tree) => setLineageNodes(tree.nodes)).catch(() => setLineageNodes([]));
    return () => controller.abort();
  }, []);

  const lineageBySession = useMemo(() => {
    const map = new Map<string, LineageNode>();
    for (const node of lineageNodes) if (node.session_id) map.set(node.session_id, node);
    return map;
  }, [lineageNodes]);

  const statusOptions = useMemo(
    () => Array.from(new Set(sessions.map((s) => s.state || s.status || 'unknown'))).sort(),
    [sessions],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sessions.filter((s) => {
      const status = s.state || s.status || 'unknown';
      if (statusFilter !== 'all' && status !== statusFilter) return false;
      if (!q) return true;
      return [s.name, s.environment_id, s.algorithm_name, s.session_id].some((v) => v?.toLowerCase().includes(q));
    });
  }, [sessions, query, statusFilter]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount);
  const pageStart = (safePage - 1) * PAGE_SIZE;
  const pageSessions = filtered.slice(pageStart, pageStart + PAGE_SIZE);

  useEffect(() => { setPage(1); }, [query, statusFilter]);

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
    } catch (err: unknown) {
      toast({ title: 'Rename failed', description: errorMessage(err), variant: 'destructive' });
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
    } catch (err: unknown) {
      toast({ title: 'Delete failed', description: errorMessage(err), variant: 'destructive' });
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        title="Past experiments"
        description="Review outcomes, recover provenance, rename, or manage previous reinforcement-learning sessions."
        meta={loading ? undefined : <Badge variant="outline" className="font-mono">{sessions.length} recorded sessions</Badge>}
        actions={<Button onClick={() => navigate('/dashboard')}><Plus /> New experiment</Button>}
      />
      <StudyEvidence />

      {loading ? (
        <div className="space-y-3" aria-busy="true" aria-label="Loading past experiments">
          {Array.from({ length: 3 }).map((_, i) => <Skeleton key={i} className="h-16 w-full" />)}
        </div>
      ) : sessions.length === 0 ? (
        <EmptyState icon={FlaskConical} title="No experiments yet" description="Train an agent or submit a queued run to build a reproducible experiment history." action={<Button onClick={() => navigate('/dashboard')}>Open Training Studio</Button>} />
      ) : (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[220px] flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
              <Input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search by name, environment or algorithm"
                aria-label="Search past experiments"
                className="pl-8"
              />
            </div>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              className="h-10 rounded-md border border-input bg-background px-3 text-sm"
            >
              <option value="all">All statuses</option>
              {statusOptions.map((st) => <option key={st} value={st}>{st.charAt(0).toUpperCase() + st.slice(1)}</option>)}
            </select>
          </div>
          {filtered.length === 0 ? (
            <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">No experiments match. Try a different search or status.</p>
          ) : null}
          {pageSessions.map(s => {
            const lineageNode = lineageBySession.get(s.session_id);
            return (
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
                    {lineageNode ? (
                      <Button asChild variant="ghost" size="sm" className="h-8 text-muted-foreground hover:text-primary">
                        <Link to={`/experiments/lineage?node=${lineageNode.id}`} onClick={(event) => event.stopPropagation()}><Network className="h-4 w-4" />Open in lineage</Link>
                      </Button>
                    ) : null}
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
            );
          })}
          {filtered.length > PAGE_SIZE ? (
            <nav className="flex flex-wrap items-center justify-between gap-3 pt-2 text-sm text-muted-foreground" aria-label="Past experiments pagination">
              <span role="status" aria-live="polite">Showing {pageStart + 1}–{Math.min(pageStart + PAGE_SIZE, filtered.length)} of {filtered.length}</span>
              <div className="flex items-center gap-2">
                <Button variant="outline" size="sm" disabled={safePage <= 1} onClick={() => setPage(safePage - 1)} aria-label="Previous page"><ChevronLeft />Previous</Button>
                <span>Page {safePage} of {pageCount}</span>
                <Button variant="outline" size="sm" disabled={safePage >= pageCount} onClick={() => setPage(safePage + 1)} aria-label="Next page">Next<ChevronRight /></Button>
              </div>
            </nav>
          ) : null}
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
  const [lineageNode, setLineageNode] = useState<LineageNode | null>(null);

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

  useEffect(() => {
    if (!sessionId) return;
    const controller = new AbortController();
    getLineageTree(controller.signal)
      .then((tree) => setLineageNode(tree.nodes.find((node) => node.session_id === sessionId) ?? null))
      .catch(() => setLineageNode(null));
    return () => controller.abort();
  }, [sessionId]);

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
    } catch (err: unknown) {
      toast({ title: 'Rename failed', description: errorMessage(err), variant: 'destructive' });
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
    } catch (err: unknown) {
      toast({ title: 'Delete failed', description: errorMessage(err), variant: 'destructive' });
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
            {lineageNode ? (
              <>
                <Button asChild variant="outline"><Link to={`/experiments/lineage?node=${lineageNode.id}`}><Network className="h-4 w-4 mr-1.5" />Open lineage</Link></Button>
                <Button asChild variant="outline"><Link to={`/experiments/lineage?node=${lineageNode.id}&action=branch`}><GitBranch className="h-4 w-4 mr-1.5" />Branch in lineage</Link></Button>
              </>
            ) : null}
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

      {status === 'completed' && <Card>
        <CardHeader><CardTitle>Saved training result</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          {session.artifacts?.video_url ? <video aria-label="Saved trained agent video" src={backendAsset(session.artifacts.video_url)} controls playsInline className="max-h-96 w-full rounded-lg bg-black" /> : <p className="text-sm text-muted-foreground">{session.artifacts?.video_status === 'pending' ? 'The demo video is being recorded.' : session.artifacts?.video_error || 'No saved video is available for this older run.'}</p>}
          <div className="flex flex-wrap gap-3">
            <Button onClick={() => navigate(`/dashboard?session_id=${encodeURIComponent(session.session_id)}`)}>Open training result</Button>
            {session.artifacts?.model_url && <Button asChild variant="outline"><a href={backendAsset(session.artifacts.model_url)}>Download trained model</a></Button>}
            {session.artifacts?.video_url && <Button asChild variant="outline"><a href={backendAsset(session.artifacts.video_url)} download="demo.mp4">Download demo video</a></Button>}
          </div>
          {!session.artifacts?.model_available && <p className="text-sm text-muted-foreground">{session.artifacts?.model_error || 'This older run has no automatically saved model.'}</p>}
        </CardContent>
      </Card>}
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
