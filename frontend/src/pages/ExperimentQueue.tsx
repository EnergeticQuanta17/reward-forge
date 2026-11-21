import { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { DndContext, closestCenter, DragEndEvent, KeyboardSensor, PointerSensor, useSensor, useSensors } from '@dnd-kit/core';
import { SortableContext, verticalListSortingStrategy, sortableKeyboardCoordinates } from '@dnd-kit/sortable';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import RunQueueRow from '@/components/runs/RunQueueRow';
import CreateJobModal from '@/components/CreateJobModal';
import JobDetailsPanel from '@/components/JobDetailsPanel';
import type { Job, CreateJobRequest, QueueStats } from '@/types/job';
import { useToast } from '@/hooks/use-toast';
import { useWebSocket } from '@/context/WebSocketContext';
import { WebSocketMessage } from '@/types/websocket';
import { Plus, Play, Pause, Trash2, Search, Activity, ArrowUpRight, Cpu, Layers, CheckCircle2, CircleAlert, MoreHorizontal, RefreshCw, Radio, Server } from 'lucide-react';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from '@/components/ui/alert-dialog';
import { PageHeader } from '@/components/studio';
import './run-queue.css';
import { API_BASE } from '@/lib/backend';

const ExperimentQueue = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { connectionState, onMessage, offMessage } = useWebSocket();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [queueStats, setQueueStats] = useState<QueueStats>({
    queuedCount: 0,
    runningCount: 0,
    pausedCount: 0,
    completedCount: 0,
    failedCount: 0,
    totalCount: 0,
    maxConcurrent: 3,
    gpuUsage: 0,
    cpuCores: 0,
    cpuPerCoreUsage: [],
  });
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [filterStatus, setFilterStatus] = useState<string>('all');
  const [isLoading, setIsLoading] = useState(true);

  const [jobsAvailable, setJobsAvailable] = useState(false);
  const [statsAvailable, setStatsAvailable] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [confirmClear, setConfirmClear] = useState<'all' | 'history' | null>(null);
  const sensors = useSensors(useSensor(PointerSensor, { activationConstraint: { distance: 6 } }), useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }));
  const online = jobsAvailable && statsAvailable;

  // Fetch jobs from backend REST API
  const fetchJobs = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs`);
      if (response.ok) {
        const data = await response.json();
        setJobs(data.jobs || []);
        setJobsAvailable(true);
        setLastUpdated(new Date());
      } else {
        setJobsAvailable(false);
        // Preserve the last snapshot and show persistent backend availability.
      }
    } catch {
      setJobsAvailable(false);
      // Keep the last known queue and let the persistent offline badge explain
      // availability without emitting a destructive toast every five seconds.
    } finally {
      setIsLoading(false);
    }
  }, []);

  // Fetch queue stats from backend
  const fetchQueueStats = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/queue/stats`);
      if (response.ok) {
        const stats = await response.json();
        setQueueStats(stats);
        setStatsAvailable(true);
      } else {
        setStatsAvailable(false);
      }
    } catch {
      setStatsAvailable(false);
      // Offline polling is represented by the page-level scheduler status.
    }
  }, []);

  // Initialize: fetch jobs and stats
  useEffect(() => {
    fetchJobs();
    fetchQueueStats();
    // Poll for updates every 5 seconds
    const interval = setInterval(() => {
      fetchJobs();
      fetchQueueStats();
    }, 5000);
    return () => clearInterval(interval);
  }, [fetchJobs, fetchQueueStats]);

  // WebSocket message handler
  const handleWebSocketMessage = useCallback((message: WebSocketMessage) => {

    switch (message.type) {
      case 'job_created':
        // Job created successfully, refresh the list
        fetchJobs();
        fetchQueueStats();
        toast({
          title: 'Job Created',
          description: `${message.data.name} has been added to the queue.`,
        });
        break;

      case 'jobs_list':
        // Update jobs list
        setJobs(message.data.jobs);
        break;

      case 'job_updated':
        // Update specific job in the list
        setJobs(prevJobs =>
          prevJobs.map(job =>
            job.id === message.data.id ? { ...job, ...message.data } : job
          )
        );
        fetchQueueStats();
        break;

      case 'job_deleted':
        if (message.data.success) {
          fetchJobs();
          fetchQueueStats();
          toast({
            title: 'Job Deleted',
            description: 'Job has been removed from the queue.',
          });
        }
        break;

      case 'jobs_reordered':
        if (message.data.success) {
          fetchJobs();
          toast({
            title: 'Jobs Reordered',
            description: 'Job queue has been reordered.',
          });
        }
        break;

      case 'queue_stats':
        setQueueStats(message.data);
        break;

      case 'completed_jobs_cleared':
        fetchJobs();
        fetchQueueStats();
        toast({
          title: 'Completed Jobs Cleared',
          description: `Removed ${message.data.count} completed/failed job(s).`,
        });
        break;

      case 'all_jobs_cleared':
        fetchJobs();
        fetchQueueStats();
        toast({
          title: 'All Jobs Cleared',
          description: `Removed ${message.data.count} job(s).`,
        });
        break;

      case 'error':
        toast({
          title: 'Error',
          description: message.data.message || 'An error occurred',
          variant: 'destructive',
        });
        break;
    }
  }, [fetchJobs, fetchQueueStats, toast]);

  // Register WebSocket message handler
  useEffect(() => {
    onMessage(handleWebSocketMessage);
    return () => offMessage(handleWebSocketMessage);
  }, [onMessage, offMessage, handleWebSocketMessage]);

  const handleCreateJob = async (jobData: CreateJobRequest) => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(jobData),
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: 'Failed to create job' }));
        throw new Error(err.detail || 'Failed to create job');
      }
      await Promise.all([fetchJobs(), fetchQueueStats()]);
    } catch (error: unknown) {
      console.error('Error creating job:', error);
      toast({
        title: 'Error',
        description: error instanceof Error ? error.message : 'Failed to create job',
        variant: 'destructive',
      });
    }
  };

  const handlePauseJob = async (id: string) => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'pause' }),
      });

      if (response.ok) {
        const updated = await response.json();
        setJobs(prevJobs => prevJobs.map(job => job.id === id ? updated : job));
        toast({ title: 'Job Paused', description: 'Training has been paused.' });
      } else {
        throw new Error('Failed to pause job');
      }
    } catch (error) {
      console.error('Error pausing job:', error);
      toast({
        title: 'Error',
        description: 'Failed to pause job',
        variant: 'destructive',
      });
    }
  };

  const handleResumeJob = async (id: string) => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'resume' }),
      });

      if (response.ok) {
        const updated = await response.json();
        setJobs(prevJobs => prevJobs.map(job => job.id === id ? updated : job));
        toast({ title: 'Job Resumed', description: 'Training has been resumed.' });
      } else {
        throw new Error('Failed to resume job');
      }
    } catch (error) {
      console.error('Error resuming job:', error);
      toast({
        title: 'Error',
        description: 'Failed to resume job',
        variant: 'destructive',
      });
    }
  };

  const handleStopJob = async (id: string) => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'stop' }),
      });

      if (response.ok) {
        const updated = await response.json();
        setJobs(prevJobs => prevJobs.map(job => job.id === id ? updated : job));
        toast({ title: 'Job Stopped', description: 'Training has been stopped.' });
      } else {
        throw new Error('Failed to stop job');
      }
    } catch (error) {
      console.error('Error stopping job:', error);
      toast({
        title: 'Error',
        description: 'Failed to stop job',
        variant: 'destructive',
      });
    }
  };

  const handleDeleteJob = async (id: string) => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${id}`, {
        method: 'DELETE',
      });

      if (response.ok) {
        setJobs(prevJobs => prevJobs.filter(job => job.id !== id));
        fetchQueueStats();
        toast({ title: 'Job Deleted', description: 'Job has been removed.' });
      } else {
        throw new Error('Failed to delete job');
      }
    } catch (error) {
      console.error('Error deleting job:', error);
      toast({
        title: 'Error',
        description: 'Failed to delete job',
        variant: 'destructive',
      });
    }
  };

  const handleCloneJob = async (id: string) => {
    const job = jobs.find(j => j.id === id);
    if (job) {
      const cloneData: CreateJobRequest = {
        name: `${job.name} (Clone)`,
        environment: job.environment,
        algorithm: job.algorithm,
        episodes: job.episodes,
        priority: job.priority,
        hyperparameters: job.hyperparameters,
      };
      await handleCreateJob(cloneData);
      toast({ title: 'Job Cloned', description: `${cloneData.name} created.` });
    }
  };

  const handleCardClick = (jobId: string) => {
    const job = jobs.find(j => j.id === jobId);
    if (job && job.sessionId) {
      // Navigate to dashboard with the job's session_id
      navigate(`/dashboard?session_id=${job.sessionId}&job_id=${jobId}`);
    } else if (job) {
      toast({
        title: 'No Active Session',
        description: 'This job doesn\'t have an active training session yet.',
        variant: 'destructive',
      });
    }
  };

  const handleClearCompleted = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/clear-completed`, {
        method: 'POST',
      });

      if (response.ok) {
        const data = await response.json();
        fetchJobs();
        fetchQueueStats();
        toast({
          title: 'Completed Jobs Cleared',
          description: `Removed ${data.count} completed/failed job(s).`,
        });
      } else {
        throw new Error('Failed to clear completed jobs');
      }
    } catch (error) {
      console.error('Error clearing completed jobs:', error);
      toast({
        title: 'Error',
        description: 'Failed to clear completed jobs',
        variant: 'destructive',
      });
        }
      };
    
  const handleClearAllJobs = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/clear-all`, { method: 'DELETE' });
      if (response.ok) {
        const data = await response.json();
        fetchJobs();
        fetchQueueStats();
        toast({
          title: 'All Jobs Cleared',
          description: `Removed ${data.count || 0} job(s).`,
        });
      } else {
        throw new Error('Failed to clear all jobs');
      }
    } catch (error) {
      console.error('Error clearing all jobs:', error);
      toast({
        title: 'Error',
        description: 'Failed to clear all jobs',
        variant: 'destructive',
      });
    }
  };

  const handleResumeAll = async () => {
    const pausedJobs = jobs.filter(j => j.status === 'paused');
    if (pausedJobs.length === 0) {
      toast({ title: 'Info', description: 'No paused jobs to start' });
      return;
    }
    await Promise.all(pausedJobs.map(j => handleResumeJob(j.id)));
    toast({ title: 'Resumed Jobs', description: `Resumed ${pausedJobs.length} job(s).` });
  };

  const handlePauseAll = async () => {
    const runningJobs = jobs.filter(j => j.status === 'running');
    if (runningJobs.length === 0) {
      toast({ title: 'Info', description: 'No running jobs to pause' });
      return;
    }
    await Promise.all(runningJobs.map(j => handlePauseJob(j.id)));
    toast({ title: 'Paused Jobs', description: `Paused ${runningJobs.length} job(s).` });
  };

  const handleMaxConcurrentChange = async (value: string) => {
    const maxConcurrent = parseInt(value);
    try {
      // Use REST API — the backend has no WebSocket handler for this.
      const response = await fetch(`${API_BASE}/api/queue/max-concurrent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ max_concurrent: maxConcurrent }),
      });

      if (response.ok) {
        setQueueStats(prev => ({ ...prev, maxConcurrent }));
        toast({
          title: 'Max Concurrent Updated',
          description: `Maximum concurrent jobs set to ${maxConcurrent}`,
        });
      } else {
        throw new Error('Failed to update max concurrent');
      }
    } catch (error) {
      console.error('Error updating max concurrent:', error);
      toast({
        title: 'Error',
        description: 'Failed to update max concurrent jobs',
        variant: 'destructive',
      });
    }
  };

  const handleDragEnd = async (event: DragEndEvent) => {
    const { active, over } = event;
    if (over && active.id !== over.id) {
      const oldIndex = jobs.findIndex(j => j.id === active.id);
      const newIndex = jobs.findIndex(j => j.id === over.id);
      const newJobs = [...jobs];
      const [movedJob] = newJobs.splice(oldIndex, 1);
      newJobs.splice(newIndex, 0, movedJob);

      // Update UI optimistically
      setJobs(newJobs);

      // Send reorder request to backend
      try {
        const jobOrder = newJobs.map(job => job.id);
        const response = await fetch(`${API_BASE}/api/jobs/reorder`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_order: jobOrder }),
        });

        if (!response.ok) {
          // Revert on error
          fetchJobs();
          throw new Error('Failed to reorder jobs');
        }
      } catch (error) {
        fetchJobs();
        console.error('Error reordering jobs:', error);
        toast({
          title: 'Error',
          description: 'Failed to reorder jobs',
          variant: 'destructive',
        });
      }
    }
  };

  const counts = {
    queued: jobs.filter(j => j.status === 'queued').length,
    running: jobs.filter(j => j.status === 'running').length,
    paused: jobs.filter(j => j.status === 'paused').length,
    completed: jobs.filter(j => j.status === 'completed').length,
    failed: jobs.filter(j => j.status === 'failed').length,
  };
  const filteredJobs = jobs.filter(job => {
    const matchesSearch = [job.name, job.id, job.algorithm, job.environment].some(value => value.toLowerCase().includes(searchTerm.toLowerCase()));
    const matchesFilter = filterStatus === 'all' || job.status === filterStatus || (filterStatus === 'active' && ['running', 'paused'].includes(job.status)) || (filterStatus === 'history' && ['completed', 'failed'].includes(job.status));
    return matchesSearch && matchesFilter;
  });
  const queued = jobs.filter(j => j.status === 'queued');
  const active = jobs.filter(j => j.status === 'running');
  const cpu = queueStats.cpuPerCoreUsage?.length ? queueStats.cpuPerCoreUsage.reduce((sum, value) => sum + value, 0) / queueStats.cpuPerCoreUsage.length : null;
  const currentSelectedJob = selectedJob ? jobs.find(j => j.id === selectedJob.id) ?? null : null;
  const groups = [
    { status: 'running', title: 'In progress', description: 'Live learners', icon: Activity },
    { status: 'paused', title: 'Paused', description: 'Ready to resume', icon: Pause },
    { status: 'queued', title: 'Up next', description: 'Drag the handle to change queue order', icon: Layers },
    { status: 'failed', title: 'Needs attention', description: 'Inspect logs before cloning a run', icon: CircleAlert },
    { status: 'completed', title: 'Finished', description: 'Training completed · evaluation is separate', icon: CheckCircle2 },
  ];

  return (
    <div className="runs-page">
      <PageHeader className="runs-header" eyebrow="OPERATIONS / RUNS" title="Run control" description="Your research in motion. Every learner, every queue, one clear view." actions={<Button onClick={() => setIsCreateModalOpen(true)} disabled={!online}><Plus size={16} /> New experiment</Button>} />

      <section className="runs-overview" aria-label="Run overview">
        <div className="runs-overview-lead"><span className="runs-eyebrow">EXECUTION OVERVIEW</span><strong>{isLoading ? 'Connecting to your workspace' : !online ? 'Waiting for local compute' : counts.running ? `${counts.running} learner${counts.running === 1 ? '' : 's'} in motion` : counts.queued ? 'Ready for the next discovery' : 'A clear runway'}</strong><span>{!online ? 'Queue controls return when the backend is reachable.' : counts.queued ? `${counts.queued} queued · ${Math.max(0, queueStats.maxConcurrent - counts.running)} concurrent slots available` : 'Create an experiment to put your next hypothesis to work.'}</span></div>
        {[{ label: 'Running', value: counts.running, icon: Activity, status: 'running' }, { label: 'Queued', value: counts.queued, icon: Layers, status: 'queued' }, { label: 'Finished', value: counts.completed, icon: CheckCircle2, status: 'completed' }, { label: 'Attention', value: counts.failed, icon: CircleAlert, status: 'failed' }].map(item => <button key={item.status} className={`runs-stat runs-stat--${item.status}`} onClick={() => setFilterStatus(filterStatus === item.status ? 'all' : item.status)} aria-pressed={filterStatus === item.status}><item.icon size={16} /><strong>{isLoading || !lastUpdated ? '—' : item.value}</strong><span>{item.label}<ArrowUpRight size={12} /></span></button>)}
      </section>

      {!isLoading && !online && <div className="runs-notice" role="status"><CircleAlert size={17} /><div><strong>Backend unavailable</strong><span>{lastUpdated ? 'Showing the last received snapshot. Run states and compute readings may be stale.' : 'Start the local backend to load runs and compute readings.'}</span></div><Button size="sm" variant="outline" onClick={() => { fetchJobs(); fetchQueueStats(); }}><RefreshCw size={14} /> Retry</Button></div>}

      <div className="runs-layout">
        <section className="runs-worklist" aria-label="Experiment queue">
          <div className="runs-list-top"><div><span className="runs-eyebrow">WORKSPACE</span><h2>Experiment queue <span>{jobs.length}</span></h2></div><DropdownMenu><DropdownMenuTrigger asChild><Button variant="ghost" size="icon" aria-label="Queue actions"><MoreHorizontal size={18} /></Button></DropdownMenuTrigger><DropdownMenuContent align="end"><DropdownMenuItem disabled={!online || !counts.paused} onSelect={handleResumeAll}><Play size={14} /> Resume paused runs</DropdownMenuItem><DropdownMenuItem disabled={!online || !counts.running} onSelect={handlePauseAll}><Pause size={14} /> Pause running learners</DropdownMenuItem><DropdownMenuSeparator /><DropdownMenuItem disabled={!online || !(counts.completed + counts.failed)} onSelect={() => setConfirmClear('history')}><Trash2 size={14} /> Clear finished and failed runs…</DropdownMenuItem><DropdownMenuItem disabled={!online || !jobs.length} onSelect={() => setConfirmClear('all')} className="text-destructive"><Trash2 size={14} /> Clear all runs…</DropdownMenuItem></DropdownMenuContent></DropdownMenu></div>
          <div className="runs-filters" aria-label="Filter runs">
            {[['all', 'All runs', jobs.length], ['queued', 'Queued', counts.queued], ['active', 'Active', counts.running + counts.paused], ['history', 'History', counts.completed + counts.failed], ['failed', 'Attention', counts.failed]].map(([value, label, count]) => <button key={value} aria-pressed={filterStatus === value} onClick={() => setFilterStatus(String(value))}>{label}<span>{count}</span></button>)}
          </div>
          <label className="runs-search"><Search size={16} /><Input aria-label="Search runs" placeholder="Search name, algorithm, environment or run ID…" value={searchTerm} onChange={event => setSearchTerm(event.target.value)} /><span>{filteredJobs.length} results</span></label>
          <div className="runs-column-labels"><span>RUN / CONFIGURATION</span><span>PROGRESS</span><span>AVG. REWARD</span><span>CONTROLS</span></div>
          {isLoading ? <div className="runs-empty" role="status"><RefreshCw className="animate-spin" /><strong>Loading your runs</strong><span>Connecting to the local scheduler…</span></div> : <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}><SortableContext items={queued.map(j => j.id)} strategy={verticalListSortingStrategy}>{groups.map(group => {
            const items = filteredJobs.filter(j => j.status === group.status);
            if (!items.length) return null;
            return <section key={group.status} className={`runs-group runs-group--${group.status}`} aria-label={group.title}><header><group.icon size={14} /><h3>{group.title}</h3><span className="runs-group-count">{items.length}</span><small>{group.description}</small></header>{items.map(job => <RunQueueRow key={job.id} job={job} position={queued.findIndex(j => j.id === job.id) + 1} disabled={!online} onInspect={() => setSelectedJob(job)} onWatch={() => handleCardClick(job.id)} onPause={() => handlePauseJob(job.id)} onResume={() => handleResumeJob(job.id)} onStop={() => handleStopJob(job.id)} />)}</section>;
          })}</SortableContext></DndContext>}
          {!isLoading && !filteredJobs.length && <div className="runs-empty"><Layers size={28} /><strong>{searchTerm ? 'No matching runs' : filterStatus === 'all' ? online ? 'Your next experiment starts here' : 'No run snapshot available' : 'Nothing in this view'}</strong><span>{searchTerm ? 'Try a different name, algorithm, environment or run ID.' : 'Runs appear here as they move through the scheduler.'}</span>{(searchTerm || filterStatus !== 'all') ? <Button variant="outline" size="sm" onClick={() => { setSearchTerm(''); setFilterStatus('all'); }}>Reset filters</Button> : online && <Button variant="outline" size="sm" onClick={() => setIsCreateModalOpen(true)}><Plus size={14} /> Create experiment</Button>}</div>}
          <footer className="runs-list-footer"><span><Radio size={12} />{online ? connectionState.isConnected ? 'Live events + 5s polling' : 'Refreshing every 5s' : 'Updates unavailable'}</span><span>{lastUpdated ? `Last received ${lastUpdated.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}` : 'No snapshot yet'}</span></footer>
        </section>

        <aside className="runs-compute" aria-label="Compute and scheduler">
          <section className="runs-compute-panel"><div className="runs-panel-heading"><span className="runs-eyebrow">LOCAL COMPUTE</span><Server size={16} /></div><h2>Execution capacity</h2><div className={`runs-connection ${online ? 'is-online' : ''}`}><span />{isLoading ? 'Connecting' : online ? 'Backend reachable' : 'Backend offline'}</div>
            <div className="runs-slot-heading"><span>Concurrent learners</span><strong>{statsAvailable ? `${counts.running} / ${queueStats.maxConcurrent}` : '— / —'}</strong></div><div className="runs-slots" aria-label={`${counts.running} running of ${queueStats.maxConcurrent} concurrent slots`}>{Array.from({ length: queueStats.maxConcurrent }, (_, i) => <span key={i} className={statsAvailable && i < counts.running ? 'is-busy' : ''}><Activity size={18} /><small>{!statsAvailable ? 'UNKNOWN' : i < counts.running ? 'BUSY' : 'OPEN'}</small></span>)}</div>
            <label className="runs-concurrency"><span>Concurrency limit</span><Select value={String(queueStats.maxConcurrent)} onValueChange={handleMaxConcurrentChange} disabled={!online}><SelectTrigger aria-label="Concurrency limit"><SelectValue /></SelectTrigger><SelectContent>{Array.from(new Set([1, 2, 3, 4, 5, queueStats.maxConcurrent])).sort((a, b) => a - b).map(n => <SelectItem key={n} value={String(n)}>{n}</SelectItem>)}</SelectContent></Select></label>
            <p className="runs-compute-note">Limits simultaneous training jobs. Actual execution depends on scheduler and worker availability.</p>
            <div className="runs-resource"><div><Cpu size={14} /><span>CPU utilization</span><strong>{!online || cpu === null ? '—' : `${cpu.toFixed(0)}%`}</strong></div><div className="runs-resource-track"><span style={{ width: `${online && cpu !== null ? Math.min(100, Math.max(0, cpu)) : 0}%` }} /></div><small>{queueStats.cpuCores ? `${queueStats.cpuCores} logical cores` : 'No core details reported'}</small></div>
            <div className="runs-resource"><div><Layers size={14} /><span>GPU utilization</span><strong>{online ? `${queueStats.gpuUsage.toFixed(0)}%` : '—'}</strong></div><div className="runs-resource-track"><span style={{ width: `${online ? Math.min(100, Math.max(0, queueStats.gpuUsage)) : 0}%` }} /></div><small>Reported by local backend</small></div>
            <Button variant="outline" className="w-full" onClick={() => { fetchJobs(); fetchQueueStats(); }}><RefreshCw size={14} /> Refresh compute readings</Button>
          </section>
          <section className="runs-next"><span className="runs-eyebrow">NEXT IN LINE</span>{queued[0] ? <><strong>{queued[0].name}</strong><span>{queued[0].algorithm} / {queued[0].environment}</span><p>{queued[0].episodes.toLocaleString()} planned episodes · {queued[0].priority} priority</p><Button variant="ghost" size="sm" onClick={() => setSelectedJob(queued[0])}>Inspect run <ArrowUpRight size={14} /></Button></> : <><strong>{lastUpdated ? 'Queue is clear' : 'Queue unavailable'}</strong><p>{lastUpdated ? 'Add an experiment when you’re ready.' : 'Connect the local backend to see the next scheduled run.'}</p></>}</section>
          {!!counts.failed && <button className="runs-attention" onClick={() => setFilterStatus('failed')}><CircleAlert size={19} /><div><strong>{counts.failed} run{counts.failed === 1 ? ' needs' : 's need'} attention</strong><span>Review errors and recorded logs</span></div><ArrowUpRight size={15} /></button>}
          {!!active.length && <Button variant="outline" disabled={!online} onClick={handlePauseAll}><Pause size={14} /> Pause {active.length} running learner{active.length === 1 ? '' : 's'}</Button>}
          {!!counts.paused && <Button variant="outline" disabled={!online} onClick={handleResumeAll}><Play size={14} /> Resume {counts.paused} paused run{counts.paused === 1 ? '' : 's'}</Button>}
        </aside>
      </div>
      <AlertDialog open={!!confirmClear} onOpenChange={open => { if (!open) setConfirmClear(null); }}><AlertDialogContent><AlertDialogHeader><AlertDialogTitle>{confirmClear === 'all' ? 'Clear every run?' : 'Clear finished and failed runs?'}</AlertDialogTitle><AlertDialogDescription>{confirmClear === 'all' ? 'This removes all runs from the queue, including queued and active work.' : 'This removes completed and failed entries from the queue.'} This cannot be undone.</AlertDialogDescription></AlertDialogHeader><AlertDialogFooter><AlertDialogCancel>Keep runs</AlertDialogCancel><AlertDialogAction onClick={() => { if (confirmClear === 'all') handleClearAllJobs(); else handleClearCompleted(); }} className="bg-destructive text-destructive-foreground hover:bg-destructive/90">Clear runs</AlertDialogAction></AlertDialogFooter></AlertDialogContent></AlertDialog>

      {/* Modals */}
      <CreateJobModal
        open={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
        onSubmit={handleCreateJob}
      />

      <JobDetailsPanel
        job={currentSelectedJob}
        open={!!currentSelectedJob}
        onClose={() => setSelectedJob(null)}
        onDelete={handleDeleteJob}
        onClone={handleCloneJob}
      />
    </div>
  );
};


export default ExperimentQueue;
