import { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { DndContext, closestCenter, DragEndEvent } from '@dnd-kit/core';
import { SortableContext, verticalListSortingStrategy } from '@dnd-kit/sortable';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { Job, CreateJobRequest, QueueStats } from '@/types/job';
import CpuUsageMeter from '@/components/cpuUsage';
import JobCard from '@/components/JobCard';
import CreateJobModal from '@/components/CreateJobModal';
import JobDetailsPanel from '@/components/JobDetailsPanel';
import { useToast } from '@/hooks/use-toast';
import { useWebSocket } from '@/context/WebSocketContext';
import { WebSocketMessage } from '@/types/websocket';
import {
  Plus,
  Play,
  Pause,
  Trash2,
  Search,
  Filter,
  Activity,
  ArrowLeft,
} from 'lucide-react';

const ExperimentQueue = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { connectionState, sendMessage, onMessage, offMessage } = useWebSocket();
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

  // Fetch jobs from backend REST API
  const fetchJobs = useCallback(async () => {
    try {
      const response = await fetch('http://localhost:8000/api/jobs');
      if (response.ok) {
        const data = await response.json();
        setJobs(data.jobs || []);
      } else {
        console.error('Failed to fetch jobs:', response.statusText);
        toast({
          title: 'Error',
          description: 'Failed to load jobs from backend',
          variant: 'destructive',
        });
      }
    } catch (error) {
      console.error('Error fetching jobs:', error);
      toast({
        title: 'Backend Connection Error',
        description: 'Could not connect to backend. Is the server running?',
        variant: 'destructive',
      });
    } finally {
      setIsLoading(false);
    }
  }, [toast]);

  // Fetch queue stats from backend
  const fetchQueueStats = useCallback(async () => {
    try {
      const response = await fetch('http://localhost:8000/api/queue/stats');
      if (response.ok) {
        const stats = await response.json();
        setQueueStats(stats);
      }
    } catch (error) {
      console.error('Error fetching queue stats:', error);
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
      const response = await fetch('http://localhost:8000/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(jobData),
      });

      if (response.ok) {
        const newJob = await response.json();
        setJobs(prevJobs => [...prevJobs, newJob]);
        fetchQueueStats();
        toast({
          title: 'Job Created',
          description: `${newJob.name} has been added to the queue.`,
        });
      } else {
        throw new Error('Failed to create job');
      }
    } catch (error) {
      console.error('Error creating job:', error);
      toast({
        title: 'Error',
        description: 'Failed to create job',
        variant: 'destructive',
      });
    }
  };

  const handlePauseJob = async (id: string) => {
    try {
      const response = await fetch(`http://localhost:8000/api/jobs/${id}`, {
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
      const response = await fetch(`http://localhost:8000/api/jobs/${id}`, {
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
      const response = await fetch(`http://localhost:8000/api/jobs/${id}`, {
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
      const response = await fetch(`http://localhost:8000/api/jobs/${id}`, {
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
      const response = await fetch('http://localhost:8000/api/jobs/clear-completed', {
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
          // No bulk "clear all" endpoint exists on the backend;
          // delete each job individually via DELETE /api/jobs/{id}.
          const deletePromises = jobs.map(job =>
            fetch(`http://localhost:8000/api/jobs/${job.id}`, { method: 'DELETE' })
          );
          await Promise.all(deletePromises);

          fetchJobs();
          fetchQueueStats();
          toast({
            title: 'All Jobs Cleared',
            description: `Removed ${jobs.length} job(s).`,
          });
        } catch (error) {
          console.error('Error clearing all jobs:', error);
          toast({
            title: 'Error',
            description: 'Failed to clear all jobs',
            variant: 'destructive',
          });
        }
      };
    
    
      const handleMaxConcurrentChange = async (value: string) => {
        const maxConcurrent = parseInt(value);
        try {
          // Use REST API — the backend has no WebSocket handler for this.
          const response = await fetch('http://localhost:8000/api/queue/max-concurrent', {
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
        const response = await fetch('http://localhost:8000/api/jobs/reorder', {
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
        console.error('Error reordering jobs:', error);
        toast({
          title: 'Error',
          description: 'Failed to reorder jobs',
          variant: 'destructive',
        });
      }
    }
  };

  const filteredJobs = jobs.filter(job => {
    const matchesSearch = job.name.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesFilter = filterStatus === 'all' || job.status === filterStatus;
    return matchesSearch && matchesFilter;
  });

  const queuedJobs = filteredJobs.filter(j => j.status === 'queued');
  const runningJobs = filteredJobs.filter(j => j.status === 'running' || j.status === 'paused');
  const completedJobs = filteredJobs.filter(j => j.status === 'completed' || j.status === 'failed');

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-muted p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-start gap-3">
            <Button
              variant="ghost"
              size="sm"
              className="mt-1"
              onClick={() => navigate('/dashboard')}
            >
              <ArrowLeft className="w-4 h-4 mr-2" />
              Dashboard
            </Button>
            <div>
            <h1 className="text-4xl font-bold flex items-center gap-3 text-gradient">
              <span className="text-green-500">🧪</span>
              Experiment Queue Manager
            </h1>
            <p className="text-muted-foreground mt-2">
              Manage and monitor your training experiments
            </p>
            </div>
          </div>
          <Button onClick={() => setIsCreateModalOpen(true)} size="lg">
            <Plus className="w-5 h-5 mr-2" />
            New Job
          </Button>
        </div>

        {/* Action Bar */}
        <Card>
          <CardContent className="p-4">
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex gap-2">
                <Button variant="outline" size="sm">
                  <Play className="w-4 h-4 mr-2" />
                  Start All
                </Button>
                                <Button variant="outline" size="sm">
                                  <Pause className="w-4 h-4 mr-2" />
                                  Pause All
                                </Button>
                                <Button variant="outline" size="sm" onClick={handleClearAllJobs}>
                                  <Trash2 className="w-4 h-4 mr-2" />
                                  Clear All
                                </Button>
                              </div>

              <div className="flex items-center gap-2">
                <span className="text-sm text-muted-foreground">Max Concurrent:</span>
                <Select
                  value={queueStats.maxConcurrent.toString()}
                  onValueChange={handleMaxConcurrentChange}
                >
                  <SelectTrigger className="w-20 h-8">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {[1, 2, 3, 4, 5].map(n => (
                      <SelectItem key={n} value={n.toString()}>{n}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="flex items-center gap-2 ml-auto">
                <Activity className="w-4 h-4 text-primary" />
                <div className="text-sm">
                  <span className="font-medium">{queueStats.queuedCount}</span> queued •{' '}
                  <span className="font-medium text-success">{queueStats.runningCount}</span> running •{' '}
                  <span className="font-medium">{queueStats.completedCount}</span> completed
                </div>
              </div>

              <div className="w-32">
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="text-muted-foreground">GPU</span>
                  <span className="font-medium">{queueStats.gpuUsage.toFixed(0)}%</span>
                </div>
                <Progress value={queueStats.gpuUsage} className="h-2" />
              </div>
              <CpuUsageMeter coreUsage={queueStats.cpuPerCoreUsage || []} />
            </div>
          </CardContent>
        </Card>

        {/* Search & Filter */}
        <div className="flex gap-3">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground" />
            <Input
              placeholder="Search experiments..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="pl-10"
            />
          </div>
          <Select value={filterStatus} onValueChange={setFilterStatus}>
            <SelectTrigger className="w-40">
              <Filter className="w-4 h-4 mr-2" />
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Jobs</SelectItem>
              <SelectItem value="queued">Queued</SelectItem>
              <SelectItem value="running">Running</SelectItem>
              <SelectItem value="completed">Completed</SelectItem>
              <SelectItem value="failed">Failed</SelectItem>
            </SelectContent>
          </Select>
        </div>

        {/* Loading State */}
        {isLoading ? (
          <Card>
            <CardContent className="p-12 text-center">
              <div className="flex flex-col items-center space-y-4">
                <div className="animate-spin h-8 w-8 border-4 border-primary border-t-transparent rounded-full" />
                <p className="text-muted-foreground">Loading jobs from backend...</p>
              </div>
            </CardContent>
          </Card>
        ) : (
          <>
            {/* Kanban Board */}
            <DndContext collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
              <div className="grid md:grid-cols-3 gap-6">
            {/* Queued Column */}
            <Card className="border-blue-500/20">
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2 text-blue-500">
                  <div className="w-2 h-2 rounded-full bg-blue-500" />
                  QUEUE
                  <Badge variant="secondary" className="ml-auto">{queuedJobs.length}</Badge>
                </CardTitle>
              </CardHeader>
              <CardContent>
                <SortableContext items={queuedJobs.map(j => j.id)} strategy={verticalListSortingStrategy}>
                  {queuedJobs.map(job => (
                    <JobCard
                      key={job.id}
                      job={job}
                      onPause={handlePauseJob}
                      onResume={handleResumeJob}
                      onStop={handleStopJob}
                      onWatch={(id) => {
                        const selected = jobs.find(j => j.id === id) || null;
                        setSelectedJob(selected);
                      }}
                      onClick={handleCardClick}
                    />
                  ))}
                </SortableContext>
                {queuedJobs.length === 0 && (
                  <div className="text-center py-8 text-muted-foreground">
                    No queued jobs
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Running Column */}
            <Card className="border-green-500/20">
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2 text-green-500">
                  <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse" />
                  RUNNING
                  <Badge variant="secondary" className="ml-auto">{runningJobs.length}</Badge>
                </CardTitle>
              </CardHeader>
              <CardContent>
                {runningJobs.map(job => (
                  <JobCard
                    key={job.id}
                    job={job}
                    onPause={handlePauseJob}
                    onResume={handleResumeJob}
                    onStop={handleStopJob}
                    onWatch={(id) => {
                      const selected = jobs.find(j => j.id === id) || null;
                      console.log("Eye button clicked, selected job:", selected);
                      setSelectedJob(selected);
                    }}
                    onClick={handleCardClick}
                  />
                ))}
                {runningJobs.length === 0 && (
                  <div className="text-center py-8 text-muted-foreground">
                    No running jobs
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Completed Column */}
            <Card className="border-gray-500/20">
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2 text-gray-500">
                  <div className="w-2 h-2 rounded-full bg-gray-500" />
                  COMPLETED
                  <Badge variant="secondary" className="ml-auto">{completedJobs.length}</Badge>
                  <Button variant="ghost" size="icon" onClick={handleClearCompleted} className="ml-2">
                    <Trash2 className="w-4 h-4" />
                  </Button>
                </CardTitle>
              </CardHeader>
              <CardContent>
                {completedJobs.map(job => (
                  <JobCard
                    key={job.id}
                    job={job}
                    onPause={handlePauseJob}
                    onResume={handleResumeJob}
                    onStop={handleStopJob}
                    onWatch={(id) => {
                      const selected = jobs.find(j => j.id === id) || null;
                      console.log("Eye button clicked, selected job:", selected);
                      setSelectedJob(selected);
                    }}
                    onClick={handleCardClick}
                  />
                ))}
                {completedJobs.length === 0 && (
                  <div className="text-center py-8 text-muted-foreground">
                    No completed jobs
                  </div>
                )}
              </CardContent>
            </Card>
              </div>
            </DndContext>
          </>
        )}
      </div>

      {/* Modals */}
      <CreateJobModal
        open={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
        onSubmit={handleCreateJob}
      />

      <JobDetailsPanel
        job={selectedJob}
        open={!!selectedJob}
        onClose={() => setSelectedJob(null)}
        onDelete={handleDeleteJob}
        onClone={handleCloneJob}
      />
    </div>
  );
};


export default ExperimentQueue;
