import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { Job, jobEpisodeLabel, jobProgressPercent } from '@/types/job';
import { Card, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { 
  Pause, 
  Play, 
  Square, 
  Eye, 
  TrendingUp, 
  TrendingDown, 
  Minus,
  Loader2,
  GripVertical
} from 'lucide-react';
import { formatDistanceToNow } from 'date-fns';

interface JobCardProps {
  job: Job;
  onPause: (id: string) => void;
  onResume: (id: string) => void;
  onStop: (id: string) => void;
  onWatch: (id: string) => void;
  onClick?: (id: string) => void;
}

const JobCard = ({ job, onPause, onResume, onStop, onWatch, onClick }: JobCardProps) => {
  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging,
  } = useSortable({ id: job.id });

  const style = {
    transform: CSS.Transform.toString(transform),
    transition,
    opacity: isDragging ? 0.5 : 1,
  };

  const getStatusColor = (status: Job['status']) => {
    switch (status) {
      case 'queued': return 'bg-blue-500';
      case 'running': return 'bg-green-500 animate-pulse';
      case 'paused': return 'bg-yellow-500';
      case 'completed': return 'bg-gray-400';
      case 'failed': return 'bg-red-500';
      default: return 'bg-gray-400';
    }
  };

  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}m ${secs}s`;
  };

  const progress = jobProgressPercent(job);
  const rewardTrend = job.averageReward > job.bestReward * 0.9 ? 'up' : 
                      job.averageReward < job.bestReward * 0.5 ? 'down' : 'stable';

  const handleCardClick = (e: React.MouseEvent) => {
    // Only trigger onClick if clicking on the card body, not on buttons
    const target = e.target as HTMLElement;
    if (!target.closest('button') && onClick) {
      onClick(job.id);
    }
  };

  return (
    <Card
      ref={setNodeRef}
      style={style}
      {...attributes}
      className="mb-3 hover:shadow-lg transition-all duration-300 cursor-pointer hover:bg-accent/50"
      onClick={handleCardClick}
    >
      <CardContent className="p-4 space-y-3">
        {/* Header */}
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-2 flex-1 min-w-0">
            <div {...listeners}>
              <GripVertical className="h-5 w-5 text-muted-foreground cursor-move" />
            </div>
            <div className={`w-2 h-2 rounded-full mt-1.5 flex-shrink-0 ${getStatusColor(job.status)}`} />
            <div className="flex-1 min-w-0">
              <h3 className="font-bold text-sm truncate" title={job.name}>
                {job.name}
              </h3>
              <p className="text-xs text-muted-foreground">
                {job.algorithm} × {job.environment}
              </p>
            </div>
          </div>
          <Badge variant="outline" className="text-xs flex-shrink-0">
            {job.priority}
          </Badge>
        </div>

        <div className="h-px bg-border" />

        {/* Stats */}
        <div className="space-y-2 text-xs">
          <div className="flex justify-between">
            <span className="text-muted-foreground">Episode:</span>
            <span className="font-medium">{jobEpisodeLabel(job)}</span>
          </div>
          <div className="flex justify-between items-center">
            <span className="text-muted-foreground">Reward:</span>
            <div className="flex items-center gap-1">
              <span className="font-medium">{(job.bestReward || 0).toFixed(2)}</span>
              {rewardTrend === 'up' && <TrendingUp className="w-3 h-3 text-green-500" />}
              {rewardTrend === 'down' && <TrendingDown className="w-3 h-3 text-red-500" />}
              {rewardTrend === 'stable' && <Minus className="w-3 h-3 text-muted-foreground" />}
            </div>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">
              {job.status === 'running' ? 'Elapsed:' : job.status === 'completed' ? 'Duration:' : 'Created:'}
            </span>
            <span className="font-medium">
              {job.status === 'running' || job.status === 'completed' 
                ? formatTime(job.timeElapsed)
                : formatDistanceToNow(new Date(job.createdAt), { addSuffix: true })}
            </span>
          </div>
          {job.status === 'running' && job.estimatedTimeRemaining && (
            <div className="flex justify-between">
              <span className="text-muted-foreground">ETA:</span>
              <span className="font-medium">{formatTime(job.estimatedTimeRemaining)}</span>
            </div>
          )}
          {job.status === 'failed' && job.errorMessage && (
            <div className="text-red-500 text-xs truncate" title={job.errorMessage}>
              Error: {job.errorMessage}
            </div>
          )}
        </div>

        {/* Progress Bar */}
        <Progress 
          value={progress ?? 0} 
          className={`h-2 ${job.status === 'running' ? 'animate-pulse' : ''}`}
        />

        {/* Actions */}
        <div className="flex gap-2 pt-1">
          {job.status === 'running' && (
            <>
              <Button
                variant="outline"
                size="sm"
                className="flex-1"
                onClick={() => onPause(job.id)}
              >
                <Pause className="w-3 h-3 mr-1" />
                Pause
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="flex-1"
                onClick={() => onStop(job.id)}
              >
                <Square className="w-3 h-3 mr-1" />
                Stop
              </Button>
            </>
          )}
          {job.status === 'paused' && (
            <Button
              variant="outline"
              size="sm"
              className="flex-1"
              onClick={() => onResume(job.id)}
            >
              <Play className="w-3 h-3 mr-1" />
              Resume
            </Button>
          )}
          {job.status === 'queued' && (
            <Button
              variant="outline"
              size="sm"
              className="flex-1"
              disabled
            >
              <Loader2 className="w-3 h-3 mr-1 animate-spin" />
              Queued
            </Button>
          )}
          <Button
            variant="ghost"
            size="sm"
            onClick={() => onWatch(job.id)}
            className="flex-shrink-0"
          >
            <Eye className="w-3 h-3" />
          </Button>
        </div>
      </CardContent>
    </Card>
  );
};

export default JobCard;
