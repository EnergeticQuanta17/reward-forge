import { Job } from '@/types/job';
import { Sheet, SheetContent, SheetHeader, SheetTitle } from '@/components/ui/sheet';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { ScrollArea } from '@/components/ui/scroll-area';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Download, Copy, Trash2, Award, Clock, TrendingUp, BarChart3 } from 'lucide-react';

interface JobDetailsPanelProps {
  job: Job | null;
  open: boolean;
  onClose: () => void;
  onDelete: (id: string) => void;
  onClone: (id: string) => void;
}

const JobDetailsPanel = ({ job, open, onClose, onDelete, onClone }: JobDetailsPanelProps) => {
  if (!job) return null;

  // Mock chart data - in real app, this would come from API
  const chartData = Array.from({ length: Math.min(job.currentEpisode, 100) }, (_, i) => ({
    episode: i + 1,
    reward: Math.random() * 500 - 100 + (i * 2),
  }));

  const formatTime = (seconds: number) => {
    const hours = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;
    return hours > 0 ? `${hours}h ${mins}m` : `${mins}m ${secs}s`;
  };

  const getStatusBadge = () => {
    const variants: Record<Job['status'], { variant: any; label: string }> = {
      queued: { variant: 'secondary', label: 'Queued' },
      running: { variant: 'default', label: 'Running' },
      paused: { variant: 'outline', label: 'Paused' },
      completed: { variant: 'secondary', label: 'Completed' },
      failed: { variant: 'destructive', label: 'Failed' },
    };
    const { variant, label } = variants[job.status];
    return <Badge variant={variant}>{label}</Badge>;
  };

  return (
    <Sheet open={open} onOpenChange={onClose}>
      <SheetContent side="right" className="w-full sm:max-w-2xl p-0">
        <div className="flex flex-col h-full">
          <SheetHeader className="p-6 border-b">
            <div className="flex items-start justify-between gap-4">
              <div className="space-y-2 flex-1">
                <SheetTitle className="text-2xl">{job.name}</SheetTitle>
                <div className="flex items-center gap-2 flex-wrap">
                  {getStatusBadge()}
                  <Badge variant="outline">{job.algorithm}</Badge>
                  <Badge variant="outline">{job.environment}</Badge>
                </div>
              </div>
            </div>
          </SheetHeader>

          <ScrollArea className="flex-1">
            <div className="p-6 space-y-6">
              {/* Metrics Grid */}
              <div className="grid grid-cols-2 gap-4">
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm font-medium flex items-center gap-2">
                      <BarChart3 className="w-4 h-4 text-primary" />
                      Current Episode
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">
                      {job.currentEpisode} / {job.episodes}
                    </div>
                    <p className="text-xs text-muted-foreground mt-1">
                      {((job.currentEpisode / job.episodes) * 100).toFixed(1)}% complete
                    </p>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm font-medium flex items-center gap-2">
                      <Award className="w-4 h-4 text-success" />
                      Best Reward
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold text-success">
                      {job.bestReward.toFixed(2)}
                    </div>
                    <p className="text-xs text-muted-foreground mt-1">
                      Peak performance
                    </p>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm font-medium flex items-center gap-2">
                      <TrendingUp className="w-4 h-4 text-info" />
                      Avg Reward
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">
                      {job.averageReward.toFixed(2)}
                    </div>
                    <p className="text-xs text-muted-foreground mt-1">
                      Last 100 episodes
                    </p>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm font-medium flex items-center gap-2">
                      <Clock className="w-4 h-4 text-warning" />
                      Time
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">
                      {formatTime(job.timeElapsed)}
                    </div>
                    <p className="text-xs text-muted-foreground mt-1">
                      {job.estimatedTimeRemaining 
                        ? `${formatTime(job.estimatedTimeRemaining)} remaining`
                        : 'Elapsed time'}
                    </p>
                  </CardContent>
                </Card>
              </div>

              {/* Training Chart */}
              <Card>
                <CardHeader>
                  <CardTitle>Training Progress</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={250}>
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis 
                        dataKey="episode" 
                        label={{ value: 'Episode', position: 'insideBottom', offset: -5 }}
                      />
                      <YAxis 
                        label={{ value: 'Reward', angle: -90, position: 'insideLeft' }}
                      />
                      <Tooltip />
                      <Line 
                        type="monotone" 
                        dataKey="reward" 
                        stroke="hsl(var(--primary))" 
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Recent Logs */}
              <Card>
                <CardHeader>
                  <CardTitle>Recent Logs</CardTitle>
                </CardHeader>
                <CardContent>
                  <ScrollArea className="h-48 w-full rounded-md border p-4 bg-muted/30">
                    <div className="space-y-1 font-mono text-xs">
                      {job.logs && job.logs.length > 0 ? (
                        job.logs.map((log, index) => (
                          <div key={index} className="text-muted-foreground">
                            {log}
                          </div>
                        ))
                      ) : (
                        <>
                          <div className="text-muted-foreground">[{new Date().toISOString()}] Training started...</div>
                          <div className="text-muted-foreground">[{new Date().toISOString()}] Initializing {job.algorithm} algorithm</div>
                          <div className="text-muted-foreground">[{new Date().toISOString()}] Loading {job.environment} environment</div>
                          <div className="text-success">[{new Date().toISOString()}] Episode {job.currentEpisode} completed</div>
                        </>
                      )}
                    </div>
                  </ScrollArea>
                </CardContent>
              </Card>

              {/* Hyperparameters */}
              {job.hyperparameters && (
                <Card>
                  <CardHeader>
                    <CardTitle>Hyperparameters</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-2 gap-3 text-sm">
                      {Object.entries(job.hyperparameters).map(([key, value]) => (
                        <div key={key} className="flex justify-between">
                          <span className="text-muted-foreground">{key}:</span>
                          <span className="font-medium">{String(value)}</span>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              )}
            </div>
          </ScrollArea>

          {/* Footer Actions */}
          <div className="p-6 border-t bg-muted/30">
            <div className="flex gap-2">
              <Button variant="outline" size="sm" className="flex-1">
                <Download className="w-4 h-4 mr-2" />
                Logs
              </Button>
              <Button variant="outline" size="sm" className="flex-1">
                <Download className="w-4 h-4 mr-2" />
                Model
              </Button>
              <Button 
                variant="outline" 
                size="sm" 
                className="flex-1"
                onClick={() => {
                  onClone(job.id);
                  onClose();
                }}
              >
                <Copy className="w-4 h-4 mr-2" />
                Clone
              </Button>
              <Button 
                variant="outline" 
                size="sm"
                onClick={() => {
                  onDelete(job.id);
                  onClose();
                }}
              >
                <Trash2 className="w-4 h-4 text-destructive" />
              </Button>
            </div>
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
};

export default JobDetailsPanel;
