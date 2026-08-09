import { useState } from 'react';
import { Link } from 'react-router-dom';
import { HelpCircle, Play, Pause, Square, Download, Copy, Trophy, TrendingUp, Clock, Zap } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group';
import { Checkbox } from '@/components/ui/checkbox';
import { Separator } from '@/components/ui/separator';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { useToast } from '@/hooks/use-toast';
import { HPOStatus, HPOConfig, Trial, HPOParameter, ParameterImportance } from '@/types/hpo';
import { PageHeader, StatusBadge } from '@/components/studio';

const ENVIRONMENTS = [
  'CartPole-v1', 'MountainCar-v0', 'Acrobot-v1', 'LunarLander-v2', 
  'BipedalWalker-v3', 'Pendulum-v1', 'MountainCarContinuous-v0'
];

const ALGORITHMS = ['PPO', 'DQN', 'SAC', 'TD3', 'A2C'];

const PARAMETER_PRESETS: Record<string, HPOParameter[]> = {
  PPO: [
    { name: 'learning_rate', displayName: 'Learning Rate', distribution: 'log', min: 1e-5, max: 1e-2 },
    { name: 'batch_size', displayName: 'Batch Size', distribution: 'choice', values: [32, 64, 128, 256] },
    { name: 'gamma', displayName: 'Gamma', distribution: 'linear', min: 0.95, max: 0.999 },
    { name: 'n_steps', displayName: 'N Steps', distribution: 'choice', values: [128, 256, 512, 1024] },
  ],
  DQN: [
    { name: 'learning_rate', displayName: 'Learning Rate', distribution: 'log', min: 1e-5, max: 1e-2 },
    { name: 'batch_size', displayName: 'Batch Size', distribution: 'choice', values: [32, 64, 128, 256] },
    { name: 'gamma', displayName: 'Gamma', distribution: 'linear', min: 0.95, max: 0.999 },
    { name: 'buffer_size', displayName: 'Buffer Size', distribution: 'choice', values: [10000, 50000, 100000] },
  ],
  SAC: [
    { name: 'learning_rate', displayName: 'Learning Rate', distribution: 'log', min: 1e-5, max: 1e-2 },
    { name: 'batch_size', displayName: 'Batch Size', distribution: 'choice', values: [64, 128, 256, 512] },
    { name: 'gamma', displayName: 'Gamma', distribution: 'linear', min: 0.95, max: 0.999 },
    { name: 'tau', displayName: 'Tau', distribution: 'log', min: 0.001, max: 0.1 },
  ],
};

export default function HyperparameterOptimization() {
  const { toast } = useToast();
  const [hpoStatus, setHpoStatus] = useState<HPOStatus>('idle');
  const [showAdvanced, setShowAdvanced] = useState(false);
  
  // Configuration state
  const [config, setConfig] = useState<HPOConfig>({
    environment: 'CartPole-v1',
    algorithm: 'PPO',
    budget_type: 'trials',
    budget_value: 20,
    parallel_workers: 4,
    optimization_method: 'random',
    parameters: [],
    early_stopping: true,
    early_stopping_steps: 50000,
    pruning: true,
    metric: 'mean_reward',
    fixed_seed: false,
  });

  // Mock data for demonstration
  const [trials, setTrials] = useState<Trial[]>([]);
  const [currentProgress, setCurrentProgress] = useState({ completed: 0, total: 20 });
  const [bestTrial, setBestTrial] = useState<Trial | null>(null);
  const [parameterImportance, setParameterImportance] = useState<ParameterImportance[]>([]);

  const addParameter = (param: HPOParameter) => {
    setConfig(prev => ({
      ...prev,
      parameters: [...prev.parameters, param]
    }));
  };

  const removeParameter = (index: number) => {
    setConfig(prev => ({
      ...prev,
      parameters: prev.parameters.filter((_, i) => i !== index)
    }));
  };

  const updateParameter = (index: number, updated: HPOParameter) => {
    setConfig(prev => ({
      ...prev,
      parameters: prev.parameters.map((p, i) => i === index ? updated : p)
    }));
  };

  const loadPreset = (algorithm: string) => {
    const preset = PARAMETER_PRESETS[algorithm] || [];
    setConfig(prev => ({
      ...prev,
      parameters: preset
    }));
    toast({
      title: 'Preset Loaded',
      description: `Loaded ${preset.length} parameters for ${algorithm}`,
    });
  };

  const handleLaunch = () => {
    if (config.parameters.length === 0) {
      toast({
        title: 'No Parameters',
        description: 'Please add at least one parameter to optimize',
        variant: 'destructive',
      });
      return;
    }

    setHpoStatus('running');
    setCurrentProgress({ completed: 0, total: config.budget_value });
    
    // Mock: Simulate trials
    const mockTrials: Trial[] = Array.from({ length: config.budget_value }, (_, i) => ({
      id: `trial-${i}`,
      trial_number: i + 1,
      status: i === 0 ? 'running' : 'queued',
      hyperparameters: {},
      reward: null,
      duration: null,
      error_message: null,
      job_id: `job-${i}`,
    }));
    setTrials(mockTrials);

    toast({
      title: 'Optimization Started',
      description: `Running ${config.budget_value} trials with ${config.parallel_workers} parallel workers`,
    });
  };

  const handlePause = () => {
    setHpoStatus('paused');
    toast({ title: 'Optimization Paused' });
  };

  const handleStop = () => {
    setHpoStatus('completed');
    toast({ title: 'Optimization Stopped' });
  };

  const calculateEstimate = () => {
    const trialsPerWorker = Math.ceil(config.budget_value / config.parallel_workers);
    const avgTimePerTrial = 30; // minutes
    const totalMinutes = trialsPerWorker * avgTimePerTrial;
    const hours = Math.floor(totalMinutes / 60);
    const minutes = totalMinutes % 60;
    return { hours, minutes, totalMinutes };
  };

  const estimate = calculateEstimate();

  if (hpoStatus === 'running' || hpoStatus === 'paused') {
    return (
      <div className="studio-page">
        <div className="space-y-6">
          <PageHeader
            eyebrow="Run / Search"
            title="Hyperparameter search"
            description="Explore the parameter space while keeping budget, progress, and the best trial visible."
            meta={<><StatusBadge status={hpoStatus === 'running' ? 'running' : 'paused'} /><Badge variant="outline" className="font-mono">{currentProgress.completed}/{currentProgress.total} trials</Badge></>}
          />
          {/* Status Header */}
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <div>
                  <CardTitle className="text-2xl flex items-center gap-2">
                    Hyperparameter Optimization: Run #{Math.random().toString(36).substr(2, 9).toUpperCase()}
                    <Badge variant={hpoStatus === 'running' ? 'default' : 'secondary'}>
                      {hpoStatus === 'running' ? '⚙️ Running' : '⏸️ Paused'}
                    </Badge>
                  </CardTitle>
                  <CardDescription className="mt-2">
                    {currentProgress.completed}/{currentProgress.total} trials complete • 
                    Started: 2 hours ago • Est. remaining: 3.5 hours
                  </CardDescription>
                </div>
                <div className="flex gap-2">
                  <Button variant="outline" size="sm" onClick={handlePause}>
                    <Pause className="mr-2 h-4 w-4" />
                    Pause
                  </Button>
                  <Button variant="destructive" size="sm" onClick={handleStop}>
                    <Square className="mr-2 h-4 w-4" />
                    Stop
                  </Button>
                  <Button variant="outline" size="sm">
                    <Download className="mr-2 h-4 w-4" />
                    Export
                  </Button>
                </div>
              </div>
              <Progress value={(currentProgress.completed / currentProgress.total) * 100} className="mt-4" />
            </CardHeader>
          </Card>

          {/* Best Trial */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Trophy className="h-5 w-5 text-yellow-500" />
                Best Trial So Far
              </CardTitle>
            </CardHeader>
            <CardContent>
              {bestTrial ? (
                <div className="space-y-4">
                  <div className="text-3xl font-bold">Trial #{bestTrial.trial_number}</div>
                  <div className="text-2xl text-muted-foreground">Reward: {bestTrial.reward?.toFixed(1)}</div>
                  <Separator />
                  <div>
                    <div className="font-semibold mb-2">Hyperparameters:</div>
                    <div className="grid grid-cols-2 gap-2 text-sm">
                      {Object.entries(bestTrial.hyperparameters).map(([key, value]) => (
                        <div key={key} className="flex justify-between p-2 bg-muted rounded">
                          <span className="text-muted-foreground">{key}:</span>
                          <span className="font-mono">{typeof value === 'number' ? value.toExponential(2) : value}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <Button variant="outline" size="sm">View Full Details</Button>
                    <Button size="sm">Use These Parameters</Button>
                  </div>
                </div>
              ) : (
                <div className="text-center py-8 text-muted-foreground">
                  No trials completed yet. First trial in progress...
                </div>
              )}
            </CardContent>
          </Card>

          {/* Progress Chart */}
          <Card>
            <CardHeader>
              <CardTitle>Optimization Progress</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={trials.filter(t => t.reward !== null).map(t => ({
                  trial: t.trial_number,
                  reward: t.reward
                }))}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="trial" label={{ value: 'Trial Number', position: 'insideBottom', offset: -5 }} />
                  <YAxis label={{ value: 'Best Reward', angle: -90, position: 'insideLeft' }} />
                  <RechartsTooltip />
                  <Line type="monotone" dataKey="reward" stroke="hsl(var(--primary))" strokeWidth={2} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          {/* Parameter Importance */}
          {config.optimization_method === 'bayesian' && parameterImportance.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Parameter Importance</CardTitle>
                <CardDescription>Which parameters have the biggest impact on performance</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={parameterImportance} layout="vertical">
                    <XAxis type="number" domain={[0, 100]} />
                    <YAxis dataKey="parameter" type="category" width={120} />
                    <RechartsTooltip />
                    <Bar dataKey="importance" fill="hsl(var(--primary))" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          )}

          {/* All Trials */}
          <Card>
            <CardHeader>
              <CardTitle>All Trials</CardTitle>
              <div className="flex gap-2 mt-2">
                <Input placeholder="Search..." className="max-w-xs" />
                <Select defaultValue="all">
                  <SelectTrigger className="w-32">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All</SelectItem>
                    <SelectItem value="running">Running</SelectItem>
                    <SelectItem value="completed">Completed</SelectItem>
                    <SelectItem value="failed">Failed</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </CardHeader>
            <CardContent>
              <div className="border rounded-lg overflow-hidden">
                <table className="w-full">
                  <thead className="bg-muted">
                    <tr>
                      <th className="p-3 text-left">#</th>
                      <th className="p-3 text-left">Status</th>
                      <th className="p-3 text-left">Reward</th>
                      <th className="p-3 text-left">Duration</th>
                      <th className="p-3 text-left">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trials.slice(0, 10).map(trial => (
                      <tr key={trial.id} className="border-t hover:bg-muted/50 cursor-pointer">
                        <td className="p-3">{trial.trial_number}</td>
                        <td className="p-3">
                          <Badge variant={
                            trial.status === 'completed' ? 'default' :
                            trial.status === 'running' ? 'secondary' :
                            trial.status === 'failed' ? 'destructive' : 'outline'
                          }>
                            {trial.status === 'completed' && '✓ '}
                            {trial.status === 'running' && '⚙️ '}
                            {trial.status === 'failed' && '✗ '}
                            {trial.status === 'queued' && '⏳ '}
                            {trial.status}
                          </Badge>
                        </td>
                        <td className="p-3 font-mono">
                          {trial.reward !== null ? trial.reward.toFixed(1) : '-'}
                        </td>
                        <td className="p-3">
                          {trial.duration ? `${Math.floor(trial.duration / 60)}m ${trial.duration % 60}s` : '-'}
                        </td>
                        <td className="p-3">
                          <Button variant="ghost" size="sm">View</Button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    );
  }

  if (hpoStatus === 'completed') {
    return (
      <div className="studio-page">
        <div className="space-y-6">
          <PageHeader
            eyebrow="Analyze / Search result"
            title="Optimization complete"
            description="Review the best configuration, compare trials, and carry the selected parameters into training."
            meta={<StatusBadge status="completed" label={`${config.budget_value} trials complete`} />}
          />
          {/* Completion Header */}
          <Card>
            <CardHeader>
              <CardTitle className="text-2xl flex items-center gap-2">
                <Trophy className="h-6 w-6 text-yellow-500" />
                Optimization Complete!
              </CardTitle>
              <CardDescription>
                Successfully completed {config.budget_value} trials in 8.5 hours
                <br />
                Started: Oct 20, 2:30 PM • Ended: Oct 20, 11:00 PM
              </CardDescription>
            </CardHeader>
          </Card>

          {/* Best Configuration */}
          <Card className="border-primary">
            <CardHeader>
              <CardTitle className="text-xl flex items-center gap-2">
                <Trophy className="h-5 w-5 text-yellow-500" />
                Best Configuration Found
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="text-2xl font-bold">Trial #7 achieved reward: 847.3</div>
              <Separator />
              <div>
                <div className="font-semibold mb-3">Optimal Hyperparameters:</div>
                <div className="bg-muted p-4 rounded-lg space-y-2 font-mono text-sm">
                  <div className="flex justify-between"><span>learning_rate:</span><span>3.2e-4</span></div>
                  <div className="flex justify-between"><span>batch_size:</span><span>128</span></div>
                  <div className="flex justify-between"><span>gamma:</span><span>0.99</span></div>
                  <div className="flex justify-between"><span>n_steps:</span><span>256</span></div>
                </div>
              </div>
              <div className="flex gap-2 flex-wrap">
                <Button variant="outline" size="sm">
                  <Copy className="mr-2 h-4 w-4" />
                  Copy to Clipboard
                </Button>
                <Button variant="outline" size="sm">
                  <Download className="mr-2 h-4 w-4" />
                  Download JSON
                </Button>
                <Button size="sm">
                  <Play className="mr-2 h-4 w-4" />
                  Start Training with These
                </Button>
                <Button variant="outline" size="sm">View Trial</Button>
              </div>
            </CardContent>
          </Card>

          {/* Statistics */}
          <div className="grid md:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Parameter Importance Analysis</CardTitle>
                <CardDescription>Which parameters had the biggest impact</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  {[
                    { name: 'learning_rate', value: 89 },
                    { name: 'batch_size', value: 43 },
                    { name: 'gamma', value: 21 },
                    { name: 'n_steps', value: 12 },
                  ].map(param => (
                    <div key={param.name}>
                      <div className="flex justify-between text-sm mb-1">
                        <span>{param.name}</span>
                        <span className="font-semibold">{param.value}%</span>
                      </div>
                      <Progress value={param.value} />
                    </div>
                  ))}
                </div>
                <div className="mt-4 p-3 bg-blue-500/10 border border-blue-500/20 rounded-lg flex gap-2">
                  <Zap className="h-5 w-5 text-blue-500 flex-shrink-0 mt-0.5" />
                  <p className="text-sm">
                    Focus on tuning <span className="font-semibold">learning_rate</span> for best improvements in future optimizations
                  </p>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Optimization Statistics</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between"><span>Total trials:</span><span className="font-semibold">20</span></div>
                  <div className="flex justify-between"><span>Successful:</span><span className="font-semibold text-green-500">17</span></div>
                  <div className="flex justify-between"><span>Failed:</span><span className="font-semibold text-red-500">3</span></div>
                  <div className="flex justify-between"><span>Average reward:</span><span className="font-semibold">542.3</span></div>
                  <div className="flex justify-between"><span>Std deviation:</span><span className="font-semibold">184.7</span></div>
                  <div className="flex justify-between"><span>Total compute time:</span><span className="font-semibold">8.5 hours</span></div>
                  <div className="flex justify-between"><span>Total cost:</span><span className="font-semibold">$14.32</span></div>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Actions */}
          <Card>
            <CardContent className="pt-6">
              <div className="flex gap-2 flex-wrap justify-center">
                <Button variant="outline">
                  <Download className="mr-2 h-4 w-4" />
                  Export Full Results CSV
                </Button>
                <Button variant="outline">Save as Template</Button>
                <Button onClick={() => setHpoStatus('idle')}>Run New Optimization</Button>
                <Button variant="outline" asChild>
                  <Link to="/dashboard">Back to Dashboard</Link>
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    );
  }

  // Configuration View (idle state)
  return (
    <div className="studio-page">
      <div className="mx-auto max-w-6xl space-y-6">
        <PageHeader
          eyebrow="Run / Search"
          title="Hyperparameter search"
          description="Define the objective, parameter space, compute budget, and execution strategy before launching trials."
          meta={<><StatusBadge status="draft" /><Badge variant="outline" className="font-mono">{config.parameters.length} parameters</Badge><Badge variant="outline" className="font-mono">{config.budget_value} trials</Badge></>}
          actions={<Button variant="outline" size="icon" aria-label="Hyperparameter search help"><HelpCircle /></Button>}
        />

        {/* Section 1: Base Configuration */}
        <Card>
          <CardHeader>
            <CardTitle>1. Base Configuration</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid md:grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label>Environment</Label>
                <Select value={config.environment} onValueChange={(v) => setConfig(prev => ({ ...prev, environment: v }))}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {ENVIRONMENTS.map(env => (
                      <SelectItem key={env} value={env}>{env}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label>Algorithm</Label>
                <Select value={config.algorithm} onValueChange={(v) => setConfig(prev => ({ ...prev, algorithm: v }))}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {ALGORITHMS.map(algo => (
                      <SelectItem key={algo} value={algo}>{algo}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="space-y-3">
              <Label>Optimization Budget</Label>
              <RadioGroup value={config.budget_type} onValueChange={(v: any) => setConfig(prev => ({ ...prev, budget_type: v }))}>
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="trials" id="budget-trials" />
                  <Label htmlFor="budget-trials" className="flex-1 cursor-pointer">
                    Number of trials:
                  </Label>
                  <Input
                    type="number"
                    className="w-24"
                    value={config.budget_value}
                    onChange={(e) => setConfig(prev => ({ ...prev, budget_value: parseInt(e.target.value) || 20 }))}
                    disabled={config.budget_type !== 'trials'}
                  />
                  <span className="text-sm text-muted-foreground">experiments</span>
                </div>
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="time" id="budget-time" />
                  <Label htmlFor="budget-time" className="flex-1 cursor-pointer">
                    Time budget:
                  </Label>
                  <Input
                    type="number"
                    className="w-24"
                    defaultValue={6}
                    disabled={config.budget_type !== 'time'}
                  />
                  <span className="text-sm text-muted-foreground">hours</span>
                </div>
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="performance" id="budget-performance" />
                  <Label htmlFor="budget-performance" className="flex-1 cursor-pointer">
                    Performance target: Stop when reward {'>'}
                  </Label>
                  <Input
                    type="number"
                    className="w-24"
                    defaultValue={500}
                    disabled={config.budget_type !== 'performance'}
                  />
                </div>
              </RadioGroup>
            </div>

            <div className="space-y-2">
              <Label>Parallel Workers</Label>
              <Select value={config.parallel_workers.toString()} onValueChange={(v) => setConfig(prev => ({ ...prev, parallel_workers: parseInt(v) }))}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {[1, 2, 4, 8, 16].map(n => (
                    <SelectItem key={n} value={n.toString()}>{n} worker{n > 1 ? 's' : ''}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">
                Run multiple trials simultaneously. Higher parallelism = faster completion but more resource usage.
              </p>
            </div>
          </CardContent>
        </Card>

        {/* Section 2: Parameters to Optimize */}
        <Card>
          <CardHeader>
            <CardTitle>2. Parameters to Optimize</CardTitle>
            <CardDescription>Select which hyperparameters to tune</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {config.parameters.length === 0 ? (
              <div className="text-center py-8 text-muted-foreground">
                No parameters added yet. Click a preset below or add custom parameters.
              </div>
            ) : (
              <div className="space-y-2">
                {config.parameters.map((param, index) => (
                  <div key={index} className="flex items-center gap-3 p-3 border rounded-lg">
                    <div className="flex-1 grid grid-cols-4 gap-3 items-center">
                      <div className="font-medium">{param.displayName || param.name}</div>
                      <div className="text-sm text-muted-foreground capitalize">{param.distribution}</div>
                      <div className="text-sm font-mono">
                        {param.distribution === 'choice' 
                          ? param.values?.join(', ')
                          : `${param.min} to ${param.max}`
                        }
                      </div>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => removeParameter(index)}
                      >
                        🗑️
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <Separator />

            <div>
              <Label className="mb-2 block">Quick Presets</Label>
              <div className="flex gap-2 flex-wrap">
                {Object.keys(PARAMETER_PRESETS).map(algo => (
                  <Button
                    key={algo}
                    variant="outline"
                    size="sm"
                    onClick={() => loadPreset(algo)}
                  >
                    📋 {algo} Defaults
                  </Button>
                ))}
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Section 3: Optimization Strategy */}
        <Card>
          <CardHeader>
            <CardTitle>3. Optimization Strategy</CardTitle>
          </CardHeader>
          <CardContent>
            <RadioGroup value={config.optimization_method} onValueChange={(v: any) => setConfig(prev => ({ ...prev, optimization_method: v }))}>
              <div className="space-y-3">
                <div className="flex items-start space-x-3 p-3 border rounded-lg hover:bg-muted/50 cursor-pointer">
                  <RadioGroupItem value="grid" id="method-grid" className="mt-1" />
                  <div className="flex-1">
                    <Label htmlFor="method-grid" className="cursor-pointer font-semibold">Grid Search</Label>
                    <p className="text-sm text-muted-foreground mt-1">
                      Try all combinations of parameters
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Best for: ≤3 parameters, exhaustive search, small search spaces
                    </p>
                  </div>
                </div>

                <div className="flex items-start space-x-3 p-3 border rounded-lg hover:bg-muted/50 cursor-pointer">
                  <RadioGroupItem value="random" id="method-random" className="mt-1" />
                  <div className="flex-1">
                    <Label htmlFor="method-random" className="cursor-pointer font-semibold">Random Search</Label>
                    <p className="text-sm text-muted-foreground mt-1">
                      Randomly sample from parameter ranges
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Best for: Quick exploration, many parameters, large search spaces
                    </p>
                  </div>
                </div>

                <div className="flex items-start space-x-3 p-3 border rounded-lg hover:bg-muted/50 cursor-pointer">
                  <RadioGroupItem value="bayesian" id="method-bayesian" className="mt-1" />
                  <div className="flex-1">
                    <Label htmlFor="method-bayesian" className="cursor-pointer font-semibold">Bayesian Optimization (TPE)</Label>
                    <p className="text-sm text-muted-foreground mt-1">
                      Intelligently search using past trial results
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Best for: Expensive training, ≤10 parameters, limited budget
                    </p>
                  </div>
                </div>

                <div className="flex items-start space-x-3 p-3 border rounded-lg hover:bg-muted/50 cursor-pointer">
                  <RadioGroupItem value="pbt" id="method-pbt" className="mt-1" />
                  <div className="flex-1">
                    <Label htmlFor="method-pbt" className="cursor-pointer font-semibold">Population-Based Training (PBT)</Label>
                    <p className="text-sm text-muted-foreground mt-1">
                      Evolve hyperparameters during training runs
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Best for: Long training runs, adaptive online tuning
                    </p>
                  </div>
                </div>
              </div>
            </RadioGroup>
          </CardContent>
        </Card>

        {/* Section 4: Advanced Options */}
        <Collapsible open={showAdvanced} onOpenChange={setShowAdvanced}>
          <Card>
            <CollapsibleTrigger className="w-full">
              <CardHeader className="cursor-pointer hover:bg-muted/50">
                <CardTitle className="text-lg flex items-center justify-between">
                  Advanced Options
                  <span className="text-sm font-normal">{showAdvanced ? '▼' : '▶'}</span>
                </CardTitle>
              </CardHeader>
            </CollapsibleTrigger>
            <CollapsibleContent>
              <CardContent className="space-y-4">
                <div className="flex items-center space-x-2">
                  <Checkbox
                    id="early-stopping"
                    checked={config.early_stopping}
                    onCheckedChange={(checked) => setConfig(prev => ({ ...prev, early_stopping: checked as boolean }))}
                  />
                  <Label htmlFor="early-stopping" className="flex-1">
                    Stop trial if no improvement after
                  </Label>
                  <Input
                    type="number"
                    className="w-28"
                    value={config.early_stopping_steps}
                    onChange={(e) => setConfig(prev => ({ ...prev, early_stopping_steps: parseInt(e.target.value) || 50000 }))}
                    disabled={!config.early_stopping}
                  />
                  <span className="text-sm text-muted-foreground">steps</span>
                </div>

                <div className="flex items-center space-x-2">
                  <Checkbox
                    id="pruning"
                    checked={config.pruning}
                    onCheckedChange={(checked) => setConfig(prev => ({ ...prev, pruning: checked as boolean }))}
                  />
                  <Label htmlFor="pruning" className="flex-1">
                    Automatically kill poorly-performing trials early (saves compute)
                  </Label>
                </div>

                <div className="space-y-2">
                  <Label>Metric to Optimize</Label>
                  <RadioGroup value={config.metric} onValueChange={(v: any) => setConfig(prev => ({ ...prev, metric: v }))}>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem value="mean_reward" id="metric-mean" />
                      <Label htmlFor="metric-mean">Mean reward (last 10 episodes)</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem value="best_reward" id="metric-best" />
                      <Label htmlFor="metric-best">Best reward achieved</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem value="stability" id="metric-stability" />
                      <Label htmlFor="metric-stability">Training stability (lowest variance)</Label>
                    </div>
                  </RadioGroup>
                </div>

                <div className="flex items-center space-x-2">
                  <Checkbox
                    id="fixed-seed"
                    checked={config.fixed_seed}
                    onCheckedChange={(checked) => setConfig(prev => ({ ...prev, fixed_seed: checked as boolean }))}
                  />
                  <Label htmlFor="fixed-seed" className="flex-1">
                    Use fixed random seed:
                  </Label>
                  <Input
                    type="number"
                    className="w-24"
                    value={config.seed || 42}
                    onChange={(e) => setConfig(prev => ({ ...prev, seed: parseInt(e.target.value) || 42 }))}
                    disabled={!config.fixed_seed}
                  />
                </div>
              </CardContent>
            </CollapsibleContent>
          </Card>
        </Collapsible>

        {/* Section 5: Summary & Launch */}
        <Card className="border-primary/25 bg-primary/[0.035]">
          <CardContent className="pt-6">
            <div className="space-y-4">
              <h3 className="text-lg font-semibold flex items-center gap-2">
                <TrendingUp className="h-5 w-5" />
                Optimization Summary
              </h3>
              <div className="space-y-2 text-sm">
                <div className="flex items-center gap-2">
                  <Clock className="h-4 w-4 text-muted-foreground" />
                  <span>
                    Estimated: ~{config.budget_value} trials × 30 min each
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <Zap className="h-4 w-4 text-muted-foreground" />
                  <span>
                    Total time: ~{estimate.hours}h {estimate.minutes}m (with {config.parallel_workers} parallel workers)
                  </span>
                </div>
                <div className="text-muted-foreground">
                  Estimated cost: ~${((config.budget_value * 30) / 60 * 2).toFixed(2)} (with early stopping)
                </div>
              </div>
              <div className="flex gap-3 pt-2">
                <Button variant="outline">Save as Template</Button>
                <Button size="lg" onClick={handleLaunch} className="flex-1">
                  <Play className="mr-2 h-5 w-5" />
                  Launch Optimization
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
