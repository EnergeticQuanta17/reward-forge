import { useState, useEffect } from 'react';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Checkbox } from '@/components/ui/checkbox';
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { CreateJobRequest, JobPriority } from '@/types/job';
import { ChevronDown, Rocket, Settings } from 'lucide-react';

interface CreateJobModalProps {
  open: boolean;
  onClose: () => void;
  onSubmit: (job: CreateJobRequest) => void;
  initialValues?: Partial<CreateJobRequest>;
}

const CreateJobModal = ({ open, onClose, onSubmit, initialValues }: CreateJobModalProps) => {
  const [formData, setFormData] = useState<CreateJobRequest>({
    name: '',
    environment: 'CartPole-v1',
    algorithm: 'PPO',
    episodes: 1000,
    priority: 'normal',
    hyperparameters: {
      learning_rate: 0.0003,
      batch_size: 64,
      gamma: 0.99,
    },
    runWithSeeds: false,
    saveCheckpoints: true,
    autoArchive: false,
  });

  useEffect(() => {
    if (open && initialValues) {
      setFormData(prev => ({
        ...prev,
        ...initialValues,
        hyperparameters: {
          ...prev.hyperparameters,
          ...(initialValues.hyperparameters || {})
        }
      }));
    }
  }, [open, initialValues]);

  const [showAdvanced, setShowAdvanced] = useState(false);

  const environments = [
    'CartPole-v1',
    'LunarLander-v2',
    'MountainCar-v0',
    'Acrobot-v1',
    'Pendulum-v1',
    'BipedalWalker-v3',
  ];

  const algorithms = ['PPO', 'DQN', 'A2C', 'SAC', 'TD3'];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const submissionData = {
      ...formData,
      episodes: formData.episodes > 0 ? formData.episodes : 1000,
    };
    onSubmit(submissionData);
    onClose();
    // Reset form
    setFormData({
      name: '',
      environment: 'CartPole-v1',
      algorithm: 'PPO',
      episodes: 1000,
      priority: 'normal',
      hyperparameters: {
        learning_rate: 0.0003,
        batch_size: 64,
        gamma: 0.99,
      },
      runWithSeeds: false,
      saveCheckpoints: true,
      autoArchive: false,
    });
  };

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Create New Training Job</DialogTitle>
          <DialogDescription>
            Queue a training run with its environment, algorithm, runtime, and optional hyperparameters.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-6">
          {/* Job Name */}
          <div className="space-y-2">
            <Label htmlFor="name">Job Name *</Label>
            <Input
              id="name"
              placeholder="e.g., CartPole-PPO-LR-Test"
              value={formData.name}
              onChange={(e) => setFormData({ ...formData, name: e.target.value })}
              required
            />
          </div>

          {/* Environment & Algorithm */}
          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-2">
              <Label htmlFor="environment">Environment *</Label>
              <Select
                value={formData.environment}
                onValueChange={(value) => setFormData({ ...formData, environment: value })}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {environments.map((env) => (
                    <SelectItem key={env} value={env}>
                      {env}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-2">
              <Label htmlFor="algorithm">Algorithm *</Label>
              <Select
                value={formData.algorithm}
                onValueChange={(value) => setFormData({ ...formData, algorithm: value })}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {algorithms.map((algo) => (
                    <SelectItem key={algo} value={algo}>
                      {algo}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {/* Episodes */}
          <div className="space-y-2">
            <Label htmlFor="episodes">Episodes *</Label>
            <Input
              id="episodes"
              type="number"
              min={1}
              max={100000}
              value={formData.episodes || ''}
              onChange={(e) => {
                const val = parseInt(e.target.value);
                setFormData({ ...formData, episodes: isNaN(val) ? 0 : val });
              }}
              onBlur={() => {
                if (!formData.episodes || formData.episodes < 1) {
                  setFormData({ ...formData, episodes: 1000 });
                }
              }}
              required
            />
          </div>

          {/* Hyperparameters */}
          <Collapsible open={showAdvanced} onOpenChange={setShowAdvanced}>
            <CollapsibleTrigger className="flex items-center gap-2 text-sm font-medium hover:text-primary transition-colors">
              <Settings className="w-4 h-4" />
              Hyperparameters (Optional)
              <ChevronDown className={`w-4 h-4 transition-transform ${showAdvanced ? 'rotate-180' : ''}`} />
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-4 space-y-4">
              <div className="grid grid-cols-3 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="learning_rate">Learning Rate</Label>
                  <Input
                    id="learning_rate"
                    type="number"
                    step="0.0001"
                    value={formData.hyperparameters?.learning_rate}
                    onChange={(e) => setFormData({
                      ...formData,
                      hyperparameters: { ...formData.hyperparameters, learning_rate: parseFloat(e.target.value) }
                    })}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="batch_size">Batch Size</Label>
                  <Input
                    id="batch_size"
                    type="number"
                    value={formData.hyperparameters?.batch_size}
                    onChange={(e) => setFormData({
                      ...formData,
                      hyperparameters: { ...formData.hyperparameters, batch_size: parseInt(e.target.value) }
                    })}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="gamma">Gamma</Label>
                  <Input
                    id="gamma"
                    type="number"
                    step="0.01"
                    value={formData.hyperparameters?.gamma}
                    onChange={(e) => setFormData({
                      ...formData,
                      hyperparameters: { ...formData.hyperparameters, gamma: parseFloat(e.target.value) }
                    })}
                  />
                </div>
              </div>
            </CollapsibleContent>
          </Collapsible>

          {/* Run Configuration */}
          <div className="space-y-3">
            <Label>Run Configuration</Label>
            <div className="space-y-2">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="runWithSeeds"
                  checked={formData.runWithSeeds}
                  onCheckedChange={(checked) => setFormData({ ...formData, runWithSeeds: checked as boolean })}
                />
                <label htmlFor="runWithSeeds" className="text-sm cursor-pointer">
                  🔁 Run with 5 different seeds (creates 5 jobs)
                </label>
              </div>
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="saveCheckpoints"
                  checked={formData.saveCheckpoints}
                  onCheckedChange={(checked) => setFormData({ ...formData, saveCheckpoints: checked as boolean })}
                />
                <label htmlFor="saveCheckpoints" className="text-sm cursor-pointer">
                  💾 Save checkpoints every 100 episodes
                </label>
              </div>
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="autoArchive"
                  checked={formData.autoArchive}
                  onCheckedChange={(checked) => setFormData({ ...formData, autoArchive: checked as boolean })}
                />
                <label htmlFor="autoArchive" className="text-sm cursor-pointer">
                  📦 Auto-archive after 7 days
                </label>
              </div>
            </div>
          </div>

          {/* Priority */}
          <div className="space-y-3">
            <Label>Priority</Label>
            <RadioGroup
              value={formData.priority}
              onValueChange={(value) => setFormData({ ...formData, priority: value as JobPriority })}
              className="flex gap-4"
            >
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="low" id="low" />
                <Label htmlFor="low" className="cursor-pointer font-normal">Low</Label>
              </div>
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="normal" id="normal" />
                <Label htmlFor="normal" className="cursor-pointer font-normal">Normal</Label>
              </div>
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="high" id="high" />
                <Label htmlFor="high" className="cursor-pointer font-normal">High</Label>
              </div>
            </RadioGroup>
          </div>

          {/* Footer */}
          <DialogFooter className="gap-2">
            <Button type="button" variant="outline" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit">
              <Rocket className="w-4 h-4 mr-2" />
              Add to Queue
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
};

export default CreateJobModal;
