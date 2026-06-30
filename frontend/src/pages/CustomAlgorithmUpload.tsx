import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Checkbox } from "@/components/ui/checkbox";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { useToast } from "@/hooks/use-toast";
import {
  ArrowLeft,
  Upload,
  Wand2,
  GitFork,
  FileCode,
  Info,
  Trash2,
  Plus,
  ChevronDown,
  CheckCircle,
  AlertTriangle,
  Loader2,
  Eye,
  Save,
  Rocket
} from "lucide-react";

const CustomAlgorithmUpload = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  
  // State management
  const [uploadMethod, setUploadMethod] = useState<"upload" | "wizard" | "fork">("upload");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isValidating, setIsValidating] = useState(false);
  const [validationResults, setValidationResults] = useState<any>(null);
  const [hyperparameters, setHyperparameters] = useState<Array<{
    id: string;
    name: string;
    type: string;
    defaultValue: string;
    min: string;
    max: string;
    description: string;
    tooltip: string;
  }>>([]);

  // Form state
  const [formData, setFormData] = useState({
    name: "",
    description: "",
    category: "",
    policyType: "",
    personality: "",
    difficulty: "intermediate",
    discreteActions: false,
    continuousActions: false,
    boxObservation: false,
    discreteObservation: false,
    multiDiscrete: false,
    imageBased: false,
    requiresGPU: false,
    usesRNN: false,
    multiAgent: false,
    paperRef: "",
    githubRepo: "",
    useCases: "",
    limitations: "",
    tags: [] as string[],
    visibility: "public",
    license: "MIT",
    termsAccepted: false,
    originalWork: false
  });

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && (file.name.endsWith('.py') || file.name.endsWith('.zip'))) {
      if (file.size <= 10 * 1024 * 1024) {
        setSelectedFile(file);
      } else {
        toast({
          title: "File too large",
          description: "Maximum file size is 10MB",
          variant: "destructive"
        });
      }
    } else {
      toast({
        title: "Invalid file type",
        description: "Please upload a .py or .zip file",
        variant: "destructive"
      });
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (file.size <= 10 * 1024 * 1024) {
        setSelectedFile(file);
      } else {
        toast({
          title: "File too large",
          description: "Maximum file size is 10MB",
          variant: "destructive"
        });
      }
    }
  };

  const addHyperparameter = () => {
    setHyperparameters([
      ...hyperparameters,
      {
        id: Date.now().toString(),
        name: "",
        type: "float",
        defaultValue: "",
        min: "",
        max: "",
        description: "",
        tooltip: ""
      }
    ]);
  };

  const removeHyperparameter = (id: string) => {
    setHyperparameters(hyperparameters.filter(h => h.id !== id));
  };

  const updateHyperparameter = (id: string, field: string, value: string) => {
    setHyperparameters(hyperparameters.map(h => 
      h.id === id ? { ...h, [field]: value } : h
    ));
  };

  const loadPreset = (preset: string) => {
    const presets: any = {
      dqn: [
        { id: "1", name: "learning_rate", type: "float", defaultValue: "0.001", min: "0.0001", max: "0.1", description: "Controls how fast the model learns", tooltip: "Step size for gradient descent" },
        { id: "2", name: "batch_size", type: "integer", defaultValue: "64", min: "1", max: "512", description: "Number of samples per training step", tooltip: "Larger batches = more stable gradients" },
        { id: "3", name: "epsilon", type: "float", defaultValue: "0.1", min: "0", max: "1", description: "Exploration rate", tooltip: "Probability of random action" },
        { id: "4", name: "gamma", type: "float", defaultValue: "0.99", min: "0", max: "1", description: "Discount factor", tooltip: "How much to value future rewards" }
      ],
      ppo: [
        { id: "1", name: "learning_rate", type: "float", defaultValue: "0.0003", min: "0.0001", max: "0.01", description: "Step size for updates", tooltip: "Learning rate" },
        { id: "2", name: "clip_range", type: "float", defaultValue: "0.2", min: "0.1", max: "0.5", description: "PPO clipping parameter", tooltip: "Limits policy updates" },
        { id: "3", name: "n_epochs", type: "integer", defaultValue: "10", min: "1", max: "50", description: "Training epochs per update", tooltip: "Number of passes through data" }
      ]
    };
    
    if (presets[preset]) {
      setHyperparameters(presets[preset]);
      toast({
        title: "Preset loaded",
        description: `${preset.toUpperCase()} hyperparameters loaded successfully`
      });
    }
  };

  const runValidation = () => {
    setIsValidating(true);
    // Simulate validation
    setTimeout(() => {
      setValidationResults({
        syntax: { status: "pass", message: "Valid Python code" },
        structure: { status: "pass", message: "All required methods found" },
        training: { status: "pass", message: "Successfully completed 50 episodes" },
        warnings: [{ message: "High memory usage (2.1 GB)" }],
        metrics: {
          avgReward: 187.3,
          stdReward: 45.2,
          time: "2m 14s"
        }
      });
      setIsValidating(false);
      toast({
        title: "Validation Complete",
        description: "Your algorithm passed all tests!"
      });
    }, 3000);
  };

  const handlePublish = () => {
    if (!formData.termsAccepted || !formData.originalWork) {
      toast({
        title: "Please accept terms",
        description: "You must accept the terms and conditions to publish",
        variant: "destructive"
      });
      return;
    }
    
    toast({
      title: "Publishing...",
      description: "Your custom algorithm is being published"
    });
    
    // Simulate publish
    setTimeout(() => {
      toast({
        title: "Successfully Published!",
        description: "Your algorithm is now available"
      });
      navigate("/algorithms");
    }, 2000);
  };

  return (
    <div className="min-h-screen bg-background p-6">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div className="flex items-center space-x-4">
            <Button 
              variant="outline" 
              size="sm"
              onClick={() => navigate("/algorithms")}
              className="hover-scale"
            >
              <ArrowLeft className="h-4 w-4 mr-2" />
              Back to Algorithms
            </Button>
            <div>
              <h1 className="text-3xl font-bold text-gradient">Custom Algorithm Upload</h1>
              <p className="text-muted-foreground">Share your RL algorithm with the community</p>
            </div>
          </div>
        </div>

        {/* Upload Method Selector */}
        <Card className="mb-6">
          <CardHeader>
            <CardTitle>How would you like to add your algorithm?</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-3 gap-4">
              <button
                onClick={() => setUploadMethod("upload")}
                className={`p-6 rounded-lg border-2 transition-all hover:scale-105 ${
                  uploadMethod === "upload" 
                    ? "border-primary bg-primary/10" 
                    : "border-border bg-card"
                }`}
              >
                <Upload className="h-8 w-8 mx-auto mb-2" />
                <div className="font-semibold">Upload Code</div>
                <div className="text-xs text-muted-foreground">Python file</div>
              </button>
              <button
                disabled
                className="p-6 rounded-lg border-2 border-border bg-muted/50 opacity-50 cursor-not-allowed"
              >
                <Wand2 className="h-8 w-8 mx-auto mb-2" />
                <div className="font-semibold">Wizard</div>
                <div className="text-xs text-muted-foreground">Coming Soon</div>
              </button>
              <button
                disabled
                className="p-6 rounded-lg border-2 border-border bg-muted/50 opacity-50 cursor-not-allowed"
              >
                <GitFork className="h-8 w-8 mx-auto mb-2" />
                <div className="font-semibold">Fork Existing</div>
                <div className="text-xs text-muted-foreground">Coming Soon</div>
              </button>
            </div>
          </CardContent>
        </Card>

        {uploadMethod === "upload" && (
          <>
            {/* Code Upload Section */}
            <Card className="mb-6">
              <CardHeader>
                <CardTitle className="flex items-center space-x-2">
                  <FileCode className="h-5 w-5" />
                  <span>Upload Algorithm Code</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  className={`border-2 border-dashed rounded-lg p-12 text-center transition-all ${
                    isDragging 
                      ? "border-primary bg-primary/10 scale-105" 
                      : "border-border hover:border-primary/50"
                  }`}
                >
                  <Upload className="h-12 w-12 mx-auto mb-4 text-muted-foreground" />
                  <p className="text-lg font-medium mb-2">Drag & Drop Python file here</p>
                  <p className="text-sm text-muted-foreground mb-4">or click to browse</p>
                  <Input
                    type="file"
                    accept=".py,.zip"
                    onChange={handleFileSelect}
                    className="hidden"
                    id="file-upload"
                  />
                  <Button variant="outline" onClick={() => document.getElementById('file-upload')?.click()}>
                    Choose Files
                  </Button>
                  <p className="text-xs text-muted-foreground mt-4">
                    Supported: .py, .zip (max 10MB)
                  </p>
                </div>

                {selectedFile && (
                  <div className="flex items-center justify-between p-4 bg-primary/10 rounded-lg border border-primary/20">
                    <div className="flex items-center space-x-3">
                      <FileCode className="h-5 w-5 text-primary" />
                      <div>
                        <p className="font-medium">{selectedFile.name}</p>
                        <p className="text-xs text-muted-foreground">
                          {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
                        </p>
                      </div>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setSelectedFile(null)}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                )}

                <div className="flex items-start space-x-2 p-4 bg-info/10 rounded-lg border border-info/20">
                  <Info className="h-4 w-4 text-info mt-0.5 flex-shrink-0" />
                  <div className="text-sm">
                    <p className="font-medium mb-1">Your code should include:</p>
                    <ul className="list-disc list-inside space-y-1 text-muted-foreground">
                      <li>A class inheriting from BaseRLAlgorithm</li>
                      <li>select_action() method</li>
                      <li>train() method</li>
                      <li>save/load methods</li>
                    </ul>
                    <div className="flex space-x-2 mt-2">
                      <Button variant="link" size="sm" className="h-auto p-0">
                        📖 View Code Template
                      </Button>
                      <Button variant="link" size="sm" className="h-auto p-0">
                        💡 See Example
                      </Button>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Basic Information */}
            <Card className="mb-6">
              <CardHeader>
                <CardTitle>Algorithm Details</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <Label htmlFor="name">Algorithm Name *</Label>
                  <Input
                    id="name"
                    placeholder="e.g., Quantum DQN"
                    value={formData.name}
                    onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                  />
                </div>

                <div>
                  <Label htmlFor="description">Short Description *</Label>
                  <Textarea
                    id="description"
                    placeholder="An enhanced DQN with quantum-inspired exploration strategies"
                    value={formData.description}
                    onChange={(e) => setFormData({ ...formData, description: e.target.value })}
                    rows={3}
                  />
                  <p className="text-xs text-muted-foreground mt-1">
                    {formData.description.length}/500 characters
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <Label>Category/Type *</Label>
                    <Select value={formData.category} onValueChange={(v) => setFormData({ ...formData, category: v })}>
                      <SelectTrigger>
                        <SelectValue placeholder="Select category" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="value-based">Value-Based</SelectItem>
                        <SelectItem value="policy-based">Policy-Based</SelectItem>
                        <SelectItem value="actor-critic">Actor-Critic</SelectItem>
                        <SelectItem value="model-based">Model-Based</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>

                  <div>
                    <Label>Policy Type *</Label>
                    <Select value={formData.policyType} onValueChange={(v) => setFormData({ ...formData, policyType: v })}>
                      <SelectTrigger>
                        <SelectValue placeholder="Select policy" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="on-policy">On-Policy</SelectItem>
                        <SelectItem value="off-policy">Off-Policy</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <div>
                  <Label htmlFor="personality">Personality (Optional) 😊</Label>
                  <Input
                    id="personality"
                    placeholder='e.g., "The Quantum Explorer"'
                    value={formData.personality}
                    onChange={(e) => setFormData({ ...formData, personality: e.target.value })}
                  />
                  <p className="text-xs text-muted-foreground mt-1">
                    A fun nickname for your algorithm
                  </p>
                </div>

                <div>
                  <Label>Difficulty Level *</Label>
                  <div className="flex space-x-4 mt-2">
                    {["beginner", "intermediate", "advanced", "expert"].map((level) => (
                      <label key={level} className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="radio"
                          name="difficulty"
                          value={level}
                          checked={formData.difficulty === level}
                          onChange={(e) => setFormData({ ...formData, difficulty: e.target.value })}
                          className="w-4 h-4"
                        />
                        <span className="capitalize">{level}</span>
                      </label>
                    ))}
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Compatibility Configuration */}
            <Card className="mb-6">
              <CardHeader>
                <CardTitle>Action Space Support *</CardTitle>
              </CardHeader>
              <CardContent className="space-y-6">
                <div>
                  <p className="text-sm mb-3">Which action types does your algorithm support?</p>
                  <div className="space-y-2">
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="discrete"
                        checked={formData.discreteActions}
                        onCheckedChange={(checked) => setFormData({ ...formData, discreteActions: checked as boolean })}
                      />
                      <Label htmlFor="discrete" className="cursor-pointer">
                        Discrete Actions (e.g., CartPole, Atari)
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="continuous"
                        checked={formData.continuousActions}
                        onCheckedChange={(checked) => setFormData({ ...formData, continuousActions: checked as boolean })}
                      />
                      <Label htmlFor="continuous" className="cursor-pointer">
                        Continuous Actions (e.g., Pendulum, MuJoCo)
                      </Label>
                    </div>
                  </div>
                </div>

                <div>
                  <p className="text-sm font-medium mb-3">Observation Space Support</p>
                  <div className="space-y-2">
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="box"
                        checked={formData.boxObservation}
                        onCheckedChange={(checked) => setFormData({ ...formData, boxObservation: checked as boolean })}
                      />
                      <Label htmlFor="box" className="cursor-pointer">
                        Box (continuous values)
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="discrete-obs"
                        checked={formData.discreteObservation}
                        onCheckedChange={(checked) => setFormData({ ...formData, discreteObservation: checked as boolean })}
                      />
                      <Label htmlFor="discrete-obs" className="cursor-pointer">
                        Discrete (integer values)
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="multi-discrete"
                        checked={formData.multiDiscrete}
                        onCheckedChange={(checked) => setFormData({ ...formData, multiDiscrete: checked as boolean })}
                      />
                      <Label htmlFor="multi-discrete" className="cursor-pointer">
                        Multi-Discrete
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="image"
                        checked={formData.imageBased}
                        onCheckedChange={(checked) => setFormData({ ...formData, imageBased: checked as boolean })}
                      />
                      <Label htmlFor="image" className="cursor-pointer">
                        Image-based (CNN required)
                      </Label>
                    </div>
                  </div>
                </div>

                <div>
                  <p className="text-sm font-medium mb-3">Special Requirements</p>
                  <div className="space-y-2">
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="gpu"
                        checked={formData.requiresGPU}
                        onCheckedChange={(checked) => setFormData({ ...formData, requiresGPU: checked as boolean })}
                      />
                      <Label htmlFor="gpu" className="cursor-pointer">
                        Requires GPU
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="rnn"
                        checked={formData.usesRNN}
                        onCheckedChange={(checked) => setFormData({ ...formData, usesRNN: checked as boolean })}
                      />
                      <Label htmlFor="rnn" className="cursor-pointer">
                        Uses Recurrent Networks (LSTM/GRU)
                      </Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="multi-agent"
                        checked={formData.multiAgent}
                        onCheckedChange={(checked) => setFormData({ ...formData, multiAgent: checked as boolean })}
                      />
                      <Label htmlFor="multi-agent" className="cursor-pointer">
                        Multi-agent capable
                      </Label>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Hyperparameters Section */}
            <Card className="mb-6">
              <CardHeader>
                <div className="flex items-center justify-between">
                  <CardTitle className="flex items-center space-x-2">
                    <span>⚙️ Hyperparameters Configuration</span>
                  </CardTitle>
                  <Button onClick={addHyperparameter} size="sm">
                    <Plus className="h-4 w-4 mr-2" />
                    Add Hyperparameter
                  </Button>
                </div>
              </CardHeader>
              <CardContent className="space-y-4">
                {hyperparameters.length === 0 ? (
                  <div className="text-center py-8 text-muted-foreground">
                    <p className="mb-4">No hyperparameters added yet</p>
                    <div className="flex justify-center space-x-2">
                      <Button variant="outline" size="sm" onClick={() => loadPreset("dqn")}>
                        📋 DQN Defaults
                      </Button>
                      <Button variant="outline" size="sm" onClick={() => loadPreset("ppo")}>
                        📋 PPO Defaults
                      </Button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="flex space-x-2 mb-4">
                      <Button variant="outline" size="sm" onClick={() => loadPreset("dqn")}>
                        📋 DQN Defaults
                      </Button>
                      <Button variant="outline" size="sm" onClick={() => loadPreset("ppo")}>
                        📋 PPO Defaults
                      </Button>
                    </div>

                    {hyperparameters.map((param, index) => (
                      <Card key={param.id} className="border-2">
                        <CardHeader className="pb-3">
                          <div className="flex items-center justify-between">
                            <Badge variant="outline">{index + 1}</Badge>
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => removeHyperparameter(param.id)}
                            >
                              <Trash2 className="h-4 w-4 text-destructive" />
                            </Button>
                          </div>
                        </CardHeader>
                        <CardContent className="space-y-3">
                          <div className="grid grid-cols-2 gap-3">
                            <div>
                              <Label>Parameter Name</Label>
                              <Input
                                placeholder="e.g., learning_rate"
                                value={param.name}
                                onChange={(e) => updateHyperparameter(param.id, "name", e.target.value)}
                              />
                            </div>
                            <div>
                              <Label>Type</Label>
                              <Select
                                value={param.type}
                                onValueChange={(v) => updateHyperparameter(param.id, "type", v)}
                              >
                                <SelectTrigger>
                                  <SelectValue />
                                </SelectTrigger>
                                <SelectContent>
                                  <SelectItem value="float">Float</SelectItem>
                                  <SelectItem value="integer">Integer</SelectItem>
                                  <SelectItem value="boolean">Boolean</SelectItem>
                                  <SelectItem value="dropdown">Dropdown</SelectItem>
                                </SelectContent>
                              </Select>
                            </div>
                          </div>

                          <div className="grid grid-cols-3 gap-3">
                            <div>
                              <Label>Default Value</Label>
                              <Input
                                placeholder="0.001"
                                value={param.defaultValue}
                                onChange={(e) => updateHyperparameter(param.id, "defaultValue", e.target.value)}
                              />
                            </div>
                            <div>
                              <Label>Min</Label>
                              <Input
                                placeholder="0.0001"
                                value={param.min}
                                onChange={(e) => updateHyperparameter(param.id, "min", e.target.value)}
                              />
                            </div>
                            <div>
                              <Label>Max</Label>
                              <Input
                                placeholder="0.1"
                                value={param.max}
                                onChange={(e) => updateHyperparameter(param.id, "max", e.target.value)}
                              />
                            </div>
                          </div>

                          <div>
                            <Label>Description</Label>
                            <Textarea
                              placeholder="Controls how fast the model learns"
                              value={param.description}
                              onChange={(e) => updateHyperparameter(param.id, "description", e.target.value)}
                              rows={2}
                            />
                          </div>

                          <div>
                            <Label>Tooltip</Label>
                            <Input
                              placeholder="Step size for gradient descent"
                              value={param.tooltip}
                              onChange={(e) => updateHyperparameter(param.id, "tooltip", e.target.value)}
                            />
                          </div>
                        </CardContent>
                      </Card>
                    ))}
                  </>
                )}
              </CardContent>
            </Card>

            {/* Advanced Configuration */}
            <Collapsible>
              <Card className="mb-6">
                <CollapsibleTrigger asChild>
                  <CardHeader className="cursor-pointer hover:bg-accent/50 transition-colors">
                    <div className="flex items-center justify-between">
                      <CardTitle>🔬 Advanced Settings (Optional)</CardTitle>
                      <ChevronDown className="h-5 w-5" />
                    </div>
                  </CardHeader>
                </CollapsibleTrigger>
                <CollapsibleContent>
                  <CardContent className="space-y-4">
                    <div>
                      <Label htmlFor="paper">Paper Reference</Label>
                      <Input
                        id="paper"
                        placeholder="https://arxiv.org/abs/..."
                        value={formData.paperRef}
                        onChange={(e) => setFormData({ ...formData, paperRef: e.target.value })}
                      />
                    </div>

                    <div>
                      <Label htmlFor="github">GitHub Repository</Label>
                      <Input
                        id="github"
                        placeholder="https://github.com/user/repo"
                        value={formData.githubRepo}
                        onChange={(e) => setFormData({ ...formData, githubRepo: e.target.value })}
                      />
                    </div>

                    <div>
                      <Label htmlFor="usecases">Best Use Cases</Label>
                      <Textarea
                        id="usecases"
                        placeholder="Sparse rewards, High-dimensional states..."
                        value={formData.useCases}
                        onChange={(e) => setFormData({ ...formData, useCases: e.target.value })}
                        rows={2}
                      />
                    </div>

                    <div>
                      <Label htmlFor="limitations">Known Limitations</Label>
                      <Textarea
                        id="limitations"
                        placeholder="Struggles with very long episodes..."
                        value={formData.limitations}
                        onChange={(e) => setFormData({ ...formData, limitations: e.target.value })}
                        rows={2}
                      />
                    </div>
                  </CardContent>
                </CollapsibleContent>
              </Card>
            </Collapsible>

            {/* Validation Section */}
            <Card className="mb-6">
              <CardHeader>
                <CardTitle>🧪 Algorithm Validation</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2 text-sm">
                  <p>Before publishing, we'll test your algorithm:</p>
                  <ul className="list-disc list-inside space-y-1 text-muted-foreground">
                    <li>Code syntax validation</li>
                    <li>Required methods present</li>
                    <li>Quick training test (CartPole-v1, 50 episodes)</li>
                  </ul>
                  <p className="text-muted-foreground">⏳ Estimated test time: 2-3 minutes</p>
                </div>

                <Button
                  onClick={runValidation}
                  disabled={isValidating || !selectedFile}
                  className="w-full"
                >
                  {isValidating ? (
                    <>
                      <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                      Running Validation...
                    </>
                  ) : (
                    <>
                      <Rocket className="h-4 w-4 mr-2" />
                      Start Validation Test
                    </>
                  )}
                </Button>

                {validationResults && (
                  <div className="border rounded-lg p-4 space-y-2">
                    <div className="flex items-center space-x-2 text-sm">
                      <CheckCircle className="h-4 w-4 text-success" />
                      <span>Syntax: {validationResults.syntax.message}</span>
                    </div>
                    <div className="flex items-center space-x-2 text-sm">
                      <CheckCircle className="h-4 w-4 text-success" />
                      <span>Structure: {validationResults.structure.message}</span>
                    </div>
                    <div className="flex items-center space-x-2 text-sm">
                      <CheckCircle className="h-4 w-4 text-success" />
                      <span>Training: {validationResults.training.message}</span>
                    </div>
                    {validationResults.warnings.map((warning: any, i: number) => (
                      <div key={i} className="flex items-center space-x-2 text-sm">
                        <AlertTriangle className="h-4 w-4 text-warning" />
                        <span>Warning: {warning.message}</span>
                      </div>
                    ))}
                    <div className="text-sm text-muted-foreground pt-2 border-t">
                      <p>📊 Avg Reward: {validationResults.metrics.avgReward} ± {validationResults.metrics.stdReward}</p>
                      <p>⏱️ Training Time: {validationResults.metrics.time}</p>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Publishing Settings */}
            <Card className="mb-6">
              <CardHeader>
                <CardTitle>🌐 Publish Settings</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <Label className="mb-3 block">Who can use this algorithm?</Label>
                  <div className="space-y-2">
                    {[
                      { value: "public", label: "Public - Anyone can use it" },
                      { value: "unlisted", label: "Unlisted - Only people with the link" },
                      { value: "private", label: "Private - Only you" }
                    ].map((option) => (
                      <label key={option.value} className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="radio"
                          name="visibility"
                          value={option.value}
                          checked={formData.visibility === option.value}
                          onChange={(e) => setFormData({ ...formData, visibility: e.target.value })}
                          className="w-4 h-4"
                        />
                        <span>{option.label}</span>
                      </label>
                    ))}
                  </div>
                </div>

                <div>
                  <Label>License</Label>
                  <Select value={formData.license} onValueChange={(v) => setFormData({ ...formData, license: v })}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="MIT">MIT License</SelectItem>
                      <SelectItem value="Apache-2.0">Apache 2.0</SelectItem>
                      <SelectItem value="GPL-3.0">GPL 3.0</SelectItem>
                      <SelectItem value="Academic">Academic Use Only</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-3 pt-4 border-t">
                  <div className="flex items-start space-x-2">
                    <Checkbox
                      id="original"
                      checked={formData.originalWork}
                      onCheckedChange={(checked) => setFormData({ ...formData, originalWork: checked as boolean })}
                    />
                    <Label htmlFor="original" className="cursor-pointer leading-tight">
                      I confirm this is my original work or I have permission to share it
                    </Label>
                  </div>
                  <div className="flex items-start space-x-2">
                    <Checkbox
                      id="terms"
                      checked={formData.termsAccepted}
                      onCheckedChange={(checked) => setFormData({ ...formData, termsAccepted: checked as boolean })}
                    />
                    <Label htmlFor="terms" className="cursor-pointer leading-tight">
                      I agree to the Terms of Service
                    </Label>
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Action Buttons */}
            <div className="flex justify-between items-center">
              <Button variant="outline">
                <Save className="h-4 w-4 mr-2" />
                Save as Draft
              </Button>
              <div className="flex space-x-2">
                <Button variant="outline">
                  <Eye className="h-4 w-4 mr-2" />
                  Preview Card
                </Button>
                <Button onClick={handlePublish} disabled={!validationResults}>
                  <Rocket className="h-4 w-4 mr-2" />
                  Publish
                </Button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export default CustomAlgorithmUpload;
