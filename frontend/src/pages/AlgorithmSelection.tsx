import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useTrainingState } from "@/context/TrainingContext";
import { useToast } from "@/hooks/use-toast";
import { EmptyState, ExperimentSummary, PageHeader, ResourcePickerShell, StatusBadge } from "@/components/studio";
import { 
  Brain, 
  Target, 
  Zap,
  Info,
  CheckCircle,
  TrendingUp,
  Activity,
  Clock,
  AlertTriangle,
  X
} from "lucide-react";

// Import the compatibility configuration
import compatibilityConfig from "@/config/environment-algorithm-compatibility.json";
import { GPU_ALGORITHM, isGpuEnvId } from "@/lib/gpuEnvs";
import { GpuEnvBadge } from "@/components/GpuEnvBadge";

interface BaseAlgorithm {
  id: string;
  name: string;
  personality: string;
  type: string;
  actionType: string;
  policyType: string;
  strengths: string[];
  bestFor: string[];
  icon: any;
  description: string;
  keyFeatures: string[];
  hyperparameters: string[];
  recommendedFor: string[];
  color: string;
  difficulty: string;
}

interface ExtendedAlgorithm extends BaseAlgorithm {
  isCompatible: boolean;
  isRecommended: boolean;
  incompatibilityReason: string;
}

const AlgorithmSelection = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { state: trainingState, selectAlgorithm } = useTrainingState();
  const [selectedFilter, setSelectedFilter] = useState("all");
  const [configData, setConfigData] = useState<typeof compatibilityConfig | null>(null);

  // Load configuration data
  useEffect(() => {
    setConfigData(compatibilityConfig);
  }, []);

  if (!configData) {
    return (
      <div className="min-h-screen bg-background p-6 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary mx-auto mb-4"></div>
          <p>Loading algorithm configuration...</p>
        </div>
      </div>
    );
  }

  // Get environment compatibility info
  const selectedEnvironmentConfig = trainingState.selectedEnvironment 
    ? configData.environments[trainingState.selectedEnvironment]
    : null;

  const algorithms = [
    {
      id: "DQN",
      name: "Deep Q-Network",
      personality: "The Methodical Explorer",
      type: "Value-Based",
      actionType: "Discrete",
      policyType: "Off-Policy",
      strengths: ["Sample Efficiency", "Stable Learning", "Experience Replay"],
      bestFor: ["Atari Games", "Discrete Control", "Grid Worlds"],
      icon: Target,
      description: "Learns by estimating the value of different actions in each state. Great for beginners and discrete action spaces.",
      keyFeatures: ["Experience Replay", "Target Network", "Epsilon-Greedy Exploration"],
      hyperparameters: ["learning_rate", "batch_size", "epsilon", "memory_size"],
      recommendedFor: ["CartPole-v1", "Breakout-v4", "FrozenLake"],
      color: "bg-primary/10 border-primary/20",
      difficulty: "Beginner"
    },
    {
      id: "PPO",
      name: "Proximal Policy Optimization", 
      personality: "The Balanced Learner",
      type: "Policy-Based",
      actionType: "Both",
      policyType: "On-Policy",
      strengths: ["Stability", "Versatility", "Easy Tuning"],
      bestFor: ["Continuous Control", "Robotics", "Complex Environments"],
      icon: Activity,
      description: "A stable and reliable algorithm that works well across many different types of environments. The Swiss Army knife of RL.",
      keyFeatures: ["Clipped Objective", "Multiple Epochs", "Advantage Estimation"],
      hyperparameters: ["learning_rate", "clip_range", "batch_size", "n_epochs"],
      recommendedFor: ["LunarLander-v3", "BipedalWalker-v3", "CartPole-v1"],
      color: "bg-success/10 border-success/20",
      difficulty: "Intermediate"
    },
    {
      id: "A2C",
      name: "Advantage Actor-Critic",
      personality: "The Quick Adapter", 
      type: "Actor-Critic",
      actionType: "Both",
      policyType: "On-Policy",
      strengths: ["Fast Convergence", "Low Variance", "Simple Implementation"],
      bestFor: ["Quick Prototyping", "Simple Environments", "Fast Training"],
      icon: Zap,
      description: "Combines value estimation with direct policy learning. Fast to train and good for getting quick results.",
      keyFeatures: ["Actor-Critic Architecture", "Advantage Function", "Synchronous Updates"],
      hyperparameters: ["learning_rate", "value_loss_coef", "entropy_coef"],
      recommendedFor: ["CartPole-v1", "LunarLander-v3"],
      color: "bg-info/10 border-info/20", 
      difficulty: "Intermediate"
    },
    {
      id: "SAC",
      name: "Soft Actor-Critic",
      personality: "The Smooth Operator",
      type: "Actor-Critic", 
      actionType: "Continuous",
      policyType: "Off-Policy",
      strengths: ["Sample Efficiency", "Maximum Entropy", "Continuous Control"],
      bestFor: ["Robotics", "Continuous Actions", "Complex Dynamics"],
      icon: TrendingUp,
      description: "Advanced algorithm optimized for continuous control tasks. Uses entropy regularization for better exploration.",
      keyFeatures: ["Maximum Entropy", "Twin Q-Networks", "Automatic Temperature Tuning"],
      hyperparameters: ["learning_rate", "tau", "alpha", "batch_size"],
      recommendedFor: ["BipedalWalker-v3", "Continuous Control"],
      color: "bg-warning/10 border-warning/20",
      difficulty: "Advanced"
    },
    {
      id: "TD3",
      name: "Twin Delayed DDPG",
      personality: "The Stable Performer",
      type: "Actor-Critic",
      actionType: "Continuous", 
      policyType: "Off-Policy",
      strengths: ["Stability", "Reduced Overestimation", "Continuous Control"],
      bestFor: ["Robotics", "Continuous Actions", "Stable Training"],
      icon: Clock,
      description: "Improved DDPG with twin critics and delayed policy updates for stable continuous control learning.",
      keyFeatures: ["Twin Critics", "Delayed Policy Updates", "Target Policy Smoothing"],
      hyperparameters: ["learning_rate", "tau", "policy_delay", "target_noise"],
      recommendedFor: ["BipedalWalker-v3", "Continuous Control"],
      color: "bg-purple-500/10 border-purple-500/20",
      difficulty: "Advanced"
    },
    {
      id: "DDPG",
      name: "Deep Deterministic Policy Gradient",
      personality: "The Deterministic Specialist",
      type: "Actor-Critic",
      actionType: "Continuous",
      policyType: "Off-Policy", 
      strengths: ["Deterministic Policies", "Continuous Control"],
      bestFor: ["Simple Continuous Control", "When Deterministic Policies Needed"],
      icon: Target,
      description: "Deterministic policy gradient method for continuous action spaces. Generally superseded by TD3.",
      keyFeatures: ["Deterministic Policy", "Experience Replay", "Target Networks"],
      hyperparameters: ["learning_rate", "tau", "noise_std"],
      recommendedFor: ["Simple Continuous Control"],
      color: "bg-gray-500/10 border-gray-500/20",
      difficulty: "Advanced"
    }
  ];

  // Filter algorithms based on environment compatibility
  const getCompatibleAlgorithms = (): ExtendedAlgorithm[] => {
    if (isGpuEnvId(trainingState.selectedEnvironment)) {
      // mjx (GPU) backend: Brax PPO is the only implemented algorithm.
      return algorithms.map(algo => ({
        ...algo,
        isCompatible: algo.id === GPU_ALGORITHM,
        isRecommended: algo.id === GPU_ALGORITHM,
        incompatibilityReason: algo.id === GPU_ALGORITHM ? "" : "GPU (MJX) environments train with PPO only"
      }));
    }
    if (!selectedEnvironmentConfig) {
      return algorithms.map(algo => ({
        ...algo,
        isCompatible: true,
        isRecommended: false,
        incompatibilityReason: ""
      }));
    }
    
    return algorithms.map(algo => {
      const compatibility = selectedEnvironmentConfig.compatibleAlgorithms[algo.id];
      return {
        ...algo,
        isCompatible: compatibility?.compatible ?? true,
        isRecommended: compatibility?.recommended ?? false,
        incompatibilityReason: compatibility?.reason ?? ""
      };
    });
  };

  const compatibleAlgorithms: ExtendedAlgorithm[] = getCompatibleAlgorithms();
  
  const filters = [
    { id: "all", label: "All Algorithms" },
    { id: "compatible", label: "Compatible Only" },
    { id: "discrete", label: "Discrete Actions" },
    { id: "continuous", label: "Continuous Actions" },
    { id: "beginner", label: "Beginner Friendly" }
  ];

  const filteredAlgorithms = compatibleAlgorithms.filter(algo => {
    if (selectedFilter === "all") return true;
    if (selectedFilter === "compatible") return algo.isCompatible;
    if (selectedFilter === "discrete") return algo.actionType === "Discrete" || algo.actionType === "Both";
    if (selectedFilter === "continuous") return algo.actionType === "Continuous" || algo.actionType === "Both";
    if (selectedFilter === "beginner") return algo.difficulty === "Beginner" || algo.difficulty === "Intermediate";
    return true;
  });

  const recommendedAlgorithms = compatibleAlgorithms.filter(algo => 
    algo.isCompatible && algo.isRecommended
  );

  const handleSelectAlgorithm = (algorithm: any) => {
    console.log('[AlgorithmSelection] About to select algorithm:', algorithm.id);
    selectAlgorithm(algorithm.id);
    console.log('[AlgorithmSelection] Algorithm selection called');
    toast({
      title: "Algorithm Selected!",
      description: `${algorithm.name} is ready to train!`,
    });
    console.log('[AlgorithmSelection] About to navigate to dashboard');
    navigate("/dashboard");
  };

  const getDifficultyColor = (difficulty: string) => {
    switch (difficulty) {
      case "Beginner": return "bg-success text-success-foreground";
      case "Intermediate": return "bg-info text-info-foreground"; 
      case "Advanced": return "bg-warning text-warning-foreground";
      default: return "bg-muted text-muted-foreground";
    }
  };

  const getTypeColor = (type: string) => {
    switch (type) {
      case "Value-Based": return "bg-blue-500/10 text-blue-600 border-blue-500/20";
      case "Policy-Based": return "bg-green-500/10 text-green-600 border-green-500/20";
      case "Actor-Critic": return "bg-purple-500/10 text-purple-600 border-purple-500/20";
      default: return "bg-muted text-muted-foreground";
    }
  };

  return (
    <div className="studio-page">
        <PageHeader
          eyebrow="Build / Algorithm"
          title="Choose a learning algorithm"
          description={`Compare compatible learners for ${trainingState.selectedEnvironment} before committing compute.`}
          meta={<><StatusBadge status="draft" label={`Selected · ${trainingState.selectedAlgorithm}`} />{isGpuEnvId(trainingState.selectedEnvironment) && <GpuEnvBadge />}</>}
          actions={
          <Button 
            onClick={() => navigate("/custom-algorithm-upload")}
            variant="outline"
          >
            <Brain className="h-4 w-4 mr-2" />
            Add Custom Algorithm
          </Button>
          }
        />

        <ResourcePickerShell
          resultCount={filteredAlgorithms.length}
          resultLabel={filteredAlgorithms.length === 1 ? "algorithm" : "algorithms"}
          summary={<ExperimentSummary />}
          filters={
            <Tabs value={selectedFilter} onValueChange={setSelectedFilter}>
              <TabsList className="h-9 w-max bg-muted/70">
                {filters.map((filter) => (
                  <TabsTrigger key={filter.id} value={filter.id}>{filter.label}</TabsTrigger>
                ))}
              </TabsList>
            </Tabs>
          }
        >

        {/* Recommended Section */}
        {recommendedAlgorithms.length > 0 && (
          <section className="studio-panel p-4 sm:p-5">
            <div className="flex items-center space-x-2 mb-4">
              <Target className="h-5 w-5 text-primary" />
              <h2 className="text-xl font-semibold">
                Recommended for {trainingState.selectedEnvironment}
              </h2>
            </div>
            <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
              {recommendedAlgorithms.slice(0, 3).map((algo) => {
                const IconComponent = algo.icon;
                return (
                  <Card key={algo.id} className="border-primary/30 bg-primary/[0.025] hover-lift">
                    <CardHeader className="pb-3">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <IconComponent className="h-5 w-5 text-primary" />
                          <CardTitle className="text-lg">{algo.name}</CardTitle>
                        </div>
                        <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20">
                          Recommended
                        </Badge>
                      </div>
                    </CardHeader>
                    <CardContent>
                      <Button 
                        onClick={() => handleSelectAlgorithm(algo)} 
                        className="w-full"
                        disabled={!algo.isCompatible}
                      >
                        <CheckCircle className="h-4 w-4 mr-2" />
                        Select {algo.id}
                      </Button>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          </section>
        )}

        {/* Algorithm Grid */}
        <div className="grid gap-4 xl:grid-cols-2">
          {filteredAlgorithms.map((algo) => {
            const IconComponent = algo.icon;
            return (
              <Card key={algo.id} className={`hover-lift ${
                !algo.isCompatible ? 'opacity-60 border-destructive/30' : ''
              }`}>
                <CardHeader>
                  <div className="flex items-start justify-between">
                    <div className="flex items-center space-x-3">
                      <div className={`p-2 ${algo.isCompatible ? 'bg-primary/10' : 'bg-destructive/10'} rounded-lg`}>
                        <IconComponent className={`h-6 w-6 ${algo.isCompatible ? 'text-primary' : 'text-destructive'}`} />
                      </div>
                      <div>
                        <CardTitle className={`text-xl ${!algo.isCompatible ? 'line-through text-muted-foreground' : ''}`}>
                          {algo.name}
                        </CardTitle>
                        <p className="text-sm text-muted-foreground italic">{algo.personality}</p>
                      </div>
                    </div>
                    <div className="flex flex-col items-end space-y-1">
                      <Badge className={getDifficultyColor(algo.difficulty)}>
                        {algo.difficulty}
                      </Badge>
                      {algo.isRecommended && algo.isCompatible && (
                        <Badge variant="outline" className="bg-success/10 text-success border-success/30 text-xs">
                          Recommended
                        </Badge>
                      )}
                      {!algo.isCompatible && (
                        <Badge variant="outline" className="bg-destructive/10 text-destructive border-destructive/30 text-xs">
                          Incompatible
                        </Badge>
                      )}
                    </div>
                  </div>
                  
                  <div className="flex flex-wrap gap-2 mt-2">
                    <Badge className={getTypeColor(algo.type)}>
                      {algo.type}
                    </Badge>
                    <Badge variant="outline">
                      {algo.actionType} Actions
                    </Badge>
                    <Badge variant="outline">
                      {algo.policyType}
                    </Badge>
                  </div>
                </CardHeader>
                
                <CardContent className="space-y-4">
                  {/* Incompatibility warning */}
                  {!algo.isCompatible && (
                    <div className="flex items-start space-x-2 p-3 bg-destructive/10 border border-destructive/20 rounded-lg">
                      <AlertTriangle className="h-4 w-4 text-destructive mt-0.5 flex-shrink-0" />
                      <div className="text-xs">
                        <p className="font-medium text-destructive">
                          Not Compatible with {trainingState.selectedEnvironment}
                        </p>
                        <p className="text-muted-foreground">
                          {algo.incompatibilityReason}
                        </p>
                      </div>
                    </div>
                  )}

                  <p className="text-sm text-muted-foreground leading-relaxed">
                    {algo.description}
                  </p>
                  
                  <div>
                    <h4 className="font-semibold text-sm mb-2">Strengths:</h4>
                    <div className="flex flex-wrap gap-1">
                      {algo.strengths.map((strength) => (
                        <Badge key={strength} variant="secondary" className="text-xs">
                          {strength}
                        </Badge>
                      ))}
                    </div>
                  </div>
                  
                  <div>
                    <h4 className="font-semibold text-sm mb-2">Best For:</h4>
                    <div className="flex flex-wrap gap-1">
                      {algo.bestFor.map((use) => (
                        <Badge key={use} variant="outline" className="text-xs">
                          {use}
                        </Badge>
                      ))}
                    </div>
                  </div>

                  <div className="flex space-x-2 pt-2">
                    <Dialog>
                      <DialogTrigger asChild>
                        <Button variant="outline" size="sm" className="flex-1">
                          <Info className="h-3 w-3 mr-1" />
                          Learn More
                        </Button>
                      </DialogTrigger>
                      <DialogContent className="max-w-3xl">
                        <DialogHeader>
                          <DialogTitle className="flex items-center space-x-2">
                            <IconComponent className="h-5 w-5" />
                            <span>{algo.name}</span>
                            <Badge className={getDifficultyColor(algo.difficulty)}>
                              {algo.difficulty}
                            </Badge>
                          </DialogTitle>
                        </DialogHeader>
                        <div className="space-y-4">
                          <div className="flex items-center space-x-2 text-muted-foreground">
                            <Brain className="h-4 w-4" />
                            <span className="italic">{algo.personality}</span>
                          </div>
                          
                          <p className="text-muted-foreground">{algo.description}</p>
                          
                          <div className="grid md:grid-cols-2 gap-4">
                            <div className="space-y-3">
                              <div>
                                <h4 className="font-semibold mb-2">Key Features</h4>
                                <ul className="text-sm space-y-1">
                                  {algo.keyFeatures.map((feature) => (
                                    <li key={feature} className="flex items-center">
                                      <CheckCircle className="h-3 w-3 mr-2 text-success" />
                                      {feature}
                                    </li>
                                  ))}
                                </ul>
                              </div>
                              
                              <div>
                                <h4 className="font-semibold mb-2">Hyperparameters</h4>
                                <div className="flex flex-wrap gap-1">
                                  {algo.hyperparameters.map((param) => (
                                    <Badge key={param} variant="outline" className="text-xs">
                                      {param}
                                    </Badge>
                                  ))}
                                </div>
                              </div>
                            </div>
                            
                            <div className="space-y-3">
                              <div>
                                <h4 className="font-semibold mb-2">Ideal Environments</h4>
                                <div className="flex flex-wrap gap-1">
                                  {algo.recommendedFor.slice(0, 3).map((env) => (
                                    <Badge key={env} variant="secondary" className="text-xs">
                                      {env}
                                    </Badge>
                                  ))}
                                </div>
                              </div>
                              
                              <div>
                                <h4 className="font-semibold mb-2">Algorithm Type</h4>
                                <div className="space-y-1 text-sm">
                                  <div className="flex justify-between">
                                    <span>Type:</span>
                                    <Badge className={getTypeColor(algo.type)}>
                                      {algo.type}
                                    </Badge>
                                  </div>
                                  <div className="flex justify-between">
                                    <span>Actions:</span>
                                    <span>{algo.actionType}</span>
                                  </div>
                                  <div className="flex justify-between">
                                    <span>Policy:</span>
                                    <span>{algo.policyType}</span>
                                  </div>
                                </div>
                              </div>
                            </div>
                          </div>
                        </div>
                      </DialogContent>
                    </Dialog>
                    
                    <Button 
                      onClick={() => handleSelectAlgorithm(algo)}
                      className="flex-1"
                      disabled={!algo.isCompatible}
                      variant={algo.isCompatible ? "default" : "outline"}
                    >
                      {algo.isCompatible ? (
                        <>
                          <CheckCircle className="h-3 w-3 mr-1" />
                          Select
                        </>
                      ) : (
                        <>
                          <X className="h-3 w-3 mr-1" />
                          Incompatible
                        </>
                      )}
                    </Button>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>

        {filteredAlgorithms.length === 0 && <EmptyState icon={Brain} title="No algorithms found" description="Broaden the compatibility or action-space filter to see more learners." />}
        </ResourcePickerShell>
    </div>
  );
};

export default AlgorithmSelection;
