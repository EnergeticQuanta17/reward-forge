import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useTrainingState } from "@/context/TrainingContext";
import { useToast } from "@/hooks/use-toast";
import { 
  ArrowLeft, 
  Search, 
  Gamepad2, 
  Target, 
  Zap,
  Info,
  CheckCircle,
  AlertTriangle,
  Check,
  X,
  Brain,
  ExternalLink
} from "lucide-react";

// Import the compatibility configuration
import compatibilityConfig from "@/config/environment-algorithm-compatibility.json";

// Types for the configuration
interface AlgorithmCompatibility {
  compatible: boolean;
  recommended: boolean;
  reason: string;
}

interface EnvironmentConfig {
  name: string;
  version: string;
  category: string;
  difficulty: string;
  description: string;
  documentationUrl: string;
  actionSpace: {
    type: string;
    description: string;
    details: string;
  };
  observationSpace: string;
  rewardRange: string;
  successCriteria: string;
  maxEpisodeSteps: number;
  compatibleAlgorithms: Record<string, AlgorithmCompatibility>;
  tags: string[];
  color: string;
  multiAgent?: {
    enabled: boolean;
    numAgents: number;
    agentType: string;
    scenarioType: string;
    communication: boolean;
    framework: string;
  };
}

const EnvironmentSelection = () => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { state: trainingState, selectEnvironment } = useTrainingState();
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("all");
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
          <p>Loading environment configuration...</p>
        </div>
      </div>
    );
  }

  // Convert config data to the format expected by the UI
  const environments = Object.entries(configData.environments).map(([id, config]) => ({
    id,
    ...config,
    rewardRange: config.rewardRange,
    successCriteria: config.successCriteria,
    recommendedAlgorithms: Object.entries(config.compatibleAlgorithms)
      .filter(([_, algoConfig]) => algoConfig.recommended)
      .map(([algoName, _]) => algoName)
  }));

  const categories = [
    { id: "all", label: "All Environments" },
    ...Object.entries(configData.categories).map(([id, categoryConfig]) => ({
      id: categoryConfig.name,
      label: categoryConfig.name
    }))
  ];

  const filteredEnvironments = environments.filter(env => {
    const matchesSearch = env.name.toLowerCase().includes(searchTerm.toLowerCase()) ||
                         env.description.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesCategory = selectedCategory === "all" || env.category === selectedCategory;
    return matchesSearch && matchesCategory;
  });

  const handleSelectEnvironment = (environment: any) => {
    console.log('[EnvironmentSelection] About to select environment:', environment.id);
    
    // Check if current algorithm is compatible with the new environment
    const environmentConfig = configData?.environments[environment.id];
    const currentAlgorithm = trainingState.selectedAlgorithm;
    
    if (environmentConfig && currentAlgorithm) {
      const compatibility = environmentConfig.compatibleAlgorithms[currentAlgorithm] as AlgorithmCompatibility;
      
      if (!compatibility?.compatible) {
        // Find recommended algorithm
        const recommendedAlgo = Object.entries(environmentConfig.compatibleAlgorithms)
          .find(([_, config]) => (config as AlgorithmCompatibility).compatible && (config as AlgorithmCompatibility).recommended);
        
        if (recommendedAlgo) {
          toast({
            title: "Algorithm Auto-Selected!",
            description: `${currentAlgorithm} is not compatible with ${environment.name}. Switched to ${recommendedAlgo[0]} (recommended).`,
          });
        }
      }
    }
    
    selectEnvironment(environment.id);
    console.log('[EnvironmentSelection] Environment selection called');
    toast({
      title: "Environment Selected!",
      description: `${environment.name} is ready. Choose an algorithm next.`,
    });
    console.log('[EnvironmentSelection] About to navigate to dashboard');
    navigate("/dashboard");
  };

  const getDifficultyColor = (difficulty: string) => {
    switch (difficulty) {
      case "Easy": return "bg-success text-success-foreground";
      case "Medium": return "bg-info text-info-foreground";
      case "Hard": return "bg-warning text-warning-foreground";
      case "Expert": return "bg-error text-error-foreground";
      default: return "bg-muted text-muted-foreground";
    }
  };

  return (
    <div className="min-h-screen bg-background p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div className="flex items-center space-x-4">
            <Button 
              variant="outline" 
              size="sm"
              onClick={() => navigate("/dashboard")}
              className="hover-scale"
            >
              <ArrowLeft className="h-4 w-4 mr-2" />
              Back to Dashboard
            </Button>
            <div>
              <h1 className="text-3xl font-bold text-gradient">Choose Environment</h1>
              <p className="text-muted-foreground">Select the world where your AI agent will learn</p>
            </div>
          </div>
        </div>

        {/* Search and Filters */}
        <div className="mb-8">
          <div className="flex flex-col md:flex-row gap-4 mb-6">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-3 h-4 w-4 text-muted-foreground" />
              <Input
                placeholder="Search environments..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="pl-10"
              />
            </div>
          </div>

          <Tabs value={selectedCategory} onValueChange={setSelectedCategory}>
            <TabsList className="mb-6">
              {categories.map((category) => (
                <TabsTrigger key={category.id} value={category.id}>
                  {category.label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        </div>

        {/* Environment Grid */}
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {filteredEnvironments.map((env) => (
            <Card key={env.id} className={`glass hover-scale transition-all duration-300 ${env.color} overflow-hidden`}>
              <CardHeader className="p-0">
                {/* GIF Preview */}
                <div className="w-full h-64 bg-muted/30 flex items-center justify-center overflow-hidden">
                  <img
                    src={`/environment-previews/${env.id}_preview.gif`}
                    alt={`${env.name} preview`}
                    className="w-full h-full object-cover"
                    onError={(e) => {
                      // Fallback to placeholder if GIF not found
                      e.currentTarget.src = '/placeholder.svg';
                      e.currentTarget.className = 'w-24 h-24 opacity-20';
                    }}
                  />
                </div>

                {/* Header Info */}
                <div className="p-4 pb-2">
                  <div className="flex items-start justify-between mb-2">
                    <div>
                      <CardTitle className="text-lg flex items-center gap-2">
                        <Gamepad2 className="h-4 w-4 text-primary" />
                        {env.name}
                      </CardTitle>
                      <p className="text-xs text-muted-foreground">{env.version}</p>
                    </div>
                    <Badge className={getDifficultyColor(env.difficulty)}>
                      {env.difficulty}
                    </Badge>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge variant="secondary" className="w-fit text-xs">
                      {env.category}
                    </Badge>
                    {env.multiAgent?.enabled && (
                      <Badge variant="outline" className="w-fit text-xs bg-cyan-500/10 border-cyan-500/30 text-cyan-600">
                        <Brain className="h-3 w-3 mr-1" />
                        {env.multiAgent.numAgents} Agents
                      </Badge>
                    )}
                  </div>
                </div>
              </CardHeader>

              <CardContent className="space-y-4 pt-2">
                {/* Short Description */}
                <p className="text-sm text-muted-foreground leading-relaxed">
                  {env.description}
                </p>

                {/* Action Buttons */}
                <div className="flex space-x-2">
                  <Dialog>
                    <DialogTrigger asChild>
                      <Button variant="outline" size="sm" className="flex-1">
                        <Info className="h-3 w-3 mr-1" />
                        Details & Compatibility
                      </Button>
                    </DialogTrigger>
                    <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
                      <DialogHeader>
                        <DialogTitle className="flex items-center justify-between">
                          <div className="flex items-center space-x-2">
                            <Gamepad2 className="h-5 w-5" />
                            <span>{env.name} {env.version}</span>
                            <Badge className={getDifficultyColor(env.difficulty)}>
                              {env.difficulty}
                            </Badge>
                          </div>
                          {env.documentationUrl && (
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={() => window.open(env.documentationUrl, '_blank')}
                              className="ml-2"
                            >
                              <ExternalLink className="h-3 w-3 mr-1" />
                              View Gymnasium Docs
                            </Button>
                          )}
                        </DialogTitle>
                      </DialogHeader>
                      <div className="space-y-4">
                        {/* GIF in dialog */}
                        <div className="w-full h-64 bg-muted/30 flex items-center justify-center overflow-hidden rounded-lg">
                          <img
                            src={`/environment-previews/${env.id}_preview.gif`}
                            alt={`${env.name} preview`}
                            className="w-full h-full object-cover"
                            onError={(e) => {
                              e.currentTarget.src = '/placeholder.svg';
                              e.currentTarget.className = 'w-24 h-24 opacity-20';
                            }}
                          />
                        </div>

                        <p className="text-muted-foreground">{env.description}</p>

                        <div className="grid md:grid-cols-2 gap-4">
                          <div className="space-y-3">
                            <h4 className="font-semibold">Environment Details</h4>
                            <div className="space-y-2 text-sm">
                              <div className="flex justify-between">
                                <span className="text-muted-foreground">Action Space:</span>
                                <span className="font-medium">{env.actionSpace.description}</span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-muted-foreground">Action Type:</span>
                                <Badge variant={env.actionSpace.type === 'discrete' ? 'default' : 'secondary'} className="text-xs">
                                  {env.actionSpace.type}
                                </Badge>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-muted-foreground">Observations:</span>
                                <span className="font-medium">{env.observationSpace}</span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-muted-foreground">Reward Range:</span>
                                <span className="font-medium">{env.rewardRange}</span>
                              </div>
                              <div className="flex justify-between">
                                <span className="text-muted-foreground">Max Steps:</span>
                                <span className="font-medium">{env.maxEpisodeSteps}</span>
                              </div>
                            </div>

                            <div className="p-3 bg-info/10 border border-info/20 rounded-lg">
                              <div className="flex items-start space-x-2">
                                <Info className="h-4 w-4 text-info mt-0.5 flex-shrink-0" />
                                <div className="text-xs">
                                  <p className="font-medium text-info mb-1">Action Space Details</p>
                                  <p className="text-muted-foreground">{env.actionSpace.details}</p>
                                </div>
                              </div>
                            </div>

                            {env.multiAgent?.enabled && (
                              <div className="space-y-2">
                                <h4 className="font-semibold flex items-center gap-2">
                                  <Brain className="h-4 w-4 text-cyan-500" />
                                  Multi-Agent Details
                                </h4>
                                <div className="space-y-2 text-sm">
                                  <div className="flex justify-between">
                                    <span className="text-muted-foreground">Number of Agents:</span>
                                    <span className="font-medium">{env.multiAgent.numAgents}</span>
                                  </div>
                                  <div className="flex justify-between">
                                    <span className="text-muted-foreground">Agent Type:</span>
                                    <Badge variant="secondary" className="text-xs capitalize">
                                      {env.multiAgent.agentType}
                                    </Badge>
                                  </div>
                                  <div className="flex justify-between">
                                    <span className="text-muted-foreground">Scenario:</span>
                                    <Badge variant="secondary" className="text-xs capitalize">
                                      {env.multiAgent.scenarioType}
                                    </Badge>
                                  </div>
                                  <div className="flex justify-between">
                                    <span className="text-muted-foreground">Communication:</span>
                                    <Badge variant={env.multiAgent.communication ? "default" : "secondary"} className="text-xs">
                                      {env.multiAgent.communication ? "Yes" : "No"}
                                    </Badge>
                                  </div>
                                  <div className="flex justify-between">
                                    <span className="text-muted-foreground">Framework:</span>
                                    <Badge variant="secondary" className="text-xs capitalize">
                                      {env.multiAgent.framework}
                                    </Badge>
                                  </div>
                                </div>
                              </div>
                            )}
                          </div>

                          <div className="space-y-3">
                            <h4 className="font-semibold">Success Criteria</h4>
                            <p className="text-sm text-muted-foreground bg-muted/30 p-3 rounded-lg">{env.successCriteria}</p>

                            <h4 className="font-semibold">Algorithm Compatibility</h4>
                            <div className="space-y-2">
                              {Object.entries(env.compatibleAlgorithms).map(([algoName, algoConfig]) => (
                                <TooltipProvider key={algoName}>
                                  <Tooltip>
                                    <TooltipTrigger asChild>
                                      <div className={`flex items-center justify-between p-2 rounded-lg border cursor-help ${
                                        algoConfig.compatible
                                          ? algoConfig.recommended
                                            ? 'bg-success/10 border-success/30'
                                            : 'bg-info/10 border-info/30'
                                          : 'bg-destructive/10 border-destructive/30'
                                      }`}>
                                        <div className="flex items-center space-x-2">
                                          {algoConfig.compatible ? (
                                            algoConfig.recommended ? (
                                              <Check className="h-4 w-4 text-success" />
                                            ) : (
                                              <Check className="h-4 w-4 text-info" />
                                            )
                                          ) : (
                                            <X className="h-4 w-4 text-destructive" />
                                          )}
                                          <span className="text-sm font-medium">{algoName}</span>
                                        </div>
                                        <div className="flex items-center space-x-1">
                                          {algoConfig.recommended && (
                                            <Badge variant="outline" className="text-xs bg-success/20 text-success border-success">
                                              Recommended
                                            </Badge>
                                          )}
                                          {!algoConfig.compatible && (
                                            <Badge variant="outline" className="text-xs bg-destructive/20 text-destructive border-destructive">
                                              Incompatible
                                            </Badge>
                                          )}
                                        </div>
                                      </div>
                                    </TooltipTrigger>
                                    <TooltipContent side="bottom" className="max-w-sm">
                                      <p className="text-sm">{algoConfig.reason}</p>
                                    </TooltipContent>
                                  </Tooltip>
                                </TooltipProvider>
                              ))}
                            </div>

                            {/* Compatibility Notice */}
                            {env.actionSpace.type === 'continuous' && (
                              <div className="flex items-start space-x-2 p-3 bg-warning/10 border border-warning/20 rounded-lg">
                                <AlertTriangle className="h-4 w-4 text-warning mt-0.5 flex-shrink-0" />
                                <div className="text-xs">
                                  <p className="font-medium text-warning">Continuous Control</p>
                                  <p className="text-muted-foreground">
                                    DQN is not compatible. Use PPO, SAC, or TD3.
                                  </p>
                                </div>
                              </div>
                            )}
                            {env.actionSpace.type === 'discrete' && (
                              <div className="flex items-start space-x-2 p-3 bg-info/10 border border-info/20 rounded-lg">
                                <Info className="h-4 w-4 text-info mt-0.5 flex-shrink-0" />
                                <div className="text-xs">
                                  <p className="font-medium text-info">Discrete Actions</p>
                                  <p className="text-muted-foreground">
                                    DQN works excellently. SAC, TD3, and DDPG are not compatible.
                                  </p>
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    </DialogContent>
                  </Dialog>

                  <Button
                    onClick={() => handleSelectEnvironment(env)}
                    className="flex-1"
                  >
                    <CheckCircle className="h-3 w-3 mr-1" />
                    Select
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>

        {filteredEnvironments.length === 0 && (
          <div className="text-center py-12">
            <Gamepad2 className="h-12 w-12 text-muted-foreground mx-auto mb-4" />
            <h3 className="text-lg font-semibold mb-2">No environments found</h3>
            <p className="text-muted-foreground">Try adjusting your search or filters</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default EnvironmentSelection;