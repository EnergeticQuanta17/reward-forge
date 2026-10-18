import React, { useState, useEffect, useCallback, useRef } from "react";
import { Plus, Check, X, Edit, Trash2, ChevronDown, Eye, Gamepad2, Target, Lightbulb, BarChart3, Zap, ChevronRight, Save, FileText, Loader2, GripVertical } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Badge } from "@/components/ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { useTrainingState } from "@/context/TrainingContext";
import { useWebSocket } from "@/context/WebSocketContext";
import { toast } from "sonner";
import { DndContext, closestCenter, KeyboardSensor, PointerSensor, useSensor, useSensors, DragEndEvent } from '@dnd-kit/core';
import { arrayMove, SortableContext, sortableKeyboardCoordinates, useSortable, verticalListSortingStrategy } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { EmptyState, PageHeader, StatusBadge } from "@/components/studio";

interface RewardRule {
  id: string;
  observation: string;
  condition: string;
  threshold?: number;
  reward: number;
  name?: string;
  expression?: string;
}

interface RewardPolicy {
  id: string;
  name: string;
  environment_id: string;
  rules: RewardRule[];
  description: string;
  is_template?: boolean;
}

interface SavedPolicy {
  id: string;
  name: string;
  description: string;
  rule_count: number;
  created_at: string;
  updated_at: string;
  is_template: boolean;
}

interface Template {
  id: string;
  name: string;
  description: string;
  rule_count: number;
  template_type: string;
}

interface ObservationInfo {
  index: number;
  name: string;
  description: string;
  range?: string;
  unit?: string;
}

interface ActionInfo {
  index: number | string;
  name: string;
  description: string;
}

interface TestResults {
    final_reward: number;
    steps: number;
    message: string;
}

const CONDITIONS = [
  "Increases",
  "Decreases",
  "Goes Above",
  "Goes Below",
  "Stays Stable"
];

const SortableRuleItem = ({ rule, onEdit, onDelete }: { rule: RewardRule, onEdit: (rule: RewardRule) => void, onDelete: (id: string) => void }) => {
    const {
      attributes,
      listeners,
      setNodeRef,
      transform,
      transition,
    } = useSortable({id: rule.id});
    
    const style = {
      transform: CSS.Transform.toString(transform),
      transition,
    };

    const getRuleDescription = (rule: RewardRule) => {
        if (rule.condition === "Expression") return `${rule.name}: (${rule.expression}) × ${rule.reward}`;
        let description = `${rule.observation} ${rule.condition.toLowerCase()}`;
        if (rule.threshold !== undefined) {
          description += ` ${rule.threshold}`;
        }
        description += ` → ${rule.reward > 0 ? '+' : ''}${rule.reward} reward`;
        return description;
    };
  
    return (
      <div ref={setNodeRef} style={style} className="flex items-center justify-between p-4 bg-muted/50 rounded-lg hover:bg-muted animate-smooth group">
        <div className="flex items-center gap-3">
            <div {...attributes} {...listeners} className="cursor-grab touch-none">
                <GripVertical className="h-5 w-5 text-muted-foreground" />
            </div>
            <div className={`w-6 h-6 rounded-full flex items-center justify-center ${
              rule.reward > 0 ? 'bg-success text-white' : 'bg-error text-white'
            }`}>
              {rule.reward > 0 ? <Check className="h-4 w-4" /> : <X className="h-4 w-4" />}
            </div>
            <span className="font-medium">{getRuleDescription(rule)}</span>
        </div>
        <div className="flex gap-2 opacity-0 group-hover:opacity-100 animate-smooth">
            <Button variant="ghost" size="sm" onClick={() => onEdit(rule)}>
                <Edit className="h-4 w-4" />
            </Button>
            <Button variant="ghost" size="sm" onClick={() => onDelete(rule.id)} className="text-error hover:text-error hover:bg-error/10">
                <Trash2 className="h-4 w-4" />
            </Button>
        </div>
      </div>
    );
};

const RewardPolicyEditor = () => {
  const { state } = useTrainingState();
  const { sendMessage, onMessage, offMessage, connectionState } = useWebSocket();
  const navigate = useNavigate();

  // State
  const [rules, setRules] = useState<RewardRule[]>([]);
  const [formData, setFormData] = useState({
    observation: "",
    condition: "",
    threshold: "",
    reward: ""
  });
  const [editingId, setEditingId] = useState<string | null>(null);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [infoExpanded, setInfoExpanded] = useState(true);

  // Environment data
  const [environmentId, setEnvironmentId] = useState<string>(state.selectedEnvironment || "");
  const [observations, setObservations] = useState<ObservationInfo[]>([]);
  const [actions, setActions] = useState<ActionInfo[]>([]);
  const [environmentName, setEnvironmentName] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(true);

  // Policy management
  const [policyName, setPolicyName] = useState<string>("My Custom Policy");
  const [policyDescription, setPolicyDescription] = useState<string>("");
  const [savedPolicies, setSavedPolicies] = useState<SavedPolicy[]>([]);
  const [templates, setTemplates] = useState<Template[]>([]);
  const [currentPolicyId, setCurrentPolicyId] = useState<string | null>(null);
  const [saving, setSaving] = useState<boolean>(false);
  const [isDirty, setIsDirty] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [testResults, setTestResults] = useState<TestResults | null>(null);

  const sensors = useSensors(
    useSensor(PointerSensor),
    useSensor(KeyboardSensor, {
      coordinateGetter: sortableKeyboardCoordinates,
    })
  );

  const handleDragEnd = (event: DragEndEvent) => {
    const {active, over} = event;
    
    if (over && active.id !== over.id) {
      setRules((items) => {
        const oldIndex = items.findIndex((item) => item.id === active.id);
        const newIndex = items.findIndex((item) => item.id === over.id);
        setIsDirty(true);
        return arrayMove(items, oldIndex, newIndex);
      });
    }
  }

  // Track connection transitions so we only surface an error when the
  // connection drops after being established. On initial mount the socket
  // may still be connecting, which is not an error.
  const wasConnectedRef = useRef(false);

  // Load environment details when component mounts or environment changes
  useEffect(() => {
    const lostConnection = wasConnectedRef.current && !connectionState.isConnected;
    wasConnectedRef.current = connectionState.isConnected;

    if (lostConnection) {
      toast.error("Backend is not connected. Please start the backend server.");
    }

    if (!environmentId) {
      toast.error("No environment selected. Please select an environment first.");
      return;
    }

    if (!connectionState.isConnected) {
      setEnvironmentName(environmentId || "CartPole-v1");
      setObservations([
        { index: 0, name: "Cart Position", description: "Position on track", range: "[-2.4, 2.4]" },
        { index: 1, name: "Cart Velocity", description: "Linear velocity", range: "[-inf, inf]" },
        { index: 2, name: "Pole Angle", description: "Angle from vertical", range: "[-0.418, 0.418]" },
        { index: 3, name: "Pole Angular Velocity", description: "Rate of tilt", range: "[-inf, inf]" },
      ]);
      setActions([
        { index: 0, name: "Push Cart Left", description: "Apply leftward force" },
        { index: 1, name: "Push Cart Right", description: "Apply rightward force" },
      ]);
      setLoading(false);
      return;
    }

    // Request environment details
    sendMessage({
      type: "get_environment_details",
      data: { environment_id: environmentId }
    });

    // Request saved policies
    sendMessage({
      type: "list_reward_policies",
      data: { environment_id: environmentId, include_templates: true }
    });

    // Request templates
    sendMessage({
      type: "get_reward_templates",
      data: { environment_id: environmentId }
    });
  }, [environmentId, sendMessage, connectionState.isConnected]);

  const handleWebSocketMessage = useCallback((message: any) => {
    const { type, data } = message;

    switch (type) {
      case "environment_details":
        // Extract observation space information
        const envData = data.environment;
        setEnvironmentName(envData.name || environmentId);

        const obsSpace = envData.observation_space || {};
        const obsArray: ObservationInfo[] = (obsSpace.observations || []).map((obs: any) => ({
          index: obs.index,
          name: obs.name,
          description: obs.description || obs.meaning || "",
          range: obs.range,
          unit: obs.unit
        }));
        setObservations(obsArray);

        const actSpace = envData.action_space || {};
        const actArray: ActionInfo[] = (actSpace.actions || []).map((act: any) => ({
          index: act.index,
          name: act.name,
          description: act.description || ""
        }));
        setActions(actArray);

        setLoading(false);
        break;

      case "reward_policies_list":
        setSavedPolicies(data.policies || []);
        break;

      case "reward_templates_list":
        setTemplates(data.templates || []);
        break;

      case "reward_policy_saved":
        toast.success(`Policy \"${data.policy_name}\" saved successfully!`);
        setSaving(false);
        setIsDirty(false);
        setCurrentPolicyId(data.policy_id);
        // Refresh policies list
        sendMessage({
          type: "list_reward_policies",
          data: { environment_id: environmentId, include_templates: true }
        });
        break;

      case "reward_policy_loaded":
        const policy = data.policy;
        setRules(policy.rules || []);
        setPolicyName(policy.name || "");
        setPolicyDescription(policy.description || "");
        setCurrentPolicyId(policy.id);
        setIsDirty(false);
        toast.success(`Policy \"${policy.name}\" loaded successfully!`);
        break;

      case "reward_template_loaded":
        const template = data.policy;
        setRules(template.rules || []);
        setPolicyName(template.name || "");
        setPolicyDescription(template.description || "");
        setCurrentPolicyId(null); // Templates don't have IDs for saving
        setIsDirty(true);
        toast.success(`Template \"${template.name}\" loaded!`);
        break;

      case "reward_policy_deleted":
        toast.success("Policy deleted successfully!");
        // Refresh policies list
        sendMessage({
          type: "list_reward_policies",
          data: { environment_id: environmentId, include_templates: true }
        });
        break;

      case "reward_policy_test_complete":
        setTestResults(data);
        setIsTesting(false);
        toast.success("Live test finished!");
        break;

      case "reward_policy_validation_error":
        toast.error(`Validation failed: ${data.errors.join(", ")}`);
        setSaving(false);
        break;

      case "error":
        toast.error(data.message || "An error occurred");
        setLoading(false);
        setSaving(false);
        setIsTesting(false);
        break;
    }
  }, [environmentId, sendMessage]);

  useEffect(() => {
    onMessage(handleWebSocketMessage);
    return () => offMessage(handleWebSocketMessage);
  }, [handleWebSocketMessage, onMessage, offMessage]);

  const needsThreshold = formData.condition === "Goes Above" || formData.condition === "Goes Below";

  const validateForm = () => {
    const newErrors: Record<string, string> = {};

    if (!formData.observation) newErrors.observation = "Please select an observation";
    if (!formData.condition) newErrors.condition = "Please select a condition";
    if (needsThreshold && !formData.threshold) newErrors.threshold = "Threshold is required";
    if (!formData.reward) newErrors.reward = "Reward value is required";

    const reward = parseFloat(formData.reward);
    if (isNaN(reward) || reward < -1000 || reward > 1000) {
      newErrors.reward = "Reward must be between -1000 and 1000";
    }

    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleAddRule = () => {
    if (!validateForm()) return;

    const newRule: RewardRule = {
      id: editingId || `rule_${Date.now()}`,
      observation: formData.observation,
      condition: formData.condition,
      threshold: needsThreshold ? parseFloat(formData.threshold) : undefined,
      reward: parseFloat(formData.reward)
    };

    if (editingId) {
      setRules(rules.map(rule => rule.id === editingId ? newRule : rule));
      setEditingId(null);
    } else {
      setRules([...rules, newRule]);
    }
    setIsDirty(true);
    setFormData({ observation: "", condition: "", threshold: "", reward: "" });
    setErrors({});
  };

  const handleEditRule = (rule: RewardRule) => {
    if (rule.condition === "Expression") { toast.info("Edit custom reward formulas in the Training Studio RL Loop reward panel."); return; }
    setFormData({
      observation: rule.observation,
      condition: rule.condition,
      threshold: rule.threshold?.toString() || "",
      reward: rule.reward.toString()
    });
    setEditingId(rule.id);
    setErrors({});
  };

  const handleDeleteRule = (id: string) => {
    setRules(rules.filter(rule => rule.id !== id));
    if (editingId === id) {
      setEditingId(null);
      setFormData({ observation: "", condition: "", threshold: "", reward: "" });
    }
    setIsDirty(true);
  };

  const getRuleDescription = (rule: RewardRule) => {
    if (rule.condition === "Expression") return `${rule.name}: (${rule.expression}) × ${rule.reward}`;
    let description = `${rule.observation} ${rule.condition.toLowerCase()}`;
    if (rule.threshold !== undefined) {
      description += ` ${rule.threshold}`;
    }
    description += ` → ${rule.reward > 0 ? '+' : ''}${rule.reward} reward`;
    return description;
  };

  const adjustReward = (delta: number) => {
    const current = parseFloat(formData.reward) || 0;
    const newValue = Math.max(-1000, Math.min(1000, current + delta));
    setFormData({ ...formData, reward: newValue.toString() });
  };

  const handleSavePolicy = () => {
    if (rules.length === 0) {
      toast.error("Please add at least one rule before saving");
      return;
    }

    if (!policyName.trim()) {
      toast.error("Please provide a policy name");
      return;
    }

    if (!connectionState.isConnected) {
      toast.error("Backend is not connected");
      return;
    }

    setSaving(true);

    const policy: RewardPolicy = {
      id: currentPolicyId || `policy_${Date.now()}`,
      name: policyName,
      environment_id: environmentId,
      rules: rules,
      description: policyDescription,
      is_template: false
    };

    sendMessage({
      type: "save_reward_policy",
      data: { policy }
    });
  };

  const handleLoadPolicy = (policyId: string, isTemplate: boolean) => {
    if (!connectionState.isConnected) {
      toast.error("Backend is not connected");
      return;
    }

    sendMessage({
      type: "load_reward_policy",
      data: {
        environment_id: environmentId,
        policy_id: policyId,
        is_template: isTemplate
      }
    });
  };

  const handleDeletePolicy = (policyId: string) => {
    if (!connectionState.isConnected) {
      toast.error("Backend is not connected");
      return;
    }

    sendMessage({
      type: "delete_reward_policy",
      data: {
        environment_id: environmentId,
        policy_id: policyId
      }
    });
  };

  const handleLoadTemplate = (templateType: string) => {
    if (!connectionState.isConnected) {
      toast.error("Backend is not connected");
      return;
    }

    sendMessage({
      type: "load_reward_template",
      data: {
        environment_id: environmentId,
        template_type: templateType
      }
    });
  };

  const handleLiveTest = () => {
    if (rules.length === 0) {
        toast.error("Add at least one rule to test.");
        return;
    }
    if (!connectionState.isConnected) {
        toast.error("Backend not connected. Cannot run test.");
        return;
    }
    // The backend does not yet implement a test_reward_policy WebSocket handler.
    // Inform the user instead of setting isTesting(true) which would spin forever
    // waiting for a reward_policy_test_complete message that is never emitted.
    toast.info(
      "Live testing is not yet supported by the backend. Save the policy and start a training run to evaluate it."
    );
  };

  const handleNewPolicy = () => {
    setRules([]);
    setPolicyName("My Custom Policy");
    setPolicyDescription("");
    setCurrentPolicyId(null);
    setIsDirty(false);
    toast.info("Started new policy");
  };

  if (loading) {
    return (
      <div className="studio-page flex min-h-[70vh] items-center justify-center">
        <div className="text-center">
          <Loader2 className="h-8 w-8 animate-spin mx-auto mb-4" />
          <p className="text-muted-foreground">Loading environment configuration...</p>
        </div>
      </div>
    );
  }

  if (!environmentId || observations.length === 0) {
    return (
      <div className="studio-page">
        <PageHeader eyebrow="Build / Reward" title="Reward design" description="Shape agent behavior with environment-aware rules and reusable policies." />
        <EmptyState
          icon={Target}
          title="Choose an environment first"
          description="Reward rules depend on the selected environment's observation and action spaces."
          action={<Button asChild><Link to="/environments">Select environment</Link></Button>}
        />
      </div>
    );
  }

  return (
    <TooltipProvider>
      <div className="studio-page">
        <PageHeader
          eyebrow="Build / Reward"
          title="Reward design"
          description="Turn observations into explicit reward rules, validate the policy, and attach it to the current experiment."
          meta={
            <>
              <StatusBadge status={isDirty ? "draft" : currentPolicyId ? "ready" : "draft"} label={isDirty ? "Unsaved changes" : currentPolicyId ? "Saved locally" : "New policy"} />
              <Badge variant="info"><Gamepad2 className="h-3 w-3 mr-1" />{environmentName}</Badge>
              <Badge variant="outline" className="font-mono">{rules.length} rules</Badge>
            </>
          }
          actions={<Button variant="outline" onClick={handleNewPolicy}><Plus /> New policy</Button>}
        />

        <div className="space-y-6">
          {/* Policy Metadata */}
          <Card>
            <CardHeader>
              <CardTitle>Policy Information</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid md:grid-cols-2 gap-4">
                <div>
                  <Label htmlFor="policy-name">Policy Name {isDirty && <span className="text-primary">*</span>}</Label>
                  <Input
                    id="policy-name"
                    value={policyName}
                    onChange={(e) => { setPolicyName(e.target.value); setIsDirty(true); }}
                    placeholder="Enter policy name"
                  />
                </div>
                <div>
                  <Label htmlFor="policy-description">Description (Optional)</Label>
                  <Input
                    id="policy-description"
                    value={policyDescription}
                    onChange={(e) => { setPolicyDescription(e.target.value); setIsDirty(true); }}
                    placeholder="Describe your reward policy"
                  />
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Environment Information Section */}
          <Collapsible open={infoExpanded} onOpenChange={setInfoExpanded}>
            <Card className="border-info/20 bg-info/5">
              <CardHeader>
                <CollapsibleTrigger className="flex items-center justify-between w-full text-left hover:opacity-80 transition-opacity">
                  <CardTitle className="flex items-center gap-2">
                    <BarChart3 className="h-5 w-5 text-info" />
                    Environment Information
                  </CardTitle>
                  <ChevronRight className={`h-5 w-5 text-info transition-transform duration-200 ${infoExpanded ? 'rotate-90' : ''}`} />
                </CollapsibleTrigger>
              </CardHeader>
              <CollapsibleContent>
                <CardContent className="pt-0">
                  <div className="grid md:grid-cols-2 gap-6">
                    {/* Observation Space */}
                    <div className="space-y-3">
                      <div className="flex items-center gap-2 mb-3">
                        <Eye className="h-4 w-4 text-success" />
                        <h3 className="font-semibold text-success">What the agent can see:</h3>
                      </div>
                      <div className="space-y-2 text-sm max-h-64 overflow-y-auto">
                        {observations.map((obs, idx) => (
                          <div key={idx} className="flex justify-between">
                            <Tooltip>
                              <TooltipTrigger asChild>
                                <span className="cursor-help underline decoration-dotted">{obs.name}:</span>
                              </TooltipTrigger>
                              <TooltipContent>
                                <p>{obs.description}</p>
                              </TooltipContent>
                            </Tooltip>
                            <span className="text-muted-foreground">
                              {obs.range} {obs.unit ? `(${obs.unit})` : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Action Space */}
                    <div className="space-y-3">
                      <div className="flex items-center gap-2 mb-3">
                        <Gamepad2 className="h-4 w-4 text-warning" />
                        <h3 className="font-semibold text-warning">What the agent can do:</h3>
                      </div>
                      <div className="space-y-2 text-sm max-h-64 overflow-y-auto">
                        {actions.map((act, idx) => (
                          <div key={idx}>
                            <strong>{act.name}:</strong> {act.description}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </CardContent>
              </CollapsibleContent>
            </Card>
          </Collapsible>

          {/* Add New Rule Section */}
          <Card className="shadow-md hover:shadow-lg animate-smooth">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Plus className="h-5 w-5 text-primary" />
                {editingId ? "Edit Rule" : "Add New Rule"}
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4">
                {/* When Dropdown */}
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <Label htmlFor="observation">When</Label>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <div className="w-4 h-4 rounded-full border border-muted-foreground/30 flex items-center justify-center text-xs cursor-help">?</div>
                        </TooltipTrigger>
                        <TooltipContent>
                          <p>Choose what aspect of the environment to monitor</p>
                        </TooltipContent>
                      </Tooltip>
                    </div>
                    <Select
                      value={formData.observation}
                      onValueChange={(value) => setFormData({...formData, observation: value})}
                    >
                      <SelectTrigger className={errors.observation ? "border-error" : ""}>
                        <SelectValue placeholder="Select observation" />
                      </SelectTrigger>
                      <SelectContent>
                        {observations.map(obs => (
                          <SelectItem key={obs.index} value={obs.name}>{obs.name}</SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <p className="text-xs text-muted-foreground">Choose what to monitor</p>
                    {errors.observation && <p className="text-sm text-error">{errors.observation}</p>}
                  </div>

                {/* Condition Dropdown */}
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <Label htmlFor="condition">Condition</Label>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <div className="w-4 h-4 rounded-full border border-muted-foreground/30 flex items-center justify-center text-xs cursor-help">?</div>
                        </TooltipTrigger>
                        <TooltipContent>
                          <p>Define when the reward should be given</p>
                        </TooltipContent>
                      </Tooltip>
                    </div>
                    <Select
                      value={formData.condition}
                      onValueChange={(value) => setFormData({...formData, condition: value})}
                    >
                      <SelectTrigger className={errors.condition ? "border-error" : ""}>
                        <SelectValue placeholder="Select condition" />
                      </SelectTrigger>
                      <SelectContent>
                        {CONDITIONS.map(condition => (
                          <SelectItem key={condition} value={condition}>{condition}</SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <p className="text-xs text-muted-foreground">When to give reward</p>
                    {errors.condition && <p className="text-sm text-error">{errors.condition}</p>}
                  </div>

                {/* Threshold Input */}
                {needsThreshold && (
                  <div className="space-y-2">
                    <Label htmlFor="threshold">Threshold</Label>
                    <Input
                      type="number"
                      step="0.1"
                      value={formData.threshold}
                      onChange={(e) => setFormData({...formData, threshold: e.target.value})}
                      placeholder="Enter value"
                      className={errors.threshold ? "border-error" : ""}
                    />
                    {errors.threshold && <p className="text-sm text-error">{errors.threshold}</p>}
                  </div>
                )}

                {/* Reward Input */}
                <div className="space-y-2">
                  <div className="flex items-center gap-2">
                    <Label htmlFor="reward">Give Reward</Label>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <div className="w-4 h-4 rounded-full border border-muted-foreground/30 flex items-center justify-center text-xs cursor-help">?</div>
                      </TooltipTrigger>
                      <TooltipContent>
                        <p>Positive numbers reward good behavior, negative punish bad behavior</p>
                      </TooltipContent>
                    </Tooltip>
                  </div>
                  <div className="flex gap-1">
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => adjustReward(-10)}
                      className="px-3"
                    >
                      -10
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => adjustReward(-1)}
                      className="px-3"
                    >
                      -1
                    </Button>
                    <Input
                      type="number"
                      min="-1000"
                      max="1000"
                      value={formData.reward}
                      onChange={(e) => setFormData({...formData, reward: e.target.value})}
                      placeholder="0"
                      className={`text-center ${errors.reward ? "border-error" : ""}`}
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => adjustReward(1)}
                      className="px-3"
                    >
                      +1
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => adjustReward(10)}
                      className="px-3"
                    >
                      +10
                    </Button>
                  </div>
                  <p className="text-xs text-muted-foreground">Positive = reward, negative = penalty</p>
                  {errors.reward && <p className="text-sm text-error">{errors.reward}</p>}
                </div>
              </div>

              <Button
                onClick={handleAddRule}
                className="w-full md:w-auto"
              >
                <Plus className="h-4 w-4 mr-2" />
                {editingId ? "Update Rule" : "Add Rule"}
              </Button>
            </CardContent>
          </Card>

          {/* Helpful Tips Section */}
          <Card className="border-warning/20 bg-warning/5">
            <CardContent className="p-4">
              <div className="flex items-start space-x-3">
                <div className="p-2 bg-warning/10 rounded-lg">
                  <Lightbulb className="h-4 w-4 text-warning" />
                </div>
                <div className="flex-1 space-y-2">
                  <h4 className="font-medium text-warning mb-2 flex items-center gap-2">
                    <Zap className="h-4 w-4" />
                    Helpful Tips
                  </h4>
                  <div className="space-y-1 text-sm text-muted-foreground">
                    <div className="flex items-start gap-2">
                      <span>•</span>
                      <span>Start with simple rules and test them before adding complexity</span>
                    </div>
                    <div className="flex items-start gap-2">
                      <span>•</span>
                      <span>Balance positive and negative rewards for best results</span>
                    </div>
                    <div className="flex items-start gap-2">
                      <span>•</span>
                      <span>Use templates as a starting point and customize to your needs</span>
                    </div>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Live Test Section */}
            <Card>
                <CardHeader>
                    <CardTitle className="flex items-center gap-2">
                        <Zap className="h-5 w-5 text-warning" />
                        Live Test
                    </CardTitle>
                </CardHeader>
                <CardContent className="flex flex-col md:flex-row items-center gap-4">
                    <Button onClick={handleLiveTest} disabled={isTesting || rules.length === 0} className="flex-1 md:flex-none">
                        {isTesting ? (
                            <><Loader2 className="h-4 w-4 mr-2 animate-spin" /> Testing...</>
                        ) : (
                            "Run Single Episode Test"
                        )}
                    </Button>
                    <div className="flex-1 w-full">
                        {isTesting ? (
                             <div className="text-center text-muted-foreground">Simulating one episode...</div>
                        ) : testResults ? (
                            <div className="p-3 bg-muted rounded-lg text-sm">
                                <p><strong>Test Complete:</strong> {testResults.message}</p>
                                <p><strong>Final Reward:</strong> {testResults.final_reward.toFixed(2)}</p>
                                <p><strong>Steps:</strong> {testResults.steps}</p>
                            </div>
                        ) : (
                            <p className="text-sm text-muted-foreground text-center md:text-left">
                                Click to run a quick simulation with the current rules to see the outcome.
                            </p>
                        )}
                    </div>
                </CardContent>
            </Card>

          {/* Current Rules Section */}
          <Card className="shadow-md">
            <CardHeader>
              <CardTitle>Current Rules ({rules.length})</CardTitle>
            </CardHeader>
            <CardContent>
              {rules.length === 0 ? (
                <div className="text-center py-12 text-muted-foreground">
                  <div className="w-16 h-16 mx-auto mb-4 bg-muted rounded-full flex items-center justify-center">
                    <Plus className="h-8 w-8" />
                  </div>
                  <p className="mb-4">No rules added yet. Create your first reward rule above.</p>

                  {/* Example Rules */}
                  <div className="text-left bg-muted/30 rounded-lg p-4 max-w-md mx-auto">
                    <h5 className="font-medium mb-2 text-foreground">Example rules you might create:</h5>
                    <div className="space-y-1 text-sm">
                      <div className="flex items-center gap-2">
                        <Check className="h-4 w-4 text-success" />
                        <span>When Forward Velocity increases → +10 reward</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <X className="h-4 w-4 text-error" />
                        <span>When Robot Height goes below 0.3 → -100 penalty</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <Check className="h-4 w-4 text-success" />
                        <span>When Robot Height stays stable → +5 reward</span>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
                    <SortableContext items={rules} strategy={verticalListSortingStrategy}>
                        <div className="space-y-3">
                            {rules.map((rule) => (
                                <SortableRuleItem key={rule.id} rule={rule} onEdit={handleEditRule} onDelete={handleDeleteRule} />
                            ))}
                        </div>
                    </SortableContext>
                </DndContext>
              )}
            </CardContent>
          </Card>

          {/* Saved Policies and Templates */}
          <div className="grid md:grid-cols-2 gap-6">
            {/* Saved Policies */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <FileText className="h-5 w-5" />
                  Saved Policies
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-2 max-h-64 overflow-y-auto">
                  {savedPolicies.filter(p => !p.is_template).length === 0 ? (
                    <p className="text-sm text-muted-foreground text-center py-4">No saved policies yet</p>
                  ) : (
                    savedPolicies.filter(p => !p.is_template).map((policy) => (
                      <div key={policy.id} className="flex items-center justify-between p-3 bg-muted/50 rounded-lg hover:bg-muted">
                        <div className="flex-1 cursor-pointer" onClick={() => handleLoadPolicy(policy.id, false)}>
                          <div className="font-medium">{policy.name}</div>
                          <div className="text-xs text-muted-foreground">{policy.rule_count} rules</div>
                        </div>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDeletePolicy(policy.id);
                          }}
                          className="text-error hover:text-error"
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </div>
                    ))
                  )}
                </div>
              </CardContent>
            </Card>

            {/* Templates */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Target className="h-5 w-5" />
                  Templates
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-2 max-h-64 overflow-y-auto">
                  {templates.map((template) => (
                    <div
                      key={template.id}
                      className="p-3 bg-muted/50 rounded-lg hover:bg-muted cursor-pointer"
                      onClick={() => handleLoadTemplate(template.template_type)}
                    >
                      <div className="font-medium">{template.name}</div>
                      <div className="text-xs text-muted-foreground">{template.description}</div>
                      <div className="text-xs text-muted-foreground mt-1">{template.rule_count} rules</div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Action Buttons */}
          <div className="flex flex-wrap gap-4 pt-4">
            <Button
              variant={isDirty ? "default" : "outline"}
              size="lg"
              className="flex-1 md:flex-none"
              onClick={handleSavePolicy}
              disabled={saving || rules.length === 0}
            >
              {saving ? (
                <>
                  <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                  Saving...
                </>
              ) : (
                <>
                  <Save className="h-4 w-4 mr-2" />
                  {isDirty ? "Save Changes" : "Save Reward Function"}
                </>
              )}
            </Button>
            <Button
              variant="secondary"
              size="lg"
              onClick={() => {
                // Save policy ID to localStorage and navigate to dashboard
                if (currentPolicyId || rules.length > 0) {
                  if (!currentPolicyId && rules.length > 0) {
                    toast.warning("Please save the policy first before testing");
                    return;
                  }
                  localStorage.setItem('selected_reward_policy_id', currentPolicyId || '');
                  localStorage.setItem('selected_reward_policy_name', policyName);
                  navigate('/dashboard');
                  toast.success("Navigate to Dashboard to start training with this policy");
                }
              }}
              disabled={rules.length === 0}
            >
              Use in Training
            </Button>
          </div>
        </div>
      </div>
    </TooltipProvider>
  );
};

export default RewardPolicyEditor;
