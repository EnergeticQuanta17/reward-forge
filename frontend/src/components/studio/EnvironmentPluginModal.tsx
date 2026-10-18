import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useToast } from "@/hooks/use-toast";
import { useTrainingState } from "@/context/TrainingContext";
import { API_BASE } from "@/lib/backend";
import {
  Code2,
  Sparkles,
  Play,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Layers,
  Zap,
  Activity,
  ArrowRight,
  ClipboardPaste,
  RotateCcw,
} from "lucide-react";

interface Template {
  id: string;
  name: string;
  category: string;
  description: string;
  action_space: string;
  observation_space: string;
  code: string;
}

interface ValidationMetrics {
  dry_run_steps: number;
  latency_ms: number;
  obs_shape: number[] | null;
  render_mode_rgb: boolean;
}

export interface PluginInfo {
  id: string;
  name: string;
  category: string;
  class_name: string;
  description: string;
  action_space: string;
  action_space_type: string;
  observation_space: string;
  observation_space_type: string;
  max_episode_steps: number;
  compatible_algorithms: string[];
  validation_metrics: ValidationMetrics;
}

interface EnvironmentPluginModalProps {
  trigger?: React.ReactNode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  onLoaded?: (plugin: PluginInfo) => void;
}

export function EnvironmentPluginModal({ trigger, open: controlledOpen, onOpenChange, onLoaded }: EnvironmentPluginModalProps) {
  const [internalOpen, setInternalOpen] = useState(false);
  const isControlled = controlledOpen !== undefined;
  const isOpen = isControlled ? controlledOpen : internalOpen;
  const setOpen = (val: boolean) => {
    if (isControlled && onOpenChange) onOpenChange(val);
    else setInternalOpen(val);
  };

  const navigate = useNavigate();
  const { toast } = useToast();
  const { selectEnvironment, selectAlgorithm } = useTrainingState();

  const [templates, setTemplates] = useState<Template[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>("template_gridworld");
  const [envName, setEnvName] = useState<string>("Custom GridWorld Arena");
  const [envId, setEnvId] = useState<string>("CustomGridWorld-v0");
  const [maxSteps, setMaxSteps] = useState<number>(100);
  const [code, setCode] = useState<string>("");
  const [isValidating, setIsValidating] = useState<boolean>(false);
  const [validationResult, setValidationResult] = useState<PluginInfo | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  // Fetch starter templates from API on open
  useEffect(() => {
    if (!isOpen) return;

    fetch(`${API_BASE}/environments/templates`)
      .then((res) => res.json())
      .then((data) => {
        if (data.templates && data.templates.length > 0) {
          setTemplates(data.templates);
          // Set initial template if code is empty
          if (!code) {
            const initial = data.templates[0];
            setSelectedTemplateId(initial.id);
            setEnvName(initial.name);
            setEnvId(initial.id === "template_gridworld" ? "CustomGridWorld-v0" : `${initial.name.replace(/\s+/g, "")}-v0`);
            setCode(initial.code);
          }
        }
      })
      .catch((err) => {
        console.warn("Could not fetch templates from backend:", err);
      });
  }, [isOpen]);

  const handleSelectTemplate = (template: Template) => {
    setSelectedTemplateId(template.id);
    setEnvName(template.name);
    setEnvId(template.id === "template_gridworld" ? "CustomGridWorld-v0" : template.id === "template_trading" ? "CustomTrading-v0" : "WindyPendulum-v0");
    setCode(template.code);
    setValidationResult(null);
    setValidationError(null);
  };

  const handleValidate = async (): Promise<PluginInfo | null> => {
    if (!code.trim()) {
      setValidationError("Please paste or write your Gymnasium environment Python code.");
      return null;
    }

    setIsValidating(true);
    setValidationError(null);
    setValidationResult(null);

    try {
      const res = await fetch(`${API_BASE}/environments/plugin`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code,
          env_id: envId.trim() || undefined,
          env_name: envName.trim() || undefined,
          max_episode_steps: Number(maxSteps) || 200,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Server error (${res.status})`);
      }

      setValidationResult(data.plugin);
      toast({
        title: "Environment Compiled & Validated",
        description: `Registered ${data.plugin.name} (${data.plugin.id}) successfully!`,
      });
      return data.plugin;
    } catch (err: any) {
      setValidationError(err.message || "Failed to validate environment plugin.");
      toast({
        title: "Plugin Validation Failed",
        description: err.message,
        variant: "destructive",
      });
      return null;
    } finally {
      setIsValidating(false);
    }
  };

  const handleLoadIntoStudio = async () => {
    let plugin = validationResult;
    if (!plugin) {
      plugin = await handleValidate();
      if (!plugin) return;
    }

    // Update Training Context
    selectEnvironment(plugin.id);

    // Auto-select a compatible algorithm
    if (plugin.compatible_algorithms && plugin.compatible_algorithms.length > 0) {
      const preferred = plugin.action_space_type === "continuous" ? "PPO" : "DQN";
      const match = plugin.compatible_algorithms.find((a) => a === preferred) || plugin.compatible_algorithms[0];
      selectAlgorithm(match);
    }

    toast({
      title: "Plugin Loaded into Experimenter",
      description: `Active environment set to ${plugin.name}. Ready to train!`,
    });

    setOpen(false);
    onLoaded?.(plugin);
    navigate("/dashboard");
  };

  const handlePasteFromClipboard = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setCode(text);
        setValidationResult(null);
        setValidationError(null);
        toast({ title: "Pasted from Clipboard", description: "Code inserted into editor." });
      }
    } catch (_) {
      toast({ title: "Clipboard error", description: "Could not read clipboard. Please paste manually into the editor.", variant: "destructive" });
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={setOpen}>
      {trigger && <DialogTrigger asChild>{trigger}</DialogTrigger>}
      <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto p-6 bg-card border-border/80 shadow-2xl">
        <DialogHeader>
          <div className="flex items-center gap-2.5">
            <span className="grid size-9 place-items-center rounded-xl bg-primary/10 text-primary border border-primary/20 shadow-inner">
              <Sparkles className="size-5" />
            </span>
            <div>
              <DialogTitle className="text-xl font-heading font-semibold tracking-tight">
                Paste & Play Environment Plugin
              </DialogTitle>
              <DialogDescription className="text-xs text-muted-foreground mt-0.5">
                Paste any Gymnasium environment code snippet to compile, auto-introspect spaces, run simulated dry runs, and train immediately.
              </DialogDescription>
            </div>
          </div>
        </DialogHeader>

        {/* Starter Templates Bar */}
        {templates.length > 0 && (
          <div className="space-y-1.5 mt-2">
            <div className="flex items-center justify-between">
              <Label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Starter Presets & Templates
              </Label>
              <Button
                variant="ghost"
                size="sm"
                className="h-6 text-xs text-muted-foreground hover:text-foreground gap-1"
                onClick={handlePasteFromClipboard}
              >
                <ClipboardPaste className="size-3" />
                Paste from Clipboard
              </Button>
            </div>
            <div className="flex flex-wrap gap-2">
              {templates.map((tpl) => (
                <button
                  key={tpl.id}
                  type="button"
                  onClick={() => handleSelectTemplate(tpl)}
                  className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition-all ${
                    selectedTemplateId === tpl.id
                      ? "border-primary bg-primary/10 text-primary shadow-sm"
                      : "border-border/70 bg-muted/30 text-muted-foreground hover:border-border hover:bg-muted/60 hover:text-foreground"
                  }`}
                >
                  <Code2 className="size-3.5" />
                  <span>{tpl.name}</span>
                  <Badge variant="outline" className="text-[0.65rem] px-1 py-0 h-4 border-border/60">
                    {tpl.action_space}
                  </Badge>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Metadata Inputs */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-1">
          <div>
            <Label htmlFor="plugin-env-name" className="text-xs font-medium">Display Name</Label>
            <Input
              id="plugin-env-name"
              value={envName}
              onChange={(e) => setEnvName(e.target.value)}
              placeholder="e.g. Custom GridWorld"
              className="h-8 text-xs font-mono mt-1"
            />
          </div>
          <div>
            <Label htmlFor="plugin-env-id" className="text-xs font-medium">Gymnasium ID</Label>
            <Input
              id="plugin-env-id"
              value={envId}
              onChange={(e) => setEnvId(e.target.value)}
              placeholder="e.g. CustomGridWorld-v0"
              className="h-8 text-xs font-mono mt-1"
            />
          </div>
          <div>
            <Label htmlFor="plugin-max-steps" className="text-xs font-medium">Max Episode Steps</Label>
            <Input
              id="plugin-max-steps"
              type="number"
              value={maxSteps}
              onChange={(e) => setMaxSteps(parseInt(e.target.value) || 200)}
              className="h-8 text-xs font-mono mt-1"
            />
          </div>
        </div>

        {/* Code Area */}
        <div className="space-y-1.5 mt-2">
          <div className="flex items-center justify-between">
            <Label className="text-xs font-medium flex items-center gap-1.5">
              <Code2 className="size-3.5 text-primary" />
              Python Gymnasium Source Code
            </Label>
            <span className="text-[0.65rem] font-mono text-muted-foreground">
              {code.split("\n").length} lines · {new Blob([code]).size} bytes
            </span>
          </div>
          <div className="relative rounded-lg border border-border/80 bg-zinc-950/90 font-mono text-xs shadow-inner">
            <textarea
              value={code}
              onChange={(e) => {
                setCode(e.target.value);
                setValidationResult(null);
                setValidationError(null);
              }}
              rows={14}
              placeholder="# Paste your Gymnasium class here..."
              className="w-full resize-y bg-transparent p-3 text-zinc-100 font-mono text-xs leading-relaxed focus:outline-none focus:ring-1 focus:ring-primary/50 placeholder:text-zinc-600"
              spellCheck={false}
            />
          </div>
        </div>

        {/* Live Validation / Error Output Card */}
        {validationError && (
          <div className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive flex items-start gap-2.5 animate-in fade-in-50">
            <AlertCircle className="size-4 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-semibold">Compilation / Dry-Run Error</p>
              <p className="font-mono text-[0.7rem] whitespace-pre-wrap">{validationError}</p>
            </div>
          </div>
        )}

        {validationResult && (
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3.5 text-xs space-y-2.5 animate-in fade-in-50">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-emerald-400 font-semibold">
                <CheckCircle2 className="size-4" />
                <span>Verified & Registered Dynamically</span>
              </div>
              <Badge variant="outline" className="bg-emerald-500/10 text-emerald-400 border-emerald-500/30 text-[0.65rem]">
                Dry-Run Latency: {validationResult.validation_metrics.latency_ms} ms
              </Badge>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
              <div className="rounded-md border border-border/60 bg-card/60 p-2">
                <span className="text-[0.65rem] text-muted-foreground block">Action Space</span>
                <span className="font-mono font-medium text-foreground">{validationResult.action_space}</span>
              </div>
              <div className="rounded-md border border-border/60 bg-card/60 p-2">
                <span className="text-[0.65rem] text-muted-foreground block">Observation Space</span>
                <span className="font-mono font-medium text-foreground">{validationResult.observation_space}</span>
              </div>
              <div className="rounded-md border border-border/60 bg-card/60 p-2">
                <span className="text-[0.65rem] text-muted-foreground block">Render Mode</span>
                <span className="font-mono font-medium text-foreground">
                  {validationResult.validation_metrics.render_mode_rgb ? "rgb_array (Active)" : "None / Headless"}
                </span>
              </div>
              <div className="rounded-md border border-border/60 bg-card/60 p-2">
                <span className="text-[0.65rem] text-muted-foreground block">Compatible Algos</span>
                <div className="flex flex-wrap gap-1 mt-0.5">
                  {validationResult.compatible_algorithms.map((algo) => (
                    <Badge key={algo} variant="secondary" className="text-[0.6rem] px-1 py-0 h-3.5">
                      {algo}
                    </Badge>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Modal Actions Footer */}
        <div className="flex items-center justify-between pt-2 border-t border-border/60">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setCode("");
              setValidationResult(null);
              setValidationError(null);
            }}
            className="text-xs text-muted-foreground hover:text-foreground"
          >
            <RotateCcw className="size-3.5 mr-1" />
            Clear
          </Button>

          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={handleValidate}
              disabled={isValidating || !code.trim()}
              className="text-xs gap-1.5"
            >
              {isValidating ? <Loader2 className="size-3.5 animate-spin" /> : <Activity className="size-3.5" />}
              {isValidating ? "Validating..." : "Compile & Dry-Run"}
            </Button>

            <Button
              size="sm"
              onClick={handleLoadIntoStudio}
              disabled={isValidating || !code.trim()}
              className="text-xs font-semibold gap-1.5 shadow-md"
            >
              <Play className="size-3.5 fill-current" />
              Load into Training Studio
              <ArrowRight className="size-3.5 ml-0.5" />
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
