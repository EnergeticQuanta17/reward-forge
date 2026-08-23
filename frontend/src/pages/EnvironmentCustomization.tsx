import { useState, useEffect } from "react";
import {
  ArrowRight,
  Code2,
  FileArchive,
  FileCode,
  FolderOpen,
  Gamepad2,
  Play,
  ShieldCheck,
  Sparkles,
  Upload,
  Activity,
  CheckCircle2,
  AlertCircle,
  Loader2,
  RotateCcw,
} from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  EnvironmentPluginModal,
  InspectorPanel,
  PageHeader,
  SectionCard,
  ValidationSummary,
} from "@/components/studio";
import { useToast } from "@/hooks/use-toast";
import { useTrainingState } from "@/context/TrainingContext";
import { API_BASE } from "@/lib/backend";

export default function EnvironmentCustomization() {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { selectEnvironment, selectAlgorithm } = useTrainingState();

  const [activeTab, setActiveTab] = useState<"paste" | "upload">("paste");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const unsupportedFiles = selectedFiles.filter(
    (file) => !file.name.endsWith(".py") && !file.name.endsWith(".zip") && !file.name.endsWith(".tar.gz")
  );

  // Paste & Play State
  const [templates, setTemplates] = useState<any[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>("template_gridworld");
  const [envName, setEnvName] = useState<string>("Custom GridWorld Arena");
  const [envId, setEnvId] = useState<string>("CustomGridWorld-v0");
  const [maxSteps, setMaxSteps] = useState<number>(100);
  const [code, setCode] = useState<string>("");
  const [isValidating, setIsValidating] = useState<boolean>(false);
  const [validationResult, setValidationResult] = useState<any | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/environments/templates`)
      .then((res) => res.json())
      .then((data) => {
        if (data.templates && data.templates.length > 0) {
          setTemplates(data.templates);
          const initial = data.templates[0];
          setSelectedTemplateId(initial.id);
          setEnvName(initial.name);
          setEnvId("CustomGridWorld-v0");
          setCode(initial.code);
        }
      })
      .catch((err) => console.warn("Could not fetch templates:", err));
  }, []);

  const handleSelectTemplate = (tpl: any) => {
    setSelectedTemplateId(tpl.id);
    setEnvName(tpl.name);
    setEnvId(
      tpl.id === "template_gridworld"
        ? "CustomGridWorld-v0"
        : tpl.id === "template_trading"
        ? "CustomTrading-v0"
        : "WindyPendulum-v0"
    );
    setCode(tpl.code);
    setValidationResult(null);
    setValidationError(null);
  };

  const handleValidatePlugin = async () => {
    if (!code.trim()) {
      setValidationError("Please paste or write Gymnasium environment Python code.");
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
      if (!res.ok) throw new Error(data.detail || `Server error (${res.status})`);

      setValidationResult(data.plugin);
      toast({
        title: "Environment Compiled & Validated",
        description: `Registered ${data.plugin.name} (${data.plugin.id}) successfully!`,
      });
      return data.plugin;
    } catch (err: any) {
      setValidationError(err.message || "Failed to validate environment.");
      toast({
        title: "Validation Failed",
        description: err.message,
        variant: "destructive",
      });
      return null;
    } finally {
      setIsValidating(false);
    }
  };

  const handleLoadAndTrain = async () => {
    let plugin = validationResult;
    if (!plugin) {
      plugin = await handleValidatePlugin();
      if (!plugin) return;
    }

    selectEnvironment(plugin.id);
    if (plugin.compatible_algorithms && plugin.compatible_algorithms.length > 0) {
      const preferred = plugin.action_space_type === "continuous" ? "PPO" : "DQN";
      const match = plugin.compatible_algorithms.find((a: string) => a === preferred) || plugin.compatible_algorithms[0];
      selectAlgorithm(match);
    }

    toast({
      title: "Environment Loaded",
      description: `${plugin.name} is ready for training in the Studio!`,
    });
    navigate("/dashboard");
  };

  return (
    <div className="studio-page">
      <PageHeader
        eyebrow="Build / Environment"
        title="Customize an environment"
        description="Paste custom Gymnasium Python source or upload environment packages directly into your RL experiment workspace."
        actions={
          <div className="flex items-center gap-2">
            <EnvironmentPluginModal
              trigger={
                <Button className="gap-2 font-semibold shadow-sm">
                  <Sparkles className="size-4" /> Quick Paste Modal
                </Button>
              }
            />
            <Button asChild variant="outline">
              <Link to="/environments">
                <Gamepad2 className="size-4" /> Browse catalog
              </Link>
            </Button>
          </div>
        }
      />

      <Tabs value={activeTab} onValueChange={(v) => setActiveTab(v as any)} className="w-full">
        <TabsList className="grid w-full max-w-md grid-cols-2 mb-4">
          <TabsTrigger value="paste" className="gap-2 text-xs">
            <Code2 className="size-3.5" />
            Paste & Play Plugin
          </TabsTrigger>
          <TabsTrigger value="upload" className="gap-2 text-xs">
            <Upload className="size-3.5" />
            Upload File Archive
          </TabsTrigger>
        </TabsList>

        <TabsContent value="paste" className="mt-0">
          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
            <SectionCard
              title="Interactive Environment Plugin Editor"
              description="Paste any Gymnasium class definition. RL Studio will check safety, introspect observation/action spaces, and run a 5-step rollout test."
            >
              {/* Presets */}
              {templates.length > 0 && (
                <div className="space-y-1.5 mb-4">
                  <Label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                    Starter Presets
                  </Label>
                  <div className="flex flex-wrap gap-2">
                    {templates.map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => handleSelectTemplate(tpl)}
                        className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition-all ${
                          selectedTemplateId === tpl.id
                            ? "border-primary bg-primary/10 text-primary shadow-sm"
                            : "border-border/70 bg-muted/30 text-muted-foreground hover:border-border hover:text-foreground"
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

              {/* Meta fields */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-3">
                <div>
                  <Label htmlFor="cust-env-name" className="text-xs font-medium">Display Name</Label>
                  <Input
                    id="cust-env-name"
                    value={envName}
                    onChange={(e) => setEnvName(e.target.value)}
                    placeholder="e.g. Custom GridWorld"
                    className="h-8 text-xs font-mono mt-1"
                  />
                </div>
                <div>
                  <Label htmlFor="cust-env-id" className="text-xs font-medium">Gymnasium ID</Label>
                  <Input
                    id="cust-env-id"
                    value={envId}
                    onChange={(e) => setEnvId(e.target.value)}
                    placeholder="e.g. CustomGridWorld-v0"
                    className="h-8 text-xs font-mono mt-1"
                  />
                </div>
                <div>
                  <Label htmlFor="cust-max-steps" className="text-xs font-medium">Max Episode Steps</Label>
                  <Input
                    id="cust-max-steps"
                    type="number"
                    value={maxSteps}
                    onChange={(e) => setMaxSteps(parseInt(e.target.value) || 200)}
                    className="h-8 text-xs font-mono mt-1"
                  />
                </div>
              </div>

              {/* Code text area */}
              <div className="space-y-1.5">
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
                    rows={16}
                    placeholder="# Paste your Gymnasium class here..."
                    className="w-full resize-y bg-transparent p-3.5 text-zinc-100 font-mono text-xs leading-relaxed focus:outline-none focus:ring-1 focus:ring-primary/50 placeholder:text-zinc-600"
                    spellCheck={false}
                  />
                </div>
              </div>

              {/* Validation Result / Error */}
              {validationError && (
                <div className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 mt-3 text-xs text-destructive flex items-start gap-2.5">
                  <AlertCircle className="size-4 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <p className="font-semibold">Validation Error</p>
                    <p className="font-mono text-[0.7rem] whitespace-pre-wrap">{validationError}</p>
                  </div>
                </div>
              )}

              {validationResult && (
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3.5 mt-3 text-xs space-y-2.5 animate-in fade-in-50">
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
                        {validationResult.compatible_algorithms.map((algo: string) => (
                          <Badge key={algo} variant="secondary" className="text-[0.6rem] px-1 py-0 h-3.5">
                            {algo}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Actions Footer */}
              <div className="flex items-center justify-between pt-4 mt-4 border-t border-border/60">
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
                  Clear Code
                </Button>

                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={handleValidatePlugin}
                    disabled={isValidating || !code.trim()}
                    className="text-xs gap-1.5"
                  >
                    {isValidating ? <Loader2 className="size-3.5 animate-spin" /> : <Activity className="size-3.5" />}
                    {isValidating ? "Validating..." : "Compile & Dry-Run"}
                  </Button>

                  <Button
                    size="sm"
                    onClick={handleLoadAndTrain}
                    disabled={isValidating || !code.trim()}
                    className="text-xs font-semibold gap-1.5 shadow-md"
                  >
                    <Play className="size-3.5 fill-current" />
                    Load into Training Studio
                    <ArrowRight className="size-3.5 ml-0.5" />
                  </Button>
                </div>
              </div>
            </SectionCard>

            <div className="space-y-4">
              <InspectorPanel
                title="Dynamic Registration Status"
                description="Custom environments compile in an isolated sandbox and register with Gymnasium."
              >
                <ValidationSummary
                  state={validationResult ? "valid" : validationError ? "invalid" : "idle"}
                  title={validationResult ? "Ready for Training" : validationError ? "Validation Errors" : "Waiting for Code Compilation"}
                  issues={
                    validationResult
                      ? [
                          `Registered as ${validationResult.id}`,
                          `Action Space: ${validationResult.action_space}`,
                          `Observation Space: ${validationResult.observation_space}`,
                          `5-step dry run completed in ${validationResult.validation_metrics.latency_ms}ms`,
                        ]
                      : validationError
                      ? [validationError]
                      : ["Paste or select a template, then hit 'Compile & Dry-Run'."]
                  }
                />
              </InspectorPanel>

              <InspectorPanel title="How it Works" description="From raw Python code to live agent training.">
                <ol className="space-y-3">
                  {[
                    [Code2, "AST Safety Check", "Verifies class definition and ensures sandbox security."],
                    [Activity, "5-Step Dry Run", "Executes reset() and step() to inspect space shapes."],
                    [Play, "Hot-Reload Register", "Registers into Gymnasium and activates in the Studio."],
                  ].map(([Icon, title, description], index) => {
                    const StepIcon = Icon as typeof Code2;
                    return (
                      <li key={title as string} className="flex gap-3">
                        <span className="grid size-7 shrink-0 place-items-center rounded-md bg-muted text-muted-foreground">
                          <StepIcon className="size-3.5" />
                        </span>
                        <div>
                          <p className="text-xs font-medium">{index + 1}. {title as string}</p>
                          <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{description as string}</p>
                        </div>
                      </li>
                    );
                  })}
                </ol>
              </InspectorPanel>
            </div>
          </div>
        </TabsContent>

        <TabsContent value="upload" className="mt-0">
          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
            <SectionCard title="Local environment files" description="Select Python source or a packaged environment from this machine.">
              <label className="group flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/20 px-6 py-10 text-center transition-colors hover:border-primary/35 hover:bg-primary/[0.025]">
                <span className="grid size-12 place-items-center rounded-xl border bg-card text-primary shadow-sm transition-transform group-hover:-translate-y-0.5">
                  <Upload className="size-5" />
                </span>
                <span className="mt-4 font-heading text-base font-semibold">Choose environment files</span>
                <span className="mt-1 max-w-sm text-sm leading-6 text-muted-foreground">
                  Python modules, ZIP packages, or compressed TAR archives.
                </span>
                <span className="mt-4 rounded-md bg-muted px-2 py-1 font-mono text-[0.65rem] text-muted-foreground">
                  .py · .zip · .tar.gz
                </span>
                <Input
                  className="sr-only"
                  type="file"
                  multiple
                  accept=".py,.zip,.tar.gz"
                  onChange={(event) => setSelectedFiles(Array.from(event.target.files ?? []))}
                />
              </label>

              {selectedFiles.length > 0 && (
                <div className="mt-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium">Selected locally</p>
                    <Button variant="ghost" size="sm" onClick={() => setSelectedFiles([])}>Clear all</Button>
                  </div>
                  {selectedFiles.map((file) => (
                    <div key={`${file.name}-${file.lastModified}`} className="flex items-center gap-3 rounded-lg border bg-muted/20 p-3">
                      <span className="grid size-8 place-items-center rounded-md bg-primary/10 text-primary">
                        {file.name.endsWith(".py") ? <FileCode className="size-4" /> : <FileArchive className="size-4" />}
                      </span>
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-mono text-xs font-medium">{file.name}</p>
                        <p className="mt-0.5 font-mono text-[0.62rem] text-muted-foreground">{(file.size / 1024).toFixed(1)} KB · local only</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </SectionCard>

            <div className="space-y-4">
              <InspectorPanel title="Preparation status" description="RL Studio checks the local selection before it can become an experiment resource.">
                <ValidationSummary
                  state={selectedFiles.length === 0 ? "idle" : unsupportedFiles.length ? "invalid" : "warning"}
                  title={selectedFiles.length === 0 ? "Waiting for files" : unsupportedFiles.length ? "Unsupported files selected" : "Files selected"}
                  issues={
                    selectedFiles.length === 0
                      ? ["Choose at least one environment file."]
                      : unsupportedFiles.length
                      ? unsupportedFiles.map((file) => `${file.name} has an unsupported extension.`)
                      : ["Tip: Switch to the 'Paste & Play Plugin' tab to test and train immediately."]
                  }
                />
              </InspectorPanel>
            </div>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
}
