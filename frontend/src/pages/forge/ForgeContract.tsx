import { useState, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import {
  Sparkles,
  Play,
  ArrowLeft,
  AlertTriangle,
  Info,
  CheckCircle2,
  Trash2,
  Plus,
  Scale,
  Target,
  Edit2,
  HelpCircle,
} from "lucide-react";
import { PageHeader, StatusBadge } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import {
  ForgeRecord,
  GoalContractDraft,
  RewardCandidateDraft,
  RewardTerm,
  usePatchContract,
  useStartForge,
} from "./forge-data";
import envRefData from "@/config/environment-reference.json";

import { WaitingForAgentCard } from "./WaitingForAgentCard";

export default function ForgeContract({
  forge,
  onContractUpdated,
}: {
  forge: ForgeRecord;
  onContractUpdated?: () => void;
}) {
  const navigate = useNavigate();
  const contract = forge.contract;
  const patchMutation = usePatchContract(forge.id);
  const startMutation = useStartForge(forge.id);

  const [candidates, setCandidates] = useState<RewardCandidateDraft[]>(
    contract?.candidates || []
  );
  const [fitness, setFitness] = useState(contract?.fitness);
  const [editingFitness, setEditingFitness] = useState(false);
  const [customTermCandIdx, setCustomTermCandIdx] = useState<number | null>(null);
  const [newTermName, setNewTermName] = useState("");
  const [newTermExpr, setNewTermExpr] = useState("");
  const [newTermWeight, setNewTermWeight] = useState("1.0");
  const [newTermIntent, setNewTermIntent] = useState("");

  const envCatalog = (envRefData as Record<string, { observation?: { variables?: Array<{ name: string }> } }>)[forge.environment_id];
  const obsVariables = envCatalog?.observation?.variables || [];

  const fitnessWarning = useMemo(() => {
    if (!fitness?.per_step_expression) return null;
    const g = forge.goal.toLowerCase();
    const f = fitness.per_step_expression.toLowerCase();
    if ((g.includes("center") || g.includes("middle") || g.includes("track")) && f.trim() === "1.0") {
      return "Goal emphasizes centering, but fitness formula is 1.0 (constant step reward / survival time). The policy may learn to balance anywhere rather than stay centered.";
    }
    if ((g.includes("fast") || g.includes("velocity") || g.includes("speed")) && !f.includes("vel") && !f.includes("obs[1]") && !f.includes("obs[3]")) {
      return "Goal mentions velocity/speed, but fitness expression does not reference velocity state variables.";
    }
    return null;
  }, [forge.goal, fitness?.per_step_expression]);

  const preStartEstimate = useMemo(() => {
    const isMujoco = forge.environment_id.includes("Hopper") || forge.environment_id.includes("HalfCheetah");
    const gens = forge.preset === "thorough" ? 4 : forge.preset === "standard" ? 3 : 2;
    const valSeeds = forge.preset === "quick" ? 3 : 5;
    const totalRuns = candidates.length * gens + valSeeds;

    let timeEst = "≈ 2–3 min";
    if (forge.preset === "standard") timeEst = isMujoco ? "≈ 15–20 min" : "≈ 5–7 min";
    else if (forge.preset === "thorough") timeEst = isMujoco ? "≈ 35–50 min" : "≈ 12–15 min";
    else timeEst = isMujoco ? "≈ 6–8 min" : "≈ 2–3 min";

    const isFake = forge.llm_provider === "fake";
    const llmCost = isFake
      ? "$0.00 (offline)"
      : forge.preset === "thorough"
      ? "≈ $0.85 approx. LLM"
      : forge.preset === "standard"
      ? "≈ $0.35 approx. LLM"
      : "≈ $0.15 approx. LLM";

    return `≈ ${totalRuns} training runs · ${timeEst} on 3 workers · ${llmCost}`;
  }, [forge.preset, forge.environment_id, candidates.length, forge.llm_provider]);

  if (!contract || forge.status === "drafting") {
    return (
      <div className="studio-page space-y-6">
        <PageHeader
          eyebrow="Initial Goal Framing & DSL Contract"
          title="Goal Contract Drafting"
          description="Your external AI agent is formulating mathematical reward functions to accomplish your goal."
        />
        <WaitingForAgentCard forge={forge} context="contract" />
      </div>
    );
  }

  const handleWeightChange = (candIdx: number, termIdx: number, val: string) => {
    const num = parseFloat(val);
    if (isNaN(num)) return;
    const next = [...candidates];
    next[candIdx].terms[termIdx].weight = num;
    setCandidates(next);
  };

  const handleDeleteTerm = (candIdx: number, termIdx: number) => {
    const next = [...candidates];
    next[candIdx].terms.splice(termIdx, 1);
    setCandidates(next);
  };

  const handleAddTerm = (candIdx: number) => {
    if (!newTermName.trim() || !newTermExpr.trim()) return;
    const next = [...candidates];
    next[candIdx].terms.push({
      name: newTermName.trim(),
      expression: newTermExpr.trim(),
      weight: parseFloat(newTermWeight) || 1.0,
      intent: newTermIntent.trim() || undefined,
    });
    setCandidates(next);
    setCustomTermCandIdx(null);
    setNewTermName("");
    setNewTermExpr("");
    setNewTermWeight("1.0");
    setNewTermIntent("");
  };

  const handleSaveAndStart = async () => {
    try {
      await patchMutation.mutateAsync({
        candidates,
        fitness,
      });
      await startMutation.mutateAsync();
      if (onContractUpdated) onContractUpdated();
    } catch (err) {
      console.error("Failed to start forge:", err);
    }
  };

  const formatFormulaPretty = (expr: string) => {
    let pretty = expr;
    pretty = pretty.replace(/obs\[(\d+)\]/g, (match, idx) => {
      const varIdx = parseInt(idx, 10);
      if (obsVariables[varIdx]?.name) {
        return obsVariables[varIdx].name;
      }
      return match;
    });
    pretty = pretty.replace(/abs\(([^)]+)\)/g, "|$1|");
    return pretty;
  };

  const getObsTooltip = (expr: string) => {
    const match = expr.match(/obs\[(\d+)\]/);
    if (match && obsVariables[parseInt(match[1])]) {
      return obsVariables[parseInt(match[1])].name;
    }
    return null;
  };

  return (
    <div className="studio-page space-y-8">
      <PageHeader
        eyebrow="Review Goal Contract & Reward Candidates"
        title="Contract Approval"
        description={`Forge designed a formal fitness metric and ${candidates.length} candidate reward strategies for "${forge.goal}". Review and refine the contract before training.`}
        actions={
          <div className="flex flex-col sm:flex-row items-end sm:items-center gap-3">
            <span className="font-mono text-[0.7rem] text-muted-foreground hidden md:inline-block">
              {preStartEstimate}
            </span>
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => navigate("/forge")}
                disabled={startMutation.isPending}
              >
                <ArrowLeft className="size-4" /> Re-draft
              </Button>
              <Button
                size="sm"
                onClick={handleSaveAndStart}
                disabled={startMutation.isPending || candidates.length === 0}
              >
                {startMutation.isPending ? (
                  <>
                    <Sparkles className="size-4 animate-spin" /> Starting Forge…
                  </>
                ) : (
                  <>
                    <Play className="size-4 fill-current" /> Start Forge Run
                  </>
                )}
              </Button>
            </div>
          </div>
        }
      />

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Left Column: Interpretation, Ambiguities & Fitness Spec */}
        <div className="space-y-6">
          {/* Interpretation Card */}
          <section className="rounded-xl border border-border bg-card p-5 space-y-3">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="size-4 text-emerald-400" />
              <h3 className="font-heading text-sm font-semibold">Goal Interpretation</h3>
            </div>
            <p className="text-xs leading-relaxed text-muted-foreground">
              {contract.interpretation}
            </p>
          </section>

          {/* Ambiguities Card */}
          {contract.ambiguities && contract.ambiguities.length > 0 && (
            <section className="rounded-xl border border-border bg-card p-5 space-y-3">
              <div className="flex items-center gap-2 text-amber-400">
                <AlertTriangle className="size-4" />
                <h3 className="font-heading text-sm font-semibold text-foreground">
                  Identified Ambiguities
                </h3>
              </div>
              <ul className="space-y-2 text-xs text-muted-foreground">
                {contract.ambiguities.map((a, i) => (
                  <li key={i} className="flex items-start gap-2 rounded-lg bg-accent/40 p-2.5">
                    <span className="font-mono text-primary">•</span>
                    <span>{a}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {/* Fitness Metric Specification */}
          <section className="rounded-xl border border-primary/30 bg-primary/5 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-primary">
                <Target className="size-4" />
                <h3 className="font-heading text-sm font-semibold text-foreground">
                  Evaluation Metric (Fitness)
                </h3>
              </div>
              <Badge variant="outline" className="font-mono text-[0.65rem] uppercase">
                Fixed Target
              </Badge>
            </div>

            <p className="text-xs text-muted-foreground">
              {fitness?.description || "Primary fitness metric evaluated deterministically across multi-seed rollouts."}
            </p>

            {fitnessWarning && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-xs text-amber-200 flex items-start gap-2">
                <AlertTriangle className="size-4 shrink-0 text-amber-400 mt-0.5" />
                <span className="leading-relaxed">{fitnessWarning}</span>
              </div>
            )}

            <div className="rounded-lg bg-card/90 border border-border/80 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Per-step Formula</span>
                <span className="font-mono text-[0.65rem] uppercase text-primary">
                  {fitness?.aggregate} ({fitness?.direction})
                </span>
              </div>
              <code className="block rounded bg-muted/60 p-2 font-mono text-xs text-foreground overflow-x-auto">
                {fitness?.per_step_expression}
              </code>
            </div>

            <div className="flex items-center justify-between text-xs pt-1 border-t border-border/40 text-muted-foreground font-mono">
              <span>Random Policy Baseline</span>
              <span className="font-semibold text-foreground">
                {fitness?.baseline_random_estimate != null
                  ? fitness.baseline_random_estimate.toFixed(2)
                  : forge.environment_id.includes("CartPole")
                  ? "≈ 9.50 (est)"
                  : "—"}
              </span>
            </div>
          </section>
        </div>

        {/* Right Column: Candidate Reward Functions */}
        <div className="lg:col-span-2 space-y-5">
          <div className="flex items-center justify-between">
            <h3 className="font-heading text-base font-semibold">
              Candidate Reward Functions ({candidates.length})
            </h3>
            <span className="text-xs text-muted-foreground">
              Trained concurrently on worker nodes
            </span>
          </div>

          <div className="space-y-4">
            {candidates.map((cand, candIdx) => (
              <div
                key={candIdx}
                className="rounded-xl border border-border bg-card p-5 space-y-4 shadow-sm"
              >
                <div className="flex items-start justify-between gap-4">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm">{cand.label}</span>
                      <Badge
                        variant="secondary"
                        className={
                          cand.base_reward_mode === "replace"
                            ? "bg-purple-500/10 text-purple-400 border-purple-500/20"
                            : "bg-blue-500/10 text-blue-400 border-blue-500/20"
                        }
                      >
                        {cand.base_reward_mode === "replace" ? "Pure replace" : "Shaping add"}
                      </Badge>
                    </div>
                    <p className="text-xs text-muted-foreground leading-relaxed">
                      {cand.strategy}
                    </p>
                  </div>
                </div>

                {/* Terms Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-border/60 text-muted-foreground text-[0.68rem] uppercase font-mono">
                        <th className="pb-2 font-medium">Term</th>
                        <th className="pb-2 font-medium w-24">Weight</th>
                        <th className="pb-2 font-medium">Formula</th>
                        <th className="pb-2 font-medium">Intent</th>
                        <th className="pb-2 text-right"></th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border/40">
                      {cand.terms.map((term, termIdx) => {
                        const obsTip = getObsTooltip(term.expression);
                        return (
                          <tr key={termIdx} className="group hover:bg-accent/30">
                            <td className="py-2.5 font-mono font-medium text-foreground">
                              {term.name}
                            </td>
                            <td className="py-2.5">
                              <Input
                                type="number"
                                step="0.1"
                                value={term.weight}
                                onChange={(e) =>
                                  handleWeightChange(candIdx, termIdx, e.target.value)
                                }
                                className="h-7 w-20 text-xs font-mono"
                              />
                            </td>
                            <td className="py-2.5 font-mono text-[0.75rem] text-primary">
                              <span
                                title={`Raw formula: ${term.expression}${obsTip ? ` (${obsTip})` : ""}`}
                                className="cursor-help underline decoration-dotted"
                              >
                                {formatFormulaPretty(term.expression)}
                              </span>
                            </td>
                            <td className="py-2.5 text-muted-foreground text-xs">
                              {term.intent || "—"}
                            </td>
                            <td className="py-2.5 text-right">
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => handleDeleteTerm(candIdx, termIdx)}
                                className="h-6 w-6 p-0 text-muted-foreground hover:text-destructive"
                              >
                                <Trash2 className="size-3.5" />
                              </Button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Add Term Form / Trigger */}
                {customTermCandIdx === candIdx ? (
                  <div className="rounded-lg border border-border/80 bg-accent/30 p-3 space-y-3">
                    <span className="text-xs font-semibold">Add Reward Term</span>
                    <div className="grid gap-2 sm:grid-cols-3">
                      <Input
                        placeholder="Term Name (e.g. speed_bonus)"
                        value={newTermName}
                        onChange={(e) => setNewTermName(e.target.value)}
                        className="h-8 text-xs font-mono"
                      />
                      <Input
                        placeholder="Expression (e.g. obs[1] * 2.0)"
                        value={newTermExpr}
                        onChange={(e) => setNewTermExpr(e.target.value)}
                        className="h-8 text-xs font-mono"
                      />
                      <Input
                        placeholder="Weight (e.g. 1.0)"
                        type="number"
                        value={newTermWeight}
                        onChange={(e) => setNewTermWeight(e.target.value)}
                        className="h-8 text-xs font-mono"
                      />
                    </div>
                    <Input
                      placeholder="Intent explanation (optional)"
                      value={newTermIntent}
                      onChange={(e) => setNewTermIntent(e.target.value)}
                      className="h-8 text-xs"
                    />
                    <div className="flex justify-end gap-2 pt-1">
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setCustomTermCandIdx(null)}
                      >
                        Cancel
                      </Button>
                      <Button size="sm" onClick={() => handleAddTerm(candIdx)}>
                        Add Term
                      </Button>
                    </div>
                  </div>
                ) : (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setCustomTermCandIdx(candIdx)}
                    className="text-xs"
                  >
                    <Plus className="size-3.5" /> Add Term
                  </Button>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
