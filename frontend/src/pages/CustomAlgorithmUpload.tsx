import { useState } from "react";
import { ArrowRight, BrainCircuit, FileCode, Save, ShieldCheck, Trash2, Upload } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { InspectorPanel, PageHeader, SectionCard, ValidationSummary } from "@/components/studio";
import { useToast } from "@/hooks/use-toast";

const LOCAL_ALGORITHM_KEY = "rl-studio.local-algorithm";

export default function CustomAlgorithmUpload() {
  const { toast } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [saved, setSaved] = useState(false);

  const validationIssues = [
    ...(!name.trim() ? ["Add a catalog name for this learner."] : []),
    ...(!file ? ["Choose one Python source file."] : file.name.endsWith(".py") ? [] : ["The source file must use the .py extension."]),
  ];

  const saveLocally = async () => {
    if (validationIssues.length > 0 || !file) {
      toast({ title: "Complete the algorithm draft first", description: validationIssues[0], variant: "destructive" });
      return;
    }

    try {
      sessionStorage.setItem(LOCAL_ALGORITHM_KEY, JSON.stringify({
        name: name.trim(),
        description: description.trim(),
        filename: file.name,
        source: await file.text(),
        savedAt: new Date().toISOString(),
      }));
      setSaved(true);
      toast({ title: "Saved locally", description: "The algorithm draft is stored in this browser session." });
    } catch {
      toast({ title: "Could not save the local draft", variant: "destructive" });
    }
  };

  return (
    <div className="studio-page">
      <PageHeader
        eyebrow="Build / Algorithm"
        title="Add a local algorithm"
        description="Inspect and retain a Python learner draft in this browser session before backend registration is available."
        actions={<Button asChild variant="outline"><Link to="/algorithms"><BrainCircuit /> Browse algorithms</Link></Button>}
      />

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <SectionCard title="Algorithm draft" description="Describe the learner and attach its Python implementation.">
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="algorithm-name">Catalog name</Label>
                <Input id="algorithm-name" value={name} onChange={(event) => { setName(event.target.value); setSaved(false); }} placeholder="Conservative Q-Learning" />
                <p className="text-xs text-muted-foreground">A concise name researchers can identify later.</p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="algorithm-file">Python source</Label>
                <Input id="algorithm-file" type="file" accept=".py,text/x-python" onChange={(event) => { setFile(event.target.files?.[0] ?? null); setSaved(false); }} />
                <p className="text-xs text-muted-foreground">One `.py` file; stored only for this browser session.</p>
              </div>
            </div>
            <div className="space-y-2">
              <Label htmlFor="algorithm-description">Research notes <span className="text-muted-foreground">(optional)</span></Label>
              <Textarea id="algorithm-description" value={description} onChange={(event) => { setDescription(event.target.value); setSaved(false); }} placeholder="State the algorithm family, intended action space, and key differences." className="min-h-28 resize-y" />
            </div>

            <div className="rounded-xl border border-dashed bg-muted/20 p-4">
              {file ? (
                <div className="flex items-center gap-3">
                  <span className="grid size-10 place-items-center rounded-lg bg-primary/10 text-primary"><FileCode className="size-5" /></span>
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-xs font-semibold">{file.name}</p>
                    <p className="mt-0.5 font-mono text-[0.62rem] text-muted-foreground">{(file.size / 1024).toFixed(1)} KB · not uploaded</p>
                  </div>
                  <Button variant="ghost" size="icon" onClick={() => { setFile(null); setSaved(false); }} aria-label="Remove file"><Trash2 className="size-4" /></Button>
                </div>
              ) : (
                <div className="flex items-center gap-3 text-sm text-muted-foreground">
                  <span className="grid size-10 place-items-center rounded-lg border bg-card"><Upload className="size-4" /></span>
                  Choose Python source above to begin validation.
                </div>
              )}
            </div>
          </div>
        </SectionCard>

        <div className="space-y-4">
          <InspectorPanel title="Draft validation" description="Persistent checks keep local state and backend capability separate.">
            <ValidationSummary
              state={saved ? "valid" : validationIssues.length ? "idle" : "warning"}
              title={saved ? "Draft saved in this session" : validationIssues.length ? "Draft is incomplete" : "Ready to save locally"}
              issues={saved
                ? ["The source remains local to this browser session."]
                : validationIssues.length
                  ? validationIssues
                  : ["Syntax, interface, and compatibility validation require backend support.", "Saving does not add this learner to the algorithm catalog."]}
            />
            <Button className="mt-4 w-full" onClick={saveLocally} disabled={validationIssues.length > 0}>
              <Save /> Save local draft
            </Button>
          </InspectorPanel>

          <InspectorPanel title="Registration pipeline" description="These checks will run when algorithm registration is supported.">
            <div className="space-y-3 text-xs">
              <div className="flex items-center gap-2.5"><FileCode className="size-4 text-primary" /><span>Inspect class and configuration metadata</span></div>
              <div className="flex items-center gap-2.5"><ShieldCheck className="size-4 text-success" /><span>Validate interfaces and allowed imports</span></div>
              <div className="flex items-center gap-2.5"><BrainCircuit className="size-4 text-info" /><span>Check environment action-space compatibility</span></div>
            </div>
            <Button variant="outline" className="mt-4 w-full" disabled>Register algorithm <ArrowRight /></Button>
          </InspectorPanel>
        </div>
      </div>
    </div>
  );
}
