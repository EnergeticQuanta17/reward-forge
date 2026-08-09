import { useState } from "react";
import { ArrowRight, FileArchive, FileCode, FolderOpen, Gamepad2, ShieldCheck, Upload } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { InspectorPanel, PageHeader, SectionCard, ValidationSummary } from "@/components/studio";

export default function EnvironmentCustomization() {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const unsupportedFiles = selectedFiles.filter((file) => !file.name.endsWith(".py") && !file.name.endsWith(".zip") && !file.name.endsWith(".tar.gz"));

  return (
    <div className="studio-page">
      <PageHeader
        eyebrow="Build / Environment"
        title="Customize an environment"
        description="Prepare local Gymnasium source or an environment package for your experiment workspace."
        actions={<Button asChild variant="outline"><Link to="/environments"><Gamepad2 /> Browse catalog</Link></Button>}
      />

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <SectionCard title="Local environment files" description="Select Python source or a packaged environment from this machine.">
          <label className="group flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/20 px-6 py-10 text-center transition-colors hover:border-primary/35 hover:bg-primary/[0.025]">
            <span className="grid size-12 place-items-center rounded-xl border bg-card text-primary shadow-sm transition-transform group-hover:-translate-y-0.5">
              <Upload className="size-5" />
            </span>
            <span className="mt-4 font-heading text-base font-semibold">Choose environment files</span>
            <span className="mt-1 max-w-sm text-sm leading-6 text-muted-foreground">Python modules, ZIP packages, or compressed TAR archives. Files remain on this device.</span>
            <span className="mt-4 rounded-md bg-muted px-2 py-1 font-mono text-[0.65rem] text-muted-foreground">.py · .zip · .tar.gz</span>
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
              title={selectedFiles.length === 0 ? "Waiting for files" : unsupportedFiles.length ? "Unsupported files selected" : "Ready for backend validation"}
              issues={selectedFiles.length === 0
                ? ["Choose at least one environment file."]
                : unsupportedFiles.length
                  ? unsupportedFiles.map((file) => `${file.name} has an unsupported extension.`)
                  : ["Package execution and registration are not yet implemented by the backend.", "Your selection has not been uploaded or published."]}
            />
          </InspectorPanel>

          <InspectorPanel title="What happens next" description="The intended import path remains explicit while backend registration is unavailable.">
            <ol className="space-y-3">
              {[
                [FolderOpen, "Inspect", "Read package metadata and entry points."],
                [ShieldCheck, "Validate", "Check Gymnasium compatibility and safety."],
                [Gamepad2, "Add to catalog", "Make the environment selectable for a run."],
              ].map(([Icon, title, description], index) => {
                const StepIcon = Icon as typeof FolderOpen;
                return (
                  <li key={title as string} className="flex gap-3">
                    <span className="grid size-7 shrink-0 place-items-center rounded-md bg-muted text-muted-foreground"><StepIcon className="size-3.5" /></span>
                    <div><p className="text-xs font-medium">{index + 1}. {title as string}</p><p className="mt-0.5 text-xs leading-5 text-muted-foreground">{description as string}</p></div>
                  </li>
                );
              })}
            </ol>
            <Button className="mt-5 w-full" disabled>
              Continue to validation <ArrowRight />
            </Button>
          </InspectorPanel>
        </div>
      </div>
    </div>
  );
}
