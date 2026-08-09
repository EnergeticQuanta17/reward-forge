import { useNavigate } from "react-router-dom";
import { ArrowLeft, Gamepad2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader, StatusBadge } from "@/components/studio";

export default function Playground() {
  const navigate = useNavigate();

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Compete / Sandbox"
        title="Agent playground"
        description="Stress-test agents trained in your own experiments against controlled environment changes."
        meta={<StatusBadge status="draft" label="Local experiments only" />}
        actions={<Button variant="outline" onClick={() => navigate("/dashboard")}><ArrowLeft /> Training Studio</Button>}
      />
      <main className="mx-auto w-full max-w-4xl">
        <Card className="overflow-hidden">
          <CardHeader>
            <div className="mb-2 flex h-11 w-11 items-center justify-center rounded-lg border border-primary/20 bg-primary/10"><Gamepad2 className="h-5 w-5 text-primary" /></div>
            <CardTitle>Start from a trained run</CardTitle>
            <CardDescription>Open an experiment to work with real training output. Pretrained sample agents and community challenges are intentionally not included.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-wrap items-center gap-3 border-t bg-muted/20 py-4">
            <Button onClick={() => navigate("/past-experiments")}>View past experiments</Button>
            <span className="text-xs text-muted-foreground">Choose a completed experiment, then open its sandbox.</span>
          </CardContent>
        </Card>
      </main>
    </div>
  );
}
