import { useNavigate } from "react-router-dom";
import { ArrowLeft, Gamepad2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export default function Playground() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b bg-card/50">
        <div className="container mx-auto px-4 py-4">
          <Button variant="ghost" onClick={() => navigate("/dashboard")} className="gap-2">
            <ArrowLeft className="h-4 w-4" /> Back to dashboard
          </Button>
        </div>
      </header>
      <main className="container mx-auto max-w-3xl px-4 py-16">
        <div className="text-center">
          <Gamepad2 className="mx-auto h-10 w-10 text-primary" />
          <h1 className="mt-4 text-4xl font-bold">Agent Playground</h1>
          <p className="mt-3 text-lg text-muted-foreground">Run and inspect agents trained in your own experiments.</p>
        </div>
        <Card className="mt-10">
          <CardHeader>
            <CardTitle>Use a trained agent</CardTitle>
            <CardDescription>Open an experiment to work with real training output. Pretrained sample agents and community challenges are not included.</CardDescription>
          </CardHeader>
          <CardContent>
            <Button onClick={() => navigate("/past-experiments")}>View past experiments</Button>
          </CardContent>
        </Card>
      </main>
    </div>
  );
}
