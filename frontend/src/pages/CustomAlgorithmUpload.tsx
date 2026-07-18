import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, FileCode, Save, Trash2, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { useToast } from "@/hooks/use-toast";

const LOCAL_ALGORITHM_KEY = "rl-studio.local-algorithm";

export default function CustomAlgorithmUpload() {
  const navigate = useNavigate();
  const { toast } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");

  const saveLocally = async () => {
    if (!file || !name.trim()) {
      toast({ title: "Add a name and Python file first", variant: "destructive" });
      return;
    }

    if (!file.name.endsWith(".py")) {
      toast({ title: "Choose a Python file", description: "Local algorithm drafts currently accept .py files only.", variant: "destructive" });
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
      toast({ title: "Saved locally", description: "The algorithm draft is stored in this browser session." });
    } catch {
      toast({ title: "Could not save the local draft", variant: "destructive" });
    }
  };

  return (
    <div className="min-h-screen bg-background p-6">
      <div className="mx-auto max-w-3xl">
        <Button variant="outline" size="sm" onClick={() => navigate("/algorithms")}>
          <ArrowLeft className="mr-2 h-4 w-4" /> Back to algorithms
        </Button>
        <div className="mt-8 mb-6">
          <h1 className="text-3xl font-bold">Add a local algorithm</h1>
          <p className="mt-2 text-muted-foreground">Keep a Python algorithm draft in this browser session. It is not published or shared.</p>
        </div>
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Upload className="h-5 w-5" /> Python algorithm</CardTitle>
            <CardDescription>No simulated validation, public profiles, licenses, or community publishing are shown here.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="space-y-2">
              <Label htmlFor="algorithm-name">Name</Label>
              <Input id="algorithm-name" value={name} onChange={(event) => setName(event.target.value)} placeholder="My algorithm" />
            </div>
            <div className="space-y-2">
              <Label htmlFor="algorithm-description">Description (optional)</Label>
              <Textarea id="algorithm-description" value={description} onChange={(event) => setDescription(event.target.value)} placeholder="What this algorithm does" />
            </div>
            <div className="space-y-2">
              <Label htmlFor="algorithm-file">Python source</Label>
              <Input id="algorithm-file" type="file" accept=".py,text/x-python" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
            </div>
            {file && <div className="flex items-center justify-between rounded-lg border p-3"><span className="flex items-center gap-2 text-sm"><FileCode className="h-4 w-4" />{file.name}</span><Button variant="ghost" size="icon" onClick={() => setFile(null)} aria-label="Remove file"><Trash2 className="h-4 w-4" /></Button></div>}
            <Button onClick={saveLocally}><Save className="mr-2 h-4 w-4" /> Save local draft</Button>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
