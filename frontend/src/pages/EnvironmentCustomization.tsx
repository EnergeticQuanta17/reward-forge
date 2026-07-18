import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, FileCode, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

export default function EnvironmentCustomization() {
  const navigate = useNavigate();
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);

  return (
    <div className="min-h-screen bg-background p-6">
      <div className="mx-auto max-w-3xl">
        <Button variant="outline" size="sm" onClick={() => navigate("/environments")}>
          <ArrowLeft className="mr-2 h-4 w-4" />
          Back to environments
        </Button>

        <div className="mt-8 mb-6">
          <h1 className="text-3xl font-bold">Environment customization</h1>
          <p className="mt-2 text-muted-foreground">
            Select local environment source files to prepare them for your own workflow.
          </p>
        </div>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Upload className="h-5 w-5" /> Add local files</CardTitle>
            <CardDescription>
              This workspace does not currently publish or list community environments.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <Input
              type="file"
              multiple
              accept=".py,.zip,.tar.gz"
              onChange={(event) => setSelectedFiles(Array.from(event.target.files ?? []))}
            />
            {selectedFiles.length > 0 && (
              <div className="space-y-2 rounded-lg border p-4">
                <p className="text-sm font-medium">Selected locally</p>
                {selectedFiles.map((file) => (
                  <div key={`${file.name}-${file.lastModified}`} className="flex items-center gap-2 text-sm text-muted-foreground">
                    <FileCode className="h-4 w-4" />
                    {file.name}
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
