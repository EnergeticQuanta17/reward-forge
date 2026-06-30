import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Checkbox } from "@/components/ui/checkbox";
import { Badge } from "@/components/ui/badge";
import { PlaygroundControls } from "@/components/PlaygroundControls";
import { EnvironmentConfiguration } from "@/types/playground";
import { ArrowLeft, Save, Eye, Rocket } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { Separator } from "@/components/ui/separator";

const defaultConfig: EnvironmentConfiguration = {
  baseEnvironmentXML: "",
  physics: {
    gravity: -9.81,
    friction: 1.0,
    wind: { x: 0, y: 0, z: 0 },
    simulationSpeed: 1.0
  },
  perturbations: {
    randomForce: {
      enabled: false,
      frequency: 5,
      magnitude: 20,
      direction: 'random'
    },
    sensorNoise: {
      enabled: false,
      level: 10,
      type: 'gaussian'
    }
  },
  obstacles: [],
  terrain: {
    mode: 'flat'
  }
};

export default function ChallengeBuilder() {
  const navigate = useNavigate();
  
  const [challengeName, setChallengeName] = useState("");
  const [description, setDescription] = useState("");
  const [baseEnvironment, setBaseEnvironment] = useState("Humanoid-v4");
  const [difficulty, setDifficulty] = useState(3);
  const [config, setConfig] = useState<EnvironmentConfiguration>(defaultConfig);
  
  const [surviveSteps, setSurviveSteps] = useState(true);
  const [minSteps, setMinSteps] = useState(100);
  const [achieveReward, setAchieveReward] = useState(false);
  const [minReward, setMinReward] = useState(500);
  const [reachPosition, setReachPosition] = useState(false);
  const [targetX, setTargetX] = useState(5.0);

  const handleResetConfig = () => {
    setConfig(defaultConfig);
  };

  const handleSaveDraft = () => {
    console.log("Saving draft...");
    // Implement save functionality
  };

  const handlePreview = () => {
    console.log("Opening preview...");
    // Implement preview functionality
  };

  const handlePublish = () => {
    console.log("Publishing challenge...");
    // Implement publish functionality
    navigate("/playground");
  };

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Button
              variant="ghost"
              onClick={() => navigate("/playground")}
              className="gap-2"
            >
              <ArrowLeft className="h-4 w-4" />
              Back to Playground
            </Button>
            <div className="flex gap-2">
              <Button variant="outline" onClick={handleSaveDraft}>
                <Save className="h-4 w-4 mr-2" />
                Save as Draft
              </Button>
              <Button variant="outline" onClick={handlePreview}>
                <Eye className="h-4 w-4 mr-2" />
                Preview
              </Button>
              <Button onClick={handlePublish}>
                <Rocket className="h-4 w-4 mr-2" />
                Publish Challenge
              </Button>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-12">
        <div className="max-w-6xl mx-auto space-y-8">
          {/* Page Title */}
          <div>
            <h1 className="text-4xl font-bold mb-2">🎯 Create Challenge</h1>
            <p className="text-muted-foreground">
              Design a custom environment challenge and share it with the community
            </p>
          </div>

          {/* Step 1: Configure Environment */}
          <Card>
            <CardHeader>
              <CardTitle>Step 1: Configure Environment</CardTitle>
              <CardDescription>Set up basic challenge information</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="challenge-name">Challenge Name *</Label>
                  <Input
                    id="challenge-name"
                    placeholder="e.g., The Earthquake"
                    value={challengeName}
                    onChange={(e) => setChallengeName(e.target.value)}
                  />
                </div>

                <div className="space-y-2">
                  <Label htmlFor="base-env">Base Environment *</Label>
                  <Select value={baseEnvironment} onValueChange={setBaseEnvironment}>
                    <SelectTrigger id="base-env">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="Humanoid-v4">Humanoid-v4</SelectItem>
                      <SelectItem value="Walker2d-v4">Walker2d-v4</SelectItem>
                      <SelectItem value="Ant-v4">Ant-v4</SelectItem>
                      <SelectItem value="HalfCheetah-v4">HalfCheetah-v4</SelectItem>
                      <SelectItem value="Hopper-v4">Hopper-v4</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>

              <div className="space-y-2">
                <Label htmlFor="description">Description *</Label>
                <Textarea
                  id="description"
                  placeholder="Describe your challenge..."
                  rows={3}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </div>

              <div className="space-y-2">
                <Label>Difficulty</Label>
                <div className="flex items-center gap-2">
                  {[1, 2, 3, 4, 5].map((level) => (
                    <Button
                      key={level}
                      variant={difficulty === level ? "default" : "outline"}
                      size="sm"
                      onClick={() => setDifficulty(level)}
                    >
                      {"★".repeat(level)}{"☆".repeat(5 - level)}
                    </Button>
                  ))}
                  <Badge variant="secondary">
                    {difficulty === 1 && "Easy"}
                    {difficulty === 2 && "Medium"}
                    {difficulty === 3 && "Hard"}
                    {difficulty === 4 && "Very Hard"}
                    {difficulty === 5 && "Expert"}
                  </Badge>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Step 2: Set Modifications */}
          <Card>
            <CardHeader>
              <CardTitle>Step 2: Set Modifications</CardTitle>
              <CardDescription>Configure environment parameters</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex gap-6">
                <div className="w-[280px]">
                  <PlaygroundControls
                    config={config}
                    onConfigChange={setConfig}
                    onReset={handleResetConfig}
                  />
                </div>
                
                <Separator orientation="vertical" />
                
                <div className="flex-1 bg-gradient-to-br from-muted/50 to-muted/20 rounded-lg flex items-center justify-center min-h-[400px]">
                  <div className="text-center space-y-2">
                    <p className="text-muted-foreground">Environment Preview</p>
                    <p className="text-sm text-muted-foreground">
                      Visual preview will appear here
                    </p>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Step 3: Define Success Criteria */}
          <Card>
            <CardHeader>
              <CardTitle>Step 3: Define Success Criteria</CardTitle>
              <CardDescription>What must agents achieve to complete this challenge?</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-4">
                <div className="flex items-start gap-3">
                  <Checkbox
                    id="survive-steps"
                    checked={surviveSteps}
                    onCheckedChange={(checked) => setSurviveSteps(checked as boolean)}
                  />
                  <div className="flex-1 space-y-2">
                    <Label htmlFor="survive-steps" className="cursor-pointer">
                      Survive for a minimum number of steps
                    </Label>
                    {surviveSteps && (
                      <Input
                        type="number"
                        value={minSteps}
                        onChange={(e) => setMinSteps(parseInt(e.target.value))}
                        className="max-w-xs"
                        placeholder="100"
                      />
                    )}
                  </div>
                </div>

                <div className="flex items-start gap-3">
                  <Checkbox
                    id="achieve-reward"
                    checked={achieveReward}
                    onCheckedChange={(checked) => setAchieveReward(checked as boolean)}
                  />
                  <div className="flex-1 space-y-2">
                    <Label htmlFor="achieve-reward" className="cursor-pointer">
                      Achieve minimum reward
                    </Label>
                    {achieveReward && (
                      <Input
                        type="number"
                        value={minReward}
                        onChange={(e) => setMinReward(parseInt(e.target.value))}
                        className="max-w-xs"
                        placeholder="500"
                      />
                    )}
                  </div>
                </div>

                <div className="flex items-start gap-3">
                  <Checkbox
                    id="reach-position"
                    checked={reachPosition}
                    onCheckedChange={(checked) => setReachPosition(checked as boolean)}
                  />
                  <div className="flex-1 space-y-2">
                    <Label htmlFor="reach-position" className="cursor-pointer">
                      Reach target position
                    </Label>
                    {reachPosition && (
                      <div className="flex gap-2 max-w-md">
                        <div>
                          <Label className="text-xs">X</Label>
                          <Input
                            type="number"
                            value={targetX}
                            onChange={(e) => setTargetX(parseFloat(e.target.value))}
                            step="0.1"
                          />
                        </div>
                        <div>
                          <Label className="text-xs">Y</Label>
                          <Input type="number" defaultValue={0} step="0.1" />
                        </div>
                        <div>
                          <Label className="text-xs">Z</Label>
                          <Input type="number" defaultValue={0} step="0.1" />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Step 4: Preview & Test */}
          <Card>
            <CardHeader>
              <CardTitle>Step 4: Preview & Test</CardTitle>
              <CardDescription>Test your challenge before publishing</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="bg-muted/50 rounded-lg p-8 text-center">
                <p className="text-muted-foreground mb-4">
                  Mini viewport showing challenge preview will appear here
                </p>
                <Button variant="outline">
                  <Eye className="h-4 w-4 mr-2" />
                  Run Test Episode
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Action Buttons */}
          <div className="flex justify-between">
            <Button variant="ghost" onClick={() => navigate("/playground")}>
              <ArrowLeft className="h-4 w-4 mr-2" />
              Cancel
            </Button>
            <div className="flex gap-2">
              <Button variant="outline" onClick={handleSaveDraft}>
                <Save className="h-4 w-4 mr-2" />
                Save as Draft
              </Button>
              <Button onClick={handlePublish}>
                <Rocket className="h-4 w-4 mr-2" />
                Publish Challenge
              </Button>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
