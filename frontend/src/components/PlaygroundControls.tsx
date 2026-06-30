import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { EnvironmentConfiguration, Obstacle } from "@/types/playground";
import { Plus, Trash2, RotateCcw } from "lucide-react";
import { Badge } from "@/components/ui/badge";

interface PlaygroundControlsProps {
  config: EnvironmentConfiguration;
  onConfigChange: (config: EnvironmentConfiguration) => void;
  onReset: () => void;
}

export const PlaygroundControls = ({ config, onConfigChange, onReset }: PlaygroundControlsProps) => {
  const updatePhysics = (key: string, value: number) => {
    onConfigChange({
      ...config,
      physics: { ...config.physics, [key]: value }
    });
  };

  const updatePerturbation = (category: 'randomForce' | 'sensorNoise', key: string, value: any) => {
    onConfigChange({
      ...config,
      perturbations: {
        ...config.perturbations,
        [category]: {
          ...config.perturbations[category],
          [key]: value
        }
      }
    });
  };

  const addObstacle = (type: Obstacle['type']) => {
    const newObstacle: Obstacle = {
      id: `obstacle-${Date.now()}`,
      type,
      position: { x: 0, y: 1, z: 0 },
      size: type === 'box' ? { x: 1, y: 1, z: 1 } : undefined,
      radius: type === 'sphere' ? 0.5 : undefined,
      color: '#888888'
    };
    onConfigChange({
      ...config,
      obstacles: [...config.obstacles, newObstacle]
    });
  };

  const removeObstacle = (id: string) => {
    onConfigChange({
      ...config,
      obstacles: config.obstacles.filter(o => o.id !== id)
    });
  };

  return (
    <div className="space-y-4 w-[280px] h-full overflow-y-auto p-4">
      {/* Physics Parameters */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm flex items-center justify-between">
            🌍 Physics
            <Button variant="ghost" size="sm" onClick={onReset}>
              <RotateCcw className="h-3 w-3" />
            </Button>
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <Label className="text-xs">Gravity</Label>
              <span className="text-xs text-muted-foreground">{config.physics.gravity.toFixed(1)} m/s²</span>
            </div>
            <Slider
              value={[config.physics.gravity]}
              onValueChange={([value]) => updatePhysics('gravity', value)}
              min={-20}
              max={20}
              step={0.5}
            />
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <Label className="text-xs">Friction</Label>
              <span className="text-xs text-muted-foreground">{config.physics.friction.toFixed(2)}</span>
            </div>
            <Slider
              value={[config.physics.friction]}
              onValueChange={([value]) => updatePhysics('friction', value)}
              min={0}
              max={2}
              step={0.1}
            />
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <Label className="text-xs">Simulation Speed</Label>
              <span className="text-xs text-muted-foreground">{config.physics.simulationSpeed}x</span>
            </div>
            <Slider
              value={[config.physics.simulationSpeed]}
              onValueChange={([value]) => updatePhysics('simulationSpeed', value)}
              min={0.25}
              max={4}
              step={0.25}
            />
          </div>
        </CardContent>
      </Card>

      {/* Perturbations */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">⚡ Perturbations</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs">Random Force</Label>
              <Switch
                checked={config.perturbations.randomForce.enabled}
                onCheckedChange={(checked) => updatePerturbation('randomForce', 'enabled', checked)}
              />
            </div>
            {config.perturbations.randomForce.enabled && (
              <div className="space-y-2 pl-2 border-l-2 border-muted">
                <div className="space-y-1">
                  <Label className="text-xs text-muted-foreground">Frequency (sec)</Label>
                  <Slider
                    value={[config.perturbations.randomForce.frequency]}
                    onValueChange={([value]) => updatePerturbation('randomForce', 'frequency', value)}
                    min={1}
                    max={10}
                    step={0.5}
                  />
                </div>
                <div className="space-y-1">
                  <Label className="text-xs text-muted-foreground">Magnitude</Label>
                  <Slider
                    value={[config.perturbations.randomForce.magnitude]}
                    onValueChange={([value]) => updatePerturbation('randomForce', 'magnitude', value)}
                    min={0}
                    max={100}
                    step={5}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <Label className="text-xs">Sensor Noise</Label>
              <Switch
                checked={config.perturbations.sensorNoise.enabled}
                onCheckedChange={(checked) => updatePerturbation('sensorNoise', 'enabled', checked)}
              />
            </div>
            {config.perturbations.sensorNoise.enabled && (
              <div className="space-y-2 pl-2 border-l-2 border-muted">
                <div className="space-y-1">
                  <Label className="text-xs text-muted-foreground">Noise Level (%)</Label>
                  <Slider
                    value={[config.perturbations.sensorNoise.level]}
                    onValueChange={([value]) => updatePerturbation('sensorNoise', 'level', value)}
                    min={0}
                    max={100}
                    step={5}
                  />
                </div>
                <Select
                  value={config.perturbations.sensorNoise.type}
                  onValueChange={(value) => updatePerturbation('sensorNoise', 'type', value)}
                >
                  <SelectTrigger className="h-8 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="gaussian">Gaussian</SelectItem>
                    <SelectItem value="uniform">Uniform</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Obstacles */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">🧱 Obstacles</CardTitle>
          <CardDescription className="text-xs">
            Click viewport to place
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid grid-cols-2 gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => addObstacle('box')}
              className="text-xs"
            >
              <Plus className="h-3 w-3 mr-1" />
              Box
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => addObstacle('sphere')}
              className="text-xs"
            >
              <Plus className="h-3 w-3 mr-1" />
              Sphere
            </Button>
          </div>

          <div className="space-y-1">
            {config.obstacles.length === 0 ? (
              <p className="text-xs text-muted-foreground text-center py-2">
                No obstacles yet
              </p>
            ) : (
              config.obstacles.map((obstacle) => (
                <div
                  key={obstacle.id}
                  className="flex items-center justify-between p-2 rounded bg-muted/50 text-xs"
                >
                  <span className="flex items-center gap-2">
                    <Badge variant="secondary" className="text-xs capitalize">
                      {obstacle.type}
                    </Badge>
                    ({obstacle.position.x.toFixed(1)}, {obstacle.position.y.toFixed(1)}, {obstacle.position.z.toFixed(1)})
                  </span>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => removeObstacle(obstacle.id)}
                    className="h-6 w-6 p-0"
                  >
                    <Trash2 className="h-3 w-3 text-destructive" />
                  </Button>
                </div>
              ))
            )}
          </div>
        </CardContent>
      </Card>

      {/* Terrain */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">🏔️ Terrain</CardTitle>
        </CardHeader>
        <CardContent>
          <Select
            value={config.terrain.mode}
            onValueChange={(value: any) => onConfigChange({
              ...config,
              terrain: { ...config.terrain, mode: value }
            })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="flat">Flat</SelectItem>
              <SelectItem value="slope">Slope</SelectItem>
              <SelectItem value="stairs">Stairs</SelectItem>
              <SelectItem value="bumpy">Bumpy</SelectItem>
            </SelectContent>
          </Select>
        </CardContent>
      </Card>
    </div>
  );
};
