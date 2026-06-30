import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Brain, Zap, Target } from "lucide-react";

interface AlgorithmCardProps {
  name: string;
  description: string;
  personality: string;
  isSelected?: boolean;
  onSelect: () => void;
}

const algorithmIcons = {
  DQN: <Brain className="h-4 w-4" />,
  PPO: <Target className="h-4 w-4" />,
  A2C: <Zap className="h-4 w-4" />,
  SAC: <Brain className="h-4 w-4" />
};

const algorithmColors = {
  DQN: "from-primary/10 to-primary/5 border-primary/20",
  PPO: "from-success/10 to-success/5 border-success/20", 
  A2C: "from-info/10 to-info/5 border-info/20",
  SAC: "from-warning/10 to-warning/5 border-warning/20"
};

export const AlgorithmCard = ({ 
  name, 
  description, 
  personality, 
  isSelected = false, 
  onSelect 
}: AlgorithmCardProps) => {
  return (
    <Card 
      className={`hover-lift cursor-pointer transition-all duration-300 ${
        isSelected 
          ? 'ring-2 ring-primary shadow-glow glass-strong' 
          : 'glass hover:shadow-lg'
      }`}
      onClick={onSelect}
    >
      <CardContent className="p-4">
        <div className="flex justify-between items-start mb-3">
          <div className="flex items-center space-x-2">
            <div className={`p-2 rounded-lg bg-gradient-to-br ${algorithmColors[name as keyof typeof algorithmColors] || 'from-muted/10 to-muted/5'}`}>
              {algorithmIcons[name as keyof typeof algorithmIcons] || <Brain className="h-4 w-4" />}
            </div>
            <h4 className="font-semibold text-sm">{name}</h4>
          </div>
          
          {isSelected && (
            <Badge variant="default" className="text-xs bg-gradient-primary">
              Active
            </Badge>
          )}
        </div>
        
        <p className="text-xs text-muted-foreground mb-2">{description}</p>
        
        <div className="flex items-center justify-between">
          <span className="text-xs text-info font-medium italic">
            "{personality}"
          </span>
        </div>
        
        {/* Algorithm Visualization */}
        <div className="mt-3 h-12 bg-gradient-to-r from-primary/10 via-success/10 to-info/10 rounded-md flex items-center justify-center">
          <div className="flex space-x-1">
            <div className="w-2 h-2 bg-primary/40 rounded-full animate-pulse"></div>
            <div className="w-2 h-2 bg-success/40 rounded-full animate-pulse delay-100"></div>
            <div className="w-2 h-2 bg-info/40 rounded-full animate-pulse delay-200"></div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};