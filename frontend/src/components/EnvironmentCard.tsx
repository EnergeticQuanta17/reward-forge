import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Target, Play } from "lucide-react";

interface EnvironmentCardProps {
  name: string;
  difficulty: "Easy" | "Medium" | "Hard" | "Expert";
  category: string;
  description: string;
  isSelected?: boolean;
  onSelect: () => void;
}

const difficultyColors = {
  Easy: "bg-success/10 border-success/30 text-success",
  Medium: "bg-info/10 border-info/30 text-info", 
  Hard: "bg-warning/10 border-warning/30 text-warning",
  Expert: "bg-error/10 border-error/30 text-error"
};

const categoryColors = {
  "Classic Control": "text-primary",
  "Atari": "text-warning",
  "Box2D": "text-info",
  "Physics": "text-success"
};

export const EnvironmentCard = ({ 
  name, 
  difficulty, 
  category, 
  description, 
  isSelected = false, 
  onSelect 
}: EnvironmentCardProps) => {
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
          <h4 className="font-semibold text-sm">{name}</h4>
          <Badge 
            variant="outline" 
            className={`text-xs ${difficultyColors[difficulty]}`}
          >
            {difficulty}
          </Badge>
        </div>
        
        <p className="text-xs text-muted-foreground mb-2">{description}</p>
        
        <div className="flex items-center justify-between">
          <span className={`text-xs font-medium ${categoryColors[category as keyof typeof categoryColors] || 'text-muted-foreground'}`}>
            {category}
          </span>
          
          {isSelected && (
            <div className="flex items-center space-x-1">
              <Target className="h-3 w-3 text-primary" />
              <span className="text-xs text-primary font-medium">Selected</span>
            </div>
          )}
        </div>
        
        {/* Environment Preview */}
        <div className="mt-3 h-16 bg-gradient-to-br from-primary/5 to-accent/5 rounded-md flex items-center justify-center">
          <div className="animate-pulse">
            <div className="w-8 h-8 bg-primary/20 rounded-full flex items-center justify-center">
              <Play className="h-4 w-4 text-primary" />
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};