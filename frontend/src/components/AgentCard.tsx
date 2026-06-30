import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Agent } from "@/types/playground";
import { Brain, Calendar, TrendingUp } from "lucide-react";
import { useNavigate } from "react-router-dom";

interface AgentCardProps {
  agent: Agent;
}

export const AgentCard = ({ agent }: AgentCardProps) => {
  const navigate = useNavigate();

  const handleTestAgent = () => {
    navigate(`/playground/sandbox/${agent.agentId}`);
  };

  return (
    <Card className="hover:shadow-lg transition-shadow cursor-pointer group">
      <CardHeader>
        <div className="flex items-start justify-between">
          <div className="flex-1">
            <CardTitle className="text-lg group-hover:text-primary transition-colors">
              {agent.name}
            </CardTitle>
            <CardDescription className="flex items-center gap-2 mt-1">
              <Brain className="h-3 w-3" />
              {agent.algorithm} • {agent.environment}
            </CardDescription>
          </div>
          <Badge variant="secondary">{agent.algorithm}</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <p className="text-muted-foreground">Avg Reward</p>
            <p className="font-semibold flex items-center gap-1">
              <TrendingUp className="h-3 w-3 text-green-500" />
              {agent.baselineMetrics.avgReward.toFixed(1)}
            </p>
          </div>
          <div>
            <p className="text-muted-foreground">Success Rate</p>
            <p className="font-semibold">{(agent.baselineMetrics.successRate * 100).toFixed(0)}%</p>
          </div>
        </div>
        
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Calendar className="h-3 w-3" />
          <span>Trained {new Date(agent.trainingDate).toLocaleDateString()}</span>
        </div>

        <Button 
          onClick={handleTestAgent}
          className="w-full"
          variant="default"
        >
          Test in Playground
        </Button>
      </CardContent>
    </Card>
  );
};
