import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Challenge } from "@/types/playground";
import { Trophy, Users, TrendingUp } from "lucide-react";
import { useNavigate } from "react-router-dom";

interface ChallengeCardProps {
  challenge: Challenge;
}

export const ChallengeCard = ({ challenge }: ChallengeCardProps) => {
  const navigate = useNavigate();

  const difficultyStars = "★".repeat(challenge.difficulty) + "☆".repeat(5 - challenge.difficulty);

    const handleTryChallenge = () => {
    // Navigate to the playground with the challenge ID as a query parameter.
    // There is no dedicated challenge-sandbox route; the Playground page can
    // read the ?challenge= param to pre-configure the environment.
    navigate(`/playground?challenge=${challenge.challengeId}`);
  };

  const handleViewLeaderboard = () => {
    navigate(`/playground/challenge/${challenge.challengeId}`);
  };

  return (
    <Card className="hover:shadow-lg transition-shadow">
      <CardHeader>
        <div className="flex items-start justify-between">
          <div className="flex-1">
            <CardTitle className="text-lg flex items-center gap-2">
              <Trophy className="h-4 w-4 text-yellow-500" />
              {challenge.name}
            </CardTitle>
            <CardDescription className="mt-1">
              by {challenge.creator} • {challenge.baseEnvironment}
            </CardDescription>
          </div>
          <Badge variant="outline">{difficultyStars}</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm text-muted-foreground line-clamp-2">
          {challenge.description}
        </p>

        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <p className="text-muted-foreground flex items-center gap-1">
              <Users className="h-3 w-3" />
              Attempts
            </p>
            <p className="font-semibold">{challenge.attempts}</p>
          </div>
          <div>
            <p className="text-muted-foreground flex items-center gap-1">
              <TrendingUp className="h-3 w-3" />
              Success Rate
            </p>
            <p className="font-semibold">{(challenge.successRate * 100).toFixed(0)}%</p>
          </div>
        </div>

        <div className="flex flex-wrap gap-1">
          {challenge.tags.slice(0, 3).map((tag) => (
            <Badge key={tag} variant="secondary" className="text-xs">
              {tag}
            </Badge>
          ))}
        </div>

        <div className="flex gap-2">
          <Button 
            onClick={handleTryChallenge}
            className="flex-1"
            variant="default"
          >
            Try Challenge
          </Button>
          <Button 
            onClick={handleViewLeaderboard}
            variant="outline"
          >
            Leaderboard
          </Button>
        </div>
      </CardContent>
    </Card>
  );
};
