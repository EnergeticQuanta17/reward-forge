import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { LeaderboardEntry, RecentAttempt } from "@/types/playground";
import { ArrowLeft, Trophy, Users, TrendingUp, Eye, Gamepad2, MessageSquare } from "lucide-react";
import { useNavigate, useParams } from "react-router-dom";
import { Separator } from "@/components/ui/separator";

// Mock data
const mockLeaderboard: LeaderboardEntry[] = [
  {
    rank: 1,
    userId: "user1",
    username: "@rlmaster",
    agentName: "PPO v5",
    algorithm: "PPO",
    score: 892,
    timestamp: "2024-01-15T10:30:00Z"
  },
  {
    rank: 2,
    userId: "user2",
    username: "@aibot",
    agentName: "SAC v2",
    algorithm: "SAC",
    score: 745,
    timestamp: "2024-01-14T15:20:00Z"
  },
  {
    rank: 3,
    userId: "user3",
    username: "You",
    agentName: "DQN v1",
    algorithm: "DQN",
    score: 623,
    timestamp: "2024-01-13T09:45:00Z"
  }
];

const mockRecentAttempts: RecentAttempt[] = [
  {
    userId: "user4",
    username: "@newuser",
    timestamp: "2024-01-15T12:00:00Z",
    success: false,
    stepsCompleted: 47
  },
  {
    userId: "user5",
    username: "@veteran",
    timestamp: "2024-01-15T11:45:00Z",
    success: true,
    stepsCompleted: 156
  }
];

export default function ChallengeLeaderboard() {
  const navigate = useNavigate();
  const { challengeId } = useParams();

  const difficultyStars = "★★★★☆";

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4">
          <Button
            variant="ghost"
            onClick={() => navigate("/playground")}
            className="gap-2"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Playground
          </Button>
        </div>
      </header>

      {/* Challenge Header */}
      <section className="border-b bg-gradient-to-b from-primary/5 to-background">
        <div className="container mx-auto px-4 py-12">
          <div className="max-w-4xl mx-auto space-y-6">
            <div className="flex items-start justify-between">
              <div className="space-y-2">
                <div className="flex items-center gap-3">
                  <Trophy className="h-8 w-8 text-yellow-500" />
                  <h1 className="text-4xl font-bold">The Earthquake</h1>
                </div>
                <div className="flex items-center gap-4 text-sm text-muted-foreground">
                  <span>by @user123</span>
                  <Separator orientation="vertical" className="h-4" />
                  <span className="flex items-center gap-1">
                    Difficulty: <Badge variant="outline">{difficultyStars}</Badge>
                  </span>
                  <Separator orientation="vertical" className="h-4" />
                  <span className="flex items-center gap-1">
                    <Users className="h-3 w-3" />
                    156 Attempts
                  </span>
                </div>
              </div>
            </div>

            <Card className="bg-card/50">
              <CardContent className="pt-6">
                <p className="text-lg">
                  Survive 100 steps with random earthquakes (2x gravity spikes every 5 seconds). 
                  Can your agent handle it?
                </p>
              </CardContent>
            </Card>

            <div className="flex gap-3">
              <Button size="lg" onClick={() => navigate(`/playground/sandbox/challenge/${challengeId}`)}>
                <Gamepad2 className="h-5 w-5 mr-2" />
                Try This Challenge
              </Button>
              <Button size="lg" variant="outline">
                <Eye className="h-5 w-5 mr-2" />
                View Configuration
              </Button>
            </div>
          </div>
        </div>
      </section>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-12">
        <div className="max-w-6xl mx-auto space-y-8">
          {/* Leaderboard */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Trophy className="h-5 w-5 text-yellow-500" />
                Leaderboard
              </CardTitle>
              <CardDescription>Top performers on this challenge</CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="w-16">Rank</TableHead>
                    <TableHead>User</TableHead>
                    <TableHead>Agent</TableHead>
                    <TableHead>Algorithm</TableHead>
                    <TableHead className="text-right">Score</TableHead>
                    <TableHead className="text-right">Date</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {mockLeaderboard.map((entry) => (
                    <TableRow key={entry.userId}>
                      <TableCell className="font-medium">
                        {entry.rank === 1 && "🥇"}
                        {entry.rank === 2 && "🥈"}
                        {entry.rank === 3 && "🥉"}
                        {entry.rank > 3 && `#${entry.rank}`}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center gap-2">
                          <Avatar className="h-6 w-6">
                            <AvatarFallback>{entry.username[1]}</AvatarFallback>
                          </Avatar>
                          <span className="font-medium">{entry.username}</span>
                          {entry.username === "You" && (
                            <Badge variant="secondary" className="text-xs">You</Badge>
                          )}
                        </div>
                      </TableCell>
                      <TableCell>{entry.agentName}</TableCell>
                      <TableCell>
                        <Badge variant="outline">{entry.algorithm}</Badge>
                      </TableCell>
                      <TableCell className="text-right font-semibold">
                        {entry.score} pts
                      </TableCell>
                      <TableCell className="text-right text-sm text-muted-foreground">
                        {new Date(entry.timestamp).toLocaleDateString()}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          {/* Statistics */}
          <div className="grid grid-cols-3 gap-6">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Total Attempts
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold flex items-center gap-2">
                  <Users className="h-6 w-6 text-primary" />
                  156
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Success Rate
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold flex items-center gap-2">
                  <TrendingUp className="h-6 w-6 text-green-500" />
                  23%
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Avg Score
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold flex items-center gap-2">
                  <Trophy className="h-6 w-6 text-yellow-500" />
                  487
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Recent Attempts */}
          <Card>
            <CardHeader>
              <CardTitle>Recent Attempts</CardTitle>
              <CardDescription>Latest challenge attempts from the community</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-3">
                {mockRecentAttempts.map((attempt, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between p-3 rounded-lg bg-muted/50"
                  >
                    <div className="flex items-center gap-3">
                      <Avatar className="h-8 w-8">
                        <AvatarFallback>{attempt.username[1]}</AvatarFallback>
                      </Avatar>
                      <div>
                        <p className="text-sm font-medium">{attempt.username}</p>
                        <p className="text-xs text-muted-foreground">
                          {new Date(attempt.timestamp).toLocaleString()}
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      {attempt.success ? (
                        <Badge variant="default" className="bg-green-500">
                          Success! {attempt.stepsCompleted} steps
                        </Badge>
                      ) : (
                        <Badge variant="secondary">
                          Failed at step {attempt.stepsCompleted}
                        </Badge>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* Discussion */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <MessageSquare className="h-5 w-5" />
                Discussion (23 comments)
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="text-center py-8 text-muted-foreground">
                <MessageSquare className="h-12 w-12 mx-auto mb-3 opacity-20" />
                <p>Discussion feature coming soon</p>
                <Button variant="outline" className="mt-4">
                  See All Comments
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>
      </main>
    </div>
  );
}
