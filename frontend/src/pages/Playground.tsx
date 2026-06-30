import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { AgentCard } from "@/components/AgentCard";
import { ChallengeCard } from "@/components/ChallengeCard";
import { Agent, Challenge } from "@/types/playground";
import { ArrowLeft, Gamepad2, Sparkles, Target, Zap } from "lucide-react";
import { useNavigate } from "react-router-dom";

// Mock data - replace with actual API calls
const mockAgents: Agent[] = [
  {
    agentId: "agent-1",
    name: "CartPole Master",
    algorithm: "PPO",
    environment: "CartPole-v1",
    modelPath: "/models/agent-1.onnx",
    trainingDate: "2024-01-15",
    baselineMetrics: {
      avgReward: 487.3,
      successRate: 0.94,
      avgEpisodeLength: 487
    },
    normalizationParams: {
      obsMean: [0, 0, 0, 0],
      obsStd: [1, 1, 1, 1]
    }
  },
  {
    agentId: "agent-2",
    name: "Lunar Pro",
    algorithm: "DQN",
    environment: "LunarLander-v2",
    modelPath: "/models/agent-2.onnx",
    trainingDate: "2024-01-20",
    baselineMetrics: {
      avgReward: 245.7,
      successRate: 0.87,
      avgEpisodeLength: 342
    },
    normalizationParams: {
      obsMean: [0, 0, 0, 0, 0, 0, 0, 0],
      obsStd: [1, 1, 1, 1, 1, 1, 1, 1]
    }
  },
  {
    agentId: "agent-3",
    name: "Humanoid Walker",
    algorithm: "SAC",
    environment: "Humanoid-v4",
    modelPath: "/models/agent-3.onnx",
    trainingDate: "2024-01-18",
    baselineMetrics: {
      avgReward: 6234.2,
      successRate: 0.78,
      avgEpisodeLength: 998
    },
    normalizationParams: {
      obsMean: Array(376).fill(0),
      obsStd: Array(376).fill(1)
    }
  }
];

const mockChallenges: Challenge[] = [
  {
    challengeId: "challenge-1",
    name: "The Earthquake",
    description: "Survive 100 steps with random earthquakes (2x gravity spikes every 5 seconds). Can your agent handle it?",
    creator: "@rlmaster",
    difficulty: 4,
    config: {
      baseEnvironmentXML: "",
      physics: {
        gravity: -9.81,
        friction: 1.0,
        wind: { x: 0, y: 0, z: 0 },
        simulationSpeed: 1
      },
      perturbations: {
        randomForce: {
          enabled: true,
          frequency: 5,
          magnitude: 50,
          direction: 'random'
        },
        sensorNoise: {
          enabled: false,
          level: 0,
          type: 'gaussian'
        }
      },
      obstacles: [],
      terrain: { mode: 'flat' }
    },
    successCriteria: {
      minSteps: 100
    },
    attempts: 156,
    successRate: 0.23,
    tags: ["physics", "hard", "random"],
    createdAt: "2024-01-10",
    baseEnvironment: "Humanoid-v4"
  },
  {
    challengeId: "challenge-2",
    name: "Obstacle Course",
    description: "Navigate through 5 randomly placed obstacles. Test your agent's spatial awareness!",
    creator: "@aibot",
    difficulty: 3,
    config: {
      baseEnvironmentXML: "",
      physics: {
        gravity: -9.81,
        friction: 1.0,
        wind: { x: 0, y: 0, z: 0 },
        simulationSpeed: 1
      },
      perturbations: {
        randomForce: {
          enabled: false,
          frequency: 5,
          magnitude: 0,
          direction: 'random'
        },
        sensorNoise: {
          enabled: false,
          level: 0,
          type: 'gaussian'
        }
      },
      obstacles: [
        { id: '1', type: 'box', position: { x: 2, y: 1, z: 0 }, size: { x: 1, y: 1, z: 1 }, color: '#888888' }
      ],
      terrain: { mode: 'flat' }
    },
    successCriteria: {
      minSteps: 200,
      targetPosition: { x: 10, y: 0, z: 0 }
    },
    attempts: 89,
    successRate: 0.45,
    tags: ["obstacles", "navigation", "medium"],
    createdAt: "2024-01-12",
    baseEnvironment: "Walker2d-v4"
  },
  {
    challengeId: "challenge-3",
    name: "The Slippery Slope",
    description: "Low friction + 15° slope. Don't slip!",
    creator: "@researcher",
    difficulty: 2,
    config: {
      baseEnvironmentXML: "",
      physics: {
        gravity: -9.81,
        friction: 0.2,
        wind: { x: 0, y: 0, z: 0 },
        simulationSpeed: 1
      },
      perturbations: {
        randomForce: {
          enabled: false,
          frequency: 5,
          magnitude: 0,
          direction: 'random'
        },
        sensorNoise: {
          enabled: false,
          level: 0,
          type: 'gaussian'
        }
      },
      obstacles: [],
      terrain: { mode: 'slope', slopeAngle: 15 }
    },
    successCriteria: {
      minSteps: 150
    },
    attempts: 234,
    successRate: 0.67,
    tags: ["physics", "friction", "easy"],
    createdAt: "2024-01-14",
    baseEnvironment: "Ant-v4"
  }
];

export default function Playground() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Button
              variant="ghost"
              onClick={() => navigate("/")}
              className="gap-2"
            >
              <ArrowLeft className="h-4 w-4" />
              Back to Dashboard
            </Button>
            <Button
              variant="default"
              onClick={() => navigate("/playground/challenge/create")}
            >
              Create Challenge
            </Button>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="border-b bg-gradient-to-b from-primary/5 to-background">
        <div className="container mx-auto px-4 py-16">
          <div className="max-w-3xl mx-auto text-center space-y-6">
            <div className="inline-flex items-center gap-2 bg-primary/10 text-primary px-4 py-2 rounded-full text-sm font-medium">
              <Gamepad2 className="h-4 w-4" />
              Agent Playground
            </div>
            <h1 className="text-4xl md:text-5xl font-bold">
              Test Your Agents' Limits
            </h1>
            <p className="text-xl text-muted-foreground">
              See how robust your agents really are. Stress-test in modified environments, create challenges, and compete with the community.
            </p>
            
            {/* Animated Demo Placeholder */}
            <div className="mt-8 relative">
              <div className="w-full h-64 bg-gradient-to-br from-primary/20 to-primary/5 rounded-lg border-2 border-dashed border-primary/20 flex items-center justify-center">
                <div className="text-center space-y-2">
                  <Sparkles className="h-12 w-12 mx-auto text-primary animate-pulse" />
                  <p className="text-sm text-muted-foreground">Interactive Demo Coming Soon</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-12 space-y-16">
        {/* Your Trained Agents */}
        <section>
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="text-3xl font-bold flex items-center gap-2">
                📊 Your Trained Agents
              </h2>
              <p className="text-muted-foreground mt-1">
                Select an agent to start testing
              </p>
            </div>
            <Button variant="outline">Load More</Button>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {mockAgents.map((agent) => (
              <AgentCard key={agent.agentId} agent={agent} />
            ))}
          </div>
        </section>

        {/* Community Challenges */}
        <section>
          <div className="mb-6">
            <h2 className="text-3xl font-bold flex items-center gap-2">
              🎯 Community Challenges
            </h2>
            <p className="text-muted-foreground mt-1">
              Trending challenges from the community
            </p>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {mockChallenges.map((challenge) => (
              <ChallengeCard key={challenge.challengeId} challenge={challenge} />
            ))}
          </div>
        </section>

        {/* Quick Start Templates */}
        <section>
          <div className="mb-6">
            <h2 className="text-3xl font-bold flex items-center gap-2">
              🚀 Quick Start Templates
            </h2>
            <p className="text-muted-foreground mt-1">
              Pre-configured test scenarios
            </p>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <Card className="hover:shadow-lg transition-shadow cursor-pointer border-2 hover:border-primary/50">
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Zap className="h-5 w-5 text-yellow-500" />
                  Chaos Mode
                </CardTitle>
                <CardDescription>
                  Random perturbations enabled
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  Start Testing
                </Button>
              </CardContent>
            </Card>

            <Card className="hover:shadow-lg transition-shadow cursor-pointer border-2 hover:border-primary/50">
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Target className="h-5 w-5 text-blue-500" />
                  Obstacle Course
                </CardTitle>
                <CardDescription>
                  Pre-placed obstacles
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  Start Testing
                </Button>
              </CardContent>
            </Card>

            <Card className="hover:shadow-lg transition-shadow cursor-pointer border-2 hover:border-primary/50">
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Sparkles className="h-5 w-5 text-purple-500" />
                  Physics Stress Test
                </CardTitle>
                <CardDescription>
                  Extreme gravity/friction
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  Start Testing
                </Button>
              </CardContent>
            </Card>
          </div>
        </section>
      </main>
    </div>
  );
}
