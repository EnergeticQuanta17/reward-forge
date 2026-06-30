import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import heroImage from "@/assets/hero-illustration.jpg";
import { 
  Bot, 
  Brain, 
  Zap, 
  Target, 
  Play, 
  TrendingUp, 
  Sparkles,
  ArrowRight,
  Globe,
  Gamepad2,
  BarChart3,
  Upload,
  Palette,
  Activity,
  Code,
  CheckCircle2,
  X,
  LightbulbIcon,
  Users,
  GraduationCap,
  Building2,
  Beaker,
  ChevronRight,
  Eye,
  LineChart
} from "lucide-react";

const Landing = () => {
  const [isPlaying, setIsPlaying] = useState(false);

  const features = [
    {
      icon: <Brain className="h-8 w-8 text-primary" />,
      title: "Explainable RL - See Inside AI Minds",
      description: "Step-by-step action explanations with Q-values, confidence scores, and visual heatmaps. Understand exactly why your agent chose each action.",
      badge: "UNIQUE",
      category: "Analysis",
      link: "/explainable-rl"
    },
    {
      icon: <Zap className="h-8 w-8 text-warning" />,
      title: "Smart Hyperparameter Tuning",
      description: "Run 100+ trials automatically with Bayesian optimization, Grid Search, Random Search, or Population-Based Training. Find optimal settings 10x faster.",
      badge: "POWERFUL",
      category: "Optimization",
      link: "/hyperparameter-optimization"
    },
    {
      icon: <Activity className="h-8 w-8 text-success" />,
      title: "Run 100+ Experiments While You Sleep",
      description: "Queue unlimited training jobs with drag-and-drop priority management. Real-time GPU/CPU monitoring. Pause, resume, or clone experiments.",
      badge: "AUTOMATION",
      category: "Queue",
      link: "/experiment-queue"
    },
    {
      icon: <Globe className="h-8 w-8 text-info" />,
      title: "25+ Environments + Upload Custom",
      description: "Classic Control, Box2D, MuJoCo physics simulations, and community marketplace. Upload your own custom challenges.",
      category: "Environment",
      link: "/environments"
    },
    {
      icon: <Bot className="h-8 w-8 text-primary" />,
      title: "8+ Algorithms + Upload Your Own",
      description: "PPO, DQN, A2C, SAC, TD3, and more. Fork existing algorithms or upload custom Python implementations with auto-validation.",
      category: "AI",
      link: "/algorithms"
    },
    {
      icon: <Palette className="h-8 w-8 text-error" />,
      title: "Visual Reward Policy Editor",
      description: "Design complex reward functions without code. When cart_position > 0.5 → +10 reward. Save templates and share with community.",
      badge: "NO CODE",
      category: "Rewards",
      link: "/reward-policy"
    },
    {
      icon: <LineChart className="h-8 w-8 text-success" />,
      title: "6 Real-time Performance Charts",
      description: "Episode rewards, loss, epsilon decay, moving averages, cumulative rewards. WebSocket live updates with step-by-step timeline scrubbing.",
      category: "Analytics",
      link: "/dashboard"
    },
    {
      icon: <Upload className="h-8 w-8 text-info" />,
      title: "Share Your Algorithms",
      description: "Upload Python files, configure hyperparameters, auto-validate, and publish to the community. Support for discrete, continuous, multi-agent.",
      badge: "COMMUNITY",
      category: "Platform",
      link: "/custom-algorithm-upload"
    }
  ];

  const stats = [
    { label: "Environments", value: "25+", icon: <Globe className="h-5 w-5" />, desc: "Classic, Box2D, MuJoCo" },
    { label: "Algorithms", value: "8+", icon: <Brain className="h-5 w-5" />, desc: "+ Custom Upload" },
    { label: "HPO Methods", value: "4", icon: <Zap className="h-5 w-5" />, desc: "Auto-optimization" },
    { label: "Live Charts", value: "6", icon: <BarChart3 className="h-5 w-5" />, desc: "Real-time metrics" },
    { label: "Explainable AI", value: "100%", icon: <LightbulbIcon className="h-5 w-5" />, desc: "Full transparency" },
    { label: "Parallel Jobs", value: "∞", icon: <Activity className="h-5 w-5" />, desc: "Queue unlimited" }
  ];

  const advancedCapabilities = [
    "6 Real-time Performance Charts",
    "WebSocket Live Updates",
    "Model Save/Load (ZIP)",
    "Episode Replay Controls",
    "Step-by-step Timeline",
    "Confidence Heatmaps",
    "Multi-episode Analysis",
    "Export Training Data",
    "Backend Auto-reconnect",
    "Session Management",
    "Custom Reward Shaping",
    "Parallel Job Queue"
  ];

  const useCases = [
    { icon: <GraduationCap className="h-6 w-6" />, title: "Students", desc: "Learn RL visually with explainable AI" },
    { icon: <Beaker className="h-6 w-6" />, title: "Researchers", desc: "Run systematic experiments with HPO" },
    { icon: <Building2 className="h-6 w-6" />, title: "Companies", desc: "Prototype RL solutions quickly" },
    { icon: <Users className="h-6 w-6" />, title: "Community", desc: "Share algorithms and environments" }
  ];

  const comparisons = [
    { feature: "Just train models", others: true, rl: "Train + Analyze + Optimize + Customize" },
    { feature: "Black box training", others: true, rl: "Explainable RL with confidence scores" },
    { feature: "Manual hyperparameter tuning", others: true, rl: "Automated HPO with 4 methods" },
    { feature: "One environment at a time", others: true, rl: "Queue unlimited experiments" },
    { feature: "Limited customization", others: true, rl: "Upload custom algorithms & environments" }
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-muted">
      {/* Navigation Header */}
      <header className="relative z-50 px-6 py-4">
        <nav className="max-w-7xl mx-auto flex items-center justify-between">
          {/* Logo */}
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-gradient-primary rounded-xl glow-primary">
              <Bot className="h-6 w-6 text-white" />
            </div>
            <div className="flex flex-col">
              <span className="text-xl font-bold text-gradient">RLPlayground</span>
              <span className="text-xs text-muted-foreground">Train AI Visually</span>
            </div>
          </div>

          {/* Navigation Links */}
          <div className="hidden md:flex items-center space-x-8">
            <a href="#features" className="text-muted-foreground hover:text-foreground transition-colors">
              Features
            </a>
            <a href="#demo" className="text-muted-foreground hover:text-foreground transition-colors">
              Demo
            </a>
            <a href="#environments" className="text-muted-foreground hover:text-foreground transition-colors">
              Environments
            </a>
          </div>

          {/* CTA Button */}
          <Link to="/dashboard">
            <Button variant="hero" size="lg" className="animate-pulse-glow">
              <Play className="h-5 w-5 mr-2" />
              Start Experimenting
            </Button>
          </Link>
        </nav>
      </header>

      {/* Hero Section */}
      <section className="relative px-6 py-20 lg:py-32">
        <div className="max-w-7xl mx-auto text-center">
          {/* Badge */}
          <Badge variant="secondary" className="mb-6 px-4 py-2 text-sm animate-pulse-glow">
            <Sparkles className="h-4 w-4 mr-2" />
            Now with Real-time Training Visualization
          </Badge>

          {/* Hero Title */}
          <h1 className="text-hero text-gradient mb-6 animate-fade-in">
            The Complete RL Laboratory
            <br />
            <span className="text-foreground">Train, Analyze, and Optimize AI Agents</span>
          </h1>

          {/* Hero Subtitle */}
          <p className="text-subtitle max-w-3xl mx-auto mb-12 animate-fade-in">
            From explainable AI to automated hyperparameter optimization - everything you need 
            for serious RL research, beautifully visualized. Queue 100+ experiments, 
            see inside every decision, and achieve breakthroughs 10x faster.
          </p>

          {/* Hero CTA Buttons */}
          <div className="flex flex-col sm:flex-row gap-4 justify-center mb-16">
            <Link to="/dashboard">
              <Button 
                variant="hero"
                size="xl" 
                className="px-12 py-6 text-xl font-bold"
              >
                <Play className="h-6 w-6 mr-3" />
                Start Training Now
                <ArrowRight className="h-6 w-6 ml-3" />
              </Button>
            </Link>
            
            <Button 
              variant="glass" 
              size="xl" 
              className="px-12 py-6 text-xl border-white/30"
              onClick={() => setIsPlaying(!isPlaying)}
            >
              <Gamepad2 className="h-6 w-6 mr-3" />
              Watch Demo
            </Button>
          </div>

          {/* Stats Row */}
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-6 mb-20 max-w-6xl mx-auto">
            {stats.map((stat, index) => (
              <Card key={index} className="glass hover-lift p-4">
                <div className="flex flex-col items-center text-center space-y-2">
                  <div className="text-primary">{stat.icon}</div>
                  <div className="font-bold text-2xl text-foreground">{stat.value}</div>
                  <div className="text-xs font-semibold text-foreground">{stat.label}</div>
                  <div className="text-xs text-muted-foreground">{stat.desc}</div>
                </div>
              </Card>
            ))}
          </div>

          {/* Demo Visualization with Hero Image */}
          <div className="relative max-w-5xl mx-auto mb-20">
            <Card className="glass-strong hover-lift animate-float overflow-hidden">
              <CardContent className="p-0">
                <div className="relative aspect-video">
                  <img 
                    src={heroImage} 
                    alt="AI Agent Learning Visualization" 
                    className="w-full h-full object-cover rounded-lg"
                  />
                  <div className="absolute inset-0 bg-gradient-to-t from-black/50 via-transparent to-transparent rounded-lg" />
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="text-center text-white">
                      {isPlaying ? (
                        <div className="animate-training">
                          <Bot className="h-20 w-20 text-white mx-auto mb-4 drop-shadow-lg" />
                          <p className="text-2xl font-bold drop-shadow-lg">Agent Learning...</p>
                          <p className="text-lg drop-shadow-lg opacity-90">Episode 47 • Reward: +23.5</p>
                        </div>
                      ) : (
                        <div>
                          <div className="w-20 h-20 bg-white/20 backdrop-blur-md rounded-full flex items-center justify-center mx-auto mb-4 border border-white/30 hover:bg-white/30 transition-all duration-300 cursor-pointer"
                               onClick={() => setIsPlaying(true)}>
                            <Play className="h-10 w-10 text-white ml-1" />
                          </div>
                          <p className="text-2xl font-bold drop-shadow-lg">Interactive RL Demo</p>
                          <p className="text-lg drop-shadow-lg opacity-90">Click to see an agent learn CartPole</p>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section id="features" className="px-6 py-20 bg-muted/30">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-16">
            <Badge variant="outline" className="mb-4">
              Complete Feature Set
            </Badge>
            <h2 className="text-4xl md:text-5xl font-bold mb-6">
              Professional-Grade Tools for
              <span className="text-gradient"> Serious RL Research</span>
            </h2>
            <p className="text-subtitle max-w-2xl mx-auto">
              From explainable AI to automated optimization, RLPlayground provides 
              everything researchers need - all beautifully visualized.
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
            {features.map((feature, index) => (
              <Link key={index} to={feature.link} className="block">
                <Card className="glass hover-lift group h-full cursor-pointer">
                  <CardContent className="p-6">
                    <div className="flex items-start justify-between mb-4">
                      <Badge variant="secondary" className="text-xs">
                        {feature.category}
                      </Badge>
                      {feature.badge && (
                        <Badge variant="outline" className="text-xs animate-pulse-glow">
                          {feature.badge}
                        </Badge>
                      )}
                    </div>
                    
                    <div className="mb-4 group-hover:scale-110 transition-transform duration-300">
                      {feature.icon}
                    </div>
                    
                    <h3 className="text-lg font-semibold mb-3 leading-tight">
                      {feature.title}
                    </h3>
                    
                    <p className="text-sm text-muted-foreground leading-relaxed">
                      {feature.description}
                    </p>

                    <div className="mt-4 flex items-center text-primary text-sm font-medium group-hover:translate-x-1 transition-transform">
                      Learn more <ChevronRight className="h-4 w-4 ml-1" />
                    </div>
                  </CardContent>
                </Card>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Advanced Capabilities Section */}
      <section className="px-6 py-20">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-12">
            <Badge variant="outline" className="mb-4">
              Advanced Capabilities
            </Badge>
            <h2 className="text-3xl md:text-4xl font-bold mb-4">
              Built for <span className="text-gradient">Production-Grade Research</span>
            </h2>
            <p className="text-subtitle max-w-2xl mx-auto">
              Professional tools that serious RL researchers demand
            </p>
          </div>

          <div className="grid md:grid-cols-3 lg:grid-cols-4 gap-4">
            {advancedCapabilities.map((capability, index) => (
              <Card key={index} className="glass">
                <CardContent className="p-4 flex items-center space-x-3">
                  <CheckCircle2 className="h-5 w-5 text-success flex-shrink-0" />
                  <span className="text-sm font-medium">{capability}</span>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* Why RLPlayground Section */}
      <section className="px-6 py-20 bg-muted/30">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-12">
            <Badge variant="outline" className="mb-4">
              Why RLPlayground
            </Badge>
            <h2 className="text-3xl md:text-4xl font-bold mb-4">
              Not Just Another <span className="text-gradient">RL Platform</span>
            </h2>
            <p className="text-subtitle max-w-2xl mx-auto">
              Built from the ground up for modern RL research and experimentation
            </p>
          </div>

          <div className="space-y-4 max-w-4xl mx-auto">
            {comparisons.map((comparison, index) => (
              <Card key={index} className="glass">
                <CardContent className="p-6">
                  <div className="grid md:grid-cols-2 gap-6">
                    <div className="flex items-start space-x-3">
                      <X className="h-5 w-5 text-error flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="font-semibold text-muted-foreground mb-1">Other Platforms</div>
                        <div className="text-sm text-muted-foreground">{comparison.feature}</div>
                      </div>
                    </div>
                    <div className="flex items-start space-x-3">
                      <CheckCircle2 className="h-5 w-5 text-success flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="font-semibold text-foreground mb-1">RLPlayground</div>
                        <div className="text-sm font-medium">{comparison.rl}</div>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* Use Cases Section */}
      <section className="px-6 py-20">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-12">
            <Badge variant="outline" className="mb-4">
              Who Uses RLPlayground
            </Badge>
            <h2 className="text-3xl md:text-4xl font-bold mb-4">
              Built for <span className="text-gradient">Everyone</span>
            </h2>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
            {useCases.map((useCase, index) => (
              <Card key={index} className="glass hover-lift">
                <CardContent className="p-6 text-center">
                  <div className="inline-flex items-center justify-center w-12 h-12 bg-primary/10 rounded-xl mb-4">
                    <div className="text-primary">{useCase.icon}</div>
                  </div>
                  <h3 className="text-lg font-semibold mb-2">{useCase.title}</h3>
                  <p className="text-sm text-muted-foreground">{useCase.desc}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="px-6 py-20 bg-muted/30">
        <div className="max-w-4xl mx-auto text-center">
          <Card className="glass-strong glow-primary">
            <CardContent className="p-12">
              <Sparkles className="h-12 w-12 text-primary mx-auto mb-6" />
              
              <h2 className="text-3xl md:text-4xl font-bold mb-4">
                Ready to start your first experiment?
              </h2>
              
              <p className="text-subtitle mb-8">
                Join researchers, students, and AI enthusiasts using RLPlayground 
                to train, analyze, and optimize RL agents faster than ever.
              </p>
              
              <div className="flex flex-col sm:flex-row gap-4 justify-center">
                <Link to="/dashboard">
                  <Button 
                    variant="hero"
                    size="xl" 
                    className="px-10 py-6 text-lg font-bold"
                  >
                    <Play className="h-5 w-5 mr-2" />
                    Start Your First Experiment
                    <ArrowRight className="h-5 w-5 ml-2" />
                  </Button>
                </Link>
                
                <Link to="/explainable-rl">
                  <Button 
                    variant="glass" 
                    size="xl" 
                    className="px-10 py-6 text-lg border-white/30"
                  >
                    <Eye className="h-5 w-5 mr-2" />
                    Try Explainable RL Demo
                  </Button>
                </Link>
              </div>
            </CardContent>
          </Card>
        </div>
      </section>

      {/* Footer */}
      <footer className="px-6 py-12 border-t border-border/50">
        <div className="max-w-7xl mx-auto text-center">
          <div className="flex items-center justify-center space-x-3 mb-4">
            <div className="p-1 bg-gradient-primary rounded-lg">
              <Bot className="h-4 w-4 text-white" />
            </div>
            <span className="font-semibold text-gradient">RLPlayground</span>
          </div>
          <p className="text-sm text-muted-foreground">
            Making reinforcement learning accessible to everyone.
          </p>
        </div>
      </footer>
    </div>
  );
};

export default Landing;