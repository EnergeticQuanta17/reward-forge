import React, { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Textarea } from '@/components/ui/textarea';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Slider } from '@/components/ui/slider';
import { Separator } from '@/components/ui/separator';
import { 
  Upload, 
  Github, 
  Search, 
  TrendingUp, 
  Calendar, 
  Star, 
  Heart,
  Eye,
  Play,
  Users,
  Target,
  Zap,
  Trophy,
  Rocket,
  Globe,
  FileText,
  CheckCircle
} from 'lucide-react';

const EnvironmentCustomization = () => {
  const [showUpload, setShowUpload] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [activeFilter, setActiveFilter] = useState('all');
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [difficulty, setDifficulty] = useState([2]);

  // Mock data for environments
  const environments = [
    {
      id: 1,
      name: 'WindyCartPole-v1',
      description: 'CartPole with random wind forces that challenge agent balance',
      difficulty: 'Hard',
      rating: 4.8,
      attempts: 347,
      successRate: 23,
      author: 'WindMaster',
      likes: 47,
      tags: ['physics', 'balance', 'custom'],
      category: 'Control'
    },
    {
      id: 2,
      name: 'MazeRunner-v2',
      description: 'Dynamic maze with moving walls and time pressure',
      difficulty: 'Expert',
      rating: 4.6,
      attempts: 189,
      successRate: 12,
      author: 'MazeGuru',
      likes: 32,
      tags: ['navigation', 'puzzle', 'dynamic'],
      category: 'Navigation'
    },
    {
      id: 3,
      name: 'CombatArena-v1',
      description: 'Multi-agent combat environment with weapon selection',
      difficulty: 'Medium',
      rating: 4.3,
      attempts: 523,
      successRate: 45,
      author: 'BattleCoder',
      likes: 89,
      tags: ['combat', 'multi-agent', 'strategy'],
      category: 'Combat'
    }
  ];

  const difficultyIcons = {
    'Easy': '🌟',
    'Medium': '⚡',
    'Hard': '💪',
    'Expert': '💀'
  };

  const handleFileUpload = (event) => {
    const files = Array.from(event.target.files);
    setUploadedFiles(files);
  };

  const filteredEnvironments = environments.filter(env => {
    const matchesSearch = env.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
                         env.description.toLowerCase().includes(searchQuery.toLowerCase());
    
    if (activeFilter === 'all') return matchesSearch;
    if (activeFilter === 'trending') return matchesSearch && env.attempts > 300;
    if (activeFilter === 'new') return matchesSearch;
    if (activeFilter === 'hard') return matchesSearch && (env.difficulty === 'Hard' || env.difficulty === 'Expert');
    
    return matchesSearch;
  });

  const EnvironmentCard = ({ env }) => (
    <Card className="group hover:shadow-lg transition-all duration-300 hover:-translate-y-1 cursor-pointer border-border/50 backdrop-blur-sm bg-card/80">
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <CardTitle className="text-lg flex items-center gap-2">
            🎮 {env.name}
            <Badge variant="outline" className="ml-auto">
              <Star className="h-3 w-3 mr-1 fill-yellow-400 text-yellow-400" />
              {env.rating}
            </Badge>
          </CardTitle>
        </div>
      </CardHeader>
      
      <CardContent className="space-y-3">
        {/* Preview Area */}
        <div className="h-32 bg-muted rounded-lg flex items-center justify-center group-hover:bg-muted/80 transition-colors">
          <Play className="h-8 w-8 text-muted-foreground group-hover:text-primary transition-colors" />
        </div>
        
        {/* Description */}
        <CardDescription className="line-clamp-2">
          {env.description}
        </CardDescription>
        
        {/* Difficulty & Stats */}
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <span>{difficultyIcons[env.difficulty]}</span>
            <span className="text-sm font-medium">Difficulty: {env.difficulty}</span>
          </div>
          
          <div className="flex items-center gap-4 text-sm text-muted-foreground">
            <span className="flex items-center gap-1">
              <Target className="h-3 w-3" />
              {env.attempts} attempts
            </span>
            <span>{env.successRate}% success</span>
          </div>
          
          <div className="text-sm text-muted-foreground">
            👤 by @{env.author}
          </div>
        </div>
        
        {/* Tags */}
        <div className="flex flex-wrap gap-1">
          {env.tags.map(tag => (
            <Badge key={tag} variant="secondary" className="text-xs">
              {tag}
            </Badge>
          ))}
        </div>
        
        {/* Action Buttons */}
        <Separator />
        <div className="flex items-center justify-between pt-2">
          <div className="flex gap-2">
            <Button size="sm" className="flex-1">
              <Rocket className="h-3 w-3 mr-1" />
              Train
            </Button>
            <Button size="sm" variant="outline">
              <Eye className="h-3 w-3" />
            </Button>
          </div>
          <Button size="sm" variant="ghost" className="text-muted-foreground hover:text-foreground">
            <Heart className="h-3 w-3 mr-1" />
            {env.likes}
          </Button>
        </div>
      </CardContent>
    </Card>
  );

  const UploadSection = () => (
    <div className="space-y-6 animate-fade-in">
      {/* File Upload */}
      <Card>
        <CardHeader>
          <CardTitle>📁 Upload Environment Files</CardTitle>
          <CardDescription>
            Upload your custom RL environment. Supported formats: .py, .zip, .tar.gz (Max: 50MB)
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="border-2 border-dashed border-border rounded-lg p-8 text-center hover:border-primary/50 transition-colors">
            <Upload className="h-12 w-12 mx-auto mb-4 text-muted-foreground" />
            <div className="space-y-2">
              <p className="text-lg font-medium">Drop your environment files here</p>
              <p className="text-sm text-muted-foreground">
                🎯 Supported: .py, .zip, .tar.gz • 💾 Max size: 50MB
              </p>
            </div>
            
            <div className="flex gap-2 justify-center mt-4">
              <Button variant="outline" className="relative">
                <input
                  type="file"
                  multiple
                  accept=".py,.zip,.tar.gz"
                  onChange={handleFileUpload}
                  className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                />
                Choose Files
              </Button>
              <Button variant="outline">
                <Github className="h-4 w-4 mr-2" />
                Upload from GitHub
              </Button>
            </div>
          </div>
          
          {uploadedFiles.length > 0 && (
            <div className="mt-4 space-y-2">
              <p className="font-medium">Uploaded Files:</p>
              {uploadedFiles.map((file, index) => (
                <div key={index} className="flex items-center justify-between p-2 bg-muted rounded">
                  <span className="text-sm">{file.name}</span>
                  <CheckCircle className="h-4 w-4 text-green-500" />
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Environment Configuration */}
      {uploadedFiles.length > 0 && (
        <div className="grid lg:grid-cols-2 gap-6 animate-fade-in">
          {/* Left Column - Form */}
          <Card>
            <CardHeader>
              <CardTitle>Environment Details</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="text-sm font-medium mb-1 block">Environment Name</label>
                <Input placeholder="MyCustomEnvironment-v1" />
                <p className="text-xs text-muted-foreground mt-1">0/50 characters</p>
              </div>
              
              <div>
                <label className="text-sm font-medium mb-1 block">Description</label>
                <Textarea 
                  placeholder="Describe your environment and what makes it unique..."
                  className="min-h-[100px]"
                />
              </div>
              
              <div>
                <label className="text-sm font-medium mb-1 block">
                  Difficulty: {difficulty[0] === 1 ? 'Easy' : difficulty[0] === 2 ? 'Medium' : difficulty[0] === 3 ? 'Hard' : 'Expert'} 
                  {difficultyIcons[difficulty[0] === 1 ? 'Easy' : difficulty[0] === 2 ? 'Medium' : difficulty[0] === 3 ? 'Hard' : 'Expert']}
                </label>
                <Slider
                  value={difficulty}
                  onValueChange={setDifficulty}
                  max={4}
                  min={1}
                  step={1}
                  className="mt-2"
                />
              </div>
              
              <div>
                <label className="text-sm font-medium mb-1 block">Category</label>
                <Select>
                  <SelectTrigger>
                    <SelectValue placeholder="Select category" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="control">Control</SelectItem>
                    <SelectItem value="navigation">Navigation</SelectItem>
                    <SelectItem value="combat">Combat</SelectItem>
                    <SelectItem value="puzzle">Puzzle</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              
              <div>
                <label className="text-sm font-medium mb-1 block">Tags</label>
                <Input placeholder="physics, balance, custom (comma separated)" />
              </div>
            </CardContent>
          </Card>

          {/* Right Column - Preview */}
          <Card>
            <CardHeader>
              <CardTitle>Live Preview</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="h-32 bg-muted rounded-lg flex items-center justify-center">
                <FileText className="h-8 w-8 text-muted-foreground" />
              </div>
              
              <div className="space-y-2">
                <h4 className="font-medium">Detected Specifications:</h4>
                <div className="space-y-1 text-sm">
                  <div className="flex items-center gap-2">
                    <CheckCircle className="h-4 w-4 text-green-500" />
                    <span>Observation Space: Box(4,) [-4.8, 4.8]...</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <CheckCircle className="h-4 w-4 text-green-500" />
                    <span>Action Space: Discrete(2) [Left, Right]</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <CheckCircle className="h-4 w-4 text-green-500" />
                    <span>Custom Features: Wind Forces, Modified Rewards</span>
                  </div>
                </div>
              </div>
              
              <Button className="w-full" size="lg">
                <Rocket className="h-4 w-4 mr-2" />
                Publish Environment
              </Button>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );

  return (
    <div className="min-h-screen bg-background">
      {/* Hero Section */}
      <div className="relative overflow-hidden bg-gradient-to-br from-primary/5 via-background to-secondary/5 border-b">
        <div className="container mx-auto px-4 py-16">
          <div className="max-w-4xl mx-auto text-center space-y-6">
            <h1 className="text-5xl font-bold bg-gradient-to-r from-primary via-primary/80 to-secondary bg-clip-text text-transparent">
              Environment Customization
            </h1>
            <p className="text-xl text-muted-foreground max-w-2xl mx-auto">
              Upload, Share, and Discover Unique RL Challenges
            </p>
            
            <div className="flex gap-4 justify-center">
              <Button 
                size="lg" 
                onClick={() => setShowUpload(!showUpload)}
                className="bg-gradient-to-r from-primary to-primary/80 hover:from-primary/90 hover:to-primary/70"
              >
                <Rocket className="h-5 w-5 mr-2" />
                Upload Environment
              </Button>
              <Button size="lg" variant="outline">
                <Globe className="h-5 w-5 mr-2" />
                Explore Community
              </Button>
            </div>
            
            {/* Stats Ticker */}
            <div className="flex items-center justify-center gap-8 text-sm text-muted-foreground pt-8">
              <span className="flex items-center gap-2">
                <Target className="h-4 w-4" />
                127 Environments
              </span>
              <span className="flex items-center gap-2">
                <Zap className="h-4 w-4" />
                15,432 Training Attempts
              </span>
              <span className="flex items-center gap-2">
                <Users className="h-4 w-4" />
                89 Active Creators
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="container mx-auto px-4 py-8 space-y-8">
        {/* Upload Section */}
        {showUpload && <UploadSection />}

        {/* Community Marketplace */}
        <div className="space-y-6">
          {/* Filters Header */}
          <Card>
            <CardContent className="p-4">
              <div className="flex flex-col lg:flex-row gap-4 items-start lg:items-center justify-between">
                <div className="flex flex-wrap gap-2">
                  {['all', 'trending', 'new', 'hard'].map(filter => (
                    <Button
                      key={filter}
                      variant={activeFilter === filter ? 'default' : 'outline'}
                      size="sm"
                      onClick={() => setActiveFilter(filter)}
                      className="capitalize"
                    >
                      {filter === 'trending' && <TrendingUp className="h-3 w-3 mr-1" />}
                      {filter === 'new' && <Calendar className="h-3 w-3 mr-1" />}
                      {filter === 'hard' && <Trophy className="h-3 w-3 mr-1" />}
                      {filter}
                    </Button>
                  ))}
                </div>
                
                <div className="flex gap-2 w-full lg:w-auto">
                  <Select defaultValue="popularity">
                    <SelectTrigger className="w-full lg:w-40">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="popularity">🔥 Popularity</SelectItem>
                      <SelectItem value="recent">📅 Recent</SelectItem>
                      <SelectItem value="rating">⭐ Rating</SelectItem>
                    </SelectContent>
                  </Select>
                  
                  <div className="relative flex-1 lg:w-64">
                    <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 h-4 w-4 text-muted-foreground" />
                    <Input
                      placeholder="Search environments..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      className="pl-10"
                    />
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Environment Grid */}
          <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-6">
            {filteredEnvironments.map(env => (
              <EnvironmentCard key={env.id} env={env} />
            ))}
          </div>

          {/* No Results State */}
          {filteredEnvironments.length === 0 && (
            <Card className="p-12 text-center">
              <div className="space-y-4">
                <Search className="h-12 w-12 mx-auto text-muted-foreground/50" />
                <div>
                  <h3 className="text-lg font-medium">No environments found</h3>
                  <p className="text-muted-foreground">
                    Try adjusting your search or filters, or be the first to upload a new environment!
                  </p>
                </div>
                <Button onClick={() => setShowUpload(true)}>
                  <Upload className="h-4 w-4 mr-2" />
                  Upload First Environment
                </Button>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};

export default EnvironmentCustomization;