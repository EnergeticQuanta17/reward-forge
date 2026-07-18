import React, { useMemo, useState } from 'react';
import {
  LineChart,
  Line,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Scatter,
  ReferenceLine,
  Cell,
  ComposedChart
} from 'recharts';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { 
  TrendingUp, 
  TrendingDown, 
  Target, 
  Activity, 
  BarChart3, 
  LineChart as LineChartIcon,
  Zap,
  Clock,
  Award,
  Brain,
  Download,
  Settings,
  Eye,
  EyeOff
} from 'lucide-react';

// Types for chart data
interface EpisodeData {
  episode: number;
  reward: number;
  cumulativeReward: number;
  movingAverage: number;
  loss?: number;
  epsilon?: number;
  steps: number;
  success: boolean;
  explorationSteps?: number;
  exploitationSteps?: number;
}

interface WindowData {
  window: number;
  avgReward: number;
  minReward: number;
  maxReward: number;
  stdDev: number;
}

interface LossData {
  step: number;
  loss: number;
  smoothedLoss: number;
  gradientNorm?: number;
  learning_rate?: number;
}

interface PerformanceChartsProps {
  episodeRewards: number[];
  currentEpisode: number;
  losses?: number[];
  isTraining: boolean;
  algorithm: string;
  environment: string;
  cumulativeRewards?: number[];
  movingAverages?: number[];
  epsilonValues?: number[];
  episodeLengths?: number[];
}

// No dummy data generators - using real training data only

const PerformanceCharts: React.FC<PerformanceChartsProps> = ({
  episodeRewards,
  currentEpisode,
  losses = [],
  isTraining,
  algorithm,
  environment,
  cumulativeRewards = [],
  epsilonValues = [],
  episodeLengths = []
}) => {
  // Chart configuration state
  const [showMovingAverage, setShowMovingAverage] = useState(true);
  const [showIndividualEpisodes, setShowIndividualEpisodes] = useState(true);
  const [windowSize, setWindowSize] = useState('10');
  const [chartStyle, setChartStyle] = useState<'line' | 'area' | 'bar'>('line');
  
  const movingAverageWindow = Number.parseInt(windowSize, 10);

  // Prepare episode data - use only real training data
  const episodeData = useMemo(() => {
    if (episodeRewards.length === 0) return [];
    
    const data: EpisodeData[] = [];
    
    episodeRewards.forEach((reward, index) => {
      const start = Math.max(0, index - movingAverageWindow + 1);
      const recentRewards = episodeRewards.slice(start, index + 1);
      data.push({
        episode: index + 1,
        reward,
        cumulativeReward: cumulativeRewards[index] ?? 0,
        // Calculate from the selected window instead of relabeling a fixed
        // 10-episode series when the user changes the control.
        movingAverage: recentRewards.reduce((sum, value) => sum + value, 0) / recentRewards.length,
        loss: losses[index] ?? 0,
        epsilon: epsilonValues[index] ?? 0,
        steps: episodeLengths[index] ?? 0,
        success: reward > (Math.max(...episodeRewards) * 0.7), // Consider top 30% as success
        explorationSteps: Math.floor((episodeLengths[index] ?? 0) * (epsilonValues[index] ?? 0)),
        exploitationSteps: Math.floor((episodeLengths[index] ?? 0) * (1 - (epsilonValues[index] ?? 0)))
      });
    });
    
    return data;
  }, [episodeRewards, losses, movingAverageWindow, cumulativeRewards, epsilonValues, episodeLengths]);

  // Prepare windowed performance data
  const windowedData = useMemo(() => {
    // Guard against a NaN/empty windowSize (e.g. while the Select is
    // transitioning) so the reduce/Math.min below never blow up.
    const windowSizeNum = Math.max(1, parseInt(windowSize, 10) || 10);
    const data: WindowData[] = [];

    for (let i = windowSizeNum - 1; i < episodeData.length; i += windowSizeNum) {
      const windowRewards = episodeData.slice(i - windowSizeNum + 1, i + 1).map(d => d.reward);
      const avgReward = windowRewards.reduce((a, b) => a + b, 0) / windowRewards.length;
      const minReward = Math.min(...windowRewards);
      const maxReward = Math.max(...windowRewards);
      const variance = windowRewards.reduce((sum, r) => sum + Math.pow(r - avgReward, 2), 0) / windowRewards.length;
      const stdDev = Math.sqrt(variance);

      data.push({
        window: Math.floor((i + 1) / windowSizeNum),
        avgReward,
        minReward,
        maxReward,
        stdDev
      });
    }

    // Short training runs (fewer episodes than the window — e.g. a 6-episode
    // CartPole run against the default 10-episode window) produced ZERO
    // windows, leaving the Performance/Convergence charts completely blank
    // even though real data existed.  Fall back to a single window spanning
    // all available episodes so those tabs always show something.
    if (data.length === 0 && episodeData.length > 0) {
      const windowRewards = episodeData.map(d => d.reward);
      const avgReward = windowRewards.reduce((a, b) => a + b, 0) / windowRewards.length;
      const variance = windowRewards.reduce((sum, r) => sum + Math.pow(r - avgReward, 2), 0) / windowRewards.length;
      data.push({
        window: 1,
        avgReward,
        minReward: Math.min(...windowRewards),
        maxReward: Math.max(...windowRewards),
        stdDev: Math.sqrt(variance)
      });
    }

    return data;
  }, [episodeData, windowSize]);

  // Calculate statistics
  const stats = useMemo(() => {
    if (episodeData.length === 0) return null;
    
    const rewards = episodeData.map(d => d.reward);
    const recentRewards = rewards.slice(-10); // Last 10 episodes
    const bestReward = Math.max(...rewards);
    const averageReward = rewards.reduce((a, b) => a + b, 0) / rewards.length;
    const recentAverage = recentRewards.reduce((a, b) => a + b, 0) / recentRewards.length;
    const improvement = recentAverage - averageReward;
    
    return {
      bestReward,
      averageReward,
      recentAverage,
      improvement,
      totalEpisodes: episodeData.length
    };
  }, [episodeData]);

  // Custom tooltip for charts
  const CustomTooltip = ({ active, payload, label }: any) => {
    if (active && payload && payload.length) {
      return (
        <div className="bg-background border rounded-lg p-3 shadow-lg">
          <p className="font-medium">{`Episode ${label}`}</p>
          {payload.map((entry: any, index: number) => (
            <p key={index} style={{ color: entry.color }}>
              {`${entry.dataKey}: ${entry.value.toFixed(2)}`}
            </p>
          ))}
        </div>
      );
    }
    return null;
  };

  const exportChartData = () => {
    const dataToExport = {
      metadata: {
        algorithm,
        environment,
        timestamp: new Date().toISOString(),
        totalEpisodes: episodeData.length
      },
      episodeData,
      windowedData,
      statistics: stats
    };
    
    const blob = new Blob([JSON.stringify(dataToExport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rl_performance_${algorithm}_${environment}_${new Date().toISOString().split('T')[0]}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Empty State - Show when no training data */}
      {episodeData.length === 0 && (
        <Card>
          <CardContent className="p-12 text-center">
            <div className="flex flex-col items-center space-y-4">
              <BarChart3 className="h-16 w-16 text-muted-foreground" />
              <div>
                <h3 className="text-lg font-semibold text-muted-foreground">No Training Data Available</h3>
                <p className="text-sm text-muted-foreground mt-2">
                  Start training your agent to see performance metrics and charts here.
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Show charts only when data is available */}
      {episodeData.length > 0 && (
        <>
          {/* Statistics Overview */}
          {stats && (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
              <Card>
                <CardContent className="p-4 text-center">
                  <div className="flex items-center justify-center mb-2">
                    <Award className="h-5 w-5 text-yellow-500" />
                  </div>
                  <div className="text-2xl font-bold">{stats.bestReward.toFixed(1)}</div>
                  <div className="text-sm text-muted-foreground">Best Reward</div>
                </CardContent>
              </Card>
              
              <Card>
                <CardContent className="p-4 text-center">
                  <div className="flex items-center justify-center mb-2">
                    <TrendingUp className="h-5 w-5 text-green-500" />
                  </div>
                  <div className="text-2xl font-bold">{stats.recentAverage.toFixed(1)}</div>
                  <div className="text-sm text-muted-foreground">Recent Avg</div>
                  <Badge variant={stats.improvement >= 0 ? "default" : "secondary"} className="text-xs mt-1">
                    {stats.improvement >= 0 ? "+" : ""}{stats.improvement.toFixed(1)}
                  </Badge>
                </CardContent>
              </Card>
              
              <Card>
                <CardContent className="p-4 text-center">
                  <div className="flex items-center justify-center mb-2">
                    <Activity className="h-5 w-5 text-purple-500" />
                  </div>
                  <div className="text-2xl font-bold">{stats.totalEpisodes}</div>
                  <div className="text-sm text-muted-foreground">Episodes</div>
                </CardContent>
              </Card>
            </div>
          )}

          {/* Chart Configuration */}
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center">
                  <Settings className="h-5 w-5 mr-2" />
                  Chart Configuration
                </CardTitle>
                <Button onClick={exportChartData} variant="outline" size="sm">
                  <Download className="h-4 w-4 mr-2" />
                  Export Data
                </Button>
              </div>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap items-center gap-4">
                <div className="flex items-center space-x-2">
                  <Label htmlFor="window-size">Window Size:</Label>
                  <Select value={windowSize} onValueChange={setWindowSize}>
                    <SelectTrigger className="w-20">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="5">5</SelectItem>
                      <SelectItem value="10">10</SelectItem>
                      <SelectItem value="20">20</SelectItem>
                      <SelectItem value="50">50</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                
                <div className="flex items-center space-x-2">
                  <Label htmlFor="chart-style">Style:</Label>
                  <Select value={chartStyle} onValueChange={(value: any) => setChartStyle(value)}>
                    <SelectTrigger className="w-20">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="line">Line</SelectItem>
                      <SelectItem value="area">Area</SelectItem>
                      <SelectItem value="bar">Bar</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                
                <div className="flex items-center space-x-2">
                  <Switch 
                    id="moving-average" 
                    checked={showMovingAverage} 
                    onCheckedChange={setShowMovingAverage} 
                  />
                  <Label htmlFor="moving-average">Moving Average</Label>
                </div>
                
                <div className="flex items-center space-x-2">
                  <Switch 
                    id="individual-episodes" 
                    checked={showIndividualEpisodes} 
                    onCheckedChange={setShowIndividualEpisodes} 
                  />
                  <Label htmlFor="individual-episodes">Individual Episodes</Label>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Charts Tabs */}
          <Card>
            <CardContent className="p-0">
              <Tabs defaultValue="rewards" className="w-full">
                <div className="border-b">
                  <TabsList className="grid w-full grid-cols-6">
                    <TabsTrigger value="rewards">Rewards</TabsTrigger>
                    <TabsTrigger value="performance">Performance</TabsTrigger>
                    <TabsTrigger value="learning">Learning</TabsTrigger>
                    <TabsTrigger value="exploration">Exploration</TabsTrigger>
                    <TabsTrigger value="convergence">Convergence</TabsTrigger>
                    <TabsTrigger value="distribution">Distribution</TabsTrigger>
                  </TabsList>
                </div>
                
                {/* Episode Rewards Chart */}
                <TabsContent value="rewards" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <TrendingUp className="h-5 w-5 mr-2 text-green-500" />
                      Episode Rewards Over Time
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        {chartStyle === 'area' ? (
                          <AreaChart data={episodeData}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="episode" />
                            <YAxis />
                            <Tooltip content={<CustomTooltip />} />
                            <Legend />
                            {showIndividualEpisodes && (
                              <Area 
                                type="monotone" 
                                dataKey="reward" 
                                stroke="#8884d8" 
                                fill="#8884d8" 
                                fillOpacity={0.3}
                                name="Episode Reward"
                              />
                            )}
                            {showMovingAverage && (
                              <Area 
                                type="monotone" 
                                dataKey="movingAverage" 
                                stroke="#82ca9d" 
                                fill="#82ca9d"
                                fillOpacity={0.6}
                                name={`Moving Average (${windowSize})`}
                              />
                            )}
                          </AreaChart>
                        ) : chartStyle === 'bar' ? (
                          <ComposedChart data={episodeData.slice(-50)}> {/* Show last 50 for readability */}
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="episode" />
                            <YAxis />
                            <Tooltip content={<CustomTooltip />} />
                            <Legend />
                            {showIndividualEpisodes && (
                              <Bar dataKey="reward" fill="#8884d8" name="Episode Reward" />
                            )}
                            {showMovingAverage && (
                              <Line
                                type="monotone"
                                dataKey="movingAverage"
                                stroke="#82ca9d"
                                strokeWidth={2}
                                dot={false}
                                name={`Moving Average (${windowSize})`}
                              />
                            )}
                          </ComposedChart>
                        ) : (
                          <LineChart data={episodeData}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="episode" />
                            <YAxis />
                            <Tooltip content={<CustomTooltip />} />
                            <Legend />
                            {showIndividualEpisodes && (
                              <Line 
                                type="monotone" 
                                dataKey="reward" 
                                stroke="#8884d8" 
                                strokeWidth={1}
                                dot={false}
                                name="Episode Reward"
                              />
                            )}
                            {showMovingAverage && (
                              <Line 
                                type="monotone" 
                                dataKey="movingAverage" 
                                stroke="#82ca9d" 
                                strokeWidth={2}
                                dot={false}
                                name={`Moving Average (${windowSize})`}
                              />
                            )}
                          </LineChart>
                        )}
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>

                {/* Performance Analysis */}
                <TabsContent value="performance" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <BarChart3 className="h-5 w-5 mr-2 text-blue-500" />
                      Performance Analysis by Window
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={windowedData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="window" />
                          <YAxis yAxisId="left" />
                          <YAxis yAxisId="right" orientation="right" />
                          <Tooltip content={<CustomTooltip />} />
                          <Legend />
                          <Bar yAxisId="left" dataKey="avgReward" fill="#8884d8" name="Avg Reward" />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>

                {/* Learning Progress */}
                <TabsContent value="learning" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <Brain className="h-5 w-5 mr-2 text-purple-500" />
                      Learning Progress (Loss & Epsilon)
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={episodeData.filter(d => d.loss)}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="episode" />
                          <YAxis yAxisId="left" />
                          <YAxis yAxisId="right" orientation="right" />
                          <Tooltip content={<CustomTooltip />} />
                          <Legend />
                          <Line yAxisId="left" type="monotone" dataKey="loss" stroke="#ff7300" strokeWidth={2} name="Loss" />
                          <Line yAxisId="right" type="monotone" dataKey="epsilon" stroke="#8884d8" strokeWidth={2} name="Epsilon (Exploration)" />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>

                {/* Exploration vs Exploitation */}
                <TabsContent value="exploration" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <Zap className="h-5 w-5 mr-2 text-yellow-500" />
                      Exploration vs Exploitation Balance
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={episodeData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="episode" />
                          <YAxis />
                          <Tooltip content={<CustomTooltip />} />
                          <Legend />
                          <Area 
                            type="monotone" 
                            dataKey="explorationSteps" 
                            stackId="1" 
                            stroke="#ff7300" 
                            fill="#ff7300" 
                            name="Exploration Steps"
                          />
                          <Area 
                            type="monotone" 
                            dataKey="exploitationSteps" 
                            stackId="1" 
                            stroke="#82ca9d" 
                            fill="#82ca9d" 
                            name="Exploitation Steps"
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>

                {/* Convergence Analysis */}
                <TabsContent value="convergence" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <Target className="h-5 w-5 mr-2 text-green-500" />
                      Convergence Analysis
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={windowedData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="window" />
                          <YAxis />
                          <Tooltip content={<CustomTooltip />} />
                          <Legend />
                          <Line type="monotone" dataKey="avgReward" stroke="#8884d8" strokeWidth={2} name="Average Reward" />
                          <Line type="monotone" dataKey="stdDev" stroke="#ff7300" strokeWidth={2} name="Standard Deviation" />
                          <ReferenceLine y={stats?.averageReward || 0} stroke="red" strokeDasharray="5 5" label="Overall Average" />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>

                {/* Reward Distribution */}
                <TabsContent value="distribution" className="p-6">
                  <div className="space-y-4">
                    <h3 className="text-lg font-semibold flex items-center">
                      <BarChart3 className="h-5 w-5 mr-2 text-indigo-500" />
                      Reward Distribution Histogram
                    </h3>
                    <div className="h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={(() => {
                          // Create histogram bins
                          const rewards = episodeData.map(d => d.reward);
                          const min = Math.min(...rewards);
                          const max = Math.max(...rewards);
                          const bins = 20;
                          const binSize = (max - min) / bins;
                          // Constant-reward runs (common during short CartPole
                          // training) have no range.  A single bin avoids a
                          // NaN index and a broken chart.
                          if (binSize === 0) {
                            return [{ range: min.toFixed(0), count: rewards.length, binStart: min }];
                          }
                          const histogram = Array(bins).fill(0).map((_, i) => ({
                            range: `${(min + i * binSize).toFixed(0)}-${(min + (i + 1) * binSize).toFixed(0)}`,
                            count: 0,
                            binStart: min + i * binSize
                          }));
                          
                          rewards.forEach(reward => {
                            const binIndex = Math.min(bins - 1, Math.floor((reward - min) / binSize));
                            histogram[binIndex].count++;
                          });
                          
                          return histogram;
                        })()}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="range" angle={-45} textAnchor="end" height={80} />
                          <YAxis />
                          <Tooltip />
                          <Bar dataKey="count" fill="#8884d8" name="Episode Count" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
};

export default PerformanceCharts;
