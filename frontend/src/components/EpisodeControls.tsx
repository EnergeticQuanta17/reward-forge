import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Badge } from '@/components/ui/badge';
import {
  Target,
  Play,
  Pause,
  Eye,
  EyeOff,
  Zap,
  RotateCcw,
  TrendingUp,
  TrendingDown,
  Clock,
  Sparkles
} from 'lucide-react';

interface EpisodeControlsProps {
  isPlaying: boolean;
  showReasoning: boolean;
  episodeSelection: string;
  autoSync: boolean;
  playbackSpeed: string;
  currentEpisode: number;
  totalEpisodes: number;
  onPlayPause: () => void;
  onShowReasoningChange: (show: boolean) => void;
  onEpisodeSelectionChange: (selection: string) => void;
  onAutoSyncChange: (sync: boolean) => void;
  onPlaybackSpeedChange: (speed: string) => void;
}

const EpisodeControls: React.FC<EpisodeControlsProps> = ({
  isPlaying,
  showReasoning,
  episodeSelection,
  autoSync,
  playbackSpeed,
  currentEpisode,
  totalEpisodes,
  onPlayPause,
  onShowReasoningChange,
  onEpisodeSelectionChange,
  onAutoSyncChange,
  onPlaybackSpeedChange
}) => {
  return (
    <Card className="overflow-hidden">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-base">
          <Target className="w-4 h-4" />
          Replay controls
        </CardTitle>
      </CardHeader>
      <CardContent className="pb-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {/* Episode Selection Criteria */}
          <div className="space-y-2 rounded-md border bg-muted/20 p-3">
            <label className="text-sm font-medium flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-primary" />
              Replay Trajectory
            </label>
            <Select value={episodeSelection} onValueChange={onEpisodeSelectionChange}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="best">
                  <div className="flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-green-600" />
                    <span>Best Episode</span>
                  </div>
                </SelectItem>
                <SelectItem value="worst">
                  <div className="flex items-center gap-2">
                    <TrendingDown className="w-4 h-4 text-red-600" />
                    <span>Worst Episode</span>
                  </div>
                </SelectItem>
                <SelectItem value="latest">
                  <div className="flex items-center gap-2">
                    <Clock className="w-4 h-4 text-blue-600" />
                    <span>Latest Episode</span>
                  </div>
                </SelectItem>
              </SelectContent>
            </Select>
            <Badge variant="outline" className="font-mono text-xs">
              Episode #{currentEpisode} of {totalEpisodes}
            </Badge>
          </div>

          {/* Video Controls */}
          <div className="space-y-2 rounded-md border bg-muted/20 p-3">
            <label className="text-sm font-medium">Video Playback</label>
            <div className="flex items-center gap-3">
              <Button
                variant="outline"
                size="sm"
                onClick={onPlayPause}
                className="flex items-center gap-2"
              >
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                {isPlaying ? 'Playing' : 'Paused'}
              </Button>
              
              <div className="flex items-center gap-2">
                <Zap className="w-4 h-4 text-muted-foreground" />
                <Select value={playbackSpeed} onValueChange={onPlaybackSpeedChange}>
                  <SelectTrigger className="w-20">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="0.5">0.5x</SelectItem>
                    <SelectItem value="1">1x</SelectItem>
                    <SelectItem value="2">2x</SelectItem>
                    <SelectItem value="4">4x</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          </div>

          {/* Analysis Controls */}
          <div className="space-y-2 rounded-md border bg-muted/20 p-3">
            <label className="text-sm font-medium">Analysis Options</label>
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Switch
                  id="show-reasoning"
                  checked={showReasoning}
                  onCheckedChange={onShowReasoningChange}
                />
                <label htmlFor="show-reasoning" className="text-sm flex items-center gap-2">
                  {showReasoning ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                  Show AI Reasoning
                </label>
              </div>

              <div className="flex items-center gap-2">
                <Switch
                  id="auto-sync"
                  checked={autoSync}
                  onCheckedChange={onAutoSyncChange}
                />
                <label htmlFor="auto-sync" className="text-sm flex items-center gap-2">
                  <RotateCcw className="w-4 h-4" />
                  Auto-sync
                </label>
              </div>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};

export default EpisodeControls;
