import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import {
  SkipBack,
  ChevronLeft,
  ChevronsLeft,
  Pause,
  Play,
  ChevronRight,
  ChevronsRight,
  SkipForward,
  MapPin
} from 'lucide-react';

interface TimelineStep {
  step: number;
  reward: number;
}

interface TimelineScrubberProps {
  currentStep: number;
  totalSteps: number;
  isPlaying: boolean;
  timelineSteps: TimelineStep[];
  onStepChange: (step: number) => void;
  onPlayPause: () => void;
  onSkipToStart: () => void;
  onSkipToEnd: () => void;
  onStepBack: () => void;
  onStepForward: () => void;
  onStepBack10?: () => void;
  onStepForward10?: () => void;
}

const TimelineScrubber: React.FC<TimelineScrubberProps> = ({
  currentStep,
  totalSteps,
  isPlaying,
  timelineSteps = [],
  onStepChange,
  onPlayPause,
  onSkipToStart = () => onStepChange(1),
  onSkipToEnd = () => onStepChange(totalSteps),
  onStepBack = () => onStepChange(Math.max(1, currentStep - 1)),
  onStepForward = () => onStepChange(Math.min(totalSteps, currentStep + 1)),
  onStepBack10,
  onStepForward10
}) => {
  const safeTimelineSteps = Array.isArray(timelineSteps) ? timelineSteps : [];
  const getStepColor = (reward: number) => {
    if (reward > 0) return 'bg-success';
    if (reward < 0) return 'bg-destructive';
    return 'bg-muted';
  };

  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2">
          <MapPin className="w-5 h-5" />
          Episode timeline
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Timeline Visualization */}
        <div className="relative">
          <Slider
            value={[currentStep]}
            onValueChange={(value) => onStepChange(value[0])}
            max={totalSteps}
            min={1}
            step={1}
            className="w-full"
          />
          
          {/* Timeline Markers */}
          <div className="relative h-2 mt-2 bg-muted rounded-full overflow-hidden">
            <div 
              className="absolute top-0 left-0 h-full bg-primary/30 transition-all duration-300"
              style={{ width: `${(currentStep / totalSteps) * 100}%` }}
            />
            
            {/* Step Markers */}
            <div className="absolute inset-0 flex items-center">
              {safeTimelineSteps.map((step, index) => (
                <div
                  key={step.step}
                  className={`absolute w-1 h-full ${getStepColor(step.reward)} cursor-pointer transition-all hover:scale-y-150`}
                  style={{ left: `${(step.step / totalSteps) * 100}%` }}
                  onClick={() => onStepChange(step.step)}
                  title={`Step ${step.step}: ${step.reward > 0 ? '+' : ''}${step.reward} reward`}
                />
              ))}
            </div>
            
            {/* Current Position Indicator */}
            <div
              className="absolute top-0 h-full w-0.5 bg-primary transition-all duration-300"
              style={{ left: `${(currentStep / totalSteps) * 100}%` }}
            />
          </div>
        </div>

        {/* Playback Controls */}
        <div className="flex items-center justify-center gap-2 flex-wrap">
          <Button variant="outline" size="sm" onClick={onSkipToStart} title="Skip to start">
            <SkipBack className="w-4 h-4" />
          </Button>
          {onStepBack10 && (
            <Button variant="outline" size="sm" onClick={onStepBack10} title="Back 10 steps">
              <ChevronsLeft className="w-4 h-4" />
              <span className="ml-1 text-xs">10</span>
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={onStepBack} title="Back 1 step">
            <ChevronLeft className="w-4 h-4" />
            <span className="ml-1 text-xs">1</span>
          </Button>
          <Button onClick={onPlayPause} className="px-6">
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            <span className="ml-2">{isPlaying ? 'Pause' : 'Play'}</span>
          </Button>
          <Button variant="outline" size="sm" onClick={onStepForward} title="Forward 1 step">
            <span className="mr-1 text-xs">1</span>
            <ChevronRight className="w-4 h-4" />
          </Button>
          {onStepForward10 && (
            <Button variant="outline" size="sm" onClick={onStepForward10} title="Forward 10 steps">
              <span className="mr-1 text-xs">10</span>
              <ChevronsRight className="w-4 h-4" />
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={onSkipToEnd} title="Skip to end">
            <SkipForward className="w-4 h-4" />
          </Button>
        </div>

        {/* Step Counter */}
        <div className="text-center font-mono text-xs text-muted-foreground">
          Step {currentStep} of {totalSteps}
        </div>

        {/* Timeline Legend */}
        <div className="flex items-center justify-center gap-4 text-xs">
          <div className="flex items-center gap-1">
            <div className="h-2 w-2 rounded-full bg-success" />
            <span>Positive Reward</span>
          </div>
          <div className="flex items-center gap-1">
            <div className="h-2 w-2 rounded-full bg-destructive" />
            <span>Negative Reward</span>
          </div>
          <div className="flex items-center gap-1">
            <div className="h-2 w-2 rounded-full bg-primary" />
            <span>Current Step</span>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};

export default TimelineScrubber;
