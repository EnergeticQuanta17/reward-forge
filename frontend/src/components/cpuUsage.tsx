
import { Progress } from '@/components/ui/progress';
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip';

const CpuUsageMeter = ({ coreUsage }: { coreUsage: number[] }) => {
  const avgUsage = coreUsage.length > 0
    ? coreUsage.reduce((a, b) => a + b, 0) / coreUsage.length
    : 0;

  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <div className="w-32 cursor-pointer">
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-muted-foreground">CPU</span>
              <span className="font-medium">{avgUsage.toFixed(0)}%</span>
            </div>
            <Progress value={avgUsage} className="h-2" />
          </div>
        </TooltipTrigger>
        <TooltipContent>
          <div className="p-2">
            <p className="font-bold mb-2">CPU Core Usage</p>
            <div className="grid grid-cols-4 gap-x-4 gap-y-2">
              {coreUsage.map((usage, i) => (
                <div key={i} className="text-center">
                  <span className="text-xs text-muted-foreground">C{i + 1}</span>
                  <Progress value={usage} className="h-2 my-1" />
                  <span className="text-xs font-medium">{usage.toFixed(0)}%</span>
                </div>
              ))}
            </div>
          </div>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
};

export default CpuUsageMeter;
