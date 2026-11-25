import { Cpu } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { GPU_BADGE_LABEL } from "@/lib/gpuEnvs";

export function GpuEnvBadge({ className = "" }: { className?: string }) {
  return (
    <Badge variant="outline" className={`w-fit shrink-0 whitespace-nowrap border-primary/40 bg-primary/10 text-xs text-primary ${className}`}>
      <Cpu className="mr-1 h-3 w-3" />
      {GPU_BADGE_LABEL}
    </Badge>
  );
}
