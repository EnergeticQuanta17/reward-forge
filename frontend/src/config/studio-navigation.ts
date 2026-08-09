import type { LucideIcon } from "lucide-react";
import {
  Activity,
  Archive,
  Beaker,
  Blocks,
  Bot,
  BrainCircuit,
  ChartNoAxesCombined,
  CircleGauge,
  FlaskConical,
  Gamepad2,
  GitCompareArrows,
  ListOrdered,
  Puzzle,
  SearchCode,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";

export type NavigationItem = {
  label: string;
  description: string;
  to: string;
  icon: LucideIcon;
  end?: boolean;
};

export type NavigationGroup = {
  label: "Overview" | "Build" | "Run" | "Analyze" | "Compete";
  items: NavigationItem[];
};

export const studioNavigation: NavigationGroup[] = [
  {
    label: "Overview",
    items: [
      {
        label: "Research home",
        description: "System readiness and recent work",
        to: "/overview",
        icon: CircleGauge,
        end: true,
      },
    ],
  },
  {
    label: "Build",
    items: [
      { label: "Environments", description: "Choose the world", to: "/environments", icon: Gamepad2 },
      { label: "Algorithms", description: "Choose the learner", to: "/algorithms", icon: BrainCircuit },
      { label: "Reward design", description: "Shape the objective", to: "/reward-policy", icon: Sparkles },
      { label: "Customize env", description: "Bring local environments", to: "/environment-customization", icon: SlidersHorizontal },
      { label: "Custom algorithm", description: "Import an implementation", to: "/custom-algorithm-upload", icon: Puzzle },
    ],
  },
  {
    label: "Run",
    items: [
      { label: "Training Studio", description: "Train and monitor agents", to: "/dashboard", icon: Bot },
      { label: "Experiment queue", description: "Schedule research runs", to: "/experiment-queue", icon: ListOrdered },
      { label: "Hyperparameter search", description: "Search the parameter space", to: "/hyperparameter-optimization", icon: FlaskConical },
    ],
  },
  {
    label: "Analyze",
    items: [
      { label: "Past experiments", description: "Review and reproduce runs", to: "/past-experiments", icon: Archive },
      { label: "Explainability", description: "Inspect agent decisions", to: "/explainable-rl", icon: SearchCode },
    ],
  },
  {
    label: "Compete",
    items: [
      { label: "Playground", description: "Compare agents in arenas", to: "/playground", icon: Beaker },
    ],
  },
];

export function findNavigationItem(pathname: string): NavigationItem | undefined {
  return studioNavigation
    .flatMap((group) => group.items)
    .find((item) => item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`));
}

export const studioUtilityLinks = [
  { label: "Live run", to: "/dashboard", icon: Activity },
  { label: "Compare", to: "/past-experiments", icon: GitCompareArrows },
  { label: "Metrics", to: "/dashboard", icon: ChartNoAxesCombined },
  { label: "Components", to: "/algorithms", icon: Blocks },
] as const;
