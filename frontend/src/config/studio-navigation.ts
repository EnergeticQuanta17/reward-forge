import type { LucideIcon } from "lucide-react";
import {
  Activity,
  Beaker,
  BrainCircuit,
  Boxes,
  FileChartColumn,
  FlaskConical,
  FolderKanban,
  Gamepad2,
  GitCompareArrows,
  ListOrdered,
  Network,
  Puzzle,
  PackageCheck,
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
  label: "Workspace" | "Operations" | "Resources" | "Compute" | "Test";
  items: NavigationItem[];
};

export const studioNavigation: NavigationGroup[] = [
  {
    label: "Workspace",
    items: [
      {
        label: "Policy Library",
        description: "Find and reuse evaluated policies",
        to: "/policies",
        icon: PackageCheck,
      },
      {
        label: "Projects",
        description: "Organize related hypotheses",
        to: "/overview",
        icon: FolderKanban,
        end: true,
      },
      {
        label: "Experiments",
        description: "Define a hypothesis and plan seeds",
        to: "/experiments",
        icon: FlaskConical,
      },
      {
        label: "Lineage",
        description: "Branch experiments and run ablations",
        to: "/experiments/lineage",
        icon: Network,
      },
    ],
  },
  {
    label: "Operations",
    items: [
      { label: "Training Studio", description: "Control one live learner in detail", to: "/dashboard", icon: Activity },
      { label: "Runs", description: "Monitor execution, queues, and incidents", to: "/experiment-queue", icon: ListOrdered },
      { label: "Compare", description: "Test variants across seeds and gates", to: "/past-experiments", icon: GitCompareArrows },
    ],
  },
  {
    label: "Resources",
    items: [
      { label: "Environments", description: "Select or customize the task world", to: "/environments", icon: Gamepad2 },
      { label: "Algorithms", description: "Select or import a learning method", to: "/algorithms", icon: BrainCircuit },
      { label: "Reward library", description: "Version the behavior objective", to: "/reward-policy", icon: Sparkles },
      { label: "Explainability", description: "Inspect decisions and pivotal steps", to: "/explainable-rl", icon: SearchCode },
    ],
  },
  {
    label: "Compute",
    items: [
      { label: "Custom algorithm", description: "Import a local implementation", to: "/custom-algorithm-upload", icon: Puzzle },
    ],
  },
  {
    label: "Test",
    items: [
      { label: "Playground", description: "Stress-test policies in controlled arenas", to: "/playground", icon: Beaker },
    ],
  },
];

export function findNavigationItem(pathname: string): NavigationItem | undefined {
  return studioNavigation
    .flatMap((group) => group.items)
    .filter((item) => item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`))
    .sort((left, right) => right.to.length - left.to.length)[0];
}

export const studioUtilityLinks = [
  { label: "Live run", to: "/dashboard", icon: Activity },
  { label: "Compare", to: "/past-experiments", icon: GitCompareArrows },
  { label: "Evidence", to: "/explainable-rl", icon: FileChartColumn },
  { label: "Resources", to: "/algorithms", icon: Boxes },
] as const;
