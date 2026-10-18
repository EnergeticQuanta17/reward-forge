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
  label: string;
  items: NavigationItem[];
};

export const studioNavigation: NavigationGroup[] = [
  {
    label: "",
    items: [
      {
        label: "Forge",
        description: "Describe a goal, get a policy",
        to: "/forge",
        icon: Sparkles,
      },
      {
        label: "Experiments",
        description: "Hypotheses, runs, lineage & compare",
        to: "/experiments",
        icon: FlaskConical,
      },
      {
        label: "Policies",
        description: "Find and reuse evaluated policies",
        to: "/policies",
        icon: PackageCheck,
      },
      {
        label: "Lab",
        description: "Manual training and analysis tools",
        to: "/lab",
        icon: Beaker,
      },
    ],
  },
];

export function findNavigationItem(pathname: string): NavigationItem | undefined {
  const direct = studioNavigation
    .flatMap((group) => group.items)
    .filter((item) => item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`))
    .sort((left, right) => right.to.length - left.to.length)[0];
  if (direct) return direct;

  if (
    pathname.startsWith("/experiments") ||
    pathname.startsWith("/overview") ||
    pathname.startsWith("/past-experiments") ||
    pathname.startsWith("/experiment-queue")
  ) {
    return studioNavigation.flatMap((g) => g.items).find((i) => i.to === "/experiments");
  }
  if (
    pathname.startsWith("/dashboard") ||
    pathname.startsWith("/environments") ||
    pathname.startsWith("/algorithms") ||
    pathname.startsWith("/reward-policy") ||
    pathname.startsWith("/explainable-rl")
  ) {
    return studioNavigation.flatMap((g) => g.items).find((i) => i.to === "/lab");
  }
  return undefined;
}

export const studioUtilityLinks = [
  { label: "Forge", to: "/forge", icon: Sparkles },
  { label: "Experiments", to: "/experiments", icon: FlaskConical },
  { label: "Policies", to: "/policies", icon: PackageCheck },
  { label: "Lab", to: "/lab", icon: Beaker },
] as const;
