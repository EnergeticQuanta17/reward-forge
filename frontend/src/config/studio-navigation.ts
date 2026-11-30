import type { LucideIcon } from "lucide-react";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { Beaker, FlaskConical, Info, PackageCheck, Sparkles } from "lucide-react";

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
  /** Operator-only group: rendered collapsed in dev and hidden entirely in public mode. */
  advanced?: boolean;
};

export const studioNavigation: NavigationGroup[] = [
  {
    label: "",
    items: [
      {
        label: "Live Studio",
        description: "Describe a goal, get a policy",
        to: "/forge",
        icon: Sparkles,
      },
      {
        label: "Policies",
        description: "Find and reuse evaluated policies",
        to: "/policies",
        icon: PackageCheck,
      },
      {
        label: "How it works",
        description: "What this is and how it works",
        to: "/about",
        icon: Info,
      },
    ],
  },
  {
    label: "Advanced",
    advanced: true,
    items: [
      {
        label: "Experiments",
        description: "Hypotheses, runs, lineage & compare",
        to: "/experiments",
        icon: FlaskConical,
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

/** Navigation groups visible for the current build (advanced tools are hidden in public mode). */
export const visibleNavigation: NavigationGroup[] = studioNavigation.filter((g) => !(g.advanced && IS_PUBLIC_MODE));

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

export const studioUtilityLinks = visibleNavigation.flatMap((group) =>
  group.items.map(({ label, to, icon }) => ({ label, to, icon })),
);
