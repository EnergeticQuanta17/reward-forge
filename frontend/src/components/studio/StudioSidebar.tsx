import { useEffect, useState } from "react";
import { Atom, ChevronRight, Cpu, FlaskConical } from "lucide-react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from "@/components/ui/sidebar";
import { useTrainingState } from "@/context/TrainingContext";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { findNavigationItem, visibleNavigation, type NavigationGroup } from "@/config/studio-navigation";
import { IS_PUBLIC_MODE } from "@/config/public-mode";

export function StudioSidebar() {
  const { state } = useTrainingState();
  const { isMobile, setOpenMobile } = useSidebar();
  const { pathname } = useLocation();
  const activeItem = findNavigationItem(pathname);

  const isLabRoute =
    pathname.startsWith("/lab") ||
    pathname.startsWith("/dashboard") ||
    pathname.startsWith("/environments") ||
    pathname.startsWith("/algorithms") ||
    pathname.startsWith("/reward-policy") ||
    pathname.startsWith("/explainable-rl");
  const showTrainingWidget = !IS_PUBLIC_MODE && (isLabRoute || state.isTraining);

  return (
    <Sidebar collapsible="icon" className="border-r-0">
      <SidebarHeader className="border-b border-sidebar-border p-2.5">
        <NavLink
          to="/forge"
          onClick={() => isMobile && setOpenMobile(false)}
          className="flex h-11 items-center gap-3 rounded-lg px-2 text-sidebar-foreground outline-none transition-colors hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-sidebar-ring group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:px-0"
        >
          <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-sidebar-primary text-sidebar-primary-foreground shadow-sm">
            <Atom className="size-4" />
          </span>
          <span className="min-w-0 group-data-[collapsible=icon]:hidden">
            <span className="block truncate font-heading text-sm font-semibold tracking-tight">RL Studio</span>
            <span className="block truncate font-mono text-[0.6875rem] uppercase tracking-[0.1em] text-sidebar-foreground/70">Reward Forge</span>
          </span>
        </NavLink>
      </SidebarHeader>

      <SidebarContent className="px-1.5 py-2">
        {visibleNavigation.map((group, gIdx) => {
          const menu = (
            <SidebarMenu>
              {group.items.map((item) => (
                <SidebarMenuItem key={item.to} className="group-data-[collapsible=icon]:flex group-data-[collapsible=icon]:justify-center">
                  <SidebarMenuButton
                    asChild
                    isActive={activeItem?.to === item.to}
                    tooltip={`${item.label} — ${item.description}`}
                    className="h-auto min-h-12 items-start gap-2.5 rounded-md px-2 py-2 text-sidebar-foreground/80 hover:bg-sidebar-accent hover:text-sidebar-accent-foreground data-[active=true]:bg-sidebar-accent data-[active=true]:font-medium data-[active=true]:text-sidebar-accent-foreground group-data-[collapsible=icon]:items-center group-data-[collapsible=icon]:justify-center"
                  >
                    <NavLink to={item.to} end={item.end} onClick={() => isMobile && setOpenMobile(false)}>
                      <item.icon className="mt-0.5 size-4 group-data-[collapsible=icon]:mt-0" />
                      <span className="min-w-0 group-data-[collapsible=icon]:hidden">
                        <span className="block truncate text-xs font-medium">{item.label}</span>
                        <span className="mt-0.5 block whitespace-normal text-[0.6875rem] font-normal leading-4 text-sidebar-foreground/65">{item.description}</span>
                      </span>
                    </NavLink>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          );

          if (group.advanced) {
            return <AdvancedGroup key={group.label} group={group} activeTo={activeItem?.to}>{menu}</AdvancedGroup>;
          }
          return (
            <SidebarGroup key={group.label || `group-${gIdx}`} className="py-1.5 group-data-[collapsible=icon]:px-0">
              <SidebarGroupContent>{menu}</SidebarGroupContent>
            </SidebarGroup>
          );
        })}
      </SidebarContent>

      {showTrainingWidget && (
        <SidebarFooter className="border-t border-sidebar-border p-2.5">
          <div className="space-y-2 group-data-[collapsible=icon]:space-y-1">
            <div className="flex items-center gap-2 rounded-lg border border-sidebar-border bg-sidebar-accent/45 p-2 group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:border-transparent group-data-[collapsible=icon]:bg-transparent">
              <div className="grid size-7 shrink-0 place-items-center rounded-md bg-emerald-400/10 text-emerald-400">
                {state.isTraining ? <FlaskConical className="size-3.5 animate-pulse" /> : <Cpu className="size-3.5" />}
              </div>
              <div className="min-w-0 group-data-[collapsible=icon]:hidden">
                <p className="truncate text-xs font-medium text-sidebar-foreground">Training status</p>
                <p className="truncate font-mono text-[0.6875rem] text-sidebar-foreground/65">{state.selectedAlgorithm} · {state.isTraining ? "running" : "ready"}</p>
              </div>
            </div>
          </div>
        </SidebarFooter>
      )}
      <SidebarRail />
    </Sidebar>
  );
}

function AdvancedGroup({
  group,
  activeTo,
  children,
}: {
  group: NavigationGroup;
  activeTo: string | undefined;
  children: React.ReactNode;
}) {
  const containsActive = group.items.some((item) => item.to === activeTo);
  const [open, setOpen] = useState(containsActive);
  // Open automatically when navigating into an advanced route.
  useEffect(() => {
    if (containsActive) setOpen(true);
  }, [containsActive]);

  return (
    <Collapsible open={open} onOpenChange={setOpen} asChild>
      <SidebarGroup className="py-1.5 group-data-[collapsible=icon]:px-0">
        <SidebarGroupLabel asChild className="h-8 px-2 text-xs font-medium text-sidebar-foreground/70 hover:text-sidebar-foreground group-data-[collapsible=icon]:hidden">
          <CollapsibleTrigger className="flex w-full items-center gap-1.5">
            <ChevronRight className={`size-3.5 transition-transform ${open ? "rotate-90" : ""}`} />
            {group.label}
          </CollapsibleTrigger>
        </SidebarGroupLabel>
        {/* forceMount keeps items rendered so the icon-collapsed sidebar can still show them. */}
        <CollapsibleContent forceMount className="data-[state=closed]:hidden group-data-[collapsible=icon]:!block">
          <SidebarGroupContent>{children}</SidebarGroupContent>
        </CollapsibleContent>
      </SidebarGroup>
    </Collapsible>
  );
}
