import { Atom, Cpu, FlaskConical } from "lucide-react";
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
import { findNavigationItem, studioNavigation } from "@/config/studio-navigation";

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
  const showTrainingWidget = isLabRoute || state.isTraining;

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
            <span className="block truncate font-mono text-[0.62rem] uppercase tracking-[0.12em] text-sidebar-foreground/55">Reward Forge</span>
          </span>
        </NavLink>
      </SidebarHeader>

      <SidebarContent className="px-1.5 py-2">
        {studioNavigation.map((group, gIdx) => (
          <SidebarGroup key={group.label || `group-${gIdx}`} className="py-1.5 group-data-[collapsible=icon]:px-0">
            {group.label ? (
              <SidebarGroupLabel className="h-7 px-2 font-mono text-[0.6rem] uppercase tracking-[0.14em] text-sidebar-foreground/45">
                {group.label}
              </SidebarGroupLabel>
            ) : null}
            <SidebarGroupContent>
              <SidebarMenu>
                {group.items.map((item) => (
                  <SidebarMenuItem key={item.to} className="group-data-[collapsible=icon]:flex group-data-[collapsible=icon]:justify-center">
                    <SidebarMenuButton
                      asChild
                      isActive={activeItem?.to === item.to}
                      tooltip={`${item.label} — ${item.description}`}
                      className="h-auto min-h-12 items-start gap-2.5 rounded-md px-2 py-2 text-sidebar-foreground/72 hover:bg-sidebar-accent hover:text-sidebar-accent-foreground data-[active=true]:bg-sidebar-accent data-[active=true]:font-medium data-[active=true]:text-sidebar-accent-foreground group-data-[collapsible=icon]:items-center group-data-[collapsible=icon]:justify-center"
                    >
                      <NavLink to={item.to} end={item.end} onClick={() => isMobile && setOpenMobile(false)}>
                          <item.icon className="mt-0.5 size-4 group-data-[collapsible=icon]:mt-0" />
                          <span className="min-w-0 group-data-[collapsible=icon]:hidden">
                            <span className="block truncate text-xs font-medium">{item.label}</span>
                            <span className="mt-0.5 block whitespace-normal text-[0.6rem] font-normal leading-3.5 text-sidebar-foreground/45">{item.description}</span>
                          </span>
                      </NavLink>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        ))}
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
                <p className="truncate font-mono text-[0.6rem] text-sidebar-foreground/50">{state.selectedAlgorithm} · {state.isTraining ? "running" : "ready"}</p>
              </div>
            </div>
          </div>
        </SidebarFooter>
      )}
      <SidebarRail />
    </Sidebar>
  );
}
