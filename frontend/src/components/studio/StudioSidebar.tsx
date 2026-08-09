import { Atom, FlaskConical, Gamepad2 } from "lucide-react";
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
import { studioNavigation } from "@/config/studio-navigation";

export function StudioSidebar() {
  const { state } = useTrainingState();
  const { isMobile, setOpenMobile } = useSidebar();
  const { pathname } = useLocation();

  return (
    <Sidebar collapsible="icon" className="border-r-0">
      <SidebarHeader className="border-b border-sidebar-border p-2.5">
        <NavLink
          to="/overview"
          onClick={() => isMobile && setOpenMobile(false)}
          className="flex h-11 items-center gap-3 rounded-lg px-2 text-sidebar-foreground outline-none transition-colors hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-sidebar-ring"
        >
          <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-sidebar-primary text-sidebar-primary-foreground shadow-sm">
            <Atom className="size-4" />
          </span>
          <span className="min-w-0 group-data-[collapsible=icon]:hidden">
            <span className="block truncate font-heading text-sm font-semibold tracking-tight">RL Studio</span>
            <span className="block truncate font-mono text-[0.62rem] uppercase tracking-[0.12em] text-sidebar-foreground/55">Research workspace</span>
          </span>
        </NavLink>
      </SidebarHeader>

      <SidebarContent className="px-1.5 py-2">
        {studioNavigation.map((group) => (
          <SidebarGroup key={group.label} className="py-1.5">
            <SidebarGroupLabel className="h-7 px-2 font-mono text-[0.6rem] uppercase tracking-[0.14em] text-sidebar-foreground/45">
              {group.label}
            </SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                {group.items.map((item) => (
                  <SidebarMenuItem key={item.to}>
                    <SidebarMenuButton
                      asChild
                      isActive={item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`)}
                      tooltip={item.label}
                      className="h-9 gap-2.5 rounded-md px-2 text-sidebar-foreground/72 hover:bg-sidebar-accent hover:text-sidebar-accent-foreground data-[active=true]:bg-sidebar-accent data-[active=true]:font-medium data-[active=true]:text-sidebar-accent-foreground"
                    >
                      <NavLink to={item.to} end={item.end} onClick={() => isMobile && setOpenMobile(false)}>
                          <item.icon className="size-4" />
                          <span>{item.label}</span>
                      </NavLink>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        ))}
      </SidebarContent>

      <SidebarFooter className="border-t border-sidebar-border p-2.5">
        <div className="flex items-center gap-2 rounded-lg border border-sidebar-border bg-sidebar-accent/45 p-2 group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:border-transparent group-data-[collapsible=icon]:bg-transparent">
          <div className="grid size-7 shrink-0 place-items-center rounded-md bg-sidebar-primary/15 text-sidebar-primary">
            {state.isTraining ? <FlaskConical className="size-3.5 animate-pulse" /> : <Gamepad2 className="size-3.5" />}
          </div>
          <div className="min-w-0 group-data-[collapsible=icon]:hidden">
            <p className="truncate text-xs font-medium text-sidebar-foreground">{state.selectedEnvironment}</p>
            <p className="truncate font-mono text-[0.62rem] text-sidebar-foreground/50">{state.selectedAlgorithm} · {state.isTraining ? "running" : "draft"}</p>
          </div>
        </div>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}
