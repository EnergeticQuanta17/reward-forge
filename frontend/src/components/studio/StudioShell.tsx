import { Outlet } from "react-router-dom";
import type { CSSProperties } from "react";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { StudioSidebar } from "./StudioSidebar";
import { StudioTopbar } from "./StudioTopbar";

export function StudioShell() {
  return (
    <SidebarProvider defaultOpen className="min-h-screen" style={{ "--sidebar-width": "14.5rem" } as CSSProperties}>
      <StudioSidebar />
      <SidebarInset className="min-w-0 min-h-screen overflow-hidden">
        <StudioTopbar />
        <div className="min-h-0 flex-1 overflow-x-hidden">
          <Outlet />
        </div>
      </SidebarInset>
    </SidebarProvider>
  );
}
