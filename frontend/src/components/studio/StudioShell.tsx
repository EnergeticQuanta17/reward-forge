import { Outlet } from "react-router-dom";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { StudioSidebar } from "./StudioSidebar";
import { StudioTopbar } from "./StudioTopbar";

export function StudioShell() {
  return (
    <SidebarProvider defaultOpen>
      <StudioSidebar />
      <SidebarInset className="min-w-0 overflow-hidden">
        <StudioTopbar />
        <div className="min-h-0 flex-1 overflow-x-hidden">
          <Outlet />
        </div>
      </SidebarInset>
    </SidebarProvider>
  );
}
