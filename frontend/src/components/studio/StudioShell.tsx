import { Outlet, useLocation } from "react-router-dom";
import { useBackendStatus } from "@/context/BackendStatus";
import { OfflineBanner } from "@/components/site/OfflineBanner";
import RecordedFallback from "@/pages/RecordedFallback";
import { IS_PUBLIC_BUILD } from "@/config/public-mode";
import type { CSSProperties } from "react";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { StudioSidebar } from "./StudioSidebar";
import { StudioTopbar } from "./StudioTopbar";

export function StudioShell() {
  const { status } = useBackendStatus();
  const { pathname } = useLocation();
  const liveOnly = /^\/(forge|policies)/.test(pathname);
  const showFallback = IS_PUBLIC_BUILD && status === "offline" && liveOnly;
  return (
    <SidebarProvider defaultOpen className="min-h-screen" style={{ "--sidebar-width": "14.5rem" } as CSSProperties}>
      <StudioSidebar />
      <SidebarInset className="min-w-0 min-h-screen overflow-hidden">
        <StudioTopbar />
        <OfflineBanner />
        <div className="min-h-0 flex-1 overflow-x-hidden">
          {showFallback ? <RecordedFallback /> : <Outlet />}
        </div>
      </SidebarInset>
    </SidebarProvider>
  );
}
