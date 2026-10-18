// Keep requests on the page's origin so forwarded ports also carry API/media/WS traffic.
export const API_BASE = (import.meta.env.VITE_API_URL || "/backend").replace(/\/$/, "");
const socketUrl = new URL(`${API_BASE}/ws`, typeof window === "undefined" ? "http://localhost:8080" : window.location.origin);
socketUrl.protocol = socketUrl.protocol === "https:" ? "wss:" : "ws:";
export const WEBSOCKET_URL = import.meta.env.VITE_WS_URL || socketUrl.toString();

export function backendAsset(path: string): string {
  return `${API_BASE}/${path.replace(/^\//, "")}`;
}
