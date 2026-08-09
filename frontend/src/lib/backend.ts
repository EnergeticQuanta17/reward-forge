const browserHost = typeof window === "undefined" ? "localhost" : window.location.hostname;
const httpProtocol = typeof window !== "undefined" && window.location.protocol === "https:" ? "https" : "http";
const wsProtocol = httpProtocol === "https" ? "wss" : "ws";

export const API_BASE = import.meta.env.VITE_API_URL ?? `${httpProtocol}://${browserHost}:8000`;
export const WEBSOCKET_URL = import.meta.env.VITE_WS_URL ?? `${wsProtocol}://${browserHost}:8000/ws`;

export function backendAsset(path: string): string {
  return `${API_BASE}/${path.replace(/^\//, "")}`;
}
