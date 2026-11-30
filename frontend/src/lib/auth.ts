import { useSyncExternalStore } from "react";
import { API_BASE } from "@/lib/backend";

/** Owner token (RLS_ADMIN_TOKEN on the backend). Stored only in this browser. */
const KEY = "rls_admin_token";
const listeners = new Set<() => void>();

export function getToken(): string | null {
  try {
    return localStorage.getItem(KEY) || null;
  } catch {
    return null;
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(KEY, token);
    else localStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: token simply not remembered */
  }
  listeners.forEach((l) => l());
}

export function useToken(): string | null {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getToken,
    () => null,
  );
}

/** Adds `Authorization: Bearer <token>` to every request aimed at the API base. Call once at startup. */
export function installAuthFetch(): void {
  if (typeof window === "undefined" || (window as unknown as { __rlsAuthFetch?: boolean }).__rlsAuthFetch) return;
  (window as unknown as { __rlsAuthFetch?: boolean }).__rlsAuthFetch = true;
  const original = window.fetch.bind(window);
  const apiOrigin = (() => {
    try {
      return new URL(API_BASE, window.location.origin);
    } catch {
      return null;
    }
  })();
  window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const token = getToken();
    if (!token || !apiOrigin) return original(input, init);
    const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    let target: URL;
    try {
      target = new URL(raw, window.location.origin);
    } catch {
      return original(input, init);
    }
    const sameApi = target.origin === apiOrigin.origin && target.pathname.startsWith(apiOrigin.pathname.replace(/\/$/, "") + "/");
    if (!sameApi) return original(input, init);
    const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
    if (!headers.has("Authorization")) headers.set("Authorization", `Bearer ${token}`);
    return original(input, { ...init, headers });
  };
}
