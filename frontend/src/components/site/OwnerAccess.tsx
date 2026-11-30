import { useState } from "react";
import { KeyRound } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { IS_PUBLIC_BUILD, IS_SHOWCASE_ONLY } from "@/config/public-mode";
import { getToken, setToken } from "@/lib/auth";

/** Owner token field. The token lives only in this browser's localStorage and is verified by the backend. */
export function OwnerAccess() {
  const [value, setValue] = useState("");
  if (!IS_PUBLIC_BUILD || IS_SHOWCASE_ONLY) return null;
  const has = !!getToken();
  const apply = (t: string | null) => {
    setToken(t);
    window.location.reload();
  };
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button type="button" aria-label="Owner access" className="grid size-8 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground">
          <KeyRound className={`size-3.5 ${has ? "text-primary" : ""}`} />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-72 space-y-2 text-sm">
        <p className="font-semibold">Owner access</p>
        <p className="text-xs text-muted-foreground">
          Visitors can browse but not start runs. The owner pastes the admin token here; it stays in this browser only.
        </p>
        {has ? (
          <Button size="sm" variant="outline" onClick={() => apply(null)}>Sign out (clear token)</Button>
        ) : (
          <form onSubmit={(e) => { e.preventDefault(); if (value.trim()) apply(value.trim()); }} className="flex gap-2">
            <Input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} placeholder="Admin token" />
            <Button size="sm" type="submit">Save</Button>
          </form>
        )}
      </PopoverContent>
    </Popover>
  );
}
