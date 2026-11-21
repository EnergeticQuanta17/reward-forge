import { Link, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { useDocumentTitle } from "@/hooks/use-document-title";
import { IS_PUBLIC_MODE } from "@/config/public-mode";

const NotFound = () => {
  const location = useLocation();
  useDocumentTitle("Page not found");

  return (
    <main className="studio-page flex min-h-[calc(100vh-3.5rem)] items-center justify-center">
      <div className="max-w-md space-y-5 text-center">
        <h1 className="font-heading text-2xl font-semibold tracking-tight text-foreground sm:text-[1.75rem]">
          This page does not exist
        </h1>
        <p className="text-sm leading-6 text-muted-foreground sm:text-base">
          We could not find anything at{" "}
          <code className="break-all rounded bg-muted px-1.5 py-0.5 font-mono text-xs text-foreground">{location.pathname}</code>
          {IS_PUBLIC_MODE ? ". The link may be old or mistyped." : ". Check the address, or pick one of these instead."}
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3">
          <Button asChild>
            <Link to="/">Home</Link>
          </Button>
          <Button asChild variant="outline">
            <Link to="/showcase">Showcase</Link>
          </Button>
          <Button asChild variant="outline">
            <Link to="/forge">Forge</Link>
          </Button>
        </div>
      </div>
    </main>
  );
};

export default NotFound;
