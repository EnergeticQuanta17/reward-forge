import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { SHOWCASE_RUNS } from "@/pages/showcase/showcase-data";

/** Rendered in place of live studio pages when the backend is offline. */
export default function RecordedFallback() {
  return (
    <div className="mx-auto max-w-2xl space-y-5 p-8 text-center">
      <h1 className="font-heading text-2xl font-bold">Live GPU box offline</h1>
      <p className="text-muted-foreground">
        The live studio reads from a GPU machine that is not reachable right now. Recorded runs and the full
        results table work without it.
      </p>
      <div className="flex flex-wrap justify-center gap-3">
        {SHOWCASE_RUNS.map((r) => (
          <Button key={r.slug} asChild><Link to={`/showcase/${r.slug}`}>{r.title}</Link></Button>
        ))}
        <Button asChild variant="outline"><Link to="/results">Results table</Link></Button>
      </div>
    </div>
  );
}
