import { Link, useLocation } from "react-router-dom";
import { EmptyState } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { SearchX } from "lucide-react";
import { useDocumentTitle } from "@/hooks/use-document-title";

const NotFound = () => {
  const location = useLocation();
  useDocumentTitle("Page not found");

  return (
    <div className="studio-page flex min-h-[calc(100vh-3.5rem)] items-center justify-center">
      <EmptyState
        icon={SearchX}
        title="Page not found"
        description={`There is no RL Studio page at ${location.pathname}.`}
        action={<Button asChild><Link to="/forge">Go to Forge</Link></Button>}
      />
    </div>
  );
};

export default NotFound;
