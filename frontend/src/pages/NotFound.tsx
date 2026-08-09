import { Link, useLocation } from "react-router-dom";
import { EmptyState } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { SearchX } from "lucide-react";

const NotFound = () => {
  const location = useLocation();

  return (
    <div className="studio-page flex min-h-[calc(100vh-3.5rem)] items-center justify-center">
      <EmptyState
        icon={SearchX}
        title="Workspace not found"
        description={`There is no RL Studio route at ${location.pathname}. Return to the research workspace to continue.`}
        action={<Button asChild><Link to="/overview">Return to research home</Link></Button>}
      />
    </div>
  );
};

export default NotFound;
