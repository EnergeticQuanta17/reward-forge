import { Link } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { PageHeader } from '@/components/studio';

export default function HyperparameterOptimization() {
  return <main className="studio-page space-y-6">
    <PageHeader eyebrow="Research roadmap" title="Hyperparameter search"
      description="Automated study execution is not available in this release." />
    <Card>
      <CardHeader><CardTitle>Search execution unavailable</CardTitle></CardHeader>
      <CardContent className="space-y-4">
        <p>This page has no study runner. No trials, rewards, progress, or parameter importance have been measured here.</p>
        <p>Use Training Studio to run a learner with explicit parameters and seeds, then compare persisted runs.</p>
        <div className="flex flex-wrap gap-3">
          <Button asChild><Link to="/dashboard">Open Training Studio</Link></Button>
          <Button asChild variant="outline"><Link to="/past-experiments">Compare runs</Link></Button>
        </div>
      </CardContent>
    </Card>
  </main>;
}
