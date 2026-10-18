import { useState } from "react";
import { ArrowUpRight, Footprints, Hand, Mountain, RotateCcw } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";

const skills = [
  { name: "Climb stairs", category: "Locomotion", icon: Mountain, goal: "Step up and down while keeping balance.", requirements: "A stair terrain scene, foot contacts, and a curriculum for step height." },
  { name: "Recover from a push", category: "Recovery", icon: RotateCcw, goal: "Regain balance after an unexpected disturbance.", requirements: "Controlled external pushes, randomized directions, and recovery-time measurements." },
  { name: "Carry a box", category: "Whole-body control", icon: Hand, goal: "Grasp a box and walk without dropping it.", requirements: "Grasp contacts, object dynamics, and a whole-body humanoid model." },
  { name: "Walk on uneven ground", category: "Locomotion", icon: Footprints, goal: "Cross rough terrain with stable foot placement.", requirements: "Heightfield terrain, randomized friction, and foot-clearance measurements." },
];

export function PlannedHumanoidSkills() {
  const [selected, setSelected] = useState<(typeof skills)[number] | null>(null);
  return <>
    <p className="policy-gallery-note">Applications to build next. These skills have no trained checkpoints yet.</p>
    <div className="policy-planned-grid">
      {skills.map(skill => <button type="button" className="policy-planned-card" key={skill.name} aria-label={`Explore ${skill.name}`} onClick={() => setSelected(skill)}>
        <skill.icon aria-hidden="true" />
        <span><strong>{skill.name}</strong><small>{skill.category} · Planned</small></span>
        <ArrowUpRight aria-hidden="true" />
      </button>)}
    </div>
    <Dialog open={Boolean(selected)} onOpenChange={open => { if (!open) setSelected(null); }}>
      <DialogContent>
        <DialogHeader><DialogTitle>{selected?.name}</DialogTitle><DialogDescription>{selected?.goal}</DialogDescription></DialogHeader>
        <p>No trained checkpoint or rollout is available for this skill.</p>
        <div><strong>Simulator requirements</strong><p className="text-sm text-muted-foreground mt-2">{selected?.requirements}</p></div>
        <p className="text-sm text-muted-foreground">Evaluation must measure task completion, falls, and robustness across held-out seeds before this can become a reusable policy.</p>
      </DialogContent>
    </Dialog>
  </>;
}
