import { ArrowDown, ArrowRight, GitBranch } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { formatValue, type AblationStudy, type LineageNode } from "./experiment-lineage-data";

import { parameterName } from "./lineage-parameter-name";

type Props = {
  parent: LineageNode;
  child: LineageNode;
  study?: AblationStudy;
  onClose: () => void;
  onInspectChild: () => void;
  restoreFocus: () => void;
};

export default function LineageTransitionDialog({ parent, child, study, onClose, onInspectChild, restoreFocus }: Props) {
  return <Dialog open onOpenChange={open => { if (!open) onClose(); }}>
    <DialogContent overlayClassName="z-[70]" className="lineage-transition-dialog z-[80] sm:max-w-3xl" onEscapeKeyDown={event => { event.preventDefault(); event.stopPropagation(); onClose(); }} onKeyDown={event => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); onClose(); } }} onCloseAutoFocus={event => { event.preventDefault(); restoreFocus(); }}>
      <DialogHeader>
        <span className="policy-eyebrow"><GitBranch size={14} /> Parent → child</span>
        <DialogTitle>Experiment transition</DialogTitle>
        <DialogDescription>Changes recorded when this child was created from its immediate parent.</DialogDescription>
      </DialogHeader>
      <div className="lineage-transition-route">
        {[parent, child].map((node, index) => <div key={node.id}>
          <span className="lineage-transition-caption">{index === 0 ? "Parent experiment · before" : "Child experiment · after"}</span>
          <h3>{node.name}</h3>
          <p>{node.environment_id} · {node.algorithm_id} · <strong>{node.status}</strong></p>
          <code>{node.config_hash}</code>
        </div>)}
        <ArrowDown className="lineage-transition-arrow" size={18} aria-hidden="true" />
      </div>
      <section className="lineage-transition-hypothesis">
        <h3>What this experiment tests</h3>
        <p>{child.hypothesis || "No hypothesis was recorded for this experiment."}</p>
        <small>{child.relation === "ablation" ? "Ablation variant" : "Branch experiment"}{child.status === "draft" ? " · Planned configuration changes; this experiment has not run yet." : ` · Experiment status: ${child.status}.`}</small>
      </section>
      <section className="lineage-transition-changes" aria-label="Recorded parameter changes">
        <h3>{child.change_set.length} recorded parameter {child.change_set.length === 1 ? "change" : "changes"}</h3>
        {child.change_set.length === 0 && <p>No configuration changes were recorded for this transition.</p>}
        {child.change_set.map(change => <article key={change.path} className="lineage-transition-change">
          <h4>{parameterName(change.path)}</h4>
          <code className="lineage-transition-path">{change.path}</code>
          <div className="lineage-transition-values">
            <div><span>Before · parent</span><code>{formatValue(change.before)}</code></div>
            <ArrowRight size={18} aria-hidden="true" />
            <div><span>After · child</span><code>{formatValue(change.after)}</code></div>
          </div>
        </article>)}
      </section>
      {study && <section className="lineage-transition-hypothesis"><h3>Ablation study: {study.name}</h3><p>Varied parameter: {parameterName(study.parameter_path)}</p><code>{study.parameter_path}</code>{study.fixed_controls.length > 0 && <p>Recorded fixed controls: {study.fixed_controls.join(", ")}</p>}</section>}
      <div className="lineage-transition-actions"><Button variant="outline" onClick={onClose}>Back to tree</Button><Button onClick={onInspectChild}>Inspect child experiment <ArrowRight size={16} /></Button></div>
    </DialogContent>
  </Dialog>;
}
