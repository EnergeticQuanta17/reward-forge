export type LifecycleStage = "Configure" | "Validate" | "Run" | "Evaluate" | "Compare";

export type RunStatus = "running" | "paused" | "queued" | "failed" | "completed" | "stopped";

export type RunRecord = {
  seed: number;
  status: RunStatus;
  progress: number;
  steps: number;
  episodes: number;
  meanReturn: number | null;
  meanLength: number | null;
  loss: number | null;
  started: string;
};

export type TimelineKind = "Config" | "Checkpoint" | "Evaluation" | "Incident";

export type TimelineEvent = {
  id: string;
  kind: TimelineKind;
  time: string;
  title: string;
  detail: string;
  meta: string;
};

export const lifecycleStages: Array<{
  label: LifecycleStage;
  description: string;
}> = [
  { label: "Configure", description: "Define the experiment" },
  { label: "Validate", description: "Catch invalid assumptions" },
  { label: "Run", description: "Monitor live learning" },
  { label: "Evaluate", description: "Test the success gate" },
  { label: "Compare", description: "Contrast seeds and variants" },
];

export const initialRunFleet: RunRecord[] = [
  { seed: 0, status: "running", progress: 58, steps: 58240, episodes: 312, meanReturn: 92.4, meanLength: 92.1, loss: 0.0032, started: "10:32:11" },
  { seed: 1, status: "running", progress: 46, steps: 45890, episodes: 276, meanReturn: 88.7, meanLength: 87.3, loss: 0.0036, started: "10:32:13" },
  { seed: 2, status: "running", progress: 41, steps: 41230, episodes: 258, meanReturn: 84.1, meanLength: 85.0, loss: 0.0038, started: "10:32:15" },
  { seed: 3, status: "queued", progress: 0, steps: 0, episodes: 0, meanReturn: null, meanLength: null, loss: null, started: "Queued" },
  { seed: 4, status: "queued", progress: 0, steps: 0, episodes: 0, meanReturn: null, meanLength: null, loss: null, started: "Queued" },
];

export const rewardSeries = [
  { steps: 0, mean: 4, confidence: [-12, 18] },
  { steps: 10000, mean: 42, confidence: [22, 64] },
  { steps: 20000, mean: 89, confidence: [56, 121] },
  { steps: 30000, mean: 128, confidence: [86, 169] },
  { steps: 40000, mean: 176, confidence: [132, 212] },
  { steps: 50000, mean: 214, confidence: [178, 246] },
  { steps: 60000, mean: 221, confidence: [190, 254] },
  { steps: 70000, mean: 226, confidence: [197, 257] },
  { steps: 80000, mean: 231, confidence: [204, 260] },
  { steps: 90000, mean: 228, confidence: [199, 257] },
  { steps: 100000, mean: 218, confidence: [184, 249] },
];

export const initialTimeline: TimelineEvent[] = [
  { id: "run-start", kind: "Config", time: "09:18:06", title: "Run started", detail: "Seed 0–4", meta: "config a1b2c3d" },
  { id: "config-change", kind: "Config", time: "09:32:14", title: "Config change", detail: "target_update_freq", meta: "10 → 50" },
  { id: "checkpoint-30", kind: "Checkpoint", time: "09:45:02", title: "Checkpoint", detail: "Step 30,000", meta: "ckpt_30k.pt" },
  { id: "eval-40", kind: "Evaluation", time: "10:06:41", title: "Eval checkpoint", detail: "Step 40,000", meta: "single-seed pass" },
  { id: "incident-plateau", kind: "Incident", time: "10:26:55", title: "Anomaly detected", detail: "Reward plateau", meta: "length drop" },
  { id: "checkpoint-55", kind: "Checkpoint", time: "10:40:12", title: "Checkpoint", detail: "Step 55,000", meta: "ckpt_55k.pt" },
];

export const validationChecks = [
  { label: "Environment contract", detail: "Observation and action spaces match DQN", status: "passed" },
  { label: "Deterministic seeds", detail: "Seeds 0–4 are unique and recorded", status: "passed" },
  { label: "Evaluation budget", detail: "100k steps and five seeds are declared", status: "passed" },
  { label: "Reward scale", detail: "No clipping or normalization drift detected", status: "passed" },
  { label: "Artifact destination", detail: "Local checkpoint directory is writable", status: "passed" },
] as const;

export const compareRows = [
  { seed: 0, steps: "58.2k", return: "92.4 ± 17.1", plateau: "No", outcome: "Collecting" },
  { seed: 1, steps: "45.9k", return: "88.7 ± 19.8", plateau: "No", outcome: "Collecting" },
  { seed: 2, steps: "41.2k", return: "84.1 ± 21.4", plateau: "Yes", outcome: "Investigate" },
  { seed: 3, steps: "—", return: "—", plateau: "—", outcome: "Queued" },
  { seed: 4, steps: "—", return: "—", plateau: "—", outcome: "Queued" },
] as const;
