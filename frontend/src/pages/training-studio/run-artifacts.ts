export interface RunArtifacts {
  run_id: string;
  model_available: boolean;
  model_url?: string | null;
  model_error?: string;
  video_status: "pending" | "saved" | "failed";
  video_url?: string | null;
  video_error?: string;
  provenance_url?: string | null;
  trace_url?: string | null;
  config_url: string;
  metrics_url: string;
}
