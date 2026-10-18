export type StudioPhase =
  | "ready"
  | "starting"
  | "training"
  | "paused"
  | "completed"
  | "stopped"
  | "failed"
  | "reconnecting";

export interface StudioViewState {
  phase: StudioPhase;
  sessionId: string | null;
  error: string | null;
  completionHandled: boolean;
}

export type StudioEvent =
  | { type: "START_REQUESTED"; sessionId: string | null }
  | { type: "START_ACCEPTED"; sessionId?: string | null }
  | { type: "START_REJECTED"; message: string }
  | { type: "PAUSED" }
  | { type: "RESUMED" }
  | { type: "COMPLETED"; sessionId?: string | null }
  | { type: "STOPPED" }
  | { type: "FAILED"; message: string }
  | { type: "DISCONNECTED" }
  | { type: "RECONNECTED"; reconciled: boolean };

export function isCurrentRunEvent(
  activeSessionId: string | null,
  activeRunId: string | null,
  event: { session_id?: string | null; run_id?: string | null },
): boolean {
  if (activeSessionId && event.session_id !== activeSessionId) return false;
  if (activeRunId && event.run_id && event.run_id !== activeRunId) return false;
  return true;
}

export const initialStudioState: StudioViewState = {
  phase: "ready",
  sessionId: null,
  error: null,
  completionHandled: false,
};

export function reduceStudioEvent(state: StudioViewState, event: StudioEvent): StudioViewState {
  switch (event.type) {
    case "START_REQUESTED":
      return { ...state, phase: "starting", sessionId: event.sessionId, error: null, completionHandled: false };
    case "START_ACCEPTED":
      if (state.completionHandled) return state;
      return { ...state, phase: "training", sessionId: event.sessionId ?? state.sessionId, error: null };
    case "START_REJECTED":
      return { ...state, phase: "ready", error: event.message };
    case "PAUSED":
      return state.phase === "training" ? { ...state, phase: "paused" } : state;
    case "RESUMED":
      return state.phase === "paused" ? { ...state, phase: "training" } : state;
    case "COMPLETED":
      if (state.completionHandled) return state;
      return { ...state, phase: "completed", sessionId: event.sessionId ?? state.sessionId, error: null, completionHandled: true };
    case "STOPPED":
      return { ...state, phase: "stopped", error: null };
    case "FAILED":
      return { ...state, phase: "failed", error: event.message };
    case "DISCONNECTED":
      return ["training", "paused", "starting"].includes(state.phase)
        ? { ...state, phase: "reconnecting", error: "Connection lost. Run state is unknown until the backend reconnects." }
        : state;
    case "RECONNECTED":
      return event.reconciled ? { ...state, phase: "training", error: null } : { ...state, phase: "reconnecting" };
  }
}

export interface RunSummary {
  completedEpisodes: number;
  latestReward: number | null;
  bestReward: number | null;
  recentAverage: number | null;
  targetMetEpisodes: number | null;
  target: number | null;
}

export function selectRunSummary(rewards: number[], target: number | null): RunSummary {
  const recorded = rewards.filter(Number.isFinite);
  const recent = recorded.slice(-10);
  return {
    completedEpisodes: recorded.length,
    latestReward: recorded.length ? recorded[recorded.length - 1] : null,
    bestReward: recorded.length ? Math.max(...recorded) : null,
    recentAverage: recent.length ? recent.reduce((total, reward) => total + reward, 0) / recent.length : null,
    targetMetEpisodes: target === null || recorded.length === 0 ? null : recorded.filter((reward) => reward >= target).length,
    target,
  };
}
