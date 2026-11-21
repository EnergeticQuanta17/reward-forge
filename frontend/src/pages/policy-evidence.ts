import { EVIDENCE_COPY } from "@/lib/evidence";

/**
 * Plain-language label for a gate decision or candidate status.
 * "inconclusive" describes result strength, so it uses the shared evidence vocabulary;
 * pass/fail outcomes stay literal.
 */
export function gateLabel(decision: string | null | undefined): string {
  switch (decision) {
    case "passed":
    case "eligible":
      return "Passed";
    case "failed":
      return "Did not pass";
    case "inconclusive":
      return EVIDENCE_COPY.exploratory.label;
    case null:
    case undefined:
    case "":
      return "Not recorded";
    default: {
      const words = decision.replace(/_/g, " ");
      return `${words.charAt(0).toUpperCase()}${words.slice(1)}`;
    }
  }
}
