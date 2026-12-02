import type { Case, Evidence } from "../types";

/**
 * What /cases/ sends to catalog.ts as JSON (#case-data): one entry per list button, in list order, with only
 * the fields the script reads that the button does not carry. The button holds the id, kind and status (data
 * attributes), the Arabic text and the order.
 */
export interface CaseExtra {
  voice: string;
  /** The word a minimal pair turns on (h3 cases), else null. */
  word: string | null;
  /** Ids of the minimal-pair rivals in the same voice, resolved here once instead of searched in the browser. */
  pairs: string[];
  evidence: Omit<Evidence, "vowels">;
  audio: Case["audio"];
}

/** A case as catalog.ts sees it: its list button's fields joined with its extra. */
export type ListCase = Pick<Case, "id" | "kind" | "status" | "arabic"> & CaseExtra;

export function caseExtras(cases: readonly Case[]): CaseExtra[] {
  return cases.map((item) => {
    const { wer, teacherWer, doubtfulVowels, digitsExpected, digitsCorrect, audioSeconds, synthesisSeconds } = item.evidence;
    return {
      voice: item.voice,
      word: item.word,
      pairs: item.rivals.flatMap((arabic) => {
        const rival = cases.find((candidate) => candidate.arabic === arabic && candidate.voice === item.voice);
        return rival ? [rival.id] : [];
      }),
      evidence: { wer, teacherWer, doubtfulVowels, digitsExpected, digitsCorrect, audioSeconds, synthesisSeconds },
      audio: item.audio,
    };
  });
}

/** The text of the page's JSON script element: "<" escaped, so no value can end the element early. */
export const caseDataJson = (cases: readonly Case[]) => JSON.stringify(caseExtras(cases)).replace(/</g, "\\u003c");
