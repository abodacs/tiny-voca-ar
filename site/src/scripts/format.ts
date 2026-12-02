import type { Case, Evidence } from "../types";

/** Format a measured value, or an em dash when it was never measured. */
export const fmt = (value: number | null, places = 2) => (value === null ? "—" : value.toFixed(places));

export const stampText = (item: Pick<Case, "status">) => (item.status === "verified" ? "مُتحقَّق منه" : "بحاجة إلى مراجعة");

export const digitsText = (item: { evidence: Pick<Evidence, "digitsCorrect" | "digitsExpected"> }) =>
  item.evidence.digitsCorrect === null ? "—" : `${item.evidence.digitsCorrect}/${item.evidence.digitsExpected}`;
