import type { Case } from "../types";

/** Format a measured value, or an em dash when it was never measured. */
export const fmt = (value: number | null, places = 2) => (value === null ? "—" : value.toFixed(places));

export const stampText = (item: Case) => (item.status === "verified" ? "VERIFIED" : "NEEDS REVIEW");

export const digitsText = (item: Case) =>
  item.evidence.digitsCorrect === null ? "—" : `${item.evidence.digitsCorrect}/${item.evidence.digitsExpected}`;
