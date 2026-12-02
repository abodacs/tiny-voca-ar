/// <reference types="node" />
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { cases } from "../data";
import { caseDataJson, caseExtras, type ListCase } from "./case-data";

const extras = caseExtras(cases);
/** What catalog.ts builds: each list button's fields joined with its entry. */
const joined: ListCase[] = cases.map((item, index) => ({
  ...extras[index], id: item.id, kind: item.kind, status: item.status, arabic: item.arabic,
}));

describe("case data sent to the case page", () => {
  it("has one entry per list row, with nothing the row's button carries", () => {
    expect(extras).toHaveLength(cases.length);
    for (const extra of extras) {
      expect(Object.keys(extra).sort()).toEqual(["audio", "evidence", "pairs", "voice", "word"]);
      expect(Object.keys(extra.evidence).sort()).toEqual(
        ["audioSeconds", "digitsCorrect", "digitsExpected", "doubtfulVowels", "synthesisSeconds", "teacherWer", "wer"]);
    }
  });

  it("gives catalog.ts every value it reads, as in the manifest", () => {
    joined.forEach((item, index) => {
      const source = cases[index];
      expect(item, item.id).toMatchObject({ voice: source.voice, word: source.word, audio: source.audio });
      // Every sent measurement equals the manifest's (the key list is checked above).
      expect({ ...source.evidence, ...item.evidence }, item.id).toEqual(source.evidence);
    });
  });

  it("points each minimal pair at its rivals' cases in the same voice", () => {
    cases.forEach((item, index) => {
      const rivals = extras[index].pairs.map((id) => cases.find((candidate) => candidate.id === id));
      expect(rivals.map((rival) => rival?.arabic), item.id).toEqual(item.rivals);
      for (const rival of rivals) expect(rival?.voice).toBe(item.voice);
    });
  });

  it("parses back from the page text, which no value can close early", () => {
    expect(JSON.parse(caseDataJson(cases))).toEqual(extras);
    const hostile = { ...cases[0], word: "</script><p>" };
    const text = caseDataJson([hostile]);
    expect(text).not.toContain("<");
    expect((JSON.parse(text) as Array<{ word: string }>)[0].word).toBe("</script><p>");
  });

  it("matches the fields the case page puts on each list button", () => {
    const page = readFileSync(fileURLToPath(new URL("../pages/cases.astro", import.meta.url)), "utf8");
    for (const field of ["data-id={item.id}", "data-kind={item.kind}", "data-kind-label={kindLabel(item.kind)}", "data-voice-label={voiceLabel(item.voice)}", "data-status={item.status}"]) expect(page).toContain(field);
    expect(page).toMatch(/class="clause-title[^"]*"[^>]*>\{item\.arabic\}</);
  });
});
