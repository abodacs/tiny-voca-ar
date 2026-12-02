/// <reference types="node" />
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import runtime from "../public/runtime/assets/config.json";
import { CASE_VOICES, cases, kindLabel, MODEL, VOICES, voiceLabel } from "./data";

const site = (path: string) => fileURLToPath(new URL(`../${path}`, import.meta.url));

describe("model the studio loads", () => {
  it("takes its voices and step from the shipped runtime config", () => {
    expect(MODEL.voices).toEqual(runtime.voices);
    expect(MODEL.voices).toEqual(runtime.model.speakers);
    expect(MODEL.step).toBe(runtime.step);
  });

  it("opens on a voice the model has", () => {
    expect(MODEL.voices).toContain(MODEL.defaultVoice);
  });

  it("ships the v0.2.0 voices, not the v0.1.0 slot names", () => {
    expect(runtime.voices).toEqual(["7001", "7003"]);
    expect(runtime.voices).not.toContain("F2");
    expect(runtime.voices).not.toContain("M2");
  });

  it("has a front end the worker can check against the model", () => {
    expect(runtime.frontend_fingerprint).toMatch(/^[0-9a-f]{64}$/);
    expect(existsSync(site("public/runtime/assets/text.py"))).toBe(true);
  });
});

describe("pages", () => {
  it.each(["src/pages/index.astro", "src/pages/cases.astro"])("%s types no voice name", (page) => {
    const source = readFileSync(site(page), "utf8");
    for (const name of ["F2", "M2", "7001", "7003"]) expect(source).not.toMatch(new RegExp(`\\b${name}\\b`));
  });
});

describe("friendly labels", () => {
  it("names every model voice without showing its slot id", () => {
    expect(VOICES.map((voice) => voice.id)).toEqual([...MODEL.voices]);
    for (const voice of VOICES) {
      expect(voice.label).not.toBe(voice.id);
      expect(voice.label).toMatch(/[؀-ۿ]/);
      expect(voiceLabel(voice.id)).toBe(voice.label);
    }
    expect(voiceLabel("unknown-voice")).toBe("unknown-voice");
  });

  it("names every case kind in Arabic", () => {
    for (const item of cases) expect(kindLabel(item.kind), item.kind).toMatch(/[؀-ۿ]/);
  });
});

describe("case register", () => {
  it("covers every voice of the model, primary first", () => {
    expect([...CASE_VOICES].sort()).toEqual([...runtime.voices].sort());
    expect(CASE_VOICES[0]).toBe(MODEL.defaultVoice);
  });

  it("gives each case a unique id and a known voice", () => {
    expect(new Set(cases.map((item) => item.id)).size).toBe(cases.length);
    for (const item of cases) expect(CASE_VOICES).toContain(item.voice);
  });

  it("has the same cases in every voice", () => {
    const perVoice = CASE_VOICES.map((voice) =>
      cases.filter((item) => item.voice === voice).map((item) => item.id.slice(voice.length + 1)).sort());
    for (const ids of perVoice) expect(ids).toEqual(perVoice[0]);
  });

  it("points every clip at a file in the build", () => {
    for (const item of cases) {
      expect(existsSync(site(`public${item.audio.student}`)), item.audio.student).toBe(true);
      if (item.audio.teacher) expect(existsSync(site(`public${item.audio.teacher}`)), item.audio.teacher).toBe(true);
    }
  });

  it("links each minimal pair to its rivals in the same voice", () => {
    for (const item of cases.filter((candidate) => candidate.kind === "h3")) {
      for (const rival of item.rivals) {
        const found = cases.filter((candidate) => candidate.arabic === rival && candidate.voice === item.voice);
        expect(found, `${item.id} -> ${rival}`).toHaveLength(1);
      }
    }
  });
});
