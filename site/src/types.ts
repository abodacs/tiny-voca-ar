import { z } from "zod";

export const EvidenceSchema = z.object({
  wer: z.number().nullable(),
  teacherWer: z.number().nullable(),
  vowels: z.number().nullable(),
  doubtfulVowels: z.number().int(),
  digitsExpected: z.number().int().nullable(),
  digitsCorrect: z.number().int().nullable(),
  audioSeconds: z.number().nullable(),
  synthesisSeconds: z.number().nullable(),
});

export const CaseSchema = z.object({
  id: z.string(),
  voice: z.string(),
  kind: z.string(),
  group: z.string().nullable(),
  word: z.string().nullable(),
  rivals: z.array(z.string()),
  arabic: z.string(),
  status: z.enum(["verified", "review"]),
  evidence: EvidenceSchema,
  audio: z.object({ student: z.string(), teacher: z.string().nullable() }),
});

export const ManifestSchema = z.object({
  source: z.string(),
  checkpoint: z.string(),
  voices: z.array(z.string()).min(1),
  cases: z.array(CaseSchema),
});

export type Case = z.infer<typeof CaseSchema>;
export type Evidence = z.infer<typeof EvidenceSchema>;
export type CaseStatus = Case["status"];

export interface LivePlayer {
  readonly playing: boolean;
  begin(): void;
  add(samples: Float32Array, rate: number): void;
  end(): boolean;
  stop(): void;
}

/** The fixed message shapes runtime/worker.js posts (verified against its payloads). */
export type WorkerMessage =
  | { type: "status"; text: string; progress?: number }
  | { type: "ready"; voices: string[]; sampleRate: number; vocos?: boolean }
  | { type: "sentence"; id: number; index: number; total: number; phonemes: string; audio: Float32Array; sampleRate: number }
  | { type: "done"; id: number; audio: Float32Array | null; sampleRate: number; phonemeTime: number; modelTime: number; vocosTime?: number; totalTime: number; streamOnly?: boolean; seconds?: number }
  | { type: "cancelled"; id: number }
  | { type: "error"; id?: number; message: string; plain?: boolean };
