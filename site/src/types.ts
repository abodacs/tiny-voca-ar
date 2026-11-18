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
  cases: z.array(CaseSchema),
});

export type Case = z.infer<typeof CaseSchema>;
export type Evidence = z.infer<typeof EvidenceSchema>;
export type CaseStatus = Case["status"];

export interface WorkerMessage {
  type: "status" | "ready" | "sentence" | "done" | "error";
  text?: string;
  progress?: number;
  sampleRate?: number;
  voices?: string[];
  id?: number;
  index?: number;
  total?: number;
  phonemes?: string;
  audio?: Float32Array;
  totalTime?: number;
  phonemeTime?: number;
  modelTime?: number;
  message?: string;
  plain?: boolean;
}
