import raw from "./data/cases.json";
import runtime from "../public/runtime/assets/config.json";
import { ManifestSchema, type Case } from "./types";

const manifest = ManifestSchema.parse(raw);

export const cases: readonly Case[] = manifest.cases;
export const source = manifest.source;
export const checkpoint = manifest.checkpoint;
/** Voices of the case register, primary first (from the manifest, never typed here). */
export const CASE_VOICES: readonly string[] = manifest.voices;

/** The release the studio ships: v0.2.1 keeps the v0.2.0 weights and adds the Vocos post-filter. */
export const MODEL = {
  release: "v0.2.1",
  step: runtime.step,
  voices: runtime.voices as readonly string[],
  /** Checked when the page opens: the primary voice when the model has it, else its first voice. */
  defaultVoice: runtime.voices.includes("7003") ? "7003" : runtime.voices[0],
} as const;

/**
 * Friendly names for the model's voice slots, in config order. The site never shows a slot id: a slot
 * without a name here falls back to its own id, so a new voice still appears instead of disappearing.
 */
const VOICE_NAMES: readonly string[] = ["الراوي الأول", "الراوي الثاني"];

export const VOICES: ReadonlyArray<{ id: string; label: string }> = MODEL.voices.map((id, index) => ({
  id,
  label: VOICE_NAMES[index] ?? id,
}));

/** The friendly name of a voice, or its id when the model does not ship that voice. */
export const voiceLabel = (id: string): string => VOICES.find((voice) => voice.id === id)?.label ?? id;

const KIND_LABELS: Readonly<Record<string, string>> = {
  short: "قصيرة",
  medium: "متوسطة",
  long: "طويلة",
  numbers: "أرقام",
  phone: "هاتف",
  date: "تاريخ",
  order_id: "معرّف طلب",
  question: "سؤال",
  arabic: "عربية",
  code_switch: "مزج لغوي",
  h3: "أزواج دنيا",
};

/** Derived from the manifest so a new kind reaches the filter automatically. */
export const KINDS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "all", label: "كل الحالات" },
  ...[...new Set(cases.map((item) => item.kind))].map((id) => ({ id, label: kindLabel(id) })),
];

/** The Arabic name of a case kind, or the raw kind when no name is mapped yet. */
export function kindLabel(kind: string): string {
  return KIND_LABELS[kind] ?? kind;
}

export const PRESETS: ReadonlyArray<{ label: string; text: string }> = [
  { label: "تحية", text: "مَرْحَبًا! هَذَا نَمُوذَجٌ صَغِيرٌ يُحَوِّلُ النَّصَّ إِلَى كَلَامٍ، وَيَعْمَلُ كُلُّهُ فِي مُتَصَفِّحِكَ." },
  { label: "أرقام", text: "فِي الْمَكْتَبَةِ 125 كِتَابًا، وَثَمَنُ الْكِتَابِ 30 دِينَارًا." },
  { label: "سؤال", text: "هَلْ تَعْرِفُ الطَّرِيقَ إِلَى الْمَكْتَبَةِ الْعَامَّةِ؟" },
  { label: "حركات", text: "كَتَبَ الطَّالِبُ الدَّرْسَ. كُتِبَ الدَّرْسُ. هَذِهِ كُتُبٌ جَدِيدَةٌ." },
  { label: "حالة صعبة", text: "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%." },
  { label: "نص طويل", text: "ذَهَبَ الْوَلَدُ إِلَى الْمَكْتَبَةِ، ثُمَّ فَتَحَ الْكِتَابَ؛ وَقَرَأَ الْفَصْلَ الْأَوَّلَ. كَانَ فِي الْغُرْفَةِ صَمْتٌ، وَلَكِنَّ صَوْتَ الْوَرَقِ كَانَ يَتَحَرَّكُ بِهُدُوءٍ؛ فَاسْتَمَعَ إِلَيْهِ مُنْتَبِهًا. ثُمَّ جَاءَ الْمُدَرِّسُ، فَسَأَلَهُ عَنِ الْفِكْرَةِ الرَّئِيسَةِ؛ فَأَجَابَ بِثِقَةٍ. بَعْدَ ذَلِكَ، فَتَحَ الدَّفْتَرَ وَكَتَبَ مُلَخِّصًا قَصِيرًا، ثُمَّ أَعَادَ قِرَاءَةَ السَّطُورِ بِصَوْتٍ خَفِيضٍ. وَعِنْدَ الْغُرُوبِ، أَعَادَ الْكِتَابَ إِلَى رَفِّهِ؛ وَخَرَجَ مُبْتَسِمًا، لِأَنَّهُ تَعَلَّمَ شَيْئًا جَدِيدًا." },
];
