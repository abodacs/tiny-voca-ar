import raw from "./data/cases.json";
import { ManifestSchema, type Case } from "./types";

const manifest = ManifestSchema.parse(raw);

export const cases: readonly Case[] = manifest.cases;
export const source = manifest.source;
export const checkpoint = manifest.checkpoint;

const KIND_LABELS: Readonly<Record<string, string>> = {
  short: "Short",
  medium: "Medium",
  long: "Long",
  numbers: "Numbers",
  phone: "Phone",
  date: "Date",
  order_id: "Order ID",
  question: "Question",
  arabic: "Arabic",
  code_switch: "Code switch",
  h3: "Minimal pairs",
};

/** Derived from the manifest so a new kind reaches the filter automatically. */
export const KINDS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "all", label: "All cases" },
  ...[...new Set(cases.map((item) => item.kind))].map((id) => ({ id, label: KIND_LABELS[id] ?? id })),
];

export const PRESETS: ReadonlyArray<{ label: string; text: string }> = [
  { label: "Greeting", text: "مَرْحَبًا! هَذَا نَمُوذَجٌ صَغِيرٌ يُحَوِّلُ النَّصَّ إِلَى كَلَامٍ، وَيَعْمَلُ كُلُّهُ فِي مُتَصَفِّحِكَ." },
  { label: "Numbers", text: "فِي الْمَكْتَبَةِ 125 كِتَابًا، وَثَمَنُ الْكِتَابِ 30 دِينَارًا." },
  { label: "Question", text: "هَلْ تَعْرِفُ الطَّرِيقَ إِلَى الْمَكْتَبَةِ الْعَامَّةِ؟" },
  { label: "Harakat", text: "كَتَبَ الطَّالِبُ الدَّرْسَ. كُتِبَ الدَّرْسُ. هَذِهِ كُتُبٌ جَدِيدَةٌ." },
  { label: "Hard case", text: "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%." },
];
