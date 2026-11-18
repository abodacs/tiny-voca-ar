import raw from "./data/cases.json";
import { ManifestSchema, type Case } from "./types";

const manifest = ManifestSchema.parse(raw);

export const cases: readonly Case[] = manifest.cases;
export const source = manifest.source;
export const checkpoint = manifest.checkpoint;

export const KINDS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "all", label: "All clauses" },
  { id: "short", label: "Short" },
  { id: "medium", label: "Medium" },
  { id: "long", label: "Long" },
  { id: "numbers", label: "Numbers" },
  { id: "phone", label: "Phone" },
  { id: "date", label: "Date" },
  { id: "order_id", label: "Order ID" },
  { id: "question", label: "Question" },
  { id: "arabic", label: "Arabic" },
  { id: "code_switch", label: "Code switch" },
  { id: "h3", label: "Minimal pairs" },
];

export const PRESETS: ReadonlyArray<{ label: string; text: string }> = [
  { label: "Greeting", text: "مَرْحَبًا! هَذَا نَمُوذَجٌ صَغِيرٌ يُحَوِّلُ النَّصَّ إِلَى كَلَامٍ، وَيَعْمَلُ كُلُّهُ فِي مُتَصَفِّحِكَ." },
  { label: "Numbers", text: "فِي الْمَكْتَبَةِ 125 كِتَابًا، وَثَمَنُ الْكِتَابِ 30 دِينَارًا." },
  { label: "Question", text: "هَلْ تَعْرِفُ الطَّرِيقَ إِلَى الْمَكْتَبَةِ الْعَامَّةِ؟" },
  { label: "Harakat", text: "كَتَبَ الطَّالِبُ الدَّرْسَ. كُتِبَ الدَّرْسُ. هَذِهِ كُتُبٌ جَدِيدَةٌ." },
  { label: "Hard case", text: "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%." },
];
