import type { CaseExtra, ListCase } from "./case-data";
import { attachSeek, el } from "./dom";
import { digitsText, fmt, stampText } from "./format";

const clauses = Array.from(document.querySelectorAll<HTMLButtonElement>(".clause"));
const dataNode = document.getElementById("case-data");
const extras: CaseExtra[] = dataNode ? (JSON.parse(dataNode.textContent ?? "[]") as CaseExtra[]) : [];
// Each list button carries its case's id, kind, status, friendly labels and Arabic text; #case-data holds the rest.
type RowCase = ListCase & { kindLabel: string; voiceLabel: string };
const cases: RowCase[] = clauses.map((button, index) => ({
  ...extras[index],
  id: button.dataset.id ?? "",
  kind: button.dataset.kind ?? "",
  kindLabel: button.dataset.kindLabel ?? "",
  voiceLabel: button.dataset.voiceLabel ?? "",
  status: button.dataset.status === "review" ? "review" : "verified",
  arabic: button.querySelector(".clause-title")?.textContent ?? "",
}));
const byId = new Map(cases.map((item) => [item.id, item]));

const search = el<HTMLInputElement>("search");
const kind = el<HTMLSelectElement>("kind");
const voice = el<HTMLSelectElement>("voice");
const status = el<HTMLSelectElement>("status");
const model = el<HTMLSelectElement>("model");
const count = el<HTMLOutputElement>("count");
const empty = el<HTMLOutputElement>("empty");
const emptyText = el<HTMLSpanElement>("empty-text");
const audio = el<HTMLAudioElement>("detail-audio");
const wave = el<HTMLDivElement>("detail-wave");
const pairs = el<HTMLDivElement>("detail-pairs");
const pairLinks = el<HTMLDivElement>("pair-links");
const note = el<HTMLSpanElement>("copy-status");

const params = new URLSearchParams(window.location.search);
if (search) search.value = params.get("q") ?? "";
if (kind) kind.value = params.get("kind") ?? "all";
if (voice) voice.value = params.get("voice") ?? "all";
if (status) status.value = params.get("status") ?? "all";
if (model) model.value = params.get("model") ?? "student";

let selectedId = params.get("case") ?? "";

function writeUrl() {
  if (!search || !kind || !status || !model) return;
  const next = new URLSearchParams(window.location.search);
  const fields: Array<[string, string, string]> = [
    ["q", search.value, ""], ["kind", kind.value, "all"], ["voice", voice?.value ?? "all", "all"], ["status", status.value, "all"],
    ["model", model.value, "student"],
  ];
  for (const [key, value, fallback] of fields) {
    if (value === fallback) next.delete(key); else next.set(key, value);
  }
  if (selectedId) next.set("case", selectedId); else next.delete("case");
  const query = next.toString();
  window.history.replaceState(null, "", query ? `${window.location.pathname}?${query}` : window.location.pathname);
}

function visible(item: ListCase): boolean {
  const q = (search?.value ?? "").trim().toLocaleLowerCase();
  if (kind && kind.value !== "all" && item.kind !== kind.value) return false;
  if (voice && voice.value !== "all" && item.voice !== voice.value) return false;
  if (status && status.value !== "all" && item.status !== status.value) return false;
  if (q && !item.id.toLocaleLowerCase().includes(q) && !item.arabic.toLocaleLowerCase().includes(q)) return false;
  return true;
}

/** صيغ العدد العربية عبر قواعد الجمع في Intl: صفر/واحد/اثنان/قليل/كثير. */
function casesLabel(n: number): string {
  if (n === 0) return "لا حالات";
  const category = new Intl.PluralRules("ar").select(n);
  if (category === "one") return "حالة واحدة";
  if (category === "two") return "حالتان";
  if (category === "few") return `${n} حالات`;
  return `${n} حالة`;
}

function applyFilters() {
  let shown = 0;
  for (const button of clauses) {
    const item = byId.get(button.dataset.id ?? "");
    const show = item ? visible(item) : false;
    button.hidden = !show;
    if (show) shown += 1;
  }
  if (count) count.textContent = casesLabel(shown);
  if (empty) {
    empty.hidden = shown !== 0;
    if (emptyText) {
      const q = (search?.value ?? "").trim();
      emptyText.textContent = q ? `لا توجد حالة تطابق ‘${q}’.` : "لا توجد حالة تطابق عوامل التصفية.";
    }
  }
  writeUrl();
}

function seededHeight(seed: string, index: number): number {
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) hash = Math.imul(hash ^ seed.charCodeAt(i), 16777619);
  hash ^= index * 2654435761;
  return 6 + (Math.abs(hash) % 44);
}

function drawWave(item: ListCase) {
  if (!wave) return;
  wave.replaceChildren();
  const bars = Math.max(24, Math.min(240, Math.floor(wave.clientWidth / 5)));
  for (let i = 0; i < bars; i += 1) {
    const bar = document.createElement("i");
    bar.style.height = `${seededHeight(item.id, i)}px`;
    wave.append(bar);
  }
  wave.dataset.id = item.id;
}

function text(id: string, value: string) {
  const node = el(id);
  if (node) node.textContent = value;
}

function renderPairs(item: ListCase) {
  if (!pairs || !pairLinks) return;
  const rivals = item.pairs.map((id) => byId.get(id)).filter((candidate): candidate is RowCase => Boolean(candidate));
  pairLinks.replaceChildren();
  for (const rival of rivals) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = rival.word ?? rival.id;
    button.setAttribute("aria-label", `اسمع ${rival.word ?? rival.id}`);
    button.addEventListener("click", () => {
      select(rival.id);
      void audio?.play().catch(() => undefined);
    });
    pairLinks.append(button);
  }
  pairs.hidden = rivals.length === 0;
}

function select(id: string) {
  const item = byId.get(id);
  if (!item) return;
  selectedId = id;
  for (const button of clauses) {
    const on = button.dataset.id === id;
    button.classList.toggle("selected", on);
    button.setAttribute("aria-pressed", String(on));
  }
  const index = cases.indexOf(item) + 1;
  text("detail-number", String(index).padStart(2, "0"));
  text("detail-id", `${item.kindLabel} · ${item.voiceLabel}`);
  text("detail-arabic", item.arabic);
  text("ev-wer", fmt(item.evidence.wer));
  text("ev-teacher", fmt(item.evidence.teacherWer));
  text("ev-vowels", String(item.evidence.doubtfulVowels));
  text("ev-digits", digitsText(item));
  text("ev-audio", `${fmt(item.evidence.audioSeconds, 1)} s`);
  text("ev-synth", `${fmt(item.evidence.synthesisSeconds)} s`);
  const stamp = el("detail-stamp");
  if (stamp) {
    stamp.textContent = stampText(item);
    stamp.classList.toggle("ok", item.status === "verified");
  }
  const source = model?.value === "teacher" && item.audio.teacher ? item.audio.teacher : item.audio.student;
  if (audio) audio.src = source;
  if (note) note.textContent = model?.value === "teacher" && !item.audio.teacher ? "لا يوجد تسجيل للمعلّم لهذه الحالة — يُشغَّل صوت الطالب." : "";
  const studio = el<HTMLAnchorElement>("studio-link");
  if (studio) studio.href = `/?text=${encodeURIComponent(item.arabic)}`;
  drawWave(item);
  renderPairs(item);
  writeUrl();
}

for (const button of clauses) {
  button.addEventListener("click", () => select(button.dataset.id ?? ""));
}
for (const input of [search, kind, voice, status, model]) {
  input?.addEventListener("input", applyFilters);
  input?.addEventListener("change", () => {
    if (selectedId) select(selectedId);
  });
}
attachSeek(wave, audio);
el("copy-link")?.addEventListener("click", () => {
  void navigator.clipboard.writeText(window.location.href).then(() => text("copy-status", "رابط الحالة مُنسوخ."));
});
el("clear-filters")?.addEventListener("click", () => {
  if (search) search.value = "";
  if (kind) kind.value = "all";
  if (voice) voice.value = "all";
  if (status) status.value = "all";
  applyFilters();
});

applyFilters();
select(selectedId && byId.has(selectedId) ? selectedId : cases[0]?.id ?? "");
