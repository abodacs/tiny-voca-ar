import type { Case } from "../types";

const dataNode = document.getElementById("case-data");
const cases: Case[] = dataNode ? (JSON.parse(dataNode.textContent ?? "{}") as { cases: Case[] }).cases : [];
const byId = new Map(cases.map((item) => [item.id, item]));

function el<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

const search = el<HTMLInputElement>("search");
const kind = el<HTMLSelectElement>("kind");
const status = el<HTMLSelectElement>("status");
const model = el<HTMLSelectElement>("model");
const count = el<HTMLOutputElement>("count");
const empty = el<HTMLOutputElement>("empty");
const audio = el<HTMLAudioElement>("detail-audio");
const wave = el<HTMLDivElement>("detail-wave");
const pairs = el<HTMLDivElement>("detail-pairs");
const pairLinks = el<HTMLDivElement>("pair-links");
const note = el<HTMLSpanElement>("copy-status");
const clauses = Array.from(document.querySelectorAll<HTMLButtonElement>(".clause"));

const params = new URLSearchParams(window.location.search);
if (search) search.value = params.get("q") ?? "";
if (kind) kind.value = params.get("kind") ?? "all";
if (status) status.value = params.get("status") ?? "all";
if (model) model.value = params.get("model") ?? "student";

const fmt = (value: number | null, places = 2) => (value === null ? "—" : value.toFixed(places));
const stampText = (item: Case) => (item.status === "verified" ? "VERIFIED" : "NEEDS REVIEW");

function writeUrl(selected: string | null) {
  if (!search || !kind || !status || !model) return;
  const next = new URLSearchParams(window.location.search);
  const fields: Array<[string, string, string]> = [
    ["q", search.value, ""], ["kind", kind.value, "all"], ["status", status.value, "all"], ["model", model.value, "student"],
  ];
  for (const [key, value, fallback] of fields) {
    if (value === fallback) next.delete(key); else next.set(key, value);
  }
  if (selected) next.set("case", selected); else next.delete("case");
  const query = next.toString();
  window.history.replaceState(null, "", query ? `${window.location.pathname}?${query}` : window.location.pathname);
}

function visible(item: Case): boolean {
  const q = (search?.value ?? "").trim().toLocaleLowerCase();
  if (kind && kind.value !== "all" && item.kind !== kind.value) return false;
  if (status && status.value !== "all" && item.status !== status.value) return false;
  if (q && !item.id.toLocaleLowerCase().includes(q) && !item.arabic.toLocaleLowerCase().includes(q)) return false;
  return true;
}

function applyFilters() {
  let shown = 0;
  for (const button of clauses) {
    const item = byId.get(button.dataset.id ?? "");
    const show = item ? visible(item) : false;
    button.hidden = !show;
    if (show) shown += 1;
  }
  if (count) count.textContent = `${shown} clauses`;
  if (empty) empty.hidden = shown !== 0;
  writeUrl(new URLSearchParams(window.location.search).get("case"));
}

function seededHeight(seed: string, index: number): number {
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) hash = Math.imul(hash ^ seed.charCodeAt(i), 16777619);
  hash ^= index * 2654435761;
  return 6 + (Math.abs(hash) % 44);
}

function drawWave(item: Case) {
  if (!wave) return;
  wave.replaceChildren();
  for (let i = 0; i < 48; i += 1) {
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

function renderPairs(item: Case) {
  if (!pairs || !pairLinks) return;
  const rivals = item.rivals
    .map((arabic) => cases.find((candidate) => candidate.arabic === arabic))
    .filter((candidate): candidate is Case => Boolean(candidate));
  pairLinks.replaceChildren();
  for (const rival of rivals) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = rival.word ?? rival.id;
    button.setAttribute("aria-label", `Hear ${rival.word ?? rival.id}`);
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
  for (const button of clauses) {
    const on = button.dataset.id === id;
    button.classList.toggle("selected", on);
    button.setAttribute("aria-pressed", String(on));
  }
  const index = cases.indexOf(item) + 1;
  text("detail-number", String(index).padStart(2, "0"));
  text("detail-id", `${item.id} · ${item.kind}`);
  text("detail-arabic", item.arabic);
  text("ev-wer", fmt(item.evidence.wer));
  text("ev-teacher", fmt(item.evidence.teacherWer));
  text("ev-vowels", String(item.evidence.doubtfulVowels));
  text("ev-digits", item.evidence.digitsCorrect === null ? "—" : `${item.evidence.digitsCorrect}/${item.evidence.digitsExpected}`);
  text("ev-audio", `${fmt(item.evidence.audioSeconds, 1)} s`);
  text("ev-synth", `${fmt(item.evidence.synthesisSeconds)} s`);
  const stamp = el("detail-stamp");
  if (stamp) {
    stamp.textContent = stampText(item);
    stamp.classList.toggle("review", item.status === "review");
    stamp.classList.toggle("filled", item.status === "verified");
  }
  const source = model?.value === "teacher" && item.audio.teacher ? item.audio.teacher : item.audio.student;
  if (audio) audio.src = source;
  if (note) note.textContent = model?.value === "teacher" && !item.audio.teacher ? "Teacher audio not available for this clause." : "";
  const studio = el<HTMLAnchorElement>("studio-link");
  if (studio) studio.href = `/studio/?text=${encodeURIComponent(item.arabic)}`;
  drawWave(item);
  renderPairs(item);
  writeUrl(id);
}

for (const button of clauses) {
  button.addEventListener("click", () => select(button.dataset.id ?? ""));
}
for (const input of [search, kind, status, model]) {
  input?.addEventListener("input", applyFilters);
  input?.addEventListener("change", () => {
    const current = new URLSearchParams(window.location.search).get("case");
    if (current) select(current);
  });
}
wave?.addEventListener("click", (event) => {
  if (!audio || !wave || !audio.duration) return;
  const box = wave.getBoundingClientRect();
  audio.currentTime = ((event.clientX - box.left) / box.width) * audio.duration;
});
wave?.addEventListener("keydown", (event) => {
  if (!audio || !audio.duration) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    audio.currentTime = Math.max(0, Math.min(audio.duration, audio.currentTime + (event.key === "ArrowRight" ? 5 : -5)));
  }
});
el("copy-link")?.addEventListener("click", () => {
  void navigator.clipboard.writeText(window.location.href).then(() => text("copy-status", "Link copied."));
});

applyFilters();
const initial = params.get("case");
select(initial && byId.has(initial) ? initial : cases[0]?.id ?? "");
