/** DOM lookup by id. */
export function el<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

/**
 * Bind a wave band to an audio element: click-to-seek, arrow-key seeking in
 * 5% steps (0.25s floor), and aria-valuenow kept on the seek position.
 */
export function attachSeek(wave: HTMLElement | null, audio: HTMLAudioElement | null) {
  if (!wave || !audio) return;
  const progress = () => {
    if (audio.duration) {
      wave.setAttribute("aria-valuenow", String(Math.round((audio.currentTime / audio.duration) * 100)));
    }
  };
  const seek = (ratio: number) => {
    if (!audio.duration) return;
    audio.currentTime = Math.max(0, Math.min(1, ratio)) * audio.duration;
    progress();
  };
  audio.addEventListener("timeupdate", progress);
  audio.addEventListener("seeked", progress);
  wave.addEventListener("click", (event) => {
    const box = wave.getBoundingClientRect();
    seek((event.clientX - box.left) / box.width);
  });
  wave.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    if (!audio.duration) return;
    event.preventDefault();
    const step = Math.max(0.25, audio.duration * 0.05);
    seek((audio.currentTime + (event.key === "ArrowRight" ? step : -step)) / audio.duration);
  });
}
