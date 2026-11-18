/// <reference types="astro/client" />
import type { LivePlayer } from "./types";

declare global {
  interface Window {
    /** Global from public/runtime/player.js (self-hosted browser player). */
    livePlayer?: (context: AudioContext, changed?: () => void) => LivePlayer;
    webkitAudioContext?: typeof AudioContext;
  }
}
