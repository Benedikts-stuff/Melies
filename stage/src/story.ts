import { delta, parseMlf, type MlfClip } from "./mlf";
import { Steady } from "./steady";

/** One sentence of the narrator and the clip that was filmed for it. */
export interface Chapter {
  clip: string;
  text: string;
  /** How the sentence was given; "voice" shows it as heard, anything else as typed. */
  input?: "voice" | "text";
}

/** Where a clip of `count` frames is after `t` frames when it plays forth and back without a cut. */
export function bounce(t: number, count: number): number {
  const span = count - 1;
  if (span <= 0) return 0;
  const at = t % (2 * span);
  return at < span ? at : 2 * span - at;
}

/** The part of `text` that is written out at `share` (0 to 1) of the way. */
export function written(text: string, share: number): string {
  return text.slice(0, Math.round(text.length * Math.min(1, Math.max(0, share))));
}

export async function loadStory(base: string): Promise<Chapter[]> {
  const reply = await fetch(`${base}/story.json`);
  if (!reply.ok) throw new Error(`no story at ${base}`);
  return ((await reply.json()) as { chapters: Chapter[] }).chapters;
}

/**
 * Loads a chapter's clip with its quiet parts held still, as the live stage shows them. A packed
 * clip (`.mlfz`, written by `npm run site`) is held already and stored as gzipped differences.
 */
export async function loadClip(base: string, chapter: Chapter): Promise<MlfClip> {
  const reply = await fetch(`${base}/${chapter.clip}`);
  if (chapter.clip.endsWith(".mlfz")) {
    const packed = new Response(reply.body!.pipeThrough(new DecompressionStream("gzip")));
    return parseMlf(delta(new Uint8Array(await packed.arrayBuffer()), true).buffer as ArrayBuffer);
  }

  const clip = parseMlf(await reply.arrayBuffer());
  const steady = new Steady(clip.header.cols);
  return { header: clip.header, frames: clip.frames.map((frame) => steady.frame(frame)) };
}
