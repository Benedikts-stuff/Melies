import type { LayerFrame } from "./mlf";

const QUIET = 10;
const MOVING = 31;

/** How much of a change of `d` (of 255) gets through: nothing below QUIET, all of it above MOVING. */
const FOLLOW = Float32Array.from({ length: 256 }, (_, d) => {
  const t = Math.min(1, Math.max(0, (d - QUIET) / (MOVING - QUIET)));
  return t * t * (3 - 2 * t);
});

/**
 * Holds quiet parts of the picture still. The model's layers shimmer slightly from frame to frame
 * even where nothing happens, which makes glyphs flip and particles twinkle all over a calm
 * scene. Each value therefore only follows a change that is large enough to be real motion;
 * small ones are held back, so a resting scene rests.
 */
export class Steady {
  private held: Float32Array[] = [];

  /** Returns `frame` with its quiet values held; `frame` itself is left as it is. */
  frame(frame: LayerFrame): LayerFrame {
    const [dots, color, aux] = [frame.dots, frame.color, frame.aux].map((layer, i) => this.layer(layer, i));
    return { dots, color, aux };
  }

  private layer(next: Uint8Array, index: number): Uint8Array {
    const held = (this.held[index] ??= Float32Array.from(next));
    const out = new Uint8Array(next.length);
    for (let i = 0; i < next.length; i++) {
      const change = next[i] - held[i];
      held[i] += FOLLOW[Math.min(255, Math.round(Math.abs(change)))] * change;
      out[i] = held[i] + 0.5;
    }
    return out;
  }
}
