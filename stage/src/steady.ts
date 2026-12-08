import type { LayerFrame, MlfHeader } from "./mlf";

const DEADBAND = 15;
const FIGURE = 64;

/**
 * Holds the tone of scenery still until it really changes (more than `DEADBAND` of 255), so quiet
 * walls stand like a tile set instead of shimmering like a video filter. Figures pass untouched.
 */
export class Steady {
  private held: Uint8Array | null = null;

  constructor(private readonly header: MlfHeader) {}

  /** Returns the dots of `frame` with steadied scenery tone; `frame` itself is left as it is. */
  dots(frame: LayerFrame): Uint8Array {
    const { rows, cols, dotsPerCell: k } = this.header;
    const width = cols * k;
    const out = frame.dots.slice();
    const first = this.held === null;
    const held = (this.held ??= new Uint8Array(rows * k * width));

    for (let y = 0; y < rows * k; y++) {
      const cellRow = Math.floor(y / k) * cols;
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        const tone = frame.dots[i * 3];
        const figure = frame.aux[(cellRow + Math.floor(x / k)) * 2] >= FIGURE;
        if (first || figure || Math.abs(tone - held[i]) > DEADBAND) held[i] = tone;
        else out[i * 3] = held[i];
      }
    }
    return out;
  }
}
