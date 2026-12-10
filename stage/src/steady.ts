import type { LayerFrame } from "./mlf";

/** Largest change among the dots around a cell (of 255) below which it rests, and from which it moves. */
const QUIET = 10;
const MOVING = 31;
/** Share of a matte change taken per frame when a figure appears and when it fades. */
const APPEAR = 0.7;
const FADE = 0.2;
/** Share of the 3x3 neighbourhood in the matte from which a cell starts to count as figure, and counts fully. */
const FIGURE = [0.35, 0.65];
/** Values per dot or cell in the dots, colour and aux layers. */
const CHANNELS = [3, 3, 2];

/**
 * Holds quiet parts of the picture still. The model's layers shimmer slightly from frame to frame
 * even where nothing happens, which makes glyphs flip and particles twinkle all over a calm
 * scene. A cell therefore only follows a frame where the picture really changes, there or right
 * next to it; elsewhere it is held back, so a resting scene rests. Whole neighbourhoods follow
 * or rest together: deciding value by value leaves a moving figure speckled with held dots.
 *
 * The actor matte is settled as well, since it comes with stray cells, small holes and an edge
 * that jumps: it appears fast and fades slowly, and a cell belongs to a figure only as far as
 * its 3x3 neighbourhood does.
 */
export class Steady {
  private held: Float32Array[] = [];
  private matte = new Float32Array(0);
  private rows = 0;

  /** `cols` is the width of the frames' cell grid. */
  constructor(private readonly cols: number) {}

  /** Returns `frame` with its quiet cells held; `frame` itself is left as it is. */
  frame(frame: LayerFrame): LayerFrame {
    const layers = [frame.dots, frame.color, frame.aux];
    if (!this.held.length) {
      this.held = layers.map((layer) => Float32Array.from(layer));
      this.rows = frame.color.length / 3 / this.cols;
      this.matte = Float32Array.from({ length: this.cols * this.rows }, (_, i) => frame.aux[2 * i]);
    }
    const follow = this.follow(frame.dots);
    const [dots, color, aux] = layers.map((layer, i) => this.layer(layer, CHANNELS[i], this.held[i], follow));
    return { dots, color, aux: this.settled(aux, frame.aux) };
  }

  /** How far each cell follows the frame: all the way where it or a neighbour moves, not at all where it only shimmers. */
  private follow(dots: Uint8Array): Float32Array {
    const { cols, rows } = this;
    const held = this.held[0];
    const k = Math.sqrt(dots.length / 3 / (cols * rows));
    const change = new Float32Array(cols * rows);

    for (let y = 0; y < rows * k; y++) {
      for (let x = 0; x < cols * k; x++) {
        const i = (y * cols * k + x) * 3;
        const cell = Math.floor(y / k) * cols + Math.floor(x / k);
        change[cell] = Math.max(change[cell], Math.abs(dots[i] - held[i]), Math.abs(dots[i + 2] - held[i + 2]));
      }
    }
    return Float32Array.from(change, (_, i) => {
      const t = Math.min(1, Math.max(0, (this.around(change, i, Math.max) - QUIET) / (MOVING - QUIET)));
      return t * t * (3 - 2 * t);
    });
  }

  private layer(next: Uint8Array, channels: number, held: Float32Array, follow: Float32Array): Uint8Array {
    const { cols } = this;
    const k = Math.sqrt(next.length / channels / follow.length);
    const out = new Uint8Array(next.length);

    for (let y = 0; y < this.rows * k; y++) {
      for (let x = 0; x < cols * k; x++) {
        const share = follow[Math.floor(y / k) * cols + Math.floor(x / k)];
        for (let i = (y * cols * k + x) * channels, end = i + channels; i < end; i++) {
          held[i] += share * (next[i] - held[i]);
          out[i] = held[i] + 0.5;
        }
      }
    }
    return out;
  }

  /** Writes the settled matte into `aux`; it follows the frame's own matte `next`, also where the picture rests. */
  private settled(aux: Uint8Array, next: Uint8Array): Uint8Array {
    const { matte } = this;
    for (let i = 0; i < matte.length; i++) {
      const change = next[2 * i] - matte[i];
      matte[i] += change * (change > 0 ? APPEAR : FADE);
    }
    for (let i = 0; i < matte.length; i++) {
      const share = this.around(matte, i, (a, b) => a + b) / 9 / 255;
      const t = Math.min(1, Math.max(0, (share - FIGURE[0]) / (FIGURE[1] - FIGURE[0])));
      aux[2 * i] = 255 * t * t * (3 - 2 * t) + 0.5;
    }
    return aux;
  }

  /** Folds the values of a cell's 3x3 neighbourhood (clamped at the border) with `fold`. */
  private around(cells: Float32Array, index: number, fold: (a: number, b: number) => number): number {
    const { cols, rows } = this;
    const [r, c] = [Math.floor(index / cols), index % cols];
    let result = 0;

    for (let dr = -1; dr <= 1; dr++) {
      const row = Math.min(rows - 1, Math.max(0, r + dr)) * cols;
      for (let dc = -1; dc <= 1; dc++) result = fold(result, cells[row + Math.min(cols - 1, Math.max(0, c + dc))]);
    }
    return result;
  }
}
