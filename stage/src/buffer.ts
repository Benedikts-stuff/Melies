/** What to draw right now: blend `a` towards `b` by `mix`. */
export interface Blend<T> {
  a: T;
  b: T;
  mix: number;
}

const IDLE_START = 0.5;

/**
 * Jitter buffer for a live frame stream.
 *
 * The generator delivers frames in bursts and not always in real time. Frames are held back until
 * `prebuffer` seconds are queued (or the stream has paused, so a short chapter still plays), then
 * shown at the constant stream rate. When the queue runs dry the last frame is held, which the
 * shader keeps softly alive, until the buffer has refilled.
 */
export class FrameBuffer<T> {
  private readonly queue: T[] = [];
  private readonly fps: number;
  private readonly prebuffer: number;
  private position = 0;
  /** Frames played and dropped so far: with `mix`, where in the stream the picture is. */
  consumed = 0;
  private idle = 0;
  private playing = false;

  constructor(fps: number, prebufferSeconds = 2.5) {
    this.fps = fps;
    this.prebuffer = prebufferSeconds * fps;
  }

  push(frame: T): void {
    this.queue.push(frame);
    this.idle = 0;
  }

  /** Advances playback by `dt` seconds; null until the first frame has arrived. */
  advance(dt: number): Blend<T> | null {
    this.idle += dt;
    const ahead = this.queue.length - 1 - this.position;
    if (!this.playing) this.playing = ahead >= this.prebuffer || (ahead > 0 && this.idle > IDLE_START);
    if (this.playing) this.position += dt * this.fps;

    if (this.position >= this.queue.length - 1) {
      this.position = Math.max(0, this.queue.length - 1);
      this.playing = false;
    }
    const played = Math.floor(this.position);
    this.queue.splice(0, played);
    this.consumed += played;
    this.position -= played;

    if (!this.queue.length) return null;
    return { a: this.queue[0], b: this.queue[1] ?? this.queue[0], mix: this.position };
  }
}
