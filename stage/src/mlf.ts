export interface MlfHeader {
  rows: number;
  cols: number;
  dotsPerCell: number;
  fps: number;
}

/** One frame of stylization layers: dots = (tone, line, nearness), aux = (actor, glow). */
export interface LayerFrame {
  dots: Uint8Array;
  color: Uint8Array;
  aux: Uint8Array;
}

export interface MlfClip {
  header: MlfHeader;
  frames: LayerFrame[];
}

const MAGIC = "MLF3";
/** Planes per cell, as in `src/melies/picasscii/frames.py`: dots at dotsPerCell² per cell, color and aux once. */
const DOT_LAYERS = 3;
const COLOR_LAYERS = 3;
const AUX_LAYERS = 2;

interface Layout {
  header: MlfHeader;
  start: number;
  cells: number;
  dots: number;
  size: number;
}

/** Reads the stream header; null while `bytes` does not hold all of it yet. */
function layout(bytes: Uint8Array): Layout | null {
  if (bytes.length < 8) return null;
  if (new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error("not an .mlf v3 stream");

  const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(4, true);
  if (bytes.length < 8 + length) return null;
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length))) as MlfHeader;
  const cells = header.rows * header.cols;
  const dots = cells * header.dotsPerCell ** 2 * DOT_LAYERS;
  return { header, start: 8 + length, cells, dots, size: dots + (COLOR_LAYERS + AUX_LAYERS) * cells };
}

function frameAt(bytes: Uint8Array, at: number, { cells, dots, size }: Layout): LayerFrame {
  return {
    dots: bytes.subarray(at, at + dots),
    color: bytes.subarray(at + dots, at + dots + COLOR_LAYERS * cells),
    aux: bytes.subarray(at + dots + COLOR_LAYERS * cells, at + size),
  };
}

export function parseMlf(buffer: ArrayBuffer): MlfClip {
  const bytes = new Uint8Array(buffer);
  const found = layout(bytes);
  if (!found) throw new Error("truncated .mlf header");

  const frames: LayerFrame[] = [];
  for (let at = found.start; at + found.size <= bytes.length; at += found.size) frames.push(frameAt(bytes, at, found));
  return { header: found.header, frames };
}

/** Writes a clip as an `.mlf` file, the inverse of `parseMlf`. */
export function encodeMlf(clip: MlfClip): Uint8Array {
  const header = new TextEncoder().encode(JSON.stringify(clip.header));
  const parts: Uint8Array[] = [new TextEncoder().encode(MAGIC), new Uint8Array(4), header];
  new DataView(parts[1].buffer).setUint32(0, header.length, true);
  for (const frame of clip.frames) parts.push(frame.dots, frame.color, frame.aux);

  const file = new Uint8Array(parts.reduce((length, part) => length + part.length, 0));
  let at = 0;
  for (const part of parts) {
    file.set(part, at);
    at += part.length;
  }
  return file;
}

/**
 * Rewrites the frames of an `.mlf` file as differences to the frame before, or back with `undo`.
 * Frames whose quiet parts are held differ in few values, so the differences compress far better.
 */
export function delta(file: Uint8Array, undo = false): Uint8Array {
  const found = layout(file);
  if (!found) throw new Error("truncated .mlf header");

  const out = Uint8Array.from(file);
  for (let i = found.start + found.size; i < file.length; i++) {
    out[i] = undo ? out[i] + out[i - found.size] : file[i] - file[i - found.size];
  }
  return out;
}

/** Reads an endless `.mlf` stream: calls back once with the header, then with every completed frame. */
export async function streamMlf(
  body: ReadableStream<Uint8Array>,
  onHeader: (header: MlfHeader) => void,
  onFrame: (frame: LayerFrame) => void,
): Promise<void> {
  const reader = body.getReader();
  let pending = new Uint8Array(0);
  let found: Layout | null = null;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const joined = new Uint8Array(pending.length + value.length);
    joined.set(pending);
    joined.set(value, pending.length);

    let at = 0;
    if (!found) {
      found = layout(joined);
      if (found) onHeader(found.header);
      at = found?.start ?? 0;
    }
    if (found) for (; at + found.size <= joined.length; at += found.size) onFrame(frameAt(joined, at, found));
    pending = joined.subarray(at);
  }
}
