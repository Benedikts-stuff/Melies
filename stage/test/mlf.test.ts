import assert from "node:assert/strict";
import { test } from "node:test";

import { delta, encodeMlf, parseMlf, streamMlf, type LayerFrame } from "../src/mlf.ts";

test("a stream cut at awkward places yields the same frames as the whole file", async () => {
  const header = new TextEncoder().encode(JSON.stringify({ rows: 2, cols: 3, dotsPerCell: 2, fps: 16 }));
  const file = new Uint8Array(8 + header.length + 3 * 102);
  file.set(new TextEncoder().encode("MLF3"));
  new DataView(file.buffer).setUint32(4, header.length, true);
  file.set(header, 8);
  for (let i = 8 + header.length; i < file.length; i++) file[i] = i % 251;

  const cuts = [0, 5, 9, 60, 61, 200, file.length];
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 1; i < cuts.length; i++) controller.enqueue(file.slice(cuts[i - 1], cuts[i]));
      controller.close();
    },
  });

  const frames: LayerFrame[] = [];
  let cols = 0;
  await streamMlf(body, (h) => (cols = h.cols), (f) => frames.push(f));

  assert.equal(cols, 3);
  assert.deepEqual(frames, parseMlf(file.buffer).frames);
});

test("a clip survives being written, stored as differences and read back", () => {
  const frame = (seed: number): LayerFrame => ({
    dots: Uint8Array.from({ length: 2 * 3 * 4 * 3 }, (_, i) => (i * seed) % 256),
    color: Uint8Array.from({ length: 2 * 3 * 3 }, (_, i) => (i + seed) % 256),
    aux: Uint8Array.from({ length: 2 * 3 * 2 }, (_, i) => (255 - i * seed) & 255),
  });
  const clip = { header: { rows: 2, cols: 3, dotsPerCell: 2, fps: 16 }, frames: [frame(7), frame(7), frame(201)] };
  const file = encodeMlf(clip);
  const stored = delta(file);

  assert.deepEqual(parseMlf(file.buffer as ArrayBuffer), clip);
  assert.ok(stored.subarray(file.length - 2 * 102, file.length - 102).every((value) => value === 0), "an unchanged frame is all zeros");
  assert.deepEqual(delta(stored, true), file);
});
