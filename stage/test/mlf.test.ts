import assert from "node:assert/strict";
import { test } from "node:test";

import { parseMlf, streamMlf, type LayerFrame } from "../src/mlf.ts";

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
