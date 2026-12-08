import assert from "node:assert/strict";
import { test } from "node:test";

import type { LayerFrame } from "../src/mlf.ts";
import { Steady } from "../src/steady.ts";

const header = { rows: 1, cols: 2, dotsPerCell: 1, fps: 16 };

/** One row of two cells: the left one is scenery, the right one a figure. */
const frame = (scenery: number, figure: number): LayerFrame => ({
  dots: new Uint8Array([scenery, 0, 0, figure, 0, 0]),
  color: new Uint8Array(6),
  aux: new Uint8Array([0, 0, 255, 0]),
});

test("scenery holds its tone through shimmer, figures and real changes pass", () => {
  const steady = new Steady(header);
  const tones = (f: LayerFrame): number[] => [steady.dots(f)[0], steady.dots(f)[3]];

  assert.deepEqual(tones(frame(100, 100)), [100, 100]);
  const shimmer = frame(110, 110);
  assert.deepEqual(tones(shimmer), [100, 110]);
  assert.equal(shimmer.dots[0], 110);
  assert.deepEqual(tones(frame(130, 90)), [130, 90]);
  assert.deepEqual(tones(frame(120, 90)), [130, 90]);
});
