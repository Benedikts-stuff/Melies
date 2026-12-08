import assert from "node:assert/strict";
import { test } from "node:test";

import type { LayerFrame } from "../src/mlf.ts";
import { Steady } from "../src/steady.ts";

const frame = (tone: number): LayerFrame => ({
  dots: new Uint8Array([tone, 0, 200]),
  color: new Uint8Array([tone, tone, tone]),
  aux: new Uint8Array([tone, 0]),
});

test("shimmer is held, real motion passes, the input stays untouched", () => {
  const steady = new Steady();
  const tone = (value: number): number => steady.frame(frame(value)).dots[0];

  assert.equal(tone(100), 100);
  for (const shimmer of [106, 95, 108, 93]) assert.equal(tone(shimmer), 100);

  const input = frame(160);
  const moved = steady.frame(input);
  assert.deepEqual([moved.dots[0], moved.color[0], moved.aux[0]], [160, 160, 160]);
  assert.equal(input.dots[0], 160);

  const partly = tone(180);
  assert.ok(partly > 160 && partly < 180, `a medium change is followed part of the way: ${partly}`);
});
