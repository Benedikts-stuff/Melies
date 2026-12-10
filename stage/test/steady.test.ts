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
  const steady = new Steady(1);
  const tone = (value: number): number => steady.frame(frame(value)).dots[0];

  assert.equal(tone(100), 100);
  for (const shimmer of [106, 95, 108, 93]) assert.equal(tone(shimmer), 100);

  const input = frame(160);
  const moved = steady.frame(input);
  assert.deepEqual([moved.dots[0], moved.color[0]], [160, 160]);
  assert.equal(input.dots[0], 160);

  const partly = tone(180);
  assert.ok(partly > 160 && partly < 180, `a medium change is followed part of the way: ${partly}`);
});

test("the matte loses stray cells, closes small holes and does not blink", () => {
  const [cols, rows] = [9, 9];
  const cell = (r: number, c: number): number => 2 * (r * cols + c);
  const scene = (edit: (aux: Uint8Array) => void): LayerFrame => {
    const aux = new Uint8Array(cols * rows * 2);
    for (let r = 2; r < 7; r++) for (let c = 4; c < 9; c++) aux[cell(r, c)] = 255;
    edit(aux);
    return { dots: new Uint8Array(cols * rows * 3), color: new Uint8Array(cols * rows * 3), aux };
  };
  const steady = new Steady(cols);

  const first = steady.frame(scene((aux) => ((aux[cell(4, 6)] = 0), (aux[cell(1, 1)] = 255)))).aux;
  assert.equal(first[cell(1, 1)], 0, "a single stray cell is no figure");
  assert.equal(first[cell(4, 6)], 255, "a one-cell hole inside the figure is closed");
  assert.equal(first[cell(4, 8)], 255);
  assert.equal(first[cell(4, 1)], 0);

  const empty = (): Uint8Array => steady.frame(scene((aux) => aux.fill(0))).aux;
  assert.equal(empty()[cell(4, 6)], 255, "a figure that drops out for one frame does not blink");
  for (let i = 0; i < 6; i++) empty();
  assert.equal(empty()[cell(4, 6)], 0, "a figure that left is gone within half a second");
});
