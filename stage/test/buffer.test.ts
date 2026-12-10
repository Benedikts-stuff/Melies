import assert from "node:assert/strict";
import { test } from "node:test";

import { FrameBuffer } from "../src/buffer.ts";

const FPS = 16;
const TICK = 1 / 60;

/** Position in the stream, in frames, of what the buffer currently shows. */
const shown = (buffer: FrameBuffer<number>): number | null => {
  const blend = buffer.advance(TICK);
  return blend && blend.a + blend.mix * (blend.b - blend.a);
};

test("bursty real-time delivery plays at a constant rate", () => {
  const buffer = new FrameBuffer<number>(FPS, 1);
  const steps: number[] = [];
  let sent = 0;
  let previous = 0;

  for (let tick = 0; tick < 60 * 12; tick++) {
    if (tick % 45 === 0 && sent < 168) for (let n = 0; n < 12; n++) buffer.push(sent++);
    const now = shown(buffer)!;
    if (now > 0 && now < 167) steps.push(now - previous);
    previous = now;
  }

  assert.equal(previous, 167);
  for (const step of steps) assert.ok(Math.abs(step - FPS * TICK) < 1e-9, `stutter: ${step}`);
});

test("holds back until the prebuffer is filled", () => {
  const buffer = new FrameBuffer<number>(FPS, 1);
  for (let n = 0; n < 10; n++) buffer.push(n);
  assert.equal(shown(buffer), 0);

  for (let n = 10; n < 20; n++) buffer.push(n);
  shown(buffer);
  assert.ok(shown(buffer)! > 0);
});

test("holds the last frame on underrun and resumes after refilling", () => {
  const buffer = new FrameBuffer<number>(FPS, 1);
  for (let n = 0; n < 20; n++) buffer.push(n);
  for (let tick = 0; tick < 60 * 3; tick++) shown(buffer);
  assert.deepEqual(buffer.advance(TICK), { a: 19, b: 19, mix: 0 });

  for (let n = 20; n < 28; n++) buffer.push(n);
  assert.equal(shown(buffer), 19);
  for (let n = 28; n < 40; n++) buffer.push(n);
  shown(buffer);
  assert.ok(shown(buffer)! > 19);
});

test("a chapter shorter than the prebuffer still plays once the stream pauses", () => {
  const buffer = new FrameBuffer<number>(FPS, 2.5);
  for (let n = 0; n < 8; n++) buffer.push(n);
  for (let tick = 0; tick < 60 * 2; tick++) shown(buffer);
  assert.equal(shown(buffer), 7);
});

test("skips to a new shot once it has arrived and refills the queue at a slower pace", () => {
  const buffer = new FrameBuffer<number>(FPS, 1);
  for (let n = 0; n < 24; n++) buffer.push(n);
  for (let tick = 0; tick < 30; tick++) shown(buffer);

  buffer.skipTo(30);
  const before = shown(buffer)!;
  assert.ok(before < 24, "plays on until the shot is there");

  for (let n = 24; n < 42; n++) buffer.push(n);
  const start = shown(buffer)!;
  assert.ok(start >= 30 && start < 31);
  assert.ok(Math.abs(shown(buffer)! - start - 0.85 * FPS * TICK) < 1e-9, "slower while the queue is short");

  for (let n = 42; n < 60; n++) buffer.push(n);
  const refilled = shown(buffer)!;
  assert.ok(Math.abs(shown(buffer)! - refilled - FPS * TICK) < 1e-9, "full speed once it has refilled");
});
