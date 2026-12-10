import assert from "node:assert/strict";
import { test } from "node:test";

import { bounce, written } from "../src/story.ts";

test("a clip plays forth and back without a jump", () => {
  const at = Array.from({ length: 13 }, (_, t) => bounce(t, 4));
  assert.deepEqual(at, [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
  assert.equal(bounce(2.5, 4), 2.5);
  assert.equal(bounce(3.5, 4), 2.5);
  assert.equal(bounce(7, 1), 0);
});

test("a sentence is written out with the scroll", () => {
  assert.equal(written("a film", -1), "");
  assert.equal(written("a film", 0.5), "a f");
  assert.equal(written("a film", 2), "a film");
});
