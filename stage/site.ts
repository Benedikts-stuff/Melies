/**
 * Builds the showcase as a static site that runs from any folder of any host.
 *
 * Usage: `npm run site -- OUT_DIR [STORY_DIR]`
 *
 * The showcase becomes `index.html` with relative paths. Without STORY_DIR the site carries the
 * packed story that is checked in under `story/`, which is what a host builds from the repository.
 * A fresh recording (`public/story`, raw `.mlf`) is packed on the way: its clips are held still as
 * on the stage, stored as differences to the frame before and gzipped (`.mlfz`), which takes a
 * chapter from 34 MB to a few. Copy `OUT_DIR/story` over `story/` to check the new recording in.
 * OUT_DIR is not emptied first; keep it off small disks.
 */
import { cpSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

import { build } from "vite";

import { delta, encodeMlf, parseMlf } from "./src/mlf.ts";
import { Steady } from "./src/steady.ts";

const [out, story = "story"] = process.argv.slice(2);
if (!out) throw new Error("usage: npm run site -- OUT_DIR [STORY_DIR]");

await build({
  configFile: false,
  base: "./",
  build: { outDir: out, emptyOutDir: false, copyPublicDir: false, rollupOptions: { input: ["showcase.html"] } },
});
renameSync(`${out}/showcase.html`, `${out}/index.html`);
cpSync("public/fonts", `${out}/fonts`, { recursive: true });
cpSync("public/favicon.svg", `${out}/favicon.svg`);
cpSync("public/og.png", `${out}/og.png`);
mkdirSync(`${out}/story`, { recursive: true });

const { chapters } = JSON.parse(readFileSync(`${story}/story.json`, "utf8"));
for (const chapter of chapters) {
  const file = readFileSync(`${story}/${chapter.clip}`);
  if (chapter.clip.endsWith(".mlfz")) {
    writeFileSync(`${out}/story/${chapter.clip}`, file);
    continue;
  }
  const clip = parseMlf(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  const steady = new Steady(clip.header.cols);
  const held = encodeMlf({ header: clip.header, frames: clip.frames.map((frame) => steady.frame(frame)) });
  const packed = gzipSync(delta(held), { level: 9 });

  chapter.clip = chapter.clip.replace(/\.mlf$/, ".mlfz");
  writeFileSync(`${out}/story/${chapter.clip}`, packed);
  console.log(`${chapter.clip}: ${(file.length / 1e6).toFixed(1)} MB -> ${(packed.length / 1e6).toFixed(1)} MB`);
}
writeFileSync(`${out}/story/story.json`, JSON.stringify({ chapters }));
