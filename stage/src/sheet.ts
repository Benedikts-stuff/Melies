import { buildAtlas, loadFont } from "./gl/atlas";
import { ASCII_GLYPHS, StageRenderer, type StageOptions } from "./gl/renderer";
import { FILM_LOOK } from "./look";
import { parseMlf } from "./mlf";
import { Steady } from "./steady";

/** The scenes every change to the look or the model is judged on (`research/test_sheet.py` decodes them). */
const TEST_SET = ["native_000", "native_006", "native_009", "native_015", "live_0", "live_1", "live_2", "live_3", "spike_lo6"];
const VARIANTS = ["__before", "__model"];
const [WIDTH, HEIGHT] = [1280, 720];
/** `?raw` shows the frames as the model gives them, without the stage's `Steady`. */
const RAW = new URLSearchParams(location.search).has("raw");

const stage = document.createElement("canvas");
const gl = stage.getContext("webgl2", { antialias: false, alpha: false })!;
const sheet = document.body.appendChild(document.createElement("canvas"));
const pen = sheet.getContext("2d")!;

/** Draws frame `at` of a preview in `look`, after playing up to it so focus and staging have settled. */
async function draw(name: string, at: number, atlas: WebGLTexture, look: StageOptions): Promise<void> {
  const clip = parseMlf(await (await fetch(`/samples/${name}.mlf`)).arrayBuffer());
  const renderer = new StageRenderer(gl, clip.header, atlas);
  const last = Math.min(at, clip.frames.length - 2);
  const steady = new Steady(clip.header.cols);
  const frames = clip.frames.slice(0, last + 2).map((frame) => (RAW ? frame : steady.frame(frame)));

  for (let i = 0; i <= last; i++) renderer.upload(frames[i], frames[i + 1]);
  renderer.render(0, look, 0, 0);
}

async function main(): Promise<void> {
  const query = new URLSearchParams(location.search);
  const at = Number(query.get("frame") ?? 40);
  const clips = query.get("clips")?.split(",") ?? TEST_SET;
  const option = query.get("option") as keyof StageOptions | null;
  // `?orbit=0.06` turns the camera as far as the stage sways by itself, which shows what stands behind a figure.
  const film: StageOptions = { ...FILM_LOOK, orbit: [Number(query.get("orbit") ?? 0), 0] };
  const columns: [string, string, StageOptions][] = option
    ? [0, film[option]].map((value) => ["__model", `${option} ${value}`, { ...film, [option]: value }])
    : VARIANTS.map((variant) => [variant, variant.slice(2), film]);
  const atlas = buildAtlas(gl, ASCII_GLYPHS, await loadFont("/fonts/DejaVuSansMono.ttf"));

  [stage.width, stage.height] = [WIDTH, HEIGHT];
  [sheet.width, sheet.height] = [WIDTH * columns.length, HEIGHT * clips.length];
  pen.font = "20px MeliesMono, monospace";
  pen.fillStyle = "#e7a65a";

  for (const [row, clip] of clips.entries()) {
    for (const [column, [variant, label, look]] of columns.entries()) {
      await draw(clip + variant, at, atlas, look);
      pen.drawImage(stage, column * WIDTH, row * HEIGHT);
      pen.fillText(`${clip} ${label}`, column * WIDTH + 16, row * HEIGHT + 32);
    }
  }
  document.title = "sheet ready";
}

void main();
