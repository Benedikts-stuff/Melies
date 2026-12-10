import { buildAtlas, loadFont } from "./gl/atlas";
import { ASCII_GLYPHS, StageRenderer, type Look, type StageOptions } from "./gl/renderer";
import { FILM_LOOK } from "./look";
import { parseMlf, type LayerFrame, type MlfClip } from "./mlf";
import { Steady } from "./steady";
import "./ui/style.css";

const options: StageOptions = { ...FILM_LOOK };

interface Playback {
  clip: MlfClip;
  /** The clip's frames as the stage shows them, with quiet parts held and the matte settled. */
  settled: LayerFrame[];
  renderer: StageRenderer;
  uploaded: number;
}

const canvas = document.querySelector<HTMLCanvasElement>("#stage")!;
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })!;
let atlas: WebGLTexture | null = null;
let playback: Playback | null = null;
let clock = 0;
let last = performance.now();
let paused = false;
let scatter = 0;
let scatterTarget = 0;
let orbitTarget: [number, number] = [0, 0];

/** Sizes the canvas to a whole number of dots so every dot or cell stays crisp. */
function fitCanvas(): void {
  if (!playback) return;
  const { cols, rows } = playback.clip.header;
  const frame = canvas.parentElement!.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const scale = Math.min(frame.width / cols, frame.height / rows) * dpr;
  const snap = (px: number): number => Math.max(options.dotPx, Math.floor(px / options.dotPx) * options.dotPx);

  canvas.width = snap(cols * scale);
  canvas.height = snap(rows * scale);
  canvas.style.width = `${canvas.width / dpr}px`;
  canvas.style.height = `${canvas.height / dpr}px`;
}

/** Loads a clip; in 3D ASCII and particle looks the old scene disperses and the new one crystallizes. */
async function play(name: string): Promise<void> {
  const disperse = playback !== null && options.look !== "dither";
  scatterTarget = 1;
  const [buffer] = await Promise.all([
    fetch(`/samples/${name}.mlf`).then((r) => r.arrayBuffer()),
    new Promise((resolve) => setTimeout(resolve, disperse ? 650 : 0)),
  ]);

  const clip = parseMlf(buffer);
  const steady = new Steady(clip.header.cols);
  const settled = clip.frames.map((frame) => steady.frame(frame));
  playback = { clip, settled, renderer: new StageRenderer(gl, clip.header, atlas!), uploaded: -1 };
  clock = 0;
  scatterTarget = 0;
  fitCanvas();
  document.querySelectorAll("#clips button").forEach((b) => b.toggleAttribute("aria-current", b.textContent === label(name)));
}

function tick(now: number): void {
  const dt = (now - last) / 1000;
  if (!paused) clock += dt;
  last = now;
  scatter += (scatterTarget - scatter) * Math.min(1, dt * (scatterTarget > scatter ? 6 : 1.8));
  options.orbit = [0, 1].map((i) => options.orbit[i] + (orbitTarget[i] - options.orbit[i]) * Math.min(1, dt * 4)) as [number, number];

  if (playback) {
    const { clip, renderer } = playback;
    const t = clock * clip.header.fps;
    const count = clip.frames.length;
    const index = Math.floor(t) % count;

    if (index !== playback.uploaded) {
      const frames = options.clean ? playback.settled : clip.frames;
      renderer.upload(frames[index], frames[(index + 1) % count]);
      playback.uploaded = index;
    }
    renderer.render(t - Math.floor(t), options, now / 1000, scatter);
  }
  requestAnimationFrame(tick);
}

const label = (name: string): string => name.replaceAll("_", " ");

function setLook(next: Look): void {
  options.look = next;
  for (const mode of ["ascii", "particles", "dither"] as const) {
    document.querySelector(`#${mode}`)?.setAttribute("aria-pressed", String(mode === next));
  }
}

function bindLookButtons(): void {
  const map: [Look, string][] = [
    ["ascii", "a"],
    ["particles", "p"],
    ["dither", "m"],
  ];
  for (const [mode, key] of map) {
    document.querySelector<HTMLButtonElement>(`#${mode}`)!.addEventListener("click", () => setLook(mode));
    window.addEventListener("keydown", (e) => {
      if (e.key.toLowerCase() === key) setLook(mode);
    });
  }
  setLook(options.look);
}

function toggle(id: string, key: string, apply: (on: boolean) => void, initial: boolean): void {
  const button = document.querySelector<HTMLButtonElement>(id)!;
  const set = (on: boolean): void => {
    button.setAttribute("aria-pressed", String(on));
    apply(on);
  };
  set(initial);
  button.addEventListener("click", () => set(button.getAttribute("aria-pressed") !== "true"));
  window.addEventListener("keydown", (e) => {
    if (e.key.toLowerCase() === key) button.click();
  });
}

function slider(id: string, key: "dotPx" | "contrast" | "brightness" | "line" | "depth" | "aperture" | "veil"): void {
  const input = document.querySelector<HTMLInputElement>(id)!;
  input.value = String(options[key]);
  input.addEventListener("input", () => {
    options[key] = Number(input.value);
    if (key === "dotPx") fitCanvas();
  });
}

async function main(): Promise<void> {
  const family = await loadFont("/fonts/DejaVuSansMono.ttf");
  atlas = buildAtlas(gl, ASCII_GLYPHS, family);

  const names = (await (await fetch("/samples/index.json")).json()) as string[];
  const nav = document.querySelector("#clips")!;

  for (const name of names) {
    const button = document.createElement("button");
    button.textContent = label(name);
    button.addEventListener("click", () => void play(name));
    nav.append(button);
  }

  bindLookButtons();
  toggle("#color", "c", (on) => (options.color = on ? 1 : 0), options.color > 0);
  toggle("#noise", "n", (on) => (options.noise = on ? 1 : 0), options.noise > 0);
  toggle("#bloom", "b", (on) => (options.bloom = on ? FILM_LOOK.bloom : 0), true);
  toggle("#diorama", "d", (on) => (options.diorama = on ? FILM_LOOK.diorama : 0), true);
  toggle("#staging", "s", (on) => (options.staging = on ? 1 : 0), options.staging > 0);
  toggle("#crisp", "l", (on) => (options.crisp = on ? 1 : 0), options.crisp > 0);
  toggle("#vivid", "v", (on) => (options.vivid = on ? 1 : 0), options.vivid > 0);
  toggle("#clean", "e", (on) => {
    options.clean = on ? 1 : 0;
    if (playback) playback.uploaded = -1;
  }, options.clean > 0);
  slider("#dot", "dotPx");
  slider("#contrast", "contrast");
  slider("#brightness", "brightness");
  slider("#line", "line");
  slider("#depth", "depth");
  slider("#aperture", "aperture");
  slider("#veil", "veil");

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !(e.target instanceof HTMLInputElement)) paused = !paused;
  });
  window.addEventListener("resize", fitCanvas);
  canvas.addEventListener("pointermove", (e) => {
    const box = canvas.getBoundingClientRect();
    orbitTarget = [((e.clientX - box.left) / box.width - 0.5) * 0.4, ((e.clientY - box.top) / box.height - 0.5) * -0.2];
  });
  canvas.addEventListener("pointerleave", () => (orbitTarget = [0, 0]));

  if (names.length) await play(names[0]);
  requestAnimationFrame(tick);
}

void main();
