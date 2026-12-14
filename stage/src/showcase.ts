import { buildAtlas, loadFont } from "./gl/atlas";
import { ASCII_GLYPHS, StageRenderer, type StageOptions } from "./gl/renderer";
import { FILM_LOOK } from "./look";
import type { MlfClip, MlfHeader } from "./mlf";
import { Ambience } from "./sound";
import { bounce, loadClip, loadStory, written, type Chapter } from "./story";
import "./ui/showcase.css";

// Relative, so the built site runs from any folder of any host.
const STORY = "story";
/** The page scrolls by itself at this share of the window height a second, everywhere. */
const DRIFT = 0.08;
/**
 * Characters a second at which a sentence is written at that pace, which sets how long its chapter
 * is: a short sentence briskly, a passage of 300 characters or more slowly enough to read along.
 */
const READ_CPS: [number, number] = [22, 14];
/** Window heights a chapter scrolls before its sentence starts, and after it is written, when its picture forms. */
const LEAD = 0.17;
const TAIL = 0.6;
/** How far the camera swings around the stage while one section scrolls past (radians). */
const SWING = 0.34;
const UNFORMED = 0.55;
const DISSOLVE = 0.7;
const DISSOLVE_MS = 450;
/** Smallest cell on screen, in CSS pixels, at which a character still reads as a character. */
const GLYPH_PX = 8;
/** Seconds after the viewer's own scrolling until the page moves on again. */
const RESUME_S = 2.5;

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const options: StageOptions = { ...FILM_LOOK };
const canvas = document.querySelector<HTMLCanvasElement>("#stage")!;
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })!;
const writtenPart = document.querySelector<HTMLElement>("#written")!;
const unwrittenPart = document.querySelector<HTMLElement>("#unwritten")!;
const hint = document.querySelector<HTMLElement>("#hint")!;
const ticks = document.querySelector<HTMLElement>("#chapters")!;
const pause = document.querySelector<HTMLButtonElement>("#pause")!;
const sound = document.querySelector<HTMLButtonElement>("#sound")!;
const ambience = new Ambience();
ambience.setMood("calm");

let chapters: Chapter[] = [];
let sections: HTMLElement[] = [];
let atlas: WebGLTexture | null = null;
let renderer: StageRenderer | null = null;
const clips = new Map<number, Promise<MlfClip>>();
const loaded = new Set<number>();
const broken = new Map<number, string>();
let playing: { clip: MlfClip; shown: number } | null = null;
let wanted = -1;
let cutting = false;
let clock = 0;
let scatter = 1;
let last = performance.now();
const stroll = { on: false, to: 0, seen: 0, wait: 0, pace: 0 };

function fitCanvas(): void {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(window.innerWidth * dpr);
  canvas.height = Math.round(window.innerHeight * dpr);
}

function clipOf(index: number): Promise<MlfClip> {
  if (!clips.has(index)) {
    const clip = loadClip(STORY, chapters[index]);
    clips.set(index, clip);
    void clip.then(() => loaded.add(index));
  }
  return clips.get(index)!;
}

/**
 * Cell size that keeps the characters readable: a stage that is small on screen, or moved aside
 * and scaled down by the page, is drawn with fewer and larger cells instead of tiny ones.
 */
function cellSize(header: MlfHeader): number {
  const zoom = new DOMMatrix(getComputedStyle(canvas).transform).a;
  const stagePx = options.floating * Math.min(window.innerWidth, (window.innerHeight * header.cols) / header.rows) * zoom;
  return Math.max(2, (2 * GLYPH_PX * header.cols) / stagePx);
}

/** Lets the picture of chapter `index` form; the one before it dissolves first. */
async function cut(index: number): Promise<void> {
  if (index === wanted) return;
  wanted = index;
  cutting = true;
  const [clip] = await Promise.all([clipOf(index), new Promise((done) => setTimeout(done, playing ? DISSOLVE_MS : 0))]);
  if (index !== wanted) return;

  renderer ??= new StageRenderer(gl, clip.header, atlas!);
  playing = { clip, shown: -1 };
  clock = 0;
  cutting = false;
  ambience.setMood(chapters[index]?.mood ?? "calm");
  mark("film", String(index));
}

/** The section at the middle of the window, and how far the page has scrolled through it (0 to 1). */
function place(): { section: HTMLElement; progress: number } {
  const middle = window.innerHeight / 2;
  for (const section of sections) {
    const box = section.getBoundingClientRect();
    if (box.bottom > middle) return { section, progress: Math.max(0, (middle - box.top) / box.height) };
  }
  return { section: sections[sections.length - 1], progress: 1 };
}

function mark(key: string, value: string): void {
  if (document.body.dataset[key] !== value) document.body.dataset[key] = value;
}

/**
 * The text of chapter `index` with its line breaks fixed. The caption balances its lines, and it
 * would balance them anew with every character that is written, so the lines are laid out once
 * with the whole text and kept.
 */
function lines(index: number): string {
  if (!broken.has(index)) {
    const caption = writtenPart.parentElement!;
    const text = chapters[index].text;
    caption.style.whiteSpace = "normal";
    writtenPart.textContent = text;
    unwrittenPart.textContent = "";

    const range = document.createRange();
    let [fixed, top] = ["", -Infinity];
    for (let i = 0; i < text.length; i++) {
      range.setStart(writtenPart.firstChild!, i);
      range.setEnd(writtenPart.firstChild!, i + 1);
      const box = range.getClientRects()[0];
      if (box && box.width > 0 && box.top > top + 4) {
        if (fixed) fixed = `${fixed.trimEnd()}\n`;
        top = box.top;
      }
      fixed += text[i];
    }
    caption.style.whiteSpace = "pre";
    broken.set(index, fixed);
  }
  return broken.get(index)!;
}

/** Writes the sentence of chapter `index` as far as the scroll has come; -1 is outside the story. */
function narrate(index: number, share: number): void {
  mark("chapter", index < 0 ? "" : String(index));
  if (index < 0) return;

  const chapter = chapters[index];
  const whole = lines(index);
  const text = written(whole, share);
  if (writtenPart.textContent !== text) {
    writtenPart.textContent = text;
    unwrittenPart.textContent = whole.slice(text.length);
    // A long passage rolls through three lines like a subtitle, so it never covers the picture.
    const caption = writtenPart.parentElement!;
    const end = Array.from(writtenPart.getClientRects()).at(-1)?.bottom ?? 0;
    caption.scrollTop += Math.max(-caption.scrollTop, end - caption.getBoundingClientRect().bottom);
  }
  mark("writing", String(share > 0 && share < 1));
  mark("input", chapter.input ?? "text");
  hint.textContent = share <= 0 ? "" : chapter.input === "voice" ? "spoken" : "typed";
  Array.from(ticks.children).forEach((tick, i) => tick.toggleAttribute("aria-current", i === index));
}

/** Reads the scroll position: which section poses the stage, which sentence, which picture. */
function follow(): { pose: number; turn: number } {
  const { section, progress } = place();
  const index = section.dataset.chapter === undefined ? -1 : Number(section.dataset.chapter);
  const [from, to] = [Number(section.dataset.from ?? 0), Number(section.dataset.to ?? 1)];
  const share = calm ? 1 : (progress - from) / (to - from);
  // A chapter's picture only forms once its sentence is written; until then the one before it stands.
  // Outside the story the picture stays, except where a section names the chapter it wants to show.
  const teaser = section.dataset.film && chapters.length ? Number(section.dataset.film) : -1;
  const film = index < 0 ? teaser : share >= 1 ? index : index - 1;

  mark("stage", section.dataset.stage ?? "film");
  narrate(index, share);
  if (film >= 0) void cut(film);
  else if (index === 0) void cut(0);

  const unformed = index === 0 && film < 0;
  return {
    pose: unformed ? UNFORMED : Number(section.dataset.scatter ?? 0),
    turn: Number(section.dataset.turn ?? 0) + (calm ? 0 : (progress - 0.5) * SWING),
  };
}

/**
 * Scrolls the page on by itself at one steady pace, once the viewer has started it with space or a
 * click. Whoever scrolls takes over, and the page picks up speed again a moment after they stop.
 */
function wander(dt: number): void {
  if (!playing) return;
  if (Math.abs(window.scrollY - stroll.seen) > 1) stroll.wait = RESUME_S;
  stroll.wait = Math.max(0, stroll.wait - dt);
  if (!stroll.on || stroll.wait > 0) {
    [stroll.to, stroll.seen, stroll.pace] = [window.scrollY, window.scrollY, 0];
    return;
  }

  // While the picture the page has asked for is still on its way, the page waits for it, so the
  // next sentence never starts under a picture that is not there yet.
  const pace = wanted >= 0 && !loaded.has(wanted) ? 0 : DRIFT * window.innerHeight;
  stroll.pace += (pace - stroll.pace) * Math.min(1, dt * 2);
  stroll.to = Math.min(stroll.to + stroll.pace * dt, document.documentElement.scrollHeight - window.innerHeight);
  window.scrollTo({ top: stroll.to, behavior: "instant" });
  stroll.seen = window.scrollY;
}

function setStroll(on: boolean): void {
  stroll.on = on;
  if (on) mark("played", "true");
  pause.textContent = on ? "pause" : "play";
  pause.setAttribute("aria-pressed", String(!on));
}

function tick(now: number): void {
  const dt = (now - last) / 1000;
  last = now;
  const { pose, turn } = follow();
  wander(Math.min(dt, 0.1));
  const target = cutting ? Math.max(pose, DISSOLVE) : pose;
  scatter += (target - scatter) * Math.min(1, dt * (target > scatter ? 6 : 1.8));
  options.orbit = [options.orbit[0] + (turn - options.orbit[0]) * Math.min(1, dt * 3), 0];

  if (playing && renderer) {
    const { frames, header } = playing.clip;
    clock += Math.min(dt, 0.1);
    options.dotPx = cellSize(header);
    const at = bounce(clock * header.fps, frames.length);
    const a = Math.floor(at);
    if (a !== playing.shown) {
      renderer.upload(frames[a], frames[Math.min(a + 1, frames.length - 1)]);
      playing.shown = a;
    }
    renderer.render(at - a, options, now / 1000, scatter);
    mark("drawn", "true");
  }
  requestAnimationFrame(tick);
}

/** Gives every sentence of the story its stretch of the page and its line in the margin. */
function layOut(): void {
  const story = document.querySelector<HTMLElement>("#story")!;
  chapters.forEach((chapter, i) => {
    const section = document.createElement("section");
    section.className = "chapter";
    section.dataset.stage = "film";
    section.dataset.chapter = String(i);
    // At the page's own pace the sentence is written at reading speed, so a long passage is a long chapter.
    const long = Math.min(1, Math.max(0, (chapter.text.length - 100) / 200));
    const cps = READ_CPS[0] + (READ_CPS[1] - READ_CPS[0]) * long;
    const span = Math.max(0.3, (chapter.text.length / cps) * DRIFT);
    const length = LEAD + span + TAIL;
    section.style.minHeight = `${length * 100}vh`;
    section.dataset.from = String(LEAD / length);
    section.dataset.to = String((LEAD + span) / length);
    section.append(Object.assign(document.createElement("p"), { textContent: chapter.text }));
    story.append(section);
    ticks.append(document.createElement("i"));
  });
  sections = Array.from(document.querySelectorAll<HTMLElement>("[data-stage]:not(body)"));
}

function bindSound(): void {
  let on = false;
  try {
    on = localStorage.getItem("melies.showcase.sound") === "on";
  } catch {
    // Private windows may refuse storage.
  }
  const start = (): void => {
    try {
      ambience.start();
    } catch {
      // Browsers without Web Audio leave the film silent.
    }
  };
  const set = (next: boolean, gesture: boolean): void => {
    on = next;
    sound.setAttribute("aria-pressed", String(on));
    ambience.setMuted(!on);
    if (on && gesture) start();
    try {
      localStorage.setItem("melies.showcase.sound", on ? "on" : "off");
    } catch {
      // Private windows may refuse storage.
    }
  };

  set(on, false);
  sound.addEventListener("click", () => set(!on, true));
  for (const gesture of ["keydown", "pointerdown"] as const) {
    window.addEventListener(gesture, () => on && start(), { once: true });
  }
  window.addEventListener("keydown", (e) => {
    if (e.key.toLowerCase() === "m" && !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey) {
      set(!on, true);
    }
  });
}

async function main(): Promise<void> {
  // Bound before anything is loaded, so an early click or key is not lost.
  setStroll(stroll.on);
  bindSound();
  window.addEventListener("click", (e) => {
    const own = e.target instanceof Element && e.target.closest("a, #sound");
    if (e.button === 0 && !own) setStroll(!stroll.on);
  });
  window.addEventListener("keydown", (e) => {
    if (e.code !== "Space") return;
    e.preventDefault();
    if (!e.repeat) setStroll(!stroll.on);
  });
  atlas = buildAtlas(gl, ASCII_GLYPHS, await loadFont("fonts/DejaVuSansMono.ttf"));
  chapters = await loadStory(STORY).catch(() => []);
  if (chapters[0]?.mood) ambience.setMood(chapters[0].mood);
  layOut();
  fitCanvas();
  window.addEventListener("resize", fitCanvas);
  window.addEventListener("resize", () => broken.clear());
  // Every clip is fetched ahead, one after the other, so a picture is there when its turn comes.
  void chapters.reduce((before, _, i) => before.then(() => clipOf(i)).then(() => undefined), Promise.resolve()).catch(() => undefined);
  requestAnimationFrame(tick);
}

void main();
