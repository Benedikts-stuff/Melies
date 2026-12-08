import { FrameBuffer } from "./buffer";
import { buildAtlas, loadFont } from "./gl/atlas";
import { ASCII_GLYPHS, StageRenderer, type Look, type StageOptions } from "./gl/renderer";
import { streamMlf, type LayerFrame, type MlfHeader } from "./mlf";
import { Steady } from "./steady";
import "./ui/demo.css";

type State = "off" | "ready" | "listening" | "thinking";

/** A frame plus its dots with steadied scenery, which the ASCII look shows. */
interface Still extends LayerFrame {
  calm: Uint8Array;
}

interface Film {
  renderer: StageRenderer;
  buffer: FrameBuffer<Still>;
  steady: Steady;
  shown?: [Still, Still, Look];
}

const options: StageOptions = {
  look: "particles",
  bloom: 0.75,
  dotPx: 2,
  contrast: 1.3,
  brightness: 0.1,
  line: 0.28,
  color: 1,
  noise: 0,
  depth: 0.35,
  orbit: [0, 0],
  aperture: 3.5,
  veil: 0.1,
  diorama: 1,
  floating: 0.68,
  staging: 1,
};

const RETRY_MS = 2000;
const HINTS: Record<State | "mute", string> = {
  off: "the projector is off",
  ready: "hold space and tell a story · enter to type",
  mute: "press enter and type a story",
  listening: "listening",
  thinking: "",
};

const canvas = document.querySelector<HTMLCanvasElement>("#stage")!;
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })!;
const caption = document.querySelector<HTMLElement>("#caption")!;
const hint = document.querySelector<HTMLElement>("#hint")!;
let film: Film | null = null;
let mic: MediaStream | null = null;
let told = false;
let scatter = 1;
let scatterTarget = 1;
let pointer: [number, number] = [0, 0];
let last = performance.now();

function setState(state: State): void {
  document.body.dataset.state = state;
  hint.textContent = told && state === "ready" ? "" : HINTS[state === "ready" && !mic ? "mute" : state];
}

function fitCanvas(): void {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(window.innerWidth * dpr);
  canvas.height = Math.round(window.innerHeight * dpr);
}

function tick(now: number): void {
  const dt = (now - last) / 1000;
  const time = now / 1000;
  last = now;
  scatter += (scatterTarget - scatter) * Math.min(1, dt * (scatterTarget > scatter ? 6 : 1.8));

  const sway = [0.1 * Math.sin(time * 0.23), 0.04 * Math.cos(time * 0.17)];
  options.orbit = [0, 1].map((i) => options.orbit[i] + (pointer[i] + sway[i] - options.orbit[i]) * Math.min(1, dt * 3)) as [number, number];

  const blend = film?.buffer.advance(dt);
  if (film && blend) {
    if (blend.a !== film.shown?.[0] || blend.b !== film.shown?.[1] || options.look !== film.shown?.[2]) {
      // Glyphs flip at the slightest shimmer, particles fade smoothly: only ASCII needs the calm tone.
      const pick = (f: Still): LayerFrame => (options.look === "ascii" ? { ...f, dots: f.calm } : f);
      film.renderer.upload(pick(blend.a), pick(blend.b));
      film.shown = [blend.a, blend.b, options.look];
    }
    film.renderer.render(blend.mix, options, time, scatter);
  }
  requestAnimationFrame(tick);
}

/** Switches between the particle and ASCII looks: the picture disperses and gathers again in the new one. */
function bindLooks(): void {
  const set = (look: Look, ripple = true): void => {
    if (ripple && look !== options.look) {
      scatterTarget = 0.6;
      setTimeout(() => (scatterTarget = 0), 260);
    }
    setTimeout(() => (options.look = look), ripple ? 180 : 0);
    for (const name of ["particles", "ascii"]) {
      document.querySelector(`#${name}`)!.setAttribute("aria-pressed", String(name === look));
    }
  };
  for (const name of ["particles", "ascii"] as const) {
    document.querySelector(`#${name}`)!.addEventListener("click", () => set(name));
    window.addEventListener("keydown", (e) => {
      if (e.key.toLowerCase() === name[0] && !(e.target instanceof HTMLInputElement)) set(name);
    });
  }
  set(options.look, false);
}

/** Resolves once the page is on screen; a hidden page must not pull a film nobody watches. */
function visible(): Promise<void> {
  return new Promise((resolve) => {
    const check = (): void => {
      if (document.hidden) return;
      document.removeEventListener("visibilitychange", check);
      resolve();
    };
    document.addEventListener("visibilitychange", check);
    check();
  });
}

/** Shows the film of the live server and keeps looking for it while it is off. */
async function project(atlas: WebGLTexture): Promise<never> {
  for (;;) {
    await visible();
    const watching = new AbortController();
    const leave = (): void => {
      if (document.hidden) watching.abort();
    };
    document.addEventListener("visibilitychange", leave);
    const response = await fetch("/live/stream", { signal: watching.signal }).catch(() => null);
    if (response?.ok && response.body) {
      setState("ready");
      const begin = (header: MlfHeader): void => {
        const renderer = new StageRenderer(gl, header, atlas);
        film = { renderer, buffer: new FrameBuffer(header.fps, 1), steady: new Steady(header) };
      };
      const frame = (next: LayerFrame): void => {
        film!.buffer.push({ ...next, calm: film!.steady.dots(next) });
        if (scatterTarget === 1) scatterTarget = 0;
      };
      await streamMlf(response.body, begin, frame).catch(() => undefined);
    }
    document.removeEventListener("visibilitychange", leave);
    scatterTarget = 1;
    setState("off");
    if (!document.hidden) await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
  }
}

/** Swaps the caption for the new line of the story. */
async function show(text: string): Promise<void> {
  const soft = { opacity: 0, filter: "blur(6px)", transform: "translateY(6px)" };
  const clear = { opacity: 1, filter: "blur(0)", transform: "none" };
  await caption.animate([clear, soft], { duration: 250, fill: "forwards" }).finished;
  caption.textContent = text;
  caption.animate([soft, clear], { duration: 700, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "forwards" });
}

interface Heard {
  heard: string;
  intent?: "advance" | "revise" | "undo";
  narration?: string;
}

/** Sends speech or text to the live server; the picture answers what was understood with a short ripple. */
async function say(body: Blob | string): Promise<void> {
  setState("thinking");
  const reply = await fetch("/live/say", { method: "POST", body }).catch(() => null);
  const answer = reply?.ok ? ((await reply.json()) as Heard) : null;
  told ||= Boolean(answer?.heard);
  setState("ready");
  if (!answer?.heard) return;

  scatterTarget = 0.18;
  setTimeout(() => (scatterTarget = 0), 220);
  if (answer.intent === "revise" || answer.intent === "undo") {
    // A note to the director is not part of the story: it shows briefly and leaves the caption alone.
    hint.textContent = `${answer.intent === "undo" ? "↶" : "↻"} ${answer.heard}`;
    setTimeout(() => setState(document.body.dataset.state as State), 4000);
  } else {
    void show(answer.narration || answer.heard);
  }
}

/** Space (or the dot) held records the narrator; Enter opens a line to type instead. */
function bindNarrator(): void {
  const talk = document.querySelector<HTMLButtonElement>("#talk")!;
  const typed = document.querySelector<HTMLInputElement>("#say")!;
  let recorder: MediaRecorder | null = null;

  const start = (): void => {
    if (recorder || !mic || document.body.dataset.state !== "ready") return;
    const chunks: Blob[] = [];
    const next = new MediaRecorder(mic);
    next.ondataavailable = (e) => chunks.push(e.data);
    next.onstop = () => void say(new Blob(chunks, { type: next.mimeType }));
    next.start();
    recorder = next;
    setState("listening");
  };
  const stop = (): void => {
    recorder?.stop();
    recorder = null;
  };

  talk.addEventListener("pointerdown", start);
  talk.addEventListener("pointerup", stop);
  talk.addEventListener("pointerleave", stop);
  window.addEventListener("keydown", (e) => {
    if (e.target === typed) return;
    if (e.code === "Space" && !e.repeat) start();
    if (e.code === "Space" || e.key === "Enter") e.preventDefault();
    if (e.key === "Enter") typed.focus();
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") stop();
  });
  typed.addEventListener("keydown", (e) => {
    if (e.key === "Escape") typed.blur();
    if (e.key !== "Enter" || !typed.value.trim()) return;
    void say(typed.value.trim());
    typed.value = "";
    typed.blur();
  });
}

async function main(): Promise<void> {
  const atlas = buildAtlas(gl, ASCII_GLYPHS, await loadFont("/fonts/DejaVuSansMono.ttf"));
  fitCanvas();
  window.addEventListener("resize", fitCanvas);
  window.addEventListener("pointermove", (e) => {
    pointer = [(e.clientX / window.innerWidth - 0.5) * 0.5, (e.clientY / window.innerHeight - 0.5) * -0.25];
  });

  setState("off");
  bindNarrator();
  bindLooks();
  requestAnimationFrame(tick);
  void project(atlas);
  mic = await navigator.mediaDevices.getUserMedia({ audio: true }).catch(() => null);
  setState(document.body.dataset.state as State);
}

void main();
