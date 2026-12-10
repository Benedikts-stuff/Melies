import { FrameBuffer } from "./buffer";
import { buildAtlas, loadFont } from "./gl/atlas";
import { ASCII_GLYPHS, StageRenderer, type StageOptions } from "./gl/renderer";
import { streamMlf, type LayerFrame, type MlfHeader } from "./mlf";
import { FILM_LOOK } from "./look";
import { Ambience } from "./sound";
import { Steady } from "./steady";
import "./ui/demo.css";

type State = "off" | "ready" | "listening" | "reading" | "thinking";

interface Film {
  buffer: FrameBuffer<LayerFrame>;
  steady: Steady;
  /** Position in the whole film of the first frame of this stream. */
  first: number;
  shown?: [LayerFrame, LayerFrame];
}

/** The film so far, as the live server reports it. */
interface Timeline {
  frames: number;
  chapters: { start: number; text: string; mood: string; rest: boolean }[];
}

const options: StageOptions = { ...FILM_LOOK };

const RETRY_MS = 2000;
/** A press shorter than this is a tap, which opens the microphone or asks for a picture. */
const TAP_MS = 350;
const HINTS: Record<State | "mute", string> = {
  off: "the projector is off",
  ready: "tap space to read aloud · hold space to tell · enter to type",
  mute: "press enter and type a story",
  listening: "listening",
  reading: "listening · tap space for a picture · esc to stop",
  thinking: "",
};

const canvas = document.querySelector<HTMLCanvasElement>("#stage")!;
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })!;
const caption = document.querySelector<HTMLElement>("#caption")!;
const hint = document.querySelector<HTMLElement>("#hint")!;
const reel = document.querySelector<HTMLElement>("#reel")!;
let renderer: StageRenderer | null = null;
let film: Film | null = null;
let timeline: Timeline = { frames: 0, chapters: [] };
let seek: number | null = null;
let hop: (() => void) | null = null;
let hopping = false;
let recording: { recorder: MediaRecorder; end: number } | null = null;
let captioned = "";
let waiting = 0;
const ambience = new Ambience();
let mic: MediaStream | null = null;
/** The microphone stays open and a tap films the passage read since the last one. */
let reading = false;
let told = false;
let scatter = 1;
let scatterTarget = 1;
let pointer: [number, number] = [0, 0];
let last = performance.now();

function setState(state: State): void {
  document.body.dataset.state = state;
  ambience.duck(state === "listening");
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

  options.orbit = [0, 1].map((i) => options.orbit[i] + (pointer[i] - options.orbit[i]) * Math.min(1, dt * 3)) as [number, number];

  const blend = film?.buffer.advance(dt);
  if (film && renderer && blend) {
    if (blend.a !== film.shown?.[0] || blend.b !== film.shown?.[1]) {
      renderer.upload(blend.a, blend.b);
      film.shown = [blend.a, blend.b];
    }
    renderer.render(blend.mix, options, time, scatter);
    follow(film.first + film.buffer.consumed + blend.mix);
  }
  requestAnimationFrame(tick);
}

/** Moves the dot to `at` (in frames), shows that chapter's line of the story, ends a recording. */
function follow(at: number): void {
  const total = Math.max(1, timeline.frames);
  document.querySelector<HTMLElement>("#playhead")!.style.left = `${Math.min(100, (at / total) * 100)}%`;
  document.body.dataset.view = total - at < 48 ? "live" : "past";

  const chapter = timeline.chapters.filter((c) => c.start <= at + 8).at(-1);
  if (chapter?.mood) ambience.setMood(chapter.mood);
  // The act is over and the scene only rests: the dot invites the next sentence.
  document.body.dataset.resting = String(Boolean(chapter?.rest) && document.body.dataset.view === "live");
  if (chapter?.text && chapter.text !== captioned) {
    captioned = chapter.text;
    void show(chapter.text);
  }
  if (recording && recording.recorder.state === "inactive" && film?.first === 0) recording.recorder.start();
  if (recording && at >= recording.end) {
    recording.recorder.stop();
    recording = null;
    setState(document.body.dataset.state as State);
    jump(null);
  }
}

/** Continues the film from frame `to`, or from its live end for null. */
function jump(to: number | null): void {
  seek = to;
  hopping = true;
  scatterTarget = 0.5;
  setTimeout(() => (scatterTarget = 0), 260);
  hop?.();
}

/** Keeps the line of chapters in step with the server and lets the viewer jump by clicking on it. */
function bindReel(): void {
  const chapters = document.querySelector<HTMLElement>("#chapters")!;
  setInterval(async () => {
    const reply = await fetch("/live/timeline").catch(() => null);
    if (!reply?.ok) return;
    const reported = (await reply.json()) as Timeline;
    const shot = reported.chapters.at(-1);
    // A new shot is shown as soon as it arrives, not after the frames the stage still holds in store.
    const live = document.body.dataset.view === "live" && reported.chapters.length > timeline.chapters.length;
    if (film && shot && !shot.rest && live) film.buffer.skipTo(shot.start - film.first);
    timeline = reported;
    reel.toggleAttribute("hidden", timeline.frames === 0);

    const starts = timeline.chapters.map((c) => c.start);
    while (chapters.children.length < starts.length) chapters.append(document.createElement("i"));
    while (chapters.children.length > starts.length) chapters.lastChild!.remove();
    starts.forEach((start, i) => {
      const length = (starts[i + 1] ?? timeline.frames) - start;
      const part = chapters.children[i] as HTMLElement;
      part.style.flex = `${Math.max(1, length)} 0 0`;
      part.classList.toggle("rest", timeline.chapters[i].rest);
    });
  }, 250);

  reel.addEventListener("pointerdown", (e) => {
    const box = reel.getBoundingClientRect();
    const share = (e.clientX - box.left) / box.width;
    jump(share > 0.985 ? null : Math.max(0, Math.floor(share * timeline.frames)));
  });
  document.querySelector("#save")!.addEventListener("click", () => {
    if (recording || timeline.frames < 2) return;
    const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: "video/webm" });
    const parts: Blob[] = [];
    recorder.ondataavailable = (e) => parts.push(e.data);
    recorder.onstop = () => {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob(parts, { type: "video/webm" }));
      link.download = `melies-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.webm`;
      link.click();
    };
    recording = { recorder, end: timeline.frames - 2 };
    hint.textContent = "saving the film, it plays once from the start";
    jump(0);
  });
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

/** The sound switch; the sound itself may only start with the first key press or click. */
function bindSound(): void {
  const button = document.querySelector<HTMLButtonElement>("#sound")!;
  const remembered = (): string | null => {
    try {
      return localStorage.getItem("melies.sound");
    } catch {
      return null;
    }
  };
  const set = (on: boolean): void => {
    button.setAttribute("aria-pressed", String(on));
    ambience.setMuted(!on);
    try {
      localStorage.setItem("melies.sound", on ? "on" : "off");
    } catch {
      // Private windows may refuse storage; the switch then only lasts for this visit.
    }
  };
  const toggle = (): void => set(button.getAttribute("aria-pressed") !== "true");

  set(remembered() !== "off");
  button.addEventListener("click", toggle);
  for (const gesture of ["keydown", "pointerdown"] as const) {
    window.addEventListener(gesture, () => ambience.start(), { once: true });
  }
  window.addEventListener("keydown", (e) => {
    if (e.key.toLowerCase() === "m" && !(e.target instanceof HTMLInputElement)) toggle();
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
    hop = () => watching.abort();
    const from = seek === null ? "" : `?from=${seek}`;
    seek = null;
    hopping = false;

    const response = await fetch(`/live/stream${from}`, { signal: watching.signal }).catch(() => null);
    if (response?.ok && response.body) {
      if (document.body.dataset.state === "off") setState("ready");
      const first = Number(response.headers.get("X-Melies-First") ?? 0);
      const begin = (header: MlfHeader): void => {
        renderer ??= new StageRenderer(gl, header, atlas);
        film = { buffer: new FrameBuffer(header.fps, 1), steady: new Steady(header.cols), first };
      };
      const frame = (next: LayerFrame): void => {
        film!.buffer.push(film!.steady.frame(next));
        if (scatterTarget === 1) scatterTarget = 0;
      };
      await streamMlf(response.body, begin, frame).catch(() => undefined);
    }
    document.removeEventListener("visibilitychange", leave);
    if (hopping) continue;
    scatterTarget = 1;
    setState("off");
    if (!document.hidden) await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
  }
}

/** Fades the caption's lower edge while it holds more lines than it shows. */
function fade(): void {
  caption.dataset.more = String(caption.scrollTop + caption.clientHeight < caption.scrollHeight - 2);
}

/** Swaps the caption for the new line of the story. */
async function show(text: string): Promise<void> {
  const soft = { opacity: 0, filter: "blur(6px)", transform: "translateY(6px)" };
  const clear = { opacity: 1, filter: "blur(0)", transform: "none" };
  await caption.animate([clear, soft], { duration: 250, fill: "forwards" }).finished;
  caption.textContent = text;
  caption.scrollTop = 0;
  fade();
  caption.animate([soft, clear], { duration: 700, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "forwards" });
}

interface Heard {
  heard: string;
  intent?: "advance" | "revise" | "undo" | "written";
  narration?: string;
}

/** Sends speech or text to the live server; the picture answers what was understood with a short ripple. */
async function say(body: Blob | string): Promise<void> {
  // Sentences may follow each other at once: the server works through them in order.
  waiting += 1;
  if (!reading) setState("thinking");
  const reply = await fetch("/live/say", { method: "POST", body }).catch(() => null);
  const answer = reply?.ok ? ((await reply.json()) as Heard) : null;
  told ||= Boolean(answer?.heard);
  waiting -= 1;
  if (document.body.dataset.state === "thinking" && waiting === 0) setState("ready");
  if (!answer?.heard) return;

  scatterTarget = 0.18;
  setTimeout(() => (scatterTarget = 0), 220);
  const note = { advance: "", revise: "↻", undo: "↶", written: "›" }[answer.intent ?? "advance"];
  if (note) {
    // A note to the director or a shot written by hand is not part of the story: it shows briefly and
    // leaves the caption alone.
    hint.textContent = `${note} ${answer.heard}`;
    setTimeout(() => setState(document.body.dataset.state as State), 4000);
  } else if (!answer.narration) {
    void show((captioned = answer.heard));
  }
  if (document.body.dataset.view === "past") jump(null);
}

/**
 * Space (or the dot) held records the narrator. A tap opens the microphone instead: it stays open
 * while a passage is read, and every further tap films what was read since the last one. Escape
 * closes it, Enter opens a line to type.
 */
function bindNarrator(): void {
  const talk = document.querySelector<HTMLButtonElement>("#talk")!;
  const typed = document.querySelector<HTMLInputElement>("#say")!;
  let recorder: MediaRecorder | null = null;
  let pressed = 0;

  const record = (): void => {
    const chunks: Blob[] = [];
    const next = new MediaRecorder(mic!);
    next.ondataavailable = (e) => chunks.push(e.data);
    next.onstop = () => void say(new Blob(chunks, { type: next.mimeType }));
    next.start();
    recorder = next;
  };
  const start = (): void => {
    pressed = performance.now();
    if (reading) {
      // The passage read so far becomes a picture, and the microphone keeps listening.
      recorder?.stop();
      record();
    }
    if (recorder || !mic || document.body.dataset.state === "off") return;
    record();
    setState("listening");
  };
  const stop = (): void => {
    if (!recorder || reading) return;
    reading = performance.now() - pressed < TAP_MS;
    if (reading) return setState("reading");
    if (waiting === 0) setState("ready");
    recorder.stop();
    recorder = null;
  };
  const close = (): void => {
    if (!reading || !recorder) return;
    reading = false;
    recorder.onstop = null;
    recorder.stop();
    recorder = null;
    setState(waiting === 0 ? "ready" : "thinking");
  };

  talk.addEventListener("pointerdown", start);
  talk.addEventListener("pointerup", stop);
  talk.addEventListener("pointerleave", stop);
  window.addEventListener("keydown", (e) => {
    if (e.target === typed) return;
    if (e.code === "Space" && !e.repeat) start();
    if (e.code === "Space" || e.key === "Enter") e.preventDefault();
    if (e.key === "Escape") close();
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
  caption.addEventListener("scroll", fade);
  // The camera only swings around the scene while the left button is held on the picture.
  let grip: [number, number] | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    grip = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (grip) pointer = [((e.clientX - grip[0]) / window.innerWidth) * 0.9, ((e.clientY - grip[1]) / window.innerHeight) * -0.5];
  });
  for (const release of ["pointerup", "pointercancel"] as const) {
    canvas.addEventListener(release, () => {
      grip = null;
      pointer = [0, 0];
    });
  }

  setState("off");
  bindNarrator();
  bindReel();
  bindSound();
  requestAnimationFrame(tick);
  void project(atlas);
  mic = await navigator.mediaDevices.getUserMedia({ audio: true }).catch(() => null);
  setState(document.body.dataset.state as State);
}

void main();
