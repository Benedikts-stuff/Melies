"""Live test: speak a sentence, watch LongLive + picasscii turn it into a running film.

Usage: ``uv run python research/live_test.py CHECKPOINT [--replay] [--brain claude|local|echo]``,
then open the stage (``npm --prefix stage run dev``).

The stage records the microphone while Space is held and posts the audio to ``/live/say``.
Whisper transcribes it on the CPU, so the GPU stays with the picture, the StoryBrain turns it
into the next shot, and the film switches to that prompt at its next block. ``/live/stream`` is
an endless `.mlf` stream; ``?from=N`` replays the film from frame N and then carries on live.
The film is also written to ``$MELIES_DATA/films/live.mlf``, and ``/live/timeline`` lists its
chapters.
A typed line that starts with ``>`` skips the brain: it is the shot, word for word, in the
running take, or with ``>>`` as a new picture.
``--brain claude`` needs ``ANTHROPIC_API_KEY``; ``--brain local --brain-model qwen2.5`` talks to
an OpenAI-compatible server (``--brain-url``, default Ollama); ``echo`` films the words as spoken.
``--replay [SCENE ...]`` plays stored scenes (``.npz`` shards, default: the validation folder)
or recorded films (``.mlf``) instead of loading LongLive, for working on the stage while the GPU
is taken.
"""

import argparse
import io
import itertools
import json
import queue
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import av
import numpy as np
import torch
from faster_whisper import WhisperModel
from live_probe import DATA, FPS, LIVE, MODELS, load_longlive
from longlive_prompts import STYLE

from melies.brain.director import (
    BrainError,
    ClaudeBrain,
    Direction,
    EchoBrain,
    LocalBrain,
    StoryBrain,
)
from melies.brain.state import Intent, StoryTimeline, Transition, WorldState
from melies.picasscii import PicassciiDecoder
from melies.picasscii.decoder import LayerSurface
from melies.picasscii.frames import BYTES_PER_CELL, LayerFrame, header_bytes, read_mlf

PORT = 8765
ROWS, COLS = LIVE[0] * 4, LIVE[1] * 4
FRAME_BYTES = ROWS * COLS * BYTES_PER_CELL
BLOCK = 3  # latent frames LongLive denoises at once (12 frames, 0.75 s)
SMOOTH = (0.25, 0.5, 0.25)  # blend of each frame with its neighbours, see `smooth`
ACTION_S = 8.0  # how long a beat is acted out before its shot comes to rest
WRITTEN = ">"  # a typed line that starts with it is the shot as written, twice for a new picture
LEAD_S = 1.5  # how far the film may run ahead of real time; more is smoother, less reacts faster
MAX_FILM_S = 15 * 60  # the reel grows 400 MB a minute; later frames are not kept
MAX_LATENTS = 999  # LongLive's position table ends at 1024 latents (4 min), then a new take starts


def cuts(intent: Intent, transition: Transition) -> bool:
    """Whether a shot starts a new picture instead of growing out of the one on screen.

    A REVISE always does: inside a running take the figures keep their look whatever the prompt
    says, so "she is older" only shows in a new one.
    """
    moved = intent is Intent.ADVANCE and transition is not Transition.CONTINUOUS
    return moved or intent is Intent.REVISE


class Narration:
    """The story so far; its last chapter is the shot of the running film."""

    def __init__(self, brain: StoryBrain) -> None:
        self.brain = brain
        self.timeline = StoryTimeline(WorldState())
        self.turns, self.shot, self.rewind, self.fresh = 0, "", False, False
        self.beats, self.rest, self.cut_at = 0, "", 0
        self.captions: dict[int, tuple[str, str, bool]] = {}
        self.marks: list[tuple[int, int]] = []
        self.frames: Callable[[], int] = lambda: 0
        self.speaking = threading.Lock()
        self.changed = threading.Condition()

    def say(self, utterance: str) -> Direction:
        """Lets the brain decide what `utterance` means and updates the timeline."""
        with self.speaking:
            try:
                direction = self.brain.direct(utterance, self.timeline, self.preview)
            except BrainError as error:
                print(f"brain failed, filming the words as spoken: {error}", flush=True)
                direction = EchoBrain().direct(utterance, self.timeline)

            with self.changed:
                direction.apply(utterance, self.timeline)
                chapters = self.timeline.chapters
                shot = chapters[-1].visual_prompt if chapters else self.shot
                fresh = cuts(direction.intent, direction.transition)
                self.cut(shot, direction.intent is not Intent.ADVANCE, fresh)
                self.beats += 1
                self.rest = "" if direction.intent is Intent.UNDO else direction.rest_prompt
                if chapters:
                    last = chapters[-1]
                    self.captions[self.turns] = last.clean_narration, last.world.mood, False
        return direction

    def write(self, shot: str, fresh: bool) -> None:
        """Films `shot` word for word without asking the brain; `fresh` starts a new picture.

        The story does not hear of it: a written shot is a stage direction, not narration.
        """
        with self.speaking, self.changed:
            self.rest = ""
            self.cut(shot, False, fresh)
            self.beats += 1

    def preview(self, intent: Intent, transition: Transition, shot: str) -> None:
        """Starts the new shot while the brain is still writing the rest of its answer."""
        if intent is not Intent.UNDO:  # an undone beat falls back to a shot only the timeline knows
            with self.changed:
                self.rest = ""
                self.cut(shot, intent is Intent.REVISE, cuts(intent, transition))

    def cut(self, shot: str, rewind: bool, fresh: bool = False) -> None:
        """Makes `shot` the running one; the caller holds `changed`."""
        if shot != self.shot:
            self.turns, self.shot, self.rewind, self.fresh = self.turns + 1, shot, rewind, fresh
            self.cut_at = self.frames()
            self.changed.notify_all()

    def filmed(self, turn: int) -> None:
        """Notes that the film has just started on the shot of `turn`."""
        if not self.marks or self.marks[-1][1] != turn:  # a new take films the same shot again
            self.marks.append((self.frames(), turn))

    def chapters(self) -> dict[str, object]:
        """The film so far for the stage: its length and where each chapter starts."""
        marks = []
        for at, turn in self.marks:
            text, mood, rest = self.captions.get(turn, ("", "", False))
            marks.append({"start": at, "text": text, "mood": mood, "rest": rest})
        return {"frames": self.frames(), "chapters": marks}

    def prompt(self) -> tuple[int, str, bool, bool]:
        """Waits for the first shot, then returns ``(turns so far, prompt, rewind, fresh)``.

        `rewind` says that the last turn was a REVISE or UNDO, whose rejected take the film
        must not build on; `fresh` that the director cut to a new picture. Once a beat has been
        acted out for `ACTION_S`, the shot changes to its resting version (silence is calm
        ambient life, not a loop of the action).
        """
        with self.changed:
            self.changed.wait_for(lambda: bool(self.shot))
            if self.rest and self.frames() - self.cut_at >= ACTION_S * FPS:
                text, mood, _ = self.captions.get(self.turns, ("", "", False))
                self.cut(self.rest, False)
                self.captions[self.turns] = text, mood, True
                self.rest = ""
            return self.turns, f"{self.shot} {STYLE}", self.rewind, self.fresh


class Hub:
    """Hands finished frames to every connected stage and keeps the whole film on disk."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.reel = path.open("w+b")  # one film, 400 MB a minute, replaced on restart
        self.reel.write(header_bytes(ROWS, COLS, FPS))
        self.head = self.reel.tell()
        self.frames = 0
        self.stages: set[queue.Queue[bytes]] = set()
        self.lock = threading.Lock()

    def send(self, frames: list[LayerFrame]) -> None:
        data = b"".join(frame.to_bytes() for frame in frames)
        with self.lock:
            if self.frames < MAX_FILM_S * FPS:
                self.reel.seek(0, 2)
                self.reel.write(data)
                self.frames += len(frames)
            for stage in self.stages:
                stage.put(data)

    def leave(self, stage: queue.Queue[bytes]) -> None:
        """Forgets a stage that disconnected; `send` may be handing out frames meanwhile."""
        with self.lock:
            self.stages.discard(stage)

    def join(self, stage: queue.Queue[bytes], at: int) -> tuple[int, bytes]:
        """Next piece for a stage that watches from frame `at`: ``(frames, data)``.

        At the end of the film (or for ``at < 0``) the stage joins the live audience instead
        and gets ``(-frames so far, b"")``.
        """
        with self.lock:
            if not 0 <= at < self.frames:
                self.stages.add(stage)
                return -self.frames, b""
            count = min(4 * BLOCK, self.frames - at)
            self.reel.seek(self.head + at * FRAME_BYTES)
            return count, self.reel.read(count * FRAME_BYTES)


def denoise(
    pipeline: torch.nn.Module, at: dict[str, object], stale: Callable[[], bool]
) -> torch.Tensor | None:
    """Denoises the next block of latents; None as soon as `stale` says its prompt is outdated."""
    noisy = torch.randn((1, BLOCK, 16, *LIVE), device="cuda", dtype=torch.bfloat16)
    steps = pipeline.denoising_step_list
    for index, step in enumerate(steps):
        if stale():
            return None
        timestep = torch.ones([1, BLOCK], device="cuda", dtype=torch.int64) * step
        _, clean = pipeline.generator(noisy_image_or_video=noisy, timestep=timestep, **at)
        if index < len(steps) - 1:
            level = steps[index + 1] * torch.ones([BLOCK], device="cuda", dtype=torch.long)
            flat = clean.flatten(0, 1)
            noisy = pipeline.scheduler.add_noise(flat, torch.randn_like(flat), level)
            noisy = noisy.unflatten(0, clean.shape[:2])

    context = torch.ones_like(timestep) * pipeline.args.context_noise
    pipeline.generator(noisy_image_or_video=clean, timestep=context, **at)
    return torch.as_tensor(clean)


def film(pipeline: torch.nn.Module, narration: Narration) -> Iterator[torch.Tensor]:
    """One LongLive take as blocks of ``(1, 16, BLOCK, h, w)`` latents.

    The loop of LongLive's ``InteractiveCausalInferencePipeline.inference`` without a fixed
    length: the prompt is read before every block instead of at planned frames. The take ends
    when the director cuts: LongLive keeps a take's opening frames in its memory for good, so a
    new place only appears in a new take. A shot that arrives while a block is being denoised
    does not wait for it: the block starts over with the new prompt, whose switch rebuilds the
    memory the dropped block had begun to write.
    """
    tokens = LIVE[0] * LIVE[1] // 4  # 2x2 patches; LongLive hard-codes 1560
    pipeline.frame_seq_length = tokens
    kind = {"device": "cuda", "dtype": torch.bfloat16}
    pipeline._initialize_kv_cache(
        1, kv_cache_size_override=pipeline.local_attn_size * tokens, **kind
    )
    pipeline._initialize_crossattn_cache(1, **kind)
    pipeline.generator.model.local_attn_size = pipeline.local_attn_size
    pipeline._set_all_modules_max_attention_size(pipeline.local_attn_size)
    caches = {"kv_cache": pipeline.kv_cache1, "crossattn_cache": pipeline.crossattn_cache}

    output = torch.zeros([1, MAX_LATENTS, 16, *LIVE], **kind)
    heard, condition, opened = 0, None, 0
    for start in range(0, MAX_LATENTS, BLOCK):
        clean = None
        while clean is None:
            count, prompt, rewind, fresh = narration.prompt()
            if count != heard and fresh and start:
                return
            if count != heard:
                narration.filmed(count)
                heard, condition = count, pipeline.text_encoder(text_prompts=[prompt])
                keep = min(pipeline.local_attn_size, opened)
                if rewind and keep:
                    # Only one level deep: a second UNDO in a row just switches the prompt.
                    output[:, start - keep : start] = output[:, opened - keep : opened].clone()
                opened = start
                pipeline._recache_after_switch(output, start, condition)

            at = {"conditional_dict": condition, "current_start": start * tokens, **caches}
            clean = denoise(pipeline, at, lambda turn=heard: narration.turns != turn)

        output[:, start : start + BLOCK] = clean
        yield clean.permute(0, 2, 1, 3, 4).float()


def smooth(past: torch.Tensor | None, layer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Blends every frame of `layer` with its neighbours and returns ``(frames, new past)``.

    The model moves too little inside each group of four frames and catches up at the next
    group, which shows as a twitch four times a second. The blend is centred, so nothing trails
    behind motion; it delays the film by one frame.
    """
    reach = len(SMOOTH) - 1
    if past is None:
        past = layer[:, :, :1].expand(-1, -1, reach, -1, -1)
    x = torch.cat([past, layer], 2)
    frames = x.shape[2] - reach
    blended = sum(weight * x[:, :, i : i + frames] for i, weight in enumerate(SMOOTH))
    return torch.as_tensor(blended), x[:, :, frames:]


def decode(decoder: PicassciiDecoder, blocks: Iterator[torch.Tensor]) -> Iterator[list[LayerFrame]]:
    """Turns one film's latent blocks into frames, block by block."""
    decoder.start_stream()
    past: dict[str, torch.Tensor] = {}
    for block in blocks:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            surface = decoder.stream(block)
        layers = {}
        for name in ("dots", "color", "aux"):
            layers[name], past[name] = smooth(past.get(name), getattr(surface, name).float())
        yield LayerSurface(**layers).to_frames()


def live(
    decoder: PicassciiDecoder, pipeline: torch.nn.Module, narration: Narration
) -> Iterator[list[LayerFrame]]:
    """The live film, take after take."""
    while True:
        yield from decode(decoder, film(pipeline, narration))


def replay(
    decoder: PicassciiDecoder, narration: Narration, scenes: list[Path]
) -> Iterator[list[LayerFrame]]:
    """Stand-in for `live`: one stored scene per sentence, played back and forth without a jump."""
    files = scenes or sorted((DATA / "val").glob("*.npz"))
    if not files:
        raise SystemExit(
            f"nothing to replay: name scenes after --replay or put shards in {DATA / 'val'}"
        )
    while True:
        turn, beat = narration.prompt()[0], narration.beats
        narration.filmed(turn)
        scene = files[beat % len(files)]
        if scene.suffix == ".mlf":  # a recorded film simply runs again from its start
            recorded = list(read_mlf(scene)[1])
            forth = [recorded[i : i + 4 * BLOCK] for i in range(0, len(recorded), 4 * BLOCK)]
            back = []
        else:
            with np.load(scene) as shard:
                z = torch.from_numpy(shard["z"]).float().cuda()[None]
            blocks = (z[:, :, i : i + BLOCK] for i in range(0, z.shape[2] - BLOCK + 1, BLOCK))
            forth = list(decode(decoder, blocks))
            back = [chunk[::-1] for chunk in reversed(forth)]
        for chunk in itertools.cycle(forth + back):
            narration.filmed(narration.prompt()[0])
            if narration.beats != beat:
                break
            yield chunk


def show(chunks: Iterator[list[LayerFrame]], hub: Hub) -> None:
    """Sends the frames to the stages, at most `LEAD_S` ahead of real time."""
    start, sent = 0.0, 0
    for frames in chunks:
        hub.send(frames)
        start = max(start, time.monotonic() - sent / FPS)  # no catching up after a stall
        sent += len(frames)
        time.sleep(max(0.0, sent / FPS - (time.monotonic() - start) - LEAD_S))
        while not hub.stages:  # nobody is watching: leave the GPU alone
            time.sleep(0.2)


def samples(audio: bytes) -> np.ndarray:
    """Decodes whatever the browser recorded to 16 kHz mono (faster-whisper's own reader fails
    with the installed PyAV)."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    with av.open(io.BytesIO(audio)) as container:
        frames = [out for frame in container.decode(audio=0) for out in resampler.resample(frame)]
    frames += resampler.resample(None)
    return np.concatenate([frame.to_ndarray()[0] for frame in frames])


def serve(narration: Narration, hub: Hub, whisper: WhisperModel, port: int) -> None:
    """Runs the HTTP side: ``GET /live/stream`` (frames out), ``POST /live/say`` (speech in)."""

    task = "translate" if isinstance(narration.brain, EchoBrain) else "transcribe"

    language: str | None = None

    def hear(audio: bytes) -> str:
        """Transcribes one utterance.

        Finding out the language takes Whisper about as long as the transcription itself, so
        it is asked until it is sure and the narrator's language is kept from then on.
        """
        nonlocal language
        speech = samples(audio)
        segments, info = whisper.transcribe(speech, task=task, vad_filter=True, language=language)
        if info.language_probability > 0.8:
            language = info.language
        return " ".join(segment.text.strip() for segment in segments)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/live/timeline":
                return self.reply(narration.chapters())
            if url.path != "/live/stream":
                return self.send_error(404)

            at = int(parse_qs(url.query).get("from", ["-1"])[0])
            frames: queue.Queue[bytes] = queue.Queue()
            count, data = hub.join(frames, at)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Melies-First", str(at if count > 0 else -count))
            self.end_headers()
            try:
                self.wfile.write(header_bytes(ROWS, COLS, FPS))
                start, sent = time.monotonic(), 0
                while count > 0:  # the recorded film, no faster than it plays
                    self.wfile.write(data)
                    at, sent = at + count, sent + count
                    time.sleep(max(0.0, sent / FPS - (time.monotonic() - start) - LEAD_S))
                    count, data = hub.join(frames, at)
                while True:
                    self.wfile.write(frames.get())
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.leave(frames)

        def reply(self, answer: dict[str, object]) -> None:
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/live/say":
                return self.send_error(404)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            typed = self.headers.get("Content-Type", "").startswith("text/")
            started = time.monotonic()
            heard = (body.decode() if typed else hear(body)).strip()
            listened = time.monotonic() - started
            written, shot = typed and heard.startswith(WRITTEN), heard.lstrip(WRITTEN).strip()
            answer: dict[str, object] = {"heard": shot if written else heard}
            if written and shot:
                fresh = heard.startswith(2 * WRITTEN)
                narration.write(shot, fresh)
                answer["intent"] = "written"
                print(f"written, {'new picture' if fresh else 'same take'}: {shot!r}", flush=True)
            elif heard and not written:
                direction = narration.say(heard)
                answer |= {"intent": direction.intent, "narration": direction.clean_narration}
                directed = time.monotonic() - started - listened
                times = f"heard in {listened:.1f} s, directed in {directed:.1f} s"
                how = f"{direction.intent}, {direction.transition}, {times}"
                print(f"{how}: {heard!r} -> {direction.visual_prompt!r}", flush=True)
            self.reply(answer)

        def log_message(self, format: str, *args: object) -> None:
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--replay", nargs="*", type=Path, metavar="SCENE",
                        help="stored scenes instead of LongLive")  # fmt: skip
    parser.add_argument("--whisper", default="medium", help="faster-whisper model size")
    parser.add_argument("--brain", choices=["echo", "claude", "local"], default="echo")
    parser.add_argument("--brain-model", help="model name for --brain claude or local")
    parser.add_argument("--brain-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    brain: StoryBrain = EchoBrain()
    if args.brain == "claude":
        brain = ClaudeBrain(args.brain_model) if args.brain_model else ClaudeBrain()
    elif args.brain == "local":
        if not args.brain_model:
            parser.error("--brain local needs --brain-model, e.g. qwen2.5")
        brain = LocalBrain(args.brain_model, args.brain_url)
    narration, hub = Narration(brain), Hub(DATA / "films" / "live.mlf")
    narration.frames = lambda: hub.frames
    decoder = PicassciiDecoder.from_pretrained(args.checkpoint.resolve()).cuda().eval()
    whisper = WhisperModel(args.whisper, device="cpu", compute_type="int8", cpu_threads=8,
                           download_root=str(MODELS / "whisper"))  # fmt: skip
    threading.Thread(target=serve, args=(narration, hub, whisper, args.port), daemon=True).start()

    if args.replay is not None:
        chunks = replay(decoder, narration, [scene.resolve() for scene in args.replay])
    else:
        chunks = live(decoder, load_longlive(interactive=True), narration)
    print(f"live test ready on port {args.port}", flush=True)
    show(chunks, hub)


if __name__ == "__main__":
    main()
