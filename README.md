# Méliès

Tell a story and watch it become a film drawn in ASCII.

![A cat lurks on a railing while the narrator reads](docs/img/stage.gif)

You speak or read aloud. A language model turns what you said into a shot, a streaming video model
films it, and a small decoder called **picasscii** turns the video model's latents straight into the
layers a WebGL stage draws with text characters. Everything visual runs on one graphics card at
home, at 16 frames a second.

The idea comes from a scene in the fourth season of Westworld, where a story is told and a machine
builds it as a small diorama of sand. The name is Georges Méliès', the stage magician who showed
around 1900 that a film can be a dream and not only a record.

## Showcase

**[melies-orcin.vercel.app](https://melies-orcin.vercel.app)**

The showcase page plays a recorded story: Franz Kafka's "Heimkehr" (1920), read to Méliès in German,
one passage per picture. Nothing on the page is computed, it is the film as the stage drew it.

| | |
| --- | --- |
| ![The cat on the railing](docs/img/cat.jpg) | ![The house with the kitchen door](docs/img/house.jpg) |
| ![Listening at the door](docs/img/door.jpg) | ![If someone opened the door](docs/img/answer.jpg) |

To open it locally, start the stage (see below) and go to `http://localhost:5173/showcase.html`.
`npm --prefix stage run site -- OUT_DIR` builds it as a static site from the packed story in
`stage/story`, which is also what the host does on every push.

## How it works

```mermaid
flowchart LR
    voice([voice or text]) --> whisper[Whisper]
    whisper --> director[director<br/>language model]
    director -->|shot prompt| longlive[LongLive<br/>Wan 2.1 latents]
    longlive -->|latent blocks| picasscii[picasscii]
    picasscii -->|six layers| stage[WebGL stage<br/>in the browser]
```

1. **Listen.** Hold space and talk, tap space to keep the microphone open while you read a passage,
   or type. Speech is transcribed by Whisper on the CPU, so the GPU stays with the picture.
2. **Direct.** A language model is the director. It decides whether you continue the story, correct
   the picture ("make it night") or take something back, and writes one shot: who is seen, where,
   and one camera movement. It also decides whether the shot grows out of the running one or starts
   a new picture, and remembers what every character looks like.
3. **Film.** LongLive, a streaming video model on Wan 2.1, films the shot block by block and can
   switch prompts while it runs. Its latents are never decoded to pixels.
4. **Decode.** picasscii reads each block of latents and writes layers instead of an image.
5. **Draw.** The look is a shader. For each of 208 × 120 cells it picks a character: strokes that
   follow the contours, dots and blocks for the surfaces. Every cell sits at its depth, so the
   picture is a small stage and not a flat screen.

| Step | Model | Runs on |
| --- | --- | --- |
| Speech | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) `small` or `medium` | CPU |
| Director | Claude Haiku through the API, any OpenAI-compatible local server, or none | API or CPU |
| Film | [LongLive](https://github.com/NVlabs/LongLive) on Wan 2.1 T2V 1.3B | GPU |
| Layers | [picasscii](https://huggingface.co/BNENGL/picasscii), 36 M parameters, trained for this project | GPU |

## picasscii

picasscii replaces the video VAE's decoder. It is a causal 3D convolutional network: twelve ConvNeXt
blocks at latent resolution with spatial attention after every fourth, then two upsampling stages.
Because it is causal in time it can decode a film block by block, without an end.

For every frame it writes six layers:

![Tone, line, nearness, colour, figure and glow of one frame](docs/img/layers.jpg)

It learned them from a teacher that labels decoded video with depth
([Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)), scenery
classes ([UperNet](https://huggingface.co/openmmlab/upernet-convnext-tiny)) and a figure mask
([BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet)), on 2,865 short scenes generated with
LongLive. Against that teacher, on 60 scenes it never saw:

| Tone L1 | Depth L1 | Line IoU | Figure IoU | Glow IoU |
| --- | --- | --- | --- | --- |
| 0.028 | 0.104 | 0.34 | 0.84 | 0.64 |

Because the look is a shader and not part of the model, it can change without retraining.

## What to expect

Measured on an RTX 3090 with a Ryzen 9 5950X:

- The film runs at 16 frames a second, 208 × 120 cells, and uses about 20 GB of graphics memory.
- The video model frames people as it likes. In about half of the takes a head touches or leaves
  the top of the picture, and no wording of the prompt changed that.
- A running take keeps its figures and its place. A new character or a new place needs a cut, which
  the director makes, and a cut can change how a character looks.
- picasscii was trained on LongLive's own, mostly anime-like pictures at one resolution.

## Latency

From the end of a sentence to its first frame on the stage, on the same machine. Each step was
timed on its own; together they come to about three and a half to four and a half seconds.

| Step | Time | |
| --- | --- | --- |
| Speech to text | 1.0 s | Whisper `small` on 8 CPU threads, for a sentence of about six seconds. `medium` takes 2.7 s. The first sentence takes about a second longer, because the language is detected once. |
| Text to shot | 1.1 to 1.9 s | Claude Haiku, streamed. The film starts as soon as the shot's prompt is complete, before the rest of the answer. Now and then a call takes about 4 s. |
| Taking the prompt | 0.1 to 0.3 s | The block the video model is working on is dropped. |
| First frames of the new shot | 1.2 to 1.3 s | LongLive encodes the prompt, rebuilds its memory with it and denoises one block of 12 frames. |
| Latents to layers | 0.055 s | picasscii, for those 12 frames. Included in the line above. |
| Showing it | next frame | The stage skips what it still holds of the old shot. |

Once a shot runs, LongLive needs about 0.74 s for a block of 0.75 s of film, so the film keeps up
with real time. picasscii alone decodes about 220 frames a second and needs about 1.5 GB of
graphics memory; the rest of the 20 GB is LongLive.

A local language model as the director was tried and is slower on this machine: the film leaves
only 3 to 4 GB of graphics memory free, and a 7B model that runs partly on the CPU takes five to
ten seconds for the same shot.

## Run it

You need Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20 or newer, and a GPU with 24 GB.

```bash
source env.sh    # points caches and weights at a data disk; edit the paths at its top
uv sync
npm --prefix stage install
```

Put the [LongLive](https://github.com/NVlabs/LongLive) checkout and its weights under
`$MELIES_MODELS/LongLive/LongLive1.0`, and download picasscii:

```bash
hf download BNENGL/picasscii --local-dir "$MELIES_DATA/picasscii"
```

Then start the film and the stage:

```bash
uv run python research/live_test.py "$MELIES_DATA/picasscii" --brain claude
npm --prefix stage run dev
```

Open `http://localhost:5173`. `--brain claude` needs `ANTHROPIC_API_KEY` (an untracked `.env` next to
`env.sh` is read). `--brain local --brain-model qwen2.5` talks to a local server such as Ollama, and
`--brain echo` films your words as they are. `--whisper small` is faster than the default `medium`.

On the stage:

| Input | What happens |
| --- | --- |
| hold space | records while held, one sentence becomes one shot |
| tap space | opens the microphone; every further tap films what was read since the last one |
| enter | type instead of talking |
| `> a prompt` | typed: goes to the video model word for word, in the running take |
| `>> a prompt` | the same as a new picture |
| drag | turns the camera |

## Layout

| Path | What is there |
| --- | --- |
| `src/melies/picasscii` | the decoder and the `.mlf` frame format |
| `src/melies/brain` | the director and the story timeline |
| `stage/` | the WebGL2 stage, the showcase page and a lab for comparing looks |
| `research/` | the live server, the teacher, dataset and training scripts |
| `tests/`, `stage/test/` | tests for both halves |

```bash
uv run ruff check . && uv run mypy --strict src/melies && uv run pytest
npm --prefix stage run check && npm --prefix stage test
```

## Licence

MIT, see [LICENSE](LICENSE). LongLive, Wan 2.1, Whisper and the teacher models have their own
licences. The stage's font is DejaVu Sans Mono. Kafka's text is in the public domain, the English
version on the showcase page is ours.
