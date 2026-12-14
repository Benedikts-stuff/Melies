<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="Méliès — Tell a story aloud, watch it become a live film in ASCII" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.6+">
  <img src="https://img.shields.io/badge/TypeScript-WebGL2-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript WebGL2">
  <a href="https://huggingface.co/BNENGL/picasscii"><img src="https://img.shields.io/badge/Hugging%20Face-picasscii-FFD21E?style=flat-square&logo=huggingface&logoColor=white" alt="Hugging Face picasscii"></a>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License MIT">
</p>

<p align="center"><b>Speak a story and a streaming video model films it live, decoded by a 36M-parameter network straight from latents into an ASCII stage.</b></p>

Text-to-video models render pixels, but a live film drawn in characters needs something else: layers
that a shader can turn into glyphs, fast enough to keep up with a narrator. In Méliès a language-model
director turns each spoken sentence into a shot, LongLive films it block by block, and **picasscii**, a
causal 3D decoder trained for this project, maps the video latents directly to six stylisation layers.
A WebGL2 stage draws them as a 208 × 120-cell film at 16 frames per second.

The idea comes from a scene in the fourth season of Westworld, where a story is told and a machine
builds it as a small diorama of sand. The name is Georges Méliès', the stage magician who showed
around 1900 that a film can be a dream and not only a record.

<p align="center"><a href="https://melies-orcin.vercel.app"><img src=".github/assets/stage.png" alt="A cat drawn in text characters lurks on a railing while the caption of the narrated sentence runs below" width="85%"></a></p>
<p align="center"><i>Kafka's "Heimkehr", given to Méliès passage by passage in German and recorded as the stage drew it. Open the <a href="https://melies-orcin.vercel.app">showcase</a> or the <a href=".github/assets/stage.gif">animated clip</a> to see it move.</i></p>

## Highlights

- **The video is never decoded to pixels.** picasscii replaces the Wan 2.1 VAE decoder: 12 ConvNeXt
  blocks at latent resolution with spatial attention after every fourth, a ×4 temporal upsample, and
  two ×2 pixel-shuffle stages (192 and 96 channels) with cross-scale attention. 35.7 M parameters in the
  default configuration.
- **Causal in time, so it streams.** Decoding a film block by block gives the same frames as decoding it
  whole (`4T'-3` frames on the first call, `4T'` after that), which the tests check.
- **The shot starts before the director has finished.** With Claude the structured JSON answer is
  streamed; its schema puts `intent`, `transition` and `visual_prompt` first, so the film switches as soon
  as those are complete. A local OpenAI-compatible model (`json_schema`, not streamed) or no model at all
  are drop-in alternatives. The timeline supports advance, revise and undo without polluting the narration.
- **A small binary format for the layers.** `.mlf` v3 stores tone, line and nearness at 2 × 2 dots per
  cell plus colour, figure matte and glow per cell: 17 bytes per cell. For the showcase every chapter is
  held still where nothing moves (as the stage does), stored as frame differences and gzipped, which takes
  an 80-frame chapter from about 34 MB to 1.0–5.4 MB.
- **The look is a shader, not part of the model,** so it changes without retraining. Each cell sits at its
  depth, so the picture is a small stage you can turn, not a flat screen.

## Quickstart

**Watch the recorded story** at [melies-orcin.vercel.app](https://melies-orcin.vercel.app), or build the
same static site from the packed story in `stage/story`. This part needs only Node (20.19+ or 22.12+, as
the locked Vite requires) and runs anywhere:

```bash
npm --prefix stage ci
npm --prefix stage run site -- ../dist
python3 -m http.server -d dist 8000    # then open http://localhost:8000
```

**Use picasscii on its own.** The core package depends only on PyTorch, NumPy, `huggingface_hub` and
`safetensors`, so picasscii can decode any Wan 2.1 latents `(B, 16, T', H', W')` without LongLive or the
rest of the live setup:

```bash
pip install "git+https://github.com/Benedikts-stuff/Melies.git"
```

```python
from pathlib import Path
import torch
from melies.picasscii import PicassciiDecoder
from melies.picasscii.frames import write_mlf

decoder = PicassciiDecoder.from_pretrained("BNENGL/picasscii").to(latents.device).eval()

with torch.no_grad():
    surface = decoder(latents)  # dots (tone, line, nearness), color, aux (figure, glow)
write_mlf(Path("clip.mlf"), surface.to_frames(), fps=16.0)

# Or block by block while a causal model generates:
decoder.start_stream()
for block in latent_blocks:
    frames = decoder.stream(block).to_frames()
```

**Run the tests.** `uv.lock` pins CUDA builds of PyTorch, which exist for Linux and Windows only, so the
Python side needs one of those (no GPU is needed for the tests themselves). The group flags keep `uv run`
to the dev tools; without them it installs the default research and LongLive groups as well:

```bash
uv run --no-default-groups --group dev pytest
uv run --no-default-groups --group dev ruff check .
npm --prefix stage ci
npm --prefix stage test
npm --prefix stage run check
```

**Run the live system.** It needs Linux, an NVIDIA GPU that can run LongLive (Wan 2.1 T2V 1.3B),
[uv](https://docs.astral.sh/uv/) and Node 20.19+ or 22.12+. Data, weights and caches live wherever you
have room: `env.sh` holds placeholder paths, and your own go into an untracked `env.local.sh` next to it,
which `env.sh` reads after its defaults. The research scripts stop with a message when `MELIES_DATA` or
`MELIES_MODELS` is unset.

```bash
cat > env.local.sh <<'EOF'
export MELIES_DATA=/your/disk/melies-data
export MELIES_MODELS=/your/disk/melies-models
export UV_PROJECT_ENVIRONMENT=/your/disk/melies-venv
export UV_CACHE_DIR=/your/disk/melies-venv-cache
EOF
source env.sh
uv sync
npm --prefix stage install
```

Put the [LongLive](https://github.com/NVlabs/LongLive) checkout and its weights under
`$MELIES_MODELS/LongLive/LongLive1.0` (the config expects `longlive_models/models/longlive_base.pt` and
`lora.pt` there), then download picasscii and start the film and the stage:

```bash
uv run hf download BNENGL/picasscii --local-dir "$MELIES_DATA/picasscii"
uv run python research/live_test.py "$MELIES_DATA/picasscii" --brain claude
npm --prefix stage run dev    # open http://localhost:5173
```

`--brain claude` reads `ANTHROPIC_API_KEY` from the environment (an untracked `.env` next to `env.sh` is
sourced too). `--brain local --brain-model qwen2.5` talks to an OpenAI-compatible server such as Ollama,
and `--brain echo` (the default) uses no model: Whisper translates speech into English, and those words,
or what you type, become the prompt. `--whisper small` is faster than the
default `medium`.

| On the stage | What happens |
| --- | --- |
| hold space | records while held; one sentence becomes one shot |
| tap space | opens the microphone; every further tap films what was read since the last one |
| enter | type instead of talking |
| `> a prompt` | typed: goes to the video model word for word, in the running take |
| `>> a prompt` | the same, as a new picture |
| drag | turns the camera |

## How it works

```mermaid
flowchart LR
    A["voice or text"] --> B["Whisper (CPU)"]
    B --> C["Director LLM"]
    C -->|"shot prompt"| D["LongLive / Wan 2.1 latents"]
    D -->|"latent blocks"| E["picasscii"]
    E -->|"6 layers, .mlf"| F["WebGL2 stage"]
```

The stage records the narrator and posts the audio to a local server, where faster-whisper transcribes
it on the CPU so the GPU stays with the picture. The director decides whether the sentence continues
the story, corrects the picture or takes something back, writes one shot and keeps every character's
look fixed; a new place or a new figure gets a hard cut, because a running LongLive take keeps its
opening frames in memory. LongLive denoises three latent frames (12 video frames, 0.75 s) per block and
can switch prompts mid-take; picasscii turns each block into layers, which stream to the browser as
`.mlf` and are drawn as characters.

picasscii learned its layers from a teacher that labels decoded video with depth
([Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)), scenery classes
([UperNet](https://huggingface.co/openmmlab/upernet-convnext-tiny)) and a figure mask
([BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet), pinned to a fixed revision because its repo code
runs on load). The training loss combines motion-weighted L1 on tone and depth, an L1 on their spatial
gradients, BCE plus soft Dice on the sparse line, figure and glow layers, and a temporal term against
flicker.

## Results

<p align="center"><img src=".github/assets/layers.jpg" alt="Tone, line, nearness, colour, figure and glow of one frame" width="85%"></p>
<p align="center"><i>The six layers picasscii writes for one frame: tone, line, nearness, colour, figure and glow.</i></p>

| | | Source |
| --- | --- | --- |
| Decoder size | 35,708,273 parameters (default config) | `src/melies/picasscii/decoder.py` |
| Live film | 120 × 208 cells at 16 fps, 17 bytes per cell | `research/live_probe.py`, `research/live_test.py`, `src/melies/picasscii/frames.py` |
| Showcase | 7 chapters × 80 frames, 1.0–5.4 MB each packed (about 34 MB raw) | `stage/story/`, `stage/site.ts` |
| Streaming | block-by-block decoding equals whole-film decoding | `tests/test_decoder.py` |
| Tests | 27 Python tests, 11 stage tests | `tests/`, `stage/test/` |

Four more stills from the same story:

| | |
| --- | --- |
| ![The cat on the railing](.github/assets/cat.jpg) | ![The house with the kitchen door](.github/assets/house.jpg) |
| ![Listening at the door](.github/assets/door.jpg) | ![If someone opened the door](.github/assets/answer.jpg) |

Limitations: a running take cannot bring in a new character or place, so the director cuts, and a cut can
change how a character looks. picasscii was trained at the live resolution only, mostly on LongLive's
own anime-styled pictures. The glyph set includes Unicode shade and box-drawing characters, so "ASCII" is
the style rather than strict 7-bit ASCII.

## Project structure

```text
src/melies/picasscii/   the decoder and the .mlf frame format
src/melies/brain/       the director (Claude, local, echo) and the story timeline
research/               live server, LongLive probe, teacher, dataset builders, training, story export
research/paths.py       MELIES_DATA / MELIES_MODELS from the environment
stage/                  WebGL2 stage (index), showcase page, lab for comparing looks
stage/story/            the packed showcase clips and their text
tests/, stage/test/     Python and TypeScript tests
env.sh                  environment for the live system (own paths go in env.local.sh)
```

## Background

A personal project from 2026. The decoder weights are published on Hugging Face as
[BNENGL/picasscii](https://huggingface.co/BNENGL/picasscii), and the showcase is a static site built
from this repository. The showcase text is Franz Kafka's "Heimkehr" (1920, public domain), given to Méliès in
German; the English version on the page is the project's own translation.

## License

Released under the MIT license — see [LICENSE](LICENSE). LongLive, Wan 2.1, Whisper and the teacher
models have their own licences, and the stage's font is DejaVu Sans Mono under its own licence
(`stage/public/fonts/DejaVu-LICENSE.txt`).

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
