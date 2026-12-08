"""End-to-end probe: text prompt -> LongLive latents -> picasscii layers, with timings.

Usage: ``uv run python research/live_probe.py CHECKPOINT``

Every scene is generated twice from the same seed: natively at the live resolution (52x30
latents, what picasscii sees on stage) and at LongLive's training resolution (104x60) as a visual
reference. The live latents go straight into picasscii, never through pixels. Writes
``previews/live_<n>__model.mlf`` for the stage and the VAE-decoded videos plus the raw latents to
``$MELIES_DATA/live``.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import imageio
import numpy as np
import peft
import torch
from longlive_prompts import STYLE
from omegaconf import OmegaConf

from melies.picasscii import PicassciiDecoder
from melies.picasscii.frames import write_mlf

MODELS = Path(os.environ.get("MELIES_MODELS", "/mnt/mimo/melies-models"))
DATA = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))
LONGLIVE = MODELS / "LongLive" / "LongLive1.0"
CONFIG = Path(__file__).with_name("longlive_inference.yaml").resolve()

FPS = 16.0
LATENT_FRAMES = 21
LIVE, REFERENCE = (30, 52), (60, 104)

SCENES = [
    "On a rain-soaked neon street at night, a young woman with short silver hair and a long red "
    "coat walks toward the camera holding a transparent umbrella. The camera slowly pushes in.",
    "In a sunlit greenhouse full of hanging plants, an old gardener in a straw hat waters flowers "
    "with a copper can and looks up smiling. The camera pans gently to the right.",
    "On a windy cliff above the sea at sunset, a boy with a blue scarf flies a red kite and runs "
    "along the edge. The camera tracks alongside him.",
    "Inside a dim workshop lit by a single desk lamp, a robot with round glass eyes assembles a "
    "small clockwork bird and lets it fly. The camera holds still.",
]


def load_longlive(interactive: bool = False) -> torch.nn.Module:
    """Builds the LongLive pipeline the same way its ``inference.py`` does.

    `interactive` picks the pipeline class that can switch prompts in a running film.
    """
    os.chdir(LONGLIVE)
    sys.path.insert(0, str(LONGLIVE))
    from pipeline import CausalInferencePipeline, InteractiveCausalInferencePipeline
    from utils.lora_utils import configure_lora_for_model
    from utils.memory import DynamicSwapInstaller

    config = OmegaConf.load(CONFIG)
    config.distributed = False
    device = torch.device("cuda")
    build = InteractiveCausalInferencePipeline if interactive else CausalInferencePipeline
    pipeline = build(config, device=device)

    state = torch.load(config.generator_ckpt, map_location="cpu", mmap=True)
    pipeline.generator.load_state_dict(state.get("generator", state.get("model")))
    pipeline.generator.model = configure_lora_for_model(
        pipeline.generator.model,
        model_name="generator",
        lora_config=config.adapter,
        is_main_process=True,
    )
    lora = torch.load(config.lora_ckpt, map_location="cpu", mmap=True)
    peft.set_peft_model_state_dict(pipeline.generator.model, lora.get("generator_lora", lora))

    pipeline = pipeline.to(dtype=torch.bfloat16)
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    pipeline.generator.to(device)
    pipeline.vae.to(device)
    return pipeline


def generate(
    pipeline: torch.nn.Module,
    prompt: str,
    size: tuple[int, int],
    seed: int,
    latent_frames: int = LATENT_FRAMES,
) -> tuple[torch.Tensor, np.ndarray, float]:
    """Returns ``(latents (1, T', 16, h, w), video (T, H, W, 3) uint8, wall seconds)``."""
    torch.manual_seed(seed)
    noise = torch.randn([1, latent_frames, 16, *size], device="cuda", dtype=torch.bfloat16)
    pipeline.frame_seq_length = size[0] * size[1] // 4  # 2x2 patches; LongLive hard-codes 1560

    start = time.time()
    video, latents = pipeline.inference(
        noise=noise, text_prompts=[prompt], return_latents=True, low_memory=True, profile=True
    )
    torch.cuda.synchronize()
    seconds = time.time() - start
    pipeline.vae.model.clear_cache()

    frames = (video[0].permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)
    return latents.float().cpu(), frames, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()

    out = DATA / "live"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    pipeline = load_longlive()

    clips, timings = [], []
    for index, scene in enumerate(SCENES):
        prompt = f"{scene} {STYLE}"
        for tag, size in (("live", LIVE), ("reference", REFERENCE)):
            latents, frames, seconds = generate(pipeline, prompt, size, seed=index)
            imageio.mimwrite(out / f"{tag}_{index}.mp4", frames, fps=FPS, quality=9)
            timings.append({"scene": index, "pass": tag, "longlive_wall_s": round(seconds, 2)})
            if tag == "live":
                np.save(out / f"live_{index}.npy", latents.half().numpy())
                clips.append(latents.permute(0, 2, 1, 3, 4))

    del pipeline
    gc.collect()
    torch.cuda.empty_cache()

    decoder = PicassciiDecoder.from_pretrained(checkpoint).cuda().eval()
    previews = DATA / "previews"
    for index, z in enumerate([clips[0], *clips]):  # first pass only warms up cuDNN
        torch.cuda.synchronize()
        start = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            frames = decoder(z.cuda()).to_frames()
        torch.cuda.synchronize()
        if index:
            seconds = time.time() - start
            write_mlf(previews / f"live_{index - 1}__model.mlf", frames, FPS)
            fps = round(len(frames) / seconds, 1)
            timings.append(
                {"scene": index - 1, "pass": "picasscii", "seconds": seconds, "fps": fps}
            )

    names = sorted(p.stem for p in previews.glob("*.mlf"))
    (previews / "index.json").write_text(json.dumps(names))
    (out / "timings.json").write_text(json.dumps(timings, indent=1))
    print(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
