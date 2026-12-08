"""Train `PicassciiDecoder` on ``(Wan latent, teacher layers)`` shards (bf16, one GPU).

Usage: ``uv run research/train_picasscii.py [--hours 8] [--batch 2] [--accum 4] [--init DIR]``

Trains on every shard in ``--shards`` and validates on ``--val``, a folder of scenes that never
appear in training (clips cut from a training scene score far too well).

Loss: L1 on tone and depth (both weighted up on moving pixels) and color, an L1 on the spatial
gradients of tone and depth (keeps contours crisp), BCE + soft Dice on the mostly-empty line,
actor and glow layers, and a temporal term on frame-to-frame change that punishes flicker on
static content and blur on moving content.
Every ``--preview-every`` steps a held-out clip is decoded to ``previews/<clip>__model.mlf`` so
the stage shows the model next to its teacher.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from melies.picasscii import PicassciiDecoder
from melies.picasscii.decoder import LayerSurface
from melies.picasscii.frames import write_mlf

DATA = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))
FPS = 16.0
LAMBDA = {"tone": 1.0, "depth": 2.0, "line": 1.0, "edges": 1.0, "color": 1.0, "aux": 1.5,
          "flicker": 1.0}  # fmt: skip
TONE, LINE, DEPTH = 0, 1, 2
FLICKER_ALPHA = 1.0
MOTION_STEP, MOTION_WEIGHT = 0.03, 8.0


class Shards(Dataset[dict[str, torch.Tensor]]):
    """Compressed per-clip shards, channel-first and scaled to ``[0, 1]``."""

    def __init__(self, files: list[Path]) -> None:
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        with np.load(self.files[i]) as shard:
            layer = lambda k: torch.from_numpy(shard[k]).permute(3, 0, 1, 2).float() / 255  # noqa: E731
            z = torch.from_numpy(shard["z"]).float()
            return {"z": z, "dots": layer("dots"), "color": layer("color"), "aux": layer("aux")}


def gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def moving(target: torch.Tensor) -> torch.Tensor:
    """Loss weight per pixel: 1, plus `MOTION_WEIGHT` where the target changed since the last frame.

    Moving pixels are a few percent of a clip. Unweighted, the model gets away with rendering
    only a fraction of each frame's motion, which shows as a shadow trailing behind figures.
    """
    step = (target[:, :, 1:] - target[:, :, :-1]).abs() > MOTION_STEP
    return 1 + MOTION_WEIGHT * F.pad(step.float(), (0, 0, 0, 0, 1, 0))


def flicker(pred: torch.Tensor, target: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """L1 between predicted and target frame-to-frame change, weighted up on static latents
    and on moving pixels."""
    frames = pred.shape[2]
    latent_of = torch.tensor([(t + 3) // 4 for t in range(frames)], device=z.device)
    motion = (z[:, :, 1:] - z[:, :, :-1]).norm(dim=1, keepdim=True)
    motion = torch.cat([torch.zeros_like(motion[:, :, :1]), motion], 2)[:, :, latent_of]
    static = torch.exp(-FLICKER_ALPHA * motion)
    static = F.interpolate(static, size=pred.shape[2:], mode="nearest")[:, :, 1:]

    change = (pred[:, :, 1:] - pred[:, :, :-1]) - (target[:, :, 1:] - target[:, :, :-1])
    return ((moving(target)[:, :, 1:] + 3 * static) * change.abs()).mean()


def sparse(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + soft Dice for mostly-empty layers, where an L1 loss collapses to all-zero output."""
    p = torch.sigmoid(logits)
    dims = (0, 2, 3, 4)
    dice = 1 - (2 * (p * target).sum(dims) + 1) / ((p * p + target * target).sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice.mean()


def losses(raw: LayerSurface, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Loss terms for the decoder's pre-sigmoid layers `raw`."""
    logits, target = raw.dots.float(), batch["dots"]
    dots = torch.sigmoid(logits)
    dense = [TONE, DEPTH]
    edges = sum(
        (p - t).abs().mean()
        for p, t in zip(gradients(dots[:, dense]), gradients(target[:, dense]), strict=True)
    )
    error = moving(target) * (dots - target).abs()
    return {
        "tone": error[:, TONE].mean(),
        "depth": error[:, DEPTH].mean(),
        "line": sparse(logits[:, LINE : LINE + 1], target[:, LINE : LINE + 1]),
        "edges": torch.as_tensor(edges),
        "color": (torch.sigmoid(raw.color.float()) - batch["color"]).abs().mean(),
        "aux": sparse(raw.aux.float(), batch["aux"]),
        "flicker": flicker(dots, target, batch["z"]),
    }


@torch.no_grad()
def evaluate(
    model: PicassciiDecoder, loader: DataLoader[dict[str, torch.Tensor]]
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    for batch in loader:
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model.logits(batch["z"])
        parts = losses(raw, batch)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + float(v) / len(loader)
    model.train()
    return sums


@torch.no_grad()
def preview(model: PicassciiDecoder, shard: Path) -> None:
    """Decodes one held-out clip so the stage can show model vs. teacher side by side."""
    model.eval()
    with np.load(shard) as data:
        z = torch.from_numpy(data["z"]).float()[None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        frames = model(z).to_frames()
    out_dir = DATA / "previews"
    write_mlf(out_dir / f"{shard.stem}__model.mlf", frames, FPS)
    names = sorted(p.stem for p in out_dir.glob("*.mlf"))
    (out_dir / "index.json").write_text(json.dumps(names))
    model.train()


def lr_at(step: int, total: int, peak: float, warmup: int = 500) -> float:
    if step < warmup:
        return peak * step / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def save(model: PicassciiDecoder, opt: torch.optim.Optimizer, step: int, folder: Path) -> None:
    model.save_pretrained(folder)
    torch.save({"opt": opt.state_dict(), "step": step}, folder / "trainer.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--preview-every", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--init", type=Path, help="checkpoint folder to continue from")
    parser.add_argument("--out", type=Path, default=DATA / "checkpoints")
    parser.add_argument("--shards", type=Path, nargs="+", default=[DATA / "shards-native"])
    parser.add_argument("--val", type=Path, default=DATA / "val")
    args = parser.parse_args()
    train(args)


def train(args: argparse.Namespace) -> None:
    train_files = sorted(f for folder in args.shards for f in folder.glob("*.npz"))
    val_files = sorted(args.val.glob("*.npz"))
    print(f"{len(train_files)} train / {len(val_files)} val clips")
    loader = DataLoader(Shards(train_files), args.batch, shuffle=True, num_workers=6,
                        pin_memory=True, drop_last=True, persistent_workers=True)  # fmt: skip
    val_loader = DataLoader(Shards(val_files), 1, num_workers=2)  # val clips differ in length

    if args.init:
        model = PicassciiDecoder.from_pretrained(args.init, checkpointing=True)
    else:
        model = PicassciiDecoder(checkpointing=True)
    model = model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.99))
    print(f"{model.num_parameters / 1e6:.1f}M parameters")

    step, best, start = 0, float("inf"), time.time()
    while step < args.steps and time.time() - start < args.hours * 3600:
        for i, batch in enumerate(loader):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                parts = losses(model.logits(batch["z"]), batch)
            loss = sum(LAMBDA[k] * v for k, v in parts.items())
            (loss / args.accum).backward()
            if (i + 1) % args.accum:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            best = checkpoint(model, opt, step, args, parts, val_loader, val_files, best, start)
            if step >= args.steps or time.time() - start > args.hours * 3600:
                break

    save(model, opt, step, args.out / "last")


def checkpoint(
    model: PicassciiDecoder,
    opt: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
    parts: dict[str, torch.Tensor],
    val_loader: DataLoader[dict[str, torch.Tensor]],
    val_files: list[Path],
    best: float,
    start: float,
) -> float:
    """Periodic logging, validation, best-checkpoint saving and stage previews."""
    if step % 50 == 0:
        logged = " ".join(f"{k}={float(v):.4f}" for k, v in parts.items())
        print(f"step {step} {logged} {(time.time() - start) / 3600:.2f}h", flush=True)
    if step % args.eval_every == 0 and val_files:
        metrics = evaluate(model, val_loader)
        print("val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
        score = sum(LAMBDA[k] * metrics[k] for k in LAMBDA)
        if score < best:
            best = score
            save(model, opt, step, args.out / "best")
    if step % args.preview_every == 0 and val_files:
        preview(model, val_files[0])
    return best


if __name__ == "__main__":
    main()
