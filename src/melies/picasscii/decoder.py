"""`PicassciiDecoder`: causal neural decoder mapping Wan2.1 latents to stylization layers.

Replaces `WanVAE.decode()`: latents `(B, 16, T', H', W')` become, at 4x temporal resolution
(`4T'-3` frames), cel tone, line strength and depth at 8x spatial resolution and local color,
actor matte and glow at 4x. The layers are quantized into `LayerFrame`s for the `.mlf` stream;
the WebGL2 stage dithers and colorizes them.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from melies.picasscii.frames import AUX_LAYERS, COLOR_LAYERS, DOT_LAYERS, DOTS_PER_CELL, LayerFrame

SPATIAL_UPSAMPLE = 4
TEMPORAL_UPSAMPLE = 4
DOT_CHANNELS = DOT_LAYERS * DOTS_PER_CELL**2
HEAD_CHANNELS = DOT_CHANNELS + COLOR_LAYERS + AUX_LAYERS


def _as_triple(kernel_size: int | tuple[int, int, int]) -> tuple[int, int, int]:
    return (kernel_size, kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size


class CausalConv3d(nn.Module):
    """3D convolution whose temporal padding is only on the past side (first frame replicated).

    While `streaming`, the padding is instead the end of the previous call's input, so a film
    decoded in pieces comes out the same as decoded whole.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        groups: int = 1,
    ) -> None:
        super().__init__()
        kernel_t, kernel_h, kernel_w = _as_triple(kernel_size)
        self.temporal_pad = kernel_t - 1
        self.streaming = False
        self.memory: Tensor | None = None
        self.spatial_pad = (kernel_h // 2, kernel_w // 2)
        self.conv = nn.Conv3d(
            in_channels, out_channels, (kernel_t, kernel_h, kernel_w), groups=groups
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.temporal_pad:
            past = x[:, :, :1].expand(-1, -1, self.temporal_pad, -1, -1)
            if self.streaming and self.memory is not None:
                past = self.memory
            x = torch.cat([past, x], dim=2)
            if self.streaming:
                self.memory = x[:, :, -self.temporal_pad :]
        pad_h, pad_w = self.spatial_pad
        x = F.pad(x, (pad_w, pad_w, pad_h, pad_h, 0, 0), mode="replicate")
        out: Tensor = self.conv(x)
        return out


class ConvNeXt3dBlock(nn.Module):
    """Depthwise causal convolution, channel LayerNorm, and MLP with a learnable layer scale."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = CausalConv3d(channels, channels, (3, 7, 7), groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = self.mlp(self.norm(self.depthwise(x).permute(0, 2, 3, 4, 1)))
        return x + self.gamma.view(1, -1, 1, 1, 1) * y.permute(0, 4, 1, 2, 3)


class SpatialAttention(nn.Module):
    """Per-frame pre-norm multi-head self-attention over all spatial tokens, with residual."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, frames, height, width = x.shape
        tokens = batch * frames
        head_dim = channels // self.heads
        y: Tensor = self.norm(x.permute(0, 2, 3, 4, 1).reshape(tokens, height * width, channels))
        q, k, v = (
            self.qkv(y)
            .reshape(tokens, height * width, 3, self.heads, head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.permute(0, 2, 1, 3).reshape(tokens, height * width, channels)
        update: Tensor = self.proj(attended).reshape(batch, frames, height, width, channels)
        return x + update.permute(0, 4, 1, 2, 3)


class CrossScaleAttention(nn.Module):
    """Pre-norm multi-head cross-attention: fine queries attend to latent-scale keys/values."""

    def __init__(self, channels: int, latent_channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query_norm = nn.LayerNorm(channels)
        self.key_norm = nn.LayerNorm(latent_channels)
        self.query = nn.Linear(channels, channels, bias=False)
        self.key_value = nn.Linear(latent_channels, 2 * channels, bias=False)
        self.proj = nn.Linear(channels, channels, bias=False)

    def forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        batch, channels, height, width = query.shape
        latent_height, latent_width = key_value.shape[-2:]
        head_dim = channels // self.heads
        q = self.query(self.query_norm(query.flatten(2).transpose(1, 2)))
        k, v = self.key_value(self.key_norm(key_value.flatten(2).transpose(1, 2))).chunk(2, dim=2)
        q = q.view(batch, height * width, self.heads, head_dim).transpose(1, 2)
        k = k.view(batch, latent_height * latent_width, self.heads, head_dim).transpose(1, 2)
        v = v.view(batch, latent_height * latent_width, self.heads, head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, height * width, channels)
        projected: Tensor = self.proj(attended)
        residual = projected.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return query + residual


@dataclass(frozen=True)
class DecoderConfig:
    """Hyperparameters of `PicassciiDecoder` (also the Hugging Face config payload)."""

    latent_channels: int = 16
    width: int = 512
    latent_blocks: int = 12
    attention_every: int = 4
    heads: int = 8
    mid_width: int = 192
    mid_blocks: int = 2
    fine_width: int = 96
    fine_blocks: int = 2
    checkpointing: bool = False


@dataclass(frozen=True)
class LayerSurface:
    """Stylization layers in ``[0, 1]`` produced by `PicassciiDecoder.forward`.

    ``dots`` is ``(B, 3, T, 2H, 2W)`` (tone, line, nearness); ``color`` is ``(B, 3, T, H, W)`` and
    ``aux`` is ``(B, 2, T, H, W)`` (actor matte, glow).
    """

    dots: Tensor
    color: Tensor
    aux: Tensor

    def to_frames(self, index: int = 0) -> list[LayerFrame]:
        """Quantizes sample `index` into channel-last `LayerFrame`s."""
        dots, color, aux = (
            (plane[index].detach().float().cpu() * 255).round().to(torch.uint8).permute(1, 2, 3, 0)
            for plane in (self.dots, self.color, self.aux)
        )
        return [
            LayerFrame(dots=d.numpy(), color=c.numpy(), aux=a.numpy())
            for d, c, a in zip(dots, color, aux, strict=True)
        ]


def _activate(raw: LayerSurface) -> LayerSurface:
    """Maps the layers of `PicassciiDecoder.logits` into ``[0, 1]``."""
    return LayerSurface(
        dots=torch.sigmoid(raw.dots), color=torch.sigmoid(raw.color), aux=torch.sigmoid(raw.aux)
    )


class PicassciiDecoder(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://huggingface.co/BNENGL/picasscii",
    license="mit",
    tags=["dither", "ascii", "video", "wan2.1"],
):
    """Causal 3D decoder: Wan2.1 video latents in, stylization layers out, ~35M parameters."""

    def __init__(
        self,
        latent_channels: int = 16,
        width: int = 512,
        latent_blocks: int = 12,
        attention_every: int = 4,
        heads: int = 8,
        mid_width: int = 192,
        mid_blocks: int = 2,
        fine_width: int = 96,
        fine_blocks: int = 2,
        checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.config = DecoderConfig(
            latent_channels=latent_channels,
            width=width,
            latent_blocks=latent_blocks,
            attention_every=attention_every,
            heads=heads,
            mid_width=mid_width,
            mid_blocks=mid_blocks,
            fine_width=fine_width,
            fine_blocks=fine_blocks,
            checkpointing=checkpointing,
        )
        self.stem = CausalConv3d(latent_channels, width, (1, 3, 3))

        pipeline: list[nn.Module] = []
        for index in range(latent_blocks):
            pipeline.append(ConvNeXt3dBlock(width))
            if (index + 1) % attention_every == 0:
                pipeline.append(SpatialAttention(width, heads))
        self.latent_pipeline = nn.ModuleList(pipeline)

        self.temporal_conv = nn.Conv3d(width, TEMPORAL_UPSAMPLE * width, kernel_size=1)
        self.up_mid = nn.Conv2d(width, 4 * mid_width, kernel_size=3, padding=1)
        self.mid_pipeline = nn.ModuleList([ConvNeXt3dBlock(mid_width) for _ in range(mid_blocks)])
        self.cross_attention = CrossScaleAttention(mid_width, width, heads)
        self.up_fine = nn.Conv2d(mid_width, 4 * fine_width, kernel_size=3, padding=1)
        self.fine_pipeline = nn.ModuleList(
            [ConvNeXt3dBlock(fine_width) for _ in range(fine_blocks)]
        )
        self.head = nn.Conv2d(fine_width, HEAD_CHANNELS, kernel_size=1)
        self._midstream = False

    @property
    def num_parameters(self) -> int:
        """Total number of parameters held by the decoder."""
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, z: Tensor) -> LayerSurface:
        """Maps Wan2.1 latents `(B, 16, T', H', W')` to a `LayerSurface`."""
        return _activate(self.logits(z))

    def start_stream(self) -> None:
        """Begins a new film: the next `stream` call is treated as its first latents."""
        for conv in self._causal_convs():
            conv.memory = None
        self._midstream = False

    @torch.no_grad()
    def stream(self, z: Tensor) -> LayerSurface:
        """Decodes the next latents of a running film.

        The outputs of consecutive calls, joined in time, equal `forward` on the whole film:
        the first call returns ``4T'-3`` frames, every later one ``4T'``.
        """
        for conv in self._causal_convs():
            conv.streaming = True
        try:
            raw = self.logits(z, lead_in=not self._midstream)
        finally:
            for conv in self._causal_convs():
                conv.streaming = False
        self._midstream = True
        return _activate(raw)

    def _causal_convs(self) -> list[CausalConv3d]:
        return [module for module in self.modules() if isinstance(module, CausalConv3d)]

    def logits(self, z: Tensor, lead_in: bool = True) -> LayerSurface:
        """Like `forward`, but returns the layers before the sigmoid (for training losses).

        `lead_in` says that `z` starts a film, whose first latent stands for a single frame.
        """
        latent = self._latent_stage(z)
        sub_frames, cross_keys = self._temporal_upsample(latent, lead_in)
        out = self._fine_stage(sub_frames, cross_keys, z.shape[0])

        def unfold(x: Tensor) -> Tensor:
            return x.view(z.shape[0], -1, *x.shape[1:]).transpose(1, 2)

        dots = F.pixel_shuffle(out[:, :DOT_CHANNELS], DOTS_PER_CELL)
        color = out[:, DOT_CHANNELS : DOT_CHANNELS + COLOR_LAYERS]
        aux = out[:, DOT_CHANNELS + COLOR_LAYERS :]
        return LayerSurface(dots=unfold(dots), color=unfold(color), aux=unfold(aux))

    def _run(self, module: nn.Module, x: Tensor) -> Tensor:
        if self.config.checkpointing and self.training:
            result: Tensor = checkpoint(module, x, use_reentrant=False)
        else:
            result = module(x)
        return result

    def _latent_stage(self, z: Tensor) -> Tensor:
        x = self._run(self.stem, z)
        for block in self.latent_pipeline:
            x = self._run(block, x)
        return x

    def _temporal_upsample(self, latent: Tensor, lead_in: bool) -> tuple[Tensor, Tensor]:
        batch, _, frames, height, width = latent.shape
        x: Tensor = self.temporal_conv(latent)
        x = x.view(batch, TEMPORAL_UPSAMPLE, -1, frames, height, width)
        x = x.permute(0, 3, 1, 2, 4, 5).reshape(
            batch, frames * TEMPORAL_UPSAMPLE, -1, height, width
        )
        skip = TEMPORAL_UPSAMPLE - 1 if lead_in else 0
        x = x[:, skip:]

        sub_frames = x.shape[1]
        source = (
            torch.arange(skip, frames * TEMPORAL_UPSAMPLE, device=x.device) // TEMPORAL_UPSAMPLE
        )
        keys = (
            latent.index_select(2, source)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch * sub_frames, -1, height, width)
        )
        return x.reshape(batch * sub_frames, -1, height, width), keys

    def _fine_stage(self, sub_frames: Tensor, cross_keys: Tensor, batch: int) -> Tensor:
        x = F.pixel_shuffle(self.up_mid(sub_frames), SPATIAL_UPSAMPLE // 2)
        x = self._over_time(self.mid_pipeline, x, batch)
        x = self.cross_attention(x, cross_keys)
        x = F.pixel_shuffle(self.up_fine(x), SPATIAL_UPSAMPLE // 2)
        x = self._over_time(self.fine_pipeline, x, batch)
        out: Tensor = self.head(x)
        return out

    def _over_time(self, blocks: nn.ModuleList, x: Tensor, batch: int) -> Tensor:
        """Runs causal 3D blocks over frames that are stacked in the batch dimension.

        Without this the four frames of one latent never see their neighbours, and the picture
        jumps at every latent boundary.
        """
        x = x.view(batch, -1, *x.shape[1:]).transpose(1, 2)
        for block in blocks:
            x = self._run(block, x)
        return x.transpose(1, 2).flatten(0, 1)
