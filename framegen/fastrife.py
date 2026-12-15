"""Streaming-optimised forward pass for the RIFE v4.2x IFNet family.

Same math as `IFNet.forward` in framegen/rife/*, restructured to cut full-resolution
memory traffic (which, not convolution FLOPs, dominates at 1080p+):

1. One warp per direction instead of two: the original warps `img` with flow_i at the
   end of step i and warps `f` with the same flow_i at the start of step i+1, so we warp
   a pre-concatenated [img | f] tensor once.
2. Each block's inputs are downsampled *before* concatenation (bilinear resize is
   per-channel, so this is exact) rather than concatenating ~28 channels at full res.
3. The fp32 copy needed for accurate grid_sample is made once per frame (`make_src`),
   not twice per warp.
4. Resizes by a factor of 1 are skipped.

Results match the reference forward to fp16 rounding (checked by scripts/check_fast.py).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _resize(t: torch.Tensor, factor: float) -> torch.Tensor:
    return t if factor == 1 else F.interpolate(t, scale_factor=factor, mode="bilinear")


def logit_shift(t: float) -> float:
    """Logit offset ``log((1 - t) / t)`` for time-weighted occlusion blending from a midpoint mask.

    Equivalent to ``((1 - t) * m) / ((1 - t) * m + t * (1 - m))`` on ``m = sigmoid(mask)``, with exact
    zero shift at ``t == 0.5`` and smooth saturation at occlusion extremes (``m -> 0`` or ``m -> 1``).
    """
    if t == 0.5:
        return 0.0
    tc = min(max(float(t), 1e-6), 1.0 - 1e-6)
    return math.log((1.0 - tc) / tc)


class FastIFNet:
    def __init__(self, net: torch.nn.Module, ph: int, pw: int, dtype: torch.dtype, device: torch.device) -> None:
        # NHWC conv weights: cuDNN's fast fp16 kernels are NHWC, so NCHW would pay a layout
        # transpose around every conv.
        self.blocks = [getattr(net, f"block{i}").to(memory_format=torch.channels_last)
                       for i in range(len(net.scale_list))]
        self.scales = list(net.scale_list)
        self.dtype = dtype
        gx = torch.linspace(-1.0, 1.0, pw, device=device).view(1, 1, pw).expand(1, ph, pw)
        gy = torch.linspace(-1.0, 1.0, ph, device=device).view(1, ph, 1).expand(1, ph, pw)
        self.base_grid = torch.stack([gx, gy], dim=-1).contiguous()  # (1,H,W,2) for grid_sample
        self.flow_to_grid = torch.tensor([2.0 / (pw - 1), 2.0 / (ph - 1)], device=device)
        # Timestep is a constant plane (0.5 = midpoint); its bilinear downsample is the same constant.
        # Static tensors, so CUDA graphs read whatever set_timestep last wrote.
        self.timestep = {}
        self._half_timestep = {}
        for s in self.scales:
            probe = _resize(torch.zeros(1, 1, ph, pw, device=device), 1.0 / s)
            self.timestep[s] = torch.full(probe.shape, 0.5, dtype=dtype, device=device)
            self._half_timestep[s] = torch.full(probe.shape, 0.5, dtype=dtype, device=device)

    def set_timestep(self, t: float) -> None:
        for plane in self.timestep.values():
            plane.fill_(t)

    @staticmethod
    def make_src(img: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """Per-frame [img(3) | encoder features] in fp32, ready for warping."""
        return torch.cat([img, feat], 1).float()

    def _warp(self, src: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        grid = flow.permute(0, 2, 3, 1).float() * self.flow_to_grid + self.base_grid
        return F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)

    @torch.no_grad()
    def __call__(self, src0: torch.Tensor, src1: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        """Frame at the current timestep (1,3,H,W) fp32 in 0..1 (unclamped) between two `make_src` tensors.

        t: optional (1,1,1,1) timestep tensor (the ONNX/TensorRT export takes it as an input) instead of the
        planes set by set_timestep."""
        dt = self.dtype
        flow = mask = feat = None
        w0, w1 = src0, src1  # at step 0 nothing is warped yet
        n = len(self.blocks)
        for i, (blk, s) in enumerate(zip(self.blocks, self.scales)):
            a = _resize(w0, 1.0 / s).to(dt)
            b = _resize(w1, 1.0 / s).to(dt)
            ts = self.timestep[s] if t is None else t.to(dt).expand(1, 1, a.shape[2], a.shape[3])
            parts = [a[:, :3], b[:, :3], a[:, 3:], b[:, 3:], ts]
            if flow is not None:
                parts += [_resize(mask, 1.0 / s), _resize(feat, 1.0 / s), _resize(flow, 1.0 / s) / s]
            x = torch.cat(parts, 1).contiguous(memory_format=torch.channels_last)
            tmp = blk.lastconv(blk.convblock(blk.conv0(x))).contiguous()
            tmp = _resize(tmp, s)
            fd = tmp[:, :4] * s
            flow = fd if flow is None else flow + fd
            mask, feat = tmp[:, 4:5], tmp[:, 5:]
            last = i == n - 1
            # On the final step only the images are needed, not the warped features.
            w0 = self._warp(src0[:, :3] if last else src0, flow[:, :2])
            w1 = self._warp(src1[:, :3] if last else src1, flow[:, 2:4])
        m = torch.sigmoid(mask.float())
        return w0 * m + w1 * (1 - m)

    @torch.no_grad()
    def flow_and_mask(self, src0: torch.Tensor, src1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Midpoint (t=0.5) optical flow (1, 4, H, W) and mask logits (1, 1, H, W) between two `make_src` tensors.

        Skips the final image warps so `warp_blend()` can synthesise one or more timesteps from the same flow.
        """
        dt = self.dtype
        flow = mask = feat = None
        w0, w1 = src0, src1
        n = len(self.blocks)
        for i, (blk, s) in enumerate(zip(self.blocks, self.scales)):
            a = _resize(w0, 1.0 / s).to(dt)
            b = _resize(w1, 1.0 / s).to(dt)
            ts = self._half_timestep[s]
            parts = [a[:, :3], b[:, :3], a[:, 3:], b[:, 3:], ts]
            if flow is not None:
                parts += [_resize(mask, 1.0 / s), _resize(feat, 1.0 / s), _resize(flow, 1.0 / s) / s]
            x = torch.cat(parts, 1).contiguous(memory_format=torch.channels_last)
            tmp = blk.lastconv(blk.convblock(blk.conv0(x))).contiguous()
            tmp = _resize(tmp, s)
            fd = tmp[:, :4] * s
            flow = fd if flow is None else flow + fd
            mask, feat = tmp[:, 4:5], tmp[:, 5:]
            if i != n - 1:
                w0 = self._warp(src0, flow[:, :2])
                w1 = self._warp(src1, flow[:, 2:4])
        return flow, mask

    @torch.no_grad()
    def warp_blend(
        self,
        src0: torch.Tensor,
        src1: torch.Tensor,
        flow: torch.Tensor,
        mask: torch.Tensor,
        t: float | torch.Tensor = 0.5,
        logit_bias: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synthesise a frame (1, 3, H, W) fp32 at timestep `t` in (0, 1) from midpoint `(flow, mask)`.

        At Python float `t == 0.5`, skips advection and scaling so the result matches `__call__` at t=0.5 exactly.
        For `t != 0.5` (or GPU scalar tensors inside a CUDA graph), performs one-step midpoint flow advection
        along `(f1 - f0)`, scales the backward flows by `2 * t` and `2 * (1 - t)`, and applies time-weighted
        occlusion blending (`sigmoid(mask + log((1 - t) / t))`).
        """
        if not torch.is_tensor(t) and t == 0.5:
            w0 = self._warp(src0[:, :3], flow[:, :2])
            w1 = self._warp(src1[:, :3], flow[:, 2:4])
            m = torch.sigmoid(mask.float())
            return w0 * m + w1 * (1.0 - m)

        fl = flow.float()
        mk = mask.float()
        disp = (0.5 - t) * (fl[:, 2:4] - fl[:, :2])
        adv = self._warp(torch.cat([fl, mk], dim=1), disp)
        fl, mk = adv[:, :4], adv[:, 4:5]
        w0 = self._warp(src0[:, :3], fl[:, :2] * (2.0 * t))
        w1 = self._warp(src1[:, :3], fl[:, 2:4] * (2.0 * (1.0 - t)))
        bias = logit_shift(float(t)) if logit_bias is None else logit_bias
        m = torch.sigmoid(mk + bias)
        return w0 * m + w1 * (1.0 - m)
