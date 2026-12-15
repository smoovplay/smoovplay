"""Multi-timestep RIFE flow reuse (90 and 120 fps): midpoint flow is computed once per real frame pair and
reused across timesteps via one-step advection, linear flow scaling and time-weighted occlusion blending.

Tests cover cache hits and invalidation on prepare(), exact t=0.5 equivalence with exact per-timestep RIFE,
non-0.5 quality bounds, Steady HUD and HDR compatibility, CUDA-graph static-buffer helpers, MetalIFNet vs
FastIFNet parity on Apple's GPU, and 90/120 fps Pipeline integration."""
from __future__ import annotations

import importlib
import math
import time

import numpy as np
import pytest
import torch

from framegen.fastrife import FastIFNet, logit_shift
from framegen.interpolator import DEFAULT_MODEL_DIR, MODELS, RifeInterpolator
from framegen.io import Tick
from framegen.pipeline import Pipeline, psnr
from framegen.settings import Settings
from framegen.steady import STEADY_HUD_THRESHOLD

MODEL = "4.22.lite"
HAS_MPS = torch.backends.mps.is_available()
needs_weights = pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / f"flownet_v{MODEL}.pkl").exists(),
    reason="RIFE weights not downloaded",
)


def _moving_pattern(w: int, h: int, shift_x: float) -> np.ndarray:
    """Smooth textured BGR uint8 frame shifted right by `shift_x` pixels."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx - shift_x
    img = np.stack([
        np.sin(x / 9.0) * 70.0 + np.cos(yy / 7.0) * 50.0 + 128.0,
        np.cos(x / 13.0) * 80.0 + 128.0 + 0.0 * yy,
        np.sin((x + yy) / 11.0) * 90.0 + 128.0,
    ], axis=-1)
    return img.clip(0, 255).astype(np.uint8)


def _moving_scene_with_hud(w: int, h: int, shift_x: float) -> np.ndarray:
    """Moving texture with a crisp static white HUD box in the top-left corner."""
    img = _moving_pattern(w, h, shift_x)
    img[8:28, 8:56] = 245
    return img


def test_logit_shift_properties():
    assert logit_shift(0.5) == 0.0
    assert math.isclose(logit_shift(0.25), math.log(3.0), rel_tol=1e-6)
    assert math.isclose(logit_shift(0.75), -math.log(3.0), rel_tol=1e-6)
    assert math.isclose(logit_shift(1 / 3), math.log(2.0), rel_tol=1e-6)
    assert math.isclose(logit_shift(2 / 3), -math.log(2.0), rel_tol=1e-6)
    # Boundary clamping keeps finite logits even at degenerate t=0 or t=1
    assert math.isfinite(logit_shift(0.0)) and logit_shift(0.0) > 10.0
    assert math.isfinite(logit_shift(1.0)) and logit_shift(1.0) < -10.0


@torch.no_grad()
def test_random_weights_midpoint_exact_and_metal_parity():
    """Weight-free check (runs in CI without downloaded checkpoints): FastIFNet.flow_and_mask + warp_blend
    matches FastIFNet.__call__ at t=0.5 exactly, and MetalIFNet.warp_from_flow matches FastIFNet at non-0.5 t."""
    torch.manual_seed(0)
    mod = importlib.import_module(f"framegen.rife.{MODELS[MODEL][0]}")
    net, encode = mod.IFNet(scale=1.0), mod.Head()
    for i in range(len(net.scale_list)):
        getattr(net, f"block{i}").lastconv[0].weight.mul_(0.1)
    dev = torch.device("mps" if HAS_MPS else "cpu")
    dt = torch.half if HAS_MPS else torch.float
    net, encode = net.eval().to(dev, dt), encode.eval().to(dev, dt)
    w, h = 160, 96
    fast = FastIFNet(net, h, w, dt, dev)
    a = torch.from_numpy(_moving_pattern(w, h, 0.0)).to(dev)
    b = torch.from_numpy(_moving_pattern(w, h, 4.0)).to(dev)
    src = []
    for f in (a, b):
        x = f.permute(2, 0, 1).flip(0).unsqueeze(0).to(dt) / 255.0
        src.append(FastIFNet.make_src(x, encode(x)))

    fl, mk = fast.flow_and_mask(src[0], src[1])
    assert torch.equal(fast.warp_blend(src[0], src[1], fl, mk, 0.5), fast(src[0], src[1]))

    if HAS_MPS:
        from framegen import metalrife
        mt = metalrife.MetalIFNet(net, encode, h, w, h, w, dev)
        s0, s1 = mt.new_slot(), mt.new_slot()
        mt.prepare(a, s0); mt.prepare(b, s1)
        ds, tp = mt.flow(s0, s1, 0.5)
        for t in (0.25, 1 / 3, 0.5, 2 / 3, 0.75):
            want = fast.warp_blend(src[0], src[1], fl, mk, t)[0].flip(0).permute(1, 2, 0).clamp(0, 1).mul(255).round().to(torch.uint8)
            got = torch.zeros_like(a)
            mt.warp_from_flow(s0, s1, ds, tp, t, got)
            assert psnr(got, want) > 45.0, (t, psnr(got, want))


@needs_weights
@pytest.mark.parametrize("device,metal", [("cpu", False)] + ([("mps", False), ("mps", True)] if HAS_MPS else []))
def test_cache_hit_and_invalidation_on_prepare(device, metal):
    w, h = 128, 96
    fp16 = device == "mps"
    it = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal, reuse_flow=True)
    assert it.reuse_flow

    f0 = torch.from_numpy(_moving_pattern(w, h, 0.0)).to(device)
    f1 = torch.from_numpy(_moving_pattern(w, h, 6.0)).to(device)
    f2 = torch.from_numpy(_moving_pattern(w, h, 12.0)).to(device)

    it.load(f0); it.prepare(0)
    it.load(f1); it.prepare(1)
    assert it._flow_computes == 0 and it._flow_key is None

    # Three timesteps on the same pair compute flow exactly once
    o25 = it.interpolate(1, 0.25).clone()
    assert it._flow_computes == 1
    o50 = it.interpolate(1, 0.5).clone()
    o75 = it.interpolate(1, 0.75).clone()
    assert it._flow_computes == 1
    assert not torch.equal(o25, o50) and not torch.equal(o50, o75)

    # Reversing slot direction without prepare() must miss the cache and recompute
    it.interpolate(0, 0.5)
    assert it._flow_computes == 2

    # Preparing a new real frame immediately invalidates the cache so stale flow can never leak
    it.load(f2); it.prepare(0)
    assert it._flow_key is None
    o_new = it.interpolate(0, 0.5).clone()
    assert it._flow_computes == 3
    assert psnr(o_new, o50) < 35.0  # genuinely different pair, not stale cached flow


@needs_weights
def test_env_var_disables_flow_reuse(monkeypatch):
    monkeypatch.setenv("SMOOVPLAY_REUSE_FLOW", "0")
    it = RifeInterpolator(64, 64, MODEL, 1.0, fp16=False, cuda_graph=False, device="cpu")
    assert not it.reuse_flow


@needs_weights
@pytest.mark.parametrize("device,metal", [("cpu", False)] + ([("mps", False), ("mps", True)] if HAS_MPS else []))
def test_exact_midpoint_equivalence_with_baseline(device, metal):
    w, h = 160, 96
    fp16 = device == "mps"
    f0 = torch.from_numpy(_moving_pattern(w, h, 0.0)).to(device)
    f1 = torch.from_numpy(_moving_pattern(w, h, 8.0)).to(device)

    outs = {}
    for reuse in (False, True):
        it = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal,
                              reuse_flow=reuse)
        it.load(f0); it.prepare(0)
        it.load(f1); it.prepare(1)
        outs[reuse] = it.interpolate(1, 0.5).clone()

    assert torch.equal(outs[True], outs[False])


@needs_weights
@pytest.mark.parametrize("device,metal", [("cpu", False)] + ([("mps", False), ("mps", True)] if HAS_MPS else []))
def test_non_midpoint_quality_bounds(device, metal):
    w, h = 192, 128
    fp16 = device == "mps"
    shift = 8.0
    f0 = torch.from_numpy(_moving_pattern(w, h, 0.0)).to(device)
    f1 = torch.from_numpy(_moving_pattern(w, h, shift)).to(device)

    it_base = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal,
                               reuse_flow=False)
    it_reuse = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal,
                                reuse_flow=True)
    for it in (it_base, it_reuse):
        it.load(f0); it.prepare(0)
        it.load(f1); it.prepare(1)

    for t in (0.25, 1 / 3, 0.5, 2 / 3, 0.75):
        gt = torch.from_numpy(_moving_pattern(w, h, shift * t)).to(device)
        out_b = it_base.interpolate(1, t).clone()
        out_r = it_reuse.interpolate(1, t).clone()
        p_reuse_gt = psnr(out_r, gt)
        p_base_gt = psnr(out_b, gt)
        p_agree = psnr(out_r, out_b)
        assert p_reuse_gt > 35.0, (device, metal, t, p_reuse_gt)
        assert p_reuse_gt >= p_base_gt - 1.5, (device, metal, t, p_reuse_gt, p_base_gt)
        assert p_agree > 32.0, (device, metal, t, p_agree)
    assert it_reuse._flow_computes == 1


@needs_weights
@pytest.mark.skipif(not HAS_MPS, reason="needs Apple's GPU (MPS)")
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_metal_matches_fast_across_reused_timesteps(scale):
    w, h = 320, 180
    f0 = torch.from_numpy(_moving_pattern(w, h, 0.0)).to("mps")
    f1 = torch.from_numpy(_moving_pattern(w, h, 8.0)).to("mps")
    it_f = RifeInterpolator(w, h, MODEL, scale, fp16=True, cuda_graph=False, device="mps", metal=False, reuse_flow=True)
    it_m = RifeInterpolator(w, h, MODEL, scale, fp16=True, cuda_graph=False, device="mps", metal=True, reuse_flow=True)
    for it in (it_f, it_m):
        it.load(f0); it.prepare(0)
        it.load(f1); it.prepare(1)
    for t in (0.25, 1 / 3, 0.5, 2 / 3, 0.75):
        of = it_f.interpolate(1, t).clone()
        om = it_m.interpolate(1, t).clone()
        assert psnr(om, of) > 45.0, (scale, t, psnr(om, of))
    assert it_f._flow_computes == 1 and it_m._flow_computes == 1


@needs_weights
@pytest.mark.parametrize("device,metal", [("cpu", False)] + ([("mps", False), ("mps", True)] if HAS_MPS else []))
def test_steady_hud_compatibility_with_flow_reuse(device, metal):
    w, h = 160, 96
    fp16 = device == "mps"
    f0_np = _moving_scene_with_hud(w, h, 0.0)
    f1_np = _moving_scene_with_hud(w, h, 8.0)
    f0 = torch.from_numpy(f0_np).to(device)
    f1 = torch.from_numpy(f1_np).to(device)

    it = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal, reuse_flow=True)
    it.set_steady(STEADY_HUD_THRESHOLD)
    it.load(f0); it.prepare(0)
    it.load(f1); it.prepare(1)

    for t in (0.25, 0.5, 0.75):
        out = it.interpolate(1, t).clone()
        # Static HUD edge pixels stay pinned to the real frame's 245 value across all timesteps
        assert (out[8, 12:52].float() - 245.0).abs().max().item() <= 2.0
    assert it._flow_computes == 1


@needs_weights
@pytest.mark.parametrize("device,metal", [("cpu", False)] + ([("mps", False), ("mps", True)] if HAS_MPS else []))
def test_hdr_compatibility_with_flow_reuse(device, metal):
    w, h = 160, 96
    fp16 = device == "mps"
    f0 = (torch.from_numpy(_moving_pattern(w, h, 0.0)).half() / 255.0).to(device)
    f1 = (torch.from_numpy(_moving_pattern(w, h, 6.0)).half() / 255.0).to(device)

    it = RifeInterpolator(w, h, MODEL, 1.0, fp16=fp16, cuda_graph=False, device=device, metal=metal,
                          hdr=True, reuse_flow=True)
    it.load(f0); it.prepare(0)
    it.load(f1); it.prepare(1)
    outs = [it.interpolate(1, t).clone() for t in (0.25, 0.5, 0.75)]
    assert it._flow_computes == 1
    for out in outs:
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all()
        assert out.min().item() >= 0.0 and out.max().item() <= 1.0


@needs_weights
def test_cuda_graph_static_buffer_helpers_match_eager():
    """Verify the static-buffer `_flow_graph` and `_warp_graph` paths (used by CUDA graphs on NVIDIA) match
    eager flow reuse exactly, runnable on CPU/MPS without CUDA hardware."""
    w, h = 128, 96
    it = RifeInterpolator(w, h, MODEL, 1.0, fp16=False, cuda_graph=False, device="cpu", reuse_flow=True)
    # Allocate the same static buffers __init__ creates when cuda_graph=True
    it._flow_buf = torch.zeros((1, 4, it.ph, it.pw), dtype=it.dtype, device=it.device)
    it._mask_buf = torch.zeros((1, 1, it.ph, it.pw), dtype=it.dtype, device=it.device)
    it._reuse_t = torch.tensor(0.5, dtype=torch.float32, device=it.device)
    it._reuse_logit = torch.tensor(0.0, dtype=torch.float32, device=it.device)

    f0 = torch.from_numpy(_moving_pattern(w, h, 0.0))
    f1 = torch.from_numpy(_moving_pattern(w, h, 6.0))
    it.load(f0); it.prepare(0)
    it.load(f1); it.prepare(1)

    eager_outs = {t: it.interpolate(1, t).clone() for t in (0.25, 0.5, 0.75)}

    it._flow_graph(0, 1)
    for t in (0.25, 0.5, 0.75):
        if t == 0.5:
            it._warp_graph(0, 1, steady=False, mid_only=True)
        else:
            it._reuse_t.fill_(t)
            it._reuse_logit.fill_(logit_shift(t))
            it._warp_graph(0, 1, steady=False, mid_only=False)
        assert torch.equal(it.out_u8, eager_outs[t]), t


@needs_weights
@pytest.mark.parametrize("hz,expected_mult", [(90, 2), (120, 3)])
def test_pipeline_90_and_120_fps_reuses_flow_once_per_pair(hz, expected_mult):
    """End-to-end Pipeline.run() at 90 and 120 fps with a real RifeInterpolator computes midpoint flow once
    per real pair instead of 2x (90 fps) or 3x (120 fps)."""
    w, h = 64, 64
    dev = "mps" if HAS_MPS else "cpu"
    it = RifeInterpolator(w, h, MODEL, 1.0, fp16=HAS_MPS, cuda_graph=False, device=dev, reuse_flow=True)

    # Wrap interpolate to count total calls vs underlying midpoint flow computes
    orig_interp = it.interpolate
    called_ts: list[float] = []

    def spy_interp(slot: int, t: float = 0.5):
        called_ts.append(t)
        return orig_interp(slot, t)

    it.interpolate = spy_interp

    class _Sink:
        gpu = False

        def __init__(self):
            self.n = 0

        def write(self, frame, text=None):
            self.n += 1

    # 12 real 30 fps frames sent as 24 60 Hz ticks (each real frame followed by its repeat)
    def source():
        for i in range(24):
            content = i // 2
            frame = _moving_pattern(w, h, content * 3.0)
            yield Tick(frame, time.perf_counter(), i, new_hint=(i % 2 == 0))

    pipe = Pipeline(it)
    sink = _Sink()
    st = pipe.run(source(), sink, label="RIFE",
                  settings=Settings({"hz": hz, "even_out": False, "overlay": False}))
    assert st.quarter_shown > 0 and st.quarter_skipped == 0
    # Each interpolated pair called interpolate `expected_mult` times, yet computed flow only once per pair!
    n_pairs = it._flow_computes
    assert n_pairs >= 8
    assert len(called_ts) >= n_pairs * expected_mult - 1
    assert len(called_ts) <= n_pairs * expected_mult + 1
