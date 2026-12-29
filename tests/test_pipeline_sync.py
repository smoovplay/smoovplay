"""The GPU path in framegen.pipeline: each generated frame finished before the pacer times it (#104), and CUDA event
interpolation timing."""

import math
import time

import numpy as np
import pytest
import torch

from framegen.cadence import DuplicateDetector
from framegen.io import Tick
from framegen.pipeline import Pipeline, Stats
from framegen.settings import Settings


class _DummyInterp:
    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = device
        self.model_name = "dummy"
        self.backend = "cuda" if str(device).startswith("cuda") else "cpu"
        self.steady_hud = False
        self.h = 8
        self.w = 8
        self.in_u8 = None
        self.slots = [None, None]

    def load(self, frame) -> None:
        self.in_u8 = frame

    def prepare(self, slot: int) -> None:
        self.slots[slot] = self.in_u8

    def interpolate(self, slot: int, t: float = 0.5):
        a = self.slots[0] if self.slots[0] is not None else self.in_u8
        b = self.slots[1] if self.slots[1] is not None else self.in_u8
        return ((a.float() + b.float()) * 0.5).to(torch.uint8)


def _bare_pipeline(interp) -> Pipeline:
    p = Pipeline.__new__(Pipeline)
    p.interp = interp
    p.detector = DuplicateDetector()
    p.cut_threshold = 25.0
    p.stats = None
    p.waiting = None
    p._out_pinned = torch.empty((8, 8, 3), dtype=torch.uint8)
    p._out_np = p._out_pinned.numpy()
    return p


class _FakeStream:
    """torch.cuda.current_stream() without a graphics card: counts the waits."""

    def __init__(self) -> None:
        self.syncs = 0
        self.cuda_stream = 0

    def synchronize(self) -> None:
        self.syncs += 1


def test_generated_gpu_out_waits_for_the_frame(monkeypatch):
    """_generated(gpu_out=True) returns the GPU tensor itself, once the GPU has finished it (#104: the pacer times
    finished frames)."""
    p = _bare_pipeline(_DummyInterp("cpu"))
    stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)

    gpu_frame = torch.full((8, 8, 3), 7, dtype=torch.uint8)
    assert p._generated(gpu_frame, gpu_out=True) is gpu_frame
    assert stream.syncs == 1

    cpu_frame = torch.full((8, 8, 3), 19, dtype=torch.uint8)
    out_np = p._generated(cpu_frame, gpu_out=False)
    assert out_np is p._out_np
    assert int(out_np[0, 0, 0]) == 19


def test_async_cuda_event_timing_drain_and_teardown_mocked(monkeypatch):
    """Non-blocking CUDA event timing drains ready events, reuses the pool, and syncs/drains at teardown."""
    created_events: list["_FakeEvent"] = []
    synced_events: list["_FakeEvent"] = []

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            assert enable_timing is True
            self.idx = len(created_events)
            self.queries = 0
            self.recorded = False
            created_events.append(self)

        def record(self) -> None:
            self.recorded = True
            self.queries = 0

        def query(self) -> bool:
            self.queries += 1
            return self.queries >= 2

        def synchronize(self) -> None:
            synced_events.append(self)

        def elapsed_time(self, end: "_FakeEvent") -> float:
            # Deterministic per-pair duration distinguishable from CPU wall time.
            return 100.0 + (self.idx // 2) + 0.25

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _FakeStream())

    class _GpuSink:
        gpu = True

        def __init__(self, quit_after: int | None = None) -> None:
            self.writes = 0
            self.quit_after = quit_after

        def write(self, frame, text=None):
            self.writes += 1
            if self.quit_after is not None and self.writes >= self.quit_after:
                return "quit"
            return None

    frames = [torch.full((8, 8, 3), (i // 2) * 20, dtype=torch.uint8) for i in range(12)]
    st = _bare_pipeline(_DummyInterp("cuda:0")).run(
        (Tick(f, time.perf_counter(), i, new_hint=(i % 2 == 0)) for i, f in enumerate(frames)),
        _GpuSink(),
        label="RIFE",
        settings=Settings({"hz": 60, "even_out": False, "overlay": False, "interp": True}),
    )

    interp_count = st.actions["interp"]
    assert interp_count >= 3
    assert len(st.gpu_interp_ms) == interp_count
    # All values come from _FakeEvent.elapsed_time (100.25, 101.25, ...), never CPU last_proc.
    assert all(ms >= 100.0 and ms % 1.0 == 0.25 for ms in st.gpu_interp_ms), st.gpu_interp_ms
    # proc_interp_ms continues to record whole-tick CPU processing times.
    assert len(st.proc_interp_ms) == interp_count
    assert all(0.0 <= ms < 100.0 for ms in st.proc_interp_ms), st.proc_interp_ms
    assert "GPU interp (CUDA events)" in st.summary()
    assert "GPU interp" not in Stats(gpu_interp_ms=[1.5], private=True).summary()
    # Event pairs are reused from event_pool once query() returns True.
    allocated_pairs = len(created_events) // 2
    assert allocated_pairs < interp_count
    # Teardown synchronized the last pending end event.
    assert len(synced_events) == 1
    assert synced_events[0].recorded

    # Mid-run quit still drains and synchronizes pending events at teardown.
    created_events.clear()
    synced_events.clear()
    st_quit = _bare_pipeline(_DummyInterp("cuda:0")).run(
        (Tick(f, time.perf_counter(), i, new_hint=(i % 2 == 0)) for i, f in enumerate(frames)),
        _GpuSink(quit_after=3),
        label="RIFE",
        settings=Settings({"hz": 60, "even_out": False, "overlay": False, "interp": True}),
    )
    assert st_quit.exit == "quit"
    assert st_quit.actions["interp"] >= 1
    assert len(st_quit.gpu_interp_ms) == st_quit.actions["interp"]
    assert len(st_quit.proc_interp_ms) == st_quit.actions["interp"]
    assert len(synced_events) == 1


class _Clock:
    """Virtual time for the pipeline module: perf_counter() reads it, sleep() moves it on."""

    def __init__(self) -> None:
        self.t = 0.0

    def perf_counter(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(0.0, s)


class _Gpu:
    """One queue of GPU work run in the order it was issued, as on the CUDA stream: issuing returns at once, and a
    synchronize() waits (moves the clock on) until everything issued so far is done."""

    def __init__(self, clock: _Clock) -> None:
        self.clock, self.free_at = clock, 0.0

    def run(self, ms: float) -> None:
        self.free_at = max(self.free_at, self.clock.t) + ms / 1000

    def synchronize(self) -> None:
        self.clock.t = max(self.clock.t, self.free_at)


class _GpuCostInterp(_DummyInterp):
    """_DummyInterp whose work takes GPU time: GEN_MS for each in-between frame (NVIDIA VFG or RIFE with Steady HUD
    on a 1080p stream), a little for loading and preparing a game frame."""

    GEN_MS = 6.0

    def __init__(self, gpu: _Gpu) -> None:
        super().__init__("cpu")
        self.gpu = gpu

    def load(self, frame) -> None:
        self.gpu.run(0.2)
        super().load(frame)

    def prepare(self, slot: int) -> None:
        self.gpu.run(1.0)
        super().prepare(slot)

    def interpolate(self, slot: int, t: float = 0.5):
        self.gpu.run(self.GEN_MS)
        return super().interpolate(slot, t)


@pytest.mark.parametrize("hz, gen_ms", [(90, 6.0), (120, 4.0), (60, 14.0)])
def test_paced_frames_reach_the_screen_evenly(monkeypatch, hz, gen_ms):
    """#104: the pacer spaces presents by the CPU's clock, so a generated frame has to be finished on the GPU when
    it's timed. In 0.3.16 (#79) the pipeline no longer waited for it: the CPU ran ahead, every in-between frame
    reached the screen as late as the GPU took to draw it, and the game's own frames came on time. Here a frame
    reaches the screen once the GPU has done everything issued before its present (stream order), and the spacing
    must stay even. 0.3.16's code fails it: at 90 fps with 6 ms a frame, 19.4, 6.5 and 7.4 ms apart, over and over
    (each 30 fps frame up for 19 ms, each in-between frame for 7), with the FPS counter at 90; at 120 fps, 3.7 to
    14.0 ms. With 2.5 ms a frame it's still 15.9, 6.9 and 10.6 at 90.
    At 60 fps only with frames in the CPU's memory (DirectML), where an in-between frame can take most of a tick."""
    import types

    import framegen.pipeline as pipeline_mod

    clock = _Clock()
    gpu = _Gpu(clock)
    monkeypatch.setattr(pipeline_mod, "time", types.SimpleNamespace(perf_counter=clock.perf_counter,
                                                                    sleep=clock.sleep))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(
        synchronize=gpu.synchronize, cuda_stream=0))

    shown: list[float] = []

    class _ScreenSink:
        gpu = True  # takes generated frames as they are (the GL window with CUDA-GL interop)

        def write(self, frame, text=None):
            shown.append(max(clock.t, gpu.free_at))  # on screen once the GPU gets to it
            gpu.run(0.5)  # upload, upscale, present
            return None

    def ticks(n: int):
        """A 30 fps game on a 60 Hz stream: a new frame every other tick (two pictures in turn, close enough not to
        be a scene cut). Waiting for a tick is time passing."""
        for i in range(n):
            arrival = i / 60
            clock.t = max(clock.t, arrival)
            yield Tick(torch.full((8, 8, 3), (i // 2) % 2 * 20, dtype=torch.uint8), arrival, i,
                       new_hint=(i % 2 == 0))

    interp = _GpuCostInterp(gpu)
    interp.GEN_MS = gen_ms
    pipe = _bare_pipeline(interp)
    pipe._cpu_frames = hz == 60
    st = pipe.run(
        ticks(240), _ScreenSink(), label="RIFE",
        settings=Settings({"hz": hz, "even_out": False, "overlay": False, "interp": True}),
    )
    assert st.actions["interp"] > 100
    steps_ms = [(b - a) * 1000 for a, b in zip(shown, shown[1:])][60:]  # after the first 60 frames
    assert len(steps_ms) > 2 * hz and st.quarter_skipped == 0  # every in-between frame shown: hz frames a second
    tick = 1000 / hz
    worst = (min(steps_ms), max(steps_ms))
    assert worst[0] >= 0.85 * tick and worst[1] <= 1.25 * tick, (
        f"uneven at {hz} fps: frames {worst[0]:.1f} to {worst[1]:.1f} ms apart (want about {tick:.1f})")


def test_cuda_event_timing_and_a_wait_for_each_generated_frame(monkeypatch):
    """gpu_out=True uses cuda.Event pairs for gpu_interp_ms while proc_interp_ms keeps whole-tick times, and waits
    for each generated frame before it's shown (#104)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    class _CudaDummyInterp:
        device = torch.device("cuda")
        model_name = "dummy_cuda"
        backend = "cuda"
        steady_hud = False
        h = 64
        w = 64

        def __init__(self) -> None:
            self.in_u8 = None
            self.slots = [None, None]

        def load(self, frame) -> None:
            self.in_u8 = frame

        def prepare(self, slot: int) -> None:
            self.slots[slot] = self.in_u8

        def interpolate(self, slot: int, t: float = 0.5):
            a = self.slots[0] if self.slots[0] is not None else self.in_u8
            b = self.slots[1] if self.slots[1] is not None else self.in_u8
            return ((a.float() + b.float()) * 0.5).to(torch.uint8)

    p = Pipeline.__new__(Pipeline)
    p.interp = _CudaDummyInterp()
    p.detector = DuplicateDetector()
    p.cut_threshold = 25.0
    p.stats = None
    p.waiting = None
    p._out_pinned = torch.empty((64, 64, 3), dtype=torch.uint8)
    p._out_np = p._out_pinned.numpy()

    class _GpuSink:
        gpu = True

        def write(self, frame, text=None):
            assert torch.is_tensor(frame) and frame.is_cuda

    sync_calls = 0
    orig_stream_sync = torch.cuda.Stream.synchronize

    def spy_stream_sync(self, *args, **kwargs):
        nonlocal sync_calls
        sync_calls += 1
        return orig_stream_sync(self, *args, **kwargs)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", spy_stream_sync)

    frames = [torch.full((64, 64, 3), (i // 2) * 30, dtype=torch.uint8, device="cuda") for i in range(12)]
    st = p.run(
        (Tick(f, time.perf_counter(), i, new_hint=(i % 2 == 0)) for i, f in enumerate(frames)),
        _GpuSink(),
        label="RIFE",
        settings=Settings({"hz": 60, "even_out": False, "overlay": False, "interp": True}),
    )
    assert st.actions["interp"] > 0
    assert sync_calls == st.actions["interp"]  # at 60 fps, one generated frame per interpolating tick
    assert len(st.gpu_interp_ms) == st.actions["interp"]
    assert all(math.isfinite(ms) and ms > 0.0 for ms in st.gpu_interp_ms), st.gpu_interp_ms
    assert len(st.proc_interp_ms) == st.actions["interp"]
    assert all(math.isfinite(ms) and ms >= 0.0 for ms in st.proc_interp_ms), st.proc_interp_ms


@pytest.mark.parametrize("dtype, shared", [(torch.uint8, True), (torch.float16, False)])
def test_frames_in_the_cpus_memory_arent_copied_twice(dtype, shared):
    """DirectML's frames are in the CPU's memory: the pipeline writes the game's frame straight into its input and hands
    its output to the window. Not with HDR, whose in_u8 is only a stand-in for the check."""
    it = _DummyInterp(torch.device("cpu"))
    it.frame_dtype = dtype
    it.in_u8, it.out_u8 = (torch.zeros((8, 8, 3), dtype=torch.uint8) for _ in range(2))
    p = Pipeline(it)
    assert np.shares_memory(p._in_np, it.in_u8.numpy()) == shared
    it.out_u8.fill_(9)
    shown = p._generated(it.out_u8, gpu_out=False)
    assert (shown == 9).all() and np.shares_memory(shown, it.out_u8.numpy()) == shared
