"""Targeted tests for async GPU output and CUDA event interpolation timing in framegen.pipeline."""

import math
import time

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


def test_generated_gpu_out_does_not_synchronize_stream(monkeypatch):
    """_generated(gpu_out=True) returns the GPU tensor directly without calling current_stream/synchronize."""
    p = _bare_pipeline(_DummyInterp("cpu"))
    calls = 0

    def fail_current_stream(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("torch.cuda.current_stream() must not be called on gpu_out=True")

    def fail_stream_sync(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("Stream.synchronize() must not be called on gpu_out=True")

    monkeypatch.setattr(torch.cuda, "current_stream", fail_current_stream)
    monkeypatch.setattr(torch.cuda.Stream, "synchronize", fail_stream_sync)

    gpu_frame = torch.full((8, 8, 3), 7, dtype=torch.uint8)
    assert p._generated(gpu_frame, gpu_out=True) is gpu_frame
    assert calls == 0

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


def test_async_cuda_event_timing_without_per_tick_sync(monkeypatch):
    """gpu_out=True uses async cuda.Event pairs for gpu_interp_ms while proc_interp_ms keeps whole-tick times."""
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
    assert sync_calls == 0
    assert st.actions["interp"] > 0
    assert len(st.gpu_interp_ms) == st.actions["interp"]
    assert all(math.isfinite(ms) and ms > 0.0 for ms in st.gpu_interp_ms), st.gpu_interp_ms
    assert len(st.proc_interp_ms) == st.actions["interp"]
    assert all(math.isfinite(ms) and ms >= 0.0 for ms in st.proc_interp_ms), st.proc_interp_ms
