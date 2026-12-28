"""rife.cpp as an AI engine (framegen/rifecpp.py), for any card: how it uses the rife-cpp package, with a stand-in for
it. With the package and a card with Vulkan (or Mesa's lavapipe) or CUDA the last tests draw real in-between frames."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402
from framegen import rifecpp, trt as tensorrt  # noqa: E402
from framegen.pipeline import Stats  # noqa: E402

try:
    import rife as installed
except ImportError:
    installed = None

PROCESSOR = types.SimpleNamespace(name="AMD Ryzen 7", uuid="cpu")


@pytest.fixture
def package(monkeypatch):
    """rife-cpp without a network: the in-between frame is the mix of both."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rife = types.ModuleType("rife")
    rife.uploads = 0

    class Interpolator:
        def __init__(self, level, device, backend):
            assert device == 0 and backend == "vulkan"
            self.level = level

        def picture(self, source, bgr=False):
            assert bgr
            rife.uploads += 1
            return types.SimpleNamespace(pixels=source.numpy().astype(np.float32))

        def __call__(self, first, second, time, out):
            out.numpy()[:] = np.rint(first.pixels * (1 - time) + second.pixels * time)
            return out

    rife.Interpolator = Interpolator
    rife.devices = lambda backend: [types.SimpleNamespace(name="AMD Radeon RX 7800 XT", uuid="00"), PROCESSOR]
    monkeypatch.setitem(sys.modules, "rife", rife)
    return rife


def test_calls_like_the_other_engines(package):
    """Two in-between frames per real one, slots in turn, and each real frame goes over once."""
    it = rifecpp.RifeCppInterpolator(64, 36)
    assert it.level == "720/4" and "7800 XT" in it.describe()
    frames = [np.full((36, 64, 3), v, np.uint8) for v in (0, 90, 180)]
    it.load(torch.from_numpy(frames[0]))
    it.prepare(0)
    for i, frame in enumerate(frames[1:], 1):
        it.load(torch.from_numpy(frame))
        it.prepare(i % 2)
        for t in (1 / 3, 2 / 3):
            got = it.interpolate(i % 2, t)
            assert got is it.out_u8 and (got.numpy() == round(90 * (i - 1 + t))).all()
    assert package.uploads == 3


def test_half_motion_detail_begins_at_a_faster_level(package):
    assert rifecpp.RifeCppInterpolator(64, 36, 0.5).level == "720/3"
    assert rifecpp.RifeCppInterpolator(2560, 1440).level == "1080/4"


def test_the_best_level_that_fits_the_display(package, monkeypatch, capsys):
    ms = {"720/4": 24.0, "720/3": 20.0, "480/3": 14.0, "360/3": 12.0}
    monkeypatch.setattr(rifecpp.RifeCppInterpolator, "tick_ms", lambda self: ms[self.level])

    def level(scale, hz):
        return rifecpp.RifeCppInterpolator(64, 36, scale, hz).level

    assert level(1.0, 60) == level(0.5, 60) == "480/3"
    assert "level 480/3: 14.0 ms" in capsys.readouterr().out
    assert level(1.0, 72) == "360/3"  # only this one fits
    assert level(1.0, 120) == level(0.5, 120) == "480/3"  # none fits
    ms.update({"720/4": 5.0, "720/3": 4.0})
    assert (level(1.0, 60), level(0.5, 60)) == ("720/4", "720/3")


def test_a_tick_is_timed_with_the_pipelines_part(package):
    it = rifecpp.RifeCppInterpolator(64, 36)
    assert 0 < it.tick_ms(8) < 1000 and package.uploads == 2 + 8


def test_unavailable_without_the_package_or_a_card(package, monkeypatch):
    assert rifecpp.unavailable_reason() is None
    package.devices = lambda backend: [PROCESSOR]
    assert "Vulkan 1.3" in rifecpp.unavailable_reason()
    monkeypatch.setitem(sys.modules, "rife", None)
    assert "rife-cpp" in rifecpp.unavailable_reason()


def test_an_nvidia_card_uses_the_packages_cuda_kernels(package, monkeypatch):
    """SmoovPlay's frames are in CUDA's memory there, and only those kernels read them without the CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    asked = []
    package.devices = lambda backend: asked.append(backend) or [types.SimpleNamespace(name="RTX 4070", uuid="00")]
    assert rifecpp.kernels() == "cuda" and rifecpp.unavailable_reason() is None and asked == ["cuda"]
    package.devices = lambda backend: []
    assert "RTX 20" in rifecpp.unavailable_reason()


@pytest.mark.parametrize("dml, trt, auto", [(False, True, "trt"), (False, False, "torch"), (True, False, "dml")])
def test_rifecpp_on_every_pc_and_autos_engine_where_it_cant_start(dml, trt, auto, monkeypatch):
    monkeypatch.setattr(tensorrt, "trt_available", lambda: trt)
    assert run.engine_of("auto", 1.0, dml, trt, True) == auto  # Auto stays what it is
    assert run.engine_of("rifecpp", 1.0, dml, trt, True) == "rifecpp"
    assert run.engine_of("rifecpp", 1.0, dml, trt, False) == auto


def test_the_engines_chosen_by_hand_stay_what_they_are(monkeypatch):
    monkeypatch.setattr(tensorrt, "trt_available", lambda: True)
    assert run.engine_of("trt", 0.5, False, True, True) == "trt"
    assert run.engine_of("torch", 1.0, False, True, True) == "torch"
    assert run.engine_of("trt", 1.0, False, False, True) == "torch"
    assert run.engine_of("trt", 1.0, True, False, True) == "dml"
    assert run.engine_of("auto", 0.5, False, True, True) == "torch"


def test_test_modes_report_has_rifecpp(tmp_path):
    stats, out = Stats(), tmp_path / "results.txt"
    stats.proc_interp_ms, stats.busy_ms, stats.simulated = [3.0] * 10, [4.0] * 10, 10
    config = {"model": "4.22.lite", "engine": "rifecpp", "motion": 1.0}
    assert run.write_results(str(out), [(config, stats)], "1920x1080", run.Settings())
    text = out.read_text(encoding="utf-8")
    assert "rife.cpp (Experimental), motion detail Full, RIFE 4.25 lite enhanced" in text and "AI frame time: 3.0 ms" in text


@pytest.mark.skipif(not installed or rifecpp.unavailable_reason() is not None, reason="needs rife-cpp and Vulkan")
@pytest.mark.parametrize("hdr", [False, True])
def test_a_moving_picture(hdr):
    """The in-between frame shows the pattern where it is at that time, much better than either real frame. HDR output:
    the same as half floats from 0 to 1, with 8 bits for the pipeline's checks."""
    if hdr and not torch.cuda.is_available():
        pytest.skip("HDR output needs an NVIDIA card")
    y, x = np.mgrid[:256, :448]

    def frame(i):
        return np.stack([120 + 80 * np.sin((x - 6 * i) / 17 + c) * np.cos(y / 23) for c in range(3)], -1).astype(np.uint8)

    def given(i):
        return torch.from_numpy(frame(i)).to(torch.float16) / 255 if hdr else torch.from_numpy(frame(i))

    it = rifecpp.RifeCppInterpolator(448, 256, hdr=hdr)
    for i in (0, 1):
        it.load(given(i))
        it.prepare(i)
    assert it.in_u8.dtype == torch.uint8 and it.out_u8.dtype == it.frame_dtype == given(0).dtype
    assert it.out_u8.device.type == ("cuda" if torch.cuda.is_available() else "cpu")
    for t in (1 / 3, 2 / 3):
        got = it.interpolate(1, t).cpu().numpy().astype(float) * (255 if hdr else 1)
        error = abs(got - frame(t)).mean()
        assert error < 1.5 and error < abs(got - frame(0)).mean() / 3 and error < abs(got - frame(1)).mean() / 3
