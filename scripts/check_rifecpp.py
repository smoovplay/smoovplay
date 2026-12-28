"""Times rife.cpp (framegen/rifecpp.py) on a real video, beside the engines that this PC has: CUDA on an
NVIDIA card, DirectML on Windows.

    .venv\\Scripts\\python scripts\\check_rifecpp.py testdata\\skate_1080p60.mp4 --save out\\check

Every second frame of the video is left out, as from a 30 fps game, and each engine draws it, as a session does:
real frame in from the CPU's memory, in-between frame where the engine leaves it (on an NVIDIA card in CUDA's memory,
where the window takes it). --save writes some of them beside the real ones.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framegen import dml  # noqa: E402
from framegen.rifecpp import RifeCppInterpolator, unavailable_reason  # noqa: E402


def draw(it, real: torch.Tensor, times: list, slot: int) -> float:
    """ms from a new real frame to its in-between frames, finished."""
    start = time.perf_counter()
    it.load(real.to(it.device))
    it.prepare(slot)
    for t in times:
        it.interpolate(slot, t)
    if it.device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def warm_up(it, frames: list, t: list) -> None:
    """Keeps the card busy until a second of frames is no faster than the second before it (at most 20 s)."""
    it.load(frames[-1].to(it.device))
    it.prepare(1)
    before = float("inf")
    for _ in range(20):
        times, end = [], time.perf_counter() + 1
        while time.perf_counter() < end:
            times.append(draw(it, frames[len(times) % len(frames)], t, len(times) % 2))
        now = float(np.mean(times))
        if now > 0.98 * before:
            return
        before = now


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, default=120, help="frames of the video that are read")
    ap.add_argument("--count", type=int, default=600, help="real frames that are timed")
    ap.add_argument("--generated", type=int, default=1, help="in-between frames per real one: 1 for 60 fps, 3 for 120")
    ap.add_argument("--motion", default="full,half", help="motion detail")
    ap.add_argument("--save", type=Path, help="folder for in-between and real frames (PNG)")
    a = ap.parse_args()
    if why := unavailable_reason():
        print(f"no rife.cpp: {why}")
        return 1

    with av.open(a.video) as video:
        frames = [torch.from_numpy(f.to_ndarray(format="bgr24")) for _, f in zip(range(a.frames), video.decode(video=0))]
    given, left_out = frames[::2], frames[1::2]
    h, w = given[0].shape[:2]
    t = [k / (a.generated + 1) for k in range(1, a.generated + 1)]
    print(f"{w}x{h}, {a.generated} in-between frame(s) per real one, {a.count} real frames; ms: mean, P95, P99, max")

    engines = {"rifecpp": lambda scale: RifeCppInterpolator(w, h, scale)}
    if torch.cuda.is_available():
        from framegen.interpolator import RifeInterpolator
        engines["cuda"] = lambda scale: RifeInterpolator(w, h, "4.22.lite", scale)
    if sys.platform == "win32" and dml.unavailable_reason() is None:
        engines["directml"] = lambda scale: dml.DmlInterpolator(w, h, "4.22.lite", scale)

    for motion in a.motion.split(","):
        for name, make in engines.items():
            it = make({"full": 1.0, "half": 0.5}[motion])
            warm_up(it, given, t)
            times = [draw(it, given[i % len(given)], t, i % 2) for i in range(a.count)]
            print(f"{motion:5}{name:9}" + " ".join(f"{v:7.2f}" for v in (
                np.mean(times), np.percentile(times, 95), np.percentile(times, 99), max(times))))
            if a.save:
                from PIL import Image
                a.save.mkdir(parents=True, exist_ok=True)
                it.load(given[0].to(it.device))
                it.prepare(0)
                for i in range(1, len(given)):
                    it.load(given[i].to(it.device))
                    it.prepare(i % 2)
                    if i % 5 == 0:
                        for kind, picture in ((f"{name}_{motion}", it.interpolate(i % 2, 0.5).cpu()), ("real", left_out[i - 1])):
                            Image.fromarray(picture.numpy()[..., ::-1]).save(a.save / f"{i:03}_{kind}.png")
            del it
    return 0


if __name__ == "__main__":
    sys.exit(main())
