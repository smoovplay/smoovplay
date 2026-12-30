"""rife.cpp as an AI engine (Experimental): RIFE on any graphics card with Vulkan 1.3, NVIDIA, AMD or Intel
(https://github.com/playeriv65/rife.cpp, Apache-2.0). Optional: `pip install rife-cpp`.

`RifeCppInterpolator` takes the same calls as `RifeInterpolator`. Its network is RIFE 4.25 lite enhanced, fine-tuned
from RIFE 4.25 lite to work on a smaller input, for example 720 or 360 lines instead of 1080; the optical flow is scaled
back up at the end. It is inside the package, so there is nothing to download, to convert or to build.

On an NVIDIA card SmoovPlay's frames are in CUDA's memory. There rife.cpp's kernels for CUDA run the same network (RTX
20 and newer) and read and write the frames where they are; through Vulkan each would go to the CPU and back.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .cadence import DuplicateDetector
from .hdr import to_u8

MODEL = "4.25 lite enhanced"  # as the log, the numbers (S) and the test report name it


def kernels() -> str:
    """Which of rife.cpp's kernels run here, "cuda" on an NVIDIA card or "vulkan"."""
    return "cuda" if torch.cuda.is_available() else "vulkan"


def cards() -> list:
    """The graphics cards that rife.cpp finds, the best one first (with CUDA, in CUDA's order). Vulkan's list ends with
    the processor, which is too slow."""
    import rife
    return [d for d in rife.devices(kernels()) if d.uuid != "cpu"]


def unavailable_reason() -> str | None:
    """Why rife.cpp can't run here, or None if it can."""
    try:
        if not cards():
            return ("no graphics card with Vulkan 1.3 found" if kernels() == "vulkan" else
                    "it needs an RTX 20 card or newer")
    except Exception as e:  # noqa: BLE001
        return f"rife-cpp isn't installed or can't start ({str(e)[:80]})"
    return None


# RIFE's levels in rife.cpp: how many lines of the picture it looks at, and after which of its blocks it stops. The best
# first. With fewer lines fast movement and small things get worse; the frame itself always has all its lines.
LEVELS = ("720/4", "720/3", "480/3", "360/3")
LEVELS_ABOVE_1080 = ("1080/4", "1080/3", "720/3", "480/3")
SHARE = 0.9  # of a display tick, as in autodetect.py; the rest is for showing the frame


class RifeCppInterpolator:
    """RIFE through rife.cpp. Same calls as RifeInterpolator; frames are CUDA tensors on an NVIDIA card, else CPU ones.
    hdr: frames are float16 PQ (framegen/hdr.py pq16), and `in_u8` their 8-bit stand-in, as in RifeInterpolator.

    Full motion detail begins at the best level, half at the next. With `hz`, the display rate, the level goes down from
    there until a whole tick with a new frame fits a display tick, or to the last but one if none does. That takes about
    a second for each level tried."""

    backend = "rifecpp"

    def __init__(self, width: int, height: int, scale: float = 1.0, hz: int | None = None,
                 hdr: bool = False) -> None:
        import rife
        self.w, self.h, self.scale = width, height, scale
        self.hdr = hdr
        self.device = torch.device("cuda" if kernels() == "cuda" else "cpu")  # where in_u8 / out_u8 live
        self.frame_dtype = torch.float16 if hdr else torch.uint8
        self.name = cards()[0].name
        levels = (LEVELS if min(width, height) <= 1080 else LEVELS_ABOVE_1080)[0 if scale >= 1 else 1:]
        self.between = rife.Interpolator(level=levels[0], device=0, backend=kernels())
        self.picture = self.between.picture
        self.inp = torch.zeros((height, width, 3), dtype=self.frame_dtype, device=self.device)
        self.out_u8 = torch.zeros_like(self.inp)
        self.in_u8 = torch.zeros_like(self.inp, dtype=torch.uint8) if hdr else self.inp
        self.slots = [None, None]
        for level in levels if hz else ():
            self.between.level = level
            ms, limit = self.tick_ms(), SHARE * 1000 / hz
            print(f"[rifecpp] level {level}: {ms:.1f} ms for a tick with a new frame (P95), {limit:.1f} fit {hz} Hz")
            if ms <= limit:
                break
        else:
            if hz:  # none fits: the fastest looks worse and gains little
                self.between.level = levels[-2]

    @property
    def level(self) -> str:
        return self.between.level

    def describe(self) -> str:
        return f"rife.cpp ({kernels()} kernels) on {self.name}, level {self.level}"

    def tick_ms(self, count: int = 40) -> float:
        """P95 of the ms from a new real frame to its in-between frame, the pipeline's own part (copies, the check for
        repeats) included, in the rhythm of a 30 fps game at 60 Hz: with pauses, in which a card lowers its clocks."""
        detector, shown = DuplicateDetector(), torch.empty_like(self.out_u8)
        noise = torch.randint(0, 256, (2, self.h, self.w, 3), dtype=torch.uint8)
        for slot in (0, 1):
            self.load(noise[slot])
            self.prepare(slot)
        self.interpolate(1)  # gets the level ready
        times, due = [], time.perf_counter()
        for i in range(count * 2):
            due = max(due + 1 / 60, time.perf_counter())
            time.sleep(max(0.0, due - time.perf_counter()))
            start, slot = time.perf_counter(), i // 2 % 2
            self.load(noise[slot])
            detector.update(self.in_u8)
            if i % 2 == 0:
                self.prepare(slot)
                shown.copy_(self.interpolate(slot))
                times.append((time.perf_counter() - start) * 1000)
        return float(np.percentile(times[count // 4:], 95))  # the first ones let the clocks come up

    def load(self, frame: torch.Tensor) -> None:
        """Copy an HxWx3 frame into the static input; on an NVIDIA card not waited for, as in RifeInterpolator."""
        self.inp.copy_(frame, non_blocking=True)
        if self.hdr:
            to_u8(self.inp, self.in_u8)

    def prepare(self, slot: int) -> None:
        """Send the input to the graphics card as slot `slot` (0/1), once for all in-between frames that need it."""
        self.slots[slot] = self.picture(self.inp, bgr=True)

    def interpolate(self, newest_slot: int, t: float = 0.5) -> torch.Tensor:
        """Frame at fraction t from slot (1-newest_slot) to newest_slot -> `out_u8` (overwritten by each call)."""
        self.between(self.slots[1 - newest_slot], self.slots[newest_slot], t, out=self.out_u8)
        return self.out_u8
