"""HDR output on a Mac (framegen/edr_present.py): the video window's Metal layer, fed by OpenGL through a shared
texture, and what run.py and the settings ask it about the display. The layer test opens a hidden window, so it needs
a Mac with a screen; the rest runs anywhere."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from framegen import edr_present, io, settings
from framegen.hdr import pq_of_nits

mac = pytest.mark.skipif(sys.platform != "darwin", reason="EDR is macOS's")


def test_off_a_mac_there_is_no_edr(monkeypatch):
    monkeypatch.setattr(edr_present.sys, "platform", "win32")
    assert edr_present.display_edr() is None
    with pytest.raises(RuntimeError):
        edr_present._get()


@mac
def test_the_display_says_how_far_it_goes_past_sdr_white():
    d = edr_present.display_edr()
    if d is None:
        pytest.skip("no display to ask")
    assert d["headroom"] >= 1.0 and d["now"] >= 1.0 and d["hdr"] == (d["headroom"] > 1.0)


def test_hdr_output_is_greyed_out_on_a_mac_whose_display_has_hdr_off(monkeypatch):
    monkeypatch.setattr(settings.sys, "platform", "darwin")
    monkeypatch.setattr(settings.os, "name", "posix")
    monkeypatch.setattr(edr_present, "HDR_FORCE", False)
    monkeypatch.setattr(edr_present, "display_edr", lambda: {"hdr": False, "headroom": 1.0, "now": 1.0})
    assert settings.system_limits() == {"hdr": {"hdr10": settings.HDR10_NEEDS_MAC}}
    hdr = next(s for s in settings.specs_json(limits=settings.system_limits())["specs"] if s["key"] == "hdr")
    assert [c.get("why_not") for c in hdr["choices"]] == [None, None, None, settings.HDR10_NEEDS_MAC]
    monkeypatch.setattr(edr_present, "display_edr", lambda: {"hdr": True, "headroom": 5.0, "now": 1.0})
    assert settings.system_limits() == {}
    monkeypatch.setattr(edr_present, "display_edr", lambda: None)  # can't tell: nothing greyed out
    assert settings.system_limits() == {}
    monkeypatch.setattr(edr_present, "display_edr", lambda: {"hdr": False, "headroom": 1.0, "now": 1.0})
    monkeypatch.setattr(edr_present, "HDR_FORCE", True)  # testing on a display without HDR
    assert settings.system_limits() == {}


def _window(monkeypatch, edr_works=True):
    w = io.GLWindowSink.__new__(io.GLWindowSink)  # no GL, no window
    w.settings = SimpleNamespace(present="gl", fullscreen=False)
    w.overlay_of, w.dx, w.hdr10, w.keep_hdr, w.fs_style = None, None, False, False, "none"
    opened = []

    def open_edr(width, height, peak=1000.0):
        opened.append(("edr", peak))
        w.dx = SimpleNamespace(hdr=True) if edr_works else None
    monkeypatch.setattr(w, "_open_edr", open_edr)
    monkeypatch.setattr(w, "_open_dxgi", lambda *a, **k: opened.append(("dxgi", k)))
    monkeypatch.setattr(io, "EDR", True)
    monkeypatch.setattr(io, "FULLSCREEN_STYLE", "none")
    return w, opened


def test_on_a_mac_hdr_output_opens_the_metal_layer_and_fullscreen_is_borderless(monkeypatch):
    w, opened = _window(monkeypatch)
    w._choose_presentation(1920, 1080, hdr=True, hdr_peak=1000.0)
    assert opened == [("edr", 1000.0)] and (w.hdr10, w.keep_hdr, w.fs_style) == (True, False, "borderless")
    w, opened = _window(monkeypatch)  # an SDR picture: the usual OpenGL window
    w._choose_presentation(1920, 1080, hdr=False, hdr_peak=1000.0)
    assert (opened, w.dx, w.hdr10, w.fs_style) == ([], None, False, "none")


def test_without_the_layer_hdr_is_shown_in_sdr(monkeypatch):
    w, opened = _window(monkeypatch, edr_works=False)
    w._choose_presentation(1920, 1080, hdr=True, hdr_peak=1000.0)
    assert opened == [("edr", 1000.0)] and (w.dx, w.hdr10, w.fs_style) == (None, False, "none")  # DXGI isn't tried


@mac
def test_opengl_draws_into_the_layers_texture_upright_and_exact():
    """What OpenGL draws into the presenter's framebuffer is what Metal gets, bit for bit, with row 0 at the top."""
    import glfw
    from OpenGL import GL

    from framegen.glsl import context_hints
    if not glfw.init():
        pytest.skip("no display")
    glwin = win = p = None
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        context_hints(glfw)
        glwin = glfw.create_window(64, 64, "gl", None, None)
        glfw.default_window_hints()
        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        win = glfw.create_window(320, 180, "edr test", None, None)
        glfw.default_window_hints()
        if not glwin or not win:
            pytest.skip("couldn't open a window")
        glfw.make_context_current(glwin)
        w, h = glfw.get_framebuffer_size(win)
        try:
            p = edr_present.EdrPresenter(GL, glfw.get_cocoa_window(win), w, h, peak_nits=1000.0)
        except OSError as e:
            renderer = GL.glGetString(GL.GL_RENDERER).decode(errors="replace")
            if "paravirtual" in renderer.lower() or "software" in renderer.lower():  # a virtual Mac, as GitHub's are
                pytest.skip(f"{renderer} can't make the layer ({e})")
            raise
        assert (p.w, p.h, p.hdr, p.tearing) == (w, h, True, False)

        def draw(width, height):
            # grey steps across (0 to 4000 nits), and the top quarter red only
            img = np.zeros((height, width, 3), np.float16)
            for i, nits in enumerate((0, 100, 203, 1000, 4000)):
                img[:, i * width // 5:(i + 1) * width // 5] = pq_of_nits(nits)
            img[: height // 4, :, :2] = 0
            tex, fbo = GL.glGenTextures(1), GL.glGenFramebuffers(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, width, height, 0, GL.GL_BGR, GL.GL_HALF_FLOAT, img)
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, fbo)
            GL.glFramebufferTexture2D(GL.GL_READ_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, p.fbo)  # the image's top row at OpenGL's top, as the window's
            GL.glBlitFramebuffer(0, 0, width, height, 0, height, width, 0, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
            GL.glDeleteFramebuffers(1, [fbo])
            GL.glDeleteTextures([tex])
            return img

        img = draw(w, h)
        p.present(True)
        back = p.read_back()
        assert back.dtype == np.float16 and back.shape == img.shape
        assert np.array_equal(back, img)  # half floats all the way: nothing rounded to 8 or 10 bits
        assert back[0, -1, 0] == 0 and back[-1, -1, 0] > 0.9  # upright: the red-only quarter is on top (BGR)

        p.resize(w // 2, h // 2)  # the window was resized: new textures, the same picture
        assert (p.w, p.h) == (w // 2, h // 2)
        img = draw(w // 2, h // 2)
        p.present(False)
        assert np.array_equal(p.read_back(), img)
        assert p.headroom() >= 1.0
    finally:
        if p is not None:
            p.close()
        for wnd in (win, glwin):
            if wnd:
                glfw.destroy_window(wnd)
        glfw.terminate()
