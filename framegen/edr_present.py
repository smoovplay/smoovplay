"""HDR output on a Mac: the video window presents HDR10 through a Metal layer, which macOS shows with EDR (settings
"hdr" = "hdr10" or Auto, framegen/hdr.py). It's the Mac's counterpart of framegen/dxgi_present.py's HDR swap chain.

Why: OpenGL on a Mac can't open an HDR window. macOS shows HDR through EDR (extended dynamic range): a layer says its
pixels are HDR10 (PQ, BT.2020) and macOS maps them to what the display can do just then, from full HDR on a display
with HDR on down to a roll-off into SDR on one without. Only a Metal layer takes that, so the window gets one.

How: the window still draws everything with OpenGL, into an offscreen framebuffer (fbo) of half floats holding PQ
values, on a hidden window's context. The visible window has no OpenGL context of its own (GLFW NO_API); its content
view hosts a CAMetalLayer with an RGBA16Float drawable, the ITU-R BT.2100 PQ colour space and HDR10 metadata. present()
copies fbo, flipped (OpenGL's rows run bottom-up, Metal's top-down), into a texture OpenGL and Metal share through an
IOSurface, and Metal copies that into the layer's next drawable. Nothing goes through the CPU.

The metadata says SDR white is 203 nits (BT.2408, hdr.SDR_WHITE_NITS) and how bright the picture goes, so macOS puts
the picture's white at the desktop's white and rolls off what the display can't reach. The Rust core's window
(mac/core/crates/sp-present/src/window.rs) sets its layer up the same way, so both show the same picture.

display_edr() says how far a display can go past SDR white. On a display with HDR switched off in System Settings >
Displays, or one that has none, that's 1.0 and run.py shows HDR in SDR instead, unless FRAMEGEN_HDR_FORCE=1 (testing:
the HDR10 layer is made anyway, and macOS fits the picture to SDR itself).

Objective-C and the C frameworks are called through ctypes, as framegen/io.py's _mac_hide_bars does. Any failure
while setting up raises, and the caller falls back to showing HDR in SDR.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from ctypes import c_bool, c_char_p, c_double, c_float, c_int, c_int32, c_long, c_size_t, c_uint, c_ulong, c_void_p

HDR_FORCE = os.environ.get("FRAMEGEN_HDR_FORCE", "") == "1"  # testing: HDR output on a display without HDR
# glFinish before Metal reads the shared texture, instead of glFlush (testing: FRAMEGEN_EDR_FINISH=1)
FINISH = os.environ.get("FRAMEGEN_EDR_FINISH", "") == "1"
MIN_NITS = 0.005  # the metadata's black, as the Rust core's

MTL_PIXEL_FORMAT_RGBA16FLOAT = 115
MTL_TEXTURE_USAGE_SHADER_READ = 1
PIXEL_FORMAT_RGBA_HALF = 0x52476841  # 'RGhA', kCVPixelFormatType_64RGBAHalf
GL_TEXTURE_RECTANGLE = 0x84F5
GL_RGBA16F = 0x881A
GL_RGBA = 0x1908
GL_HALF_FLOAT = 0x140B
CF_NUMBER_SINT32 = 3
IOSURFACE_LOCK_READ_ONLY = 1

NEEDS = "Needs a display with HDR on (System Settings > Displays > High Dynamic Range)."


class CGSize(ctypes.Structure):
    _fields_ = [("width", c_double), ("height", c_double)]


class _Mac:
    """The Objective-C runtime and the frameworks this needs, loaded once."""

    def __init__(self) -> None:
        def lib(name: str):
            return ctypes.cdll.LoadLibrary(f"/System/Library/Frameworks/{name}.framework/{name}")

        self.objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        self.objc.objc_getClass.restype, self.objc.objc_getClass.argtypes = c_void_p, [c_char_p]
        self.objc.sel_registerName.restype, self.objc.sel_registerName.argtypes = c_void_p, [c_char_p]
        self.objc.objc_autoreleasePoolPush.restype = c_void_p
        self.objc.objc_autoreleasePoolPop.argtypes = [c_void_p]
        self._send = ctypes.cast(self.objc.objc_msgSend, c_void_p).value
        self._protos: dict = {}
        self._sels: dict = {}
        self.cf, self.cg = lib("CoreFoundation"), lib("CoreGraphics")
        self.appkit, self.metal, self.qc = lib("AppKit"), lib("Metal"), lib("QuartzCore")
        self.iosurface, self.gl = lib("IOSurface"), lib("OpenGL")

        cf, cg, ios, gl = self.cf, self.cg, self.iosurface, self.gl
        cf.CFDictionaryCreateMutable.restype = c_void_p
        cf.CFDictionaryCreateMutable.argtypes = [c_void_p, c_long, c_void_p, c_void_p]
        cf.CFDictionarySetValue.argtypes = [c_void_p, c_void_p, c_void_p]
        cf.CFNumberCreate.restype, cf.CFNumberCreate.argtypes = c_void_p, [c_void_p, c_long, c_void_p]
        cf.CFRelease.argtypes = [c_void_p]
        cg.CGColorSpaceCreateWithName.restype, cg.CGColorSpaceCreateWithName.argtypes = c_void_p, [c_void_p]
        cg.CGColorSpaceRelease.argtypes = [c_void_p]
        self.metal.MTLCreateSystemDefaultDevice.restype = c_void_p
        ios.IOSurfaceCreate.restype, ios.IOSurfaceCreate.argtypes = c_void_p, [c_void_p]
        ios.IOSurfaceLock.argtypes = [c_void_p, c_uint, c_void_p]
        ios.IOSurfaceUnlock.argtypes = [c_void_p, c_uint, c_void_p]
        ios.IOSurfaceGetBaseAddress.restype, ios.IOSurfaceGetBaseAddress.argtypes = c_void_p, [c_void_p]
        ios.IOSurfaceGetBytesPerRow.restype, ios.IOSurfaceGetBytesPerRow.argtypes = c_size_t, [c_void_p]
        gl.CGLGetCurrentContext.restype = c_void_p
        gl.CGLTexImageIOSurface2D.restype = c_int
        gl.CGLTexImageIOSurface2D.argtypes = [c_void_p, c_uint, c_uint, c_int, c_int, c_uint, c_uint, c_void_p, c_uint]

    def cls(self, name: str) -> int:
        c = self.objc.objc_getClass(name.encode())
        if not c:
            raise OSError(f"no Objective-C class {name}")
        return c

    def send(self, obj, selector: str, *args, restype=c_void_p, argtypes=()):
        """[obj selector...], with the arguments' C types given (objc_msgSend takes each call's own prototype)."""
        key = (restype, tuple(argtypes))
        proto = self._protos.get(key)
        if proto is None:
            proto = self._protos[key] = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(self._send)
        sel = self._sels.get(selector)
        if sel is None:
            sel = self._sels[selector] = self.objc.sel_registerName(selector.encode())
        return proto(obj, sel, *args)

    def constant(self, library, name: str) -> int:
        """A framework's constant that is a pointer (a CFString key, a callbacks table's address)."""
        return c_void_p.in_dll(library, name).value


_mac: _Mac | None = None


def _get() -> _Mac:
    global _mac
    if sys.platform != "darwin":
        raise RuntimeError("EDR is macOS-only")
    if _mac is None:
        _mac = _Mac()
    return _mac


def display_edr() -> dict | None:
    """The main display's EDR facts: {"hdr": it can go past SDR white, "headroom": how many times SDR white it can
    reach at most, "now": how many times right now}. A display with HDR off in System Settings, or without any, has
    1.0. None off a Mac, or if it can't be told."""
    if sys.platform != "darwin":
        return None
    try:
        m = _get()
        screen = m.send(m.cls("NSScreen"), "mainScreen")
        if not screen:
            return None
        top = m.send(screen, "maximumPotentialExtendedDynamicRangeColorComponentValue", restype=c_double)
        now = m.send(screen, "maximumExtendedDynamicRangeColorComponentValue", restype=c_double)
        return {"hdr": top > 1.0, "headroom": float(top), "now": float(now)}
    except Exception:  # noqa: BLE001 - unknown: as without HDR
        return None


class EdrPresenter:
    """A Metal layer on the window `nswindow` (an NSWindow, from glfw.get_cocoa_window), fed by OpenGL. Draw PQ
    values into `fbo` (sized with resize()), then present().

    Needs the OpenGL context that will draw to be current. Raises OSError (or RuntimeError) if anything is missing.
    """

    hdr = True
    tearing = False  # the layer never tears: with VSync off a frame is shown at the next refresh
    mode = "iosurface"

    def __init__(self, GL, nswindow, w: int, h: int, peak_nits: float = 1000.0, white_nits: float = 203.0) -> None:
        self.GL, self.m = GL, _get()
        self.window = ctypes.cast(nswindow, c_void_p).value if not isinstance(nswindow, int) else nswindow
        self.peak_nits, self.white_nits = peak_nits, white_nits
        self.w = self.h = 0
        self.device = self.queue = self.layer = self.surface = self.shared = None
        self.tex = self.fbo = self.back_tex = self.back_fbo = None
        self.presents, self.skipped, self._vsync = 0, 0, None
        try:
            self._open(w, h)
        except BaseException:
            self.close()
            raise

    def _open(self, w: int, h: int) -> None:
        GL, m = self.GL, self.m
        if not self.window:
            raise OSError("no window to put the Metal layer on")
        self.device = m.metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise OSError("no Metal device")
        self.queue = m.send(self.device, "newCommandQueue")
        if not self.queue:
            raise OSError("couldn't make a Metal command queue")
        layer = m.send(m.send(m.cls("CAMetalLayer"), "alloc"), "init")
        if not layer:
            raise OSError("couldn't make a Metal layer")
        self.layer = layer
        m.send(layer, "setDevice:", self.device, restype=None, argtypes=[c_void_p])
        m.send(layer, "setPixelFormat:", MTL_PIXEL_FORMAT_RGBA16FLOAT, restype=None, argtypes=[c_ulong])
        m.send(layer, "setFramebufferOnly:", False, restype=None, argtypes=[c_bool])  # present() copies into it
        m.send(layer, "setOpaque:", True, restype=None, argtypes=[c_bool])
        m.send(layer, "setMaximumDrawableCount:", 2, restype=None, argtypes=[c_ulong])
        # HDR10 as it is: PQ values in BT.2020, which macOS maps to the display's EDR headroom. The metadata says
        # where SDR white is and how bright the picture goes, so highlights the display can't reach are rolled off.
        space = m.cg.CGColorSpaceCreateWithName(m.constant(m.cg, "kCGColorSpaceITUR_2100_PQ"))
        if not space:
            raise OSError("no BT.2100 PQ colour space on this macOS")
        m.send(layer, "setColorspace:", space, restype=None, argtypes=[c_void_p])
        m.cg.CGColorSpaceRelease(space)
        m.send(layer, "setWantsExtendedDynamicRangeContent:", True, restype=None, argtypes=[c_bool])
        meta = m.send(m.cls("CAEDRMetadata"), "HDR10MetadataWithMinLuminance:maxLuminance:opticalOutputScale:",
                      MIN_NITS, self.peak_nits, self.white_nits, argtypes=[c_float, c_float, c_float])
        m.send(layer, "setEDRMetadata:", meta, restype=None, argtypes=[c_void_p])
        view = m.send(self.window, "contentView")
        if not view:
            raise OSError("the window has no content view")
        m.send(view, "setLayer:", layer, restype=None, argtypes=[c_void_p])  # the view hosts the layer: set it first
        m.send(view, "setWantsLayer:", True, restype=None, argtypes=[c_bool])
        self.tex, self.fbo = GL.glGenTextures(1), GL.glGenFramebuffers(1)
        self.back_tex, self.back_fbo = GL.glGenTextures(1), GL.glGenFramebuffers(1)
        self.resize(max(w, 1), max(h, 1))
        self.present(True, check=True)  # fails here, not mid-session, if this Mac's OpenGL can't do it

    def _surface(self, w: int, h: int) -> int:
        """A w x h IOSurface of RGBA half floats, which OpenGL and Metal can both use as a texture."""
        m = self.m
        keys = ctypes.addressof(c_void_p.in_dll(m.cf, "kCFTypeDictionaryKeyCallBacks"))
        values = ctypes.addressof(c_void_p.in_dll(m.cf, "kCFTypeDictionaryValueCallBacks"))
        d = m.cf.CFDictionaryCreateMutable(None, 0, keys, values)
        try:
            for key, value in (("kIOSurfaceWidth", w), ("kIOSurfaceHeight", h), ("kIOSurfaceBytesPerElement", 8),
                               ("kIOSurfacePixelFormat", PIXEL_FORMAT_RGBA_HALF)):
                n = m.cf.CFNumberCreate(None, CF_NUMBER_SINT32, ctypes.byref(c_int32(value)))
                m.cf.CFDictionarySetValue(d, m.constant(m.iosurface, key), n)
                m.cf.CFRelease(n)
            surface = m.iosurface.IOSurfaceCreate(d)
        finally:
            m.cf.CFRelease(d)
        if not surface:
            raise OSError(f"couldn't make a {w}x{h} half-float IOSurface")
        return surface

    def _detach(self) -> None:
        m = self.m
        if self.shared:
            m.send(self.shared, "release", restype=None)
        if self.surface:
            m.cf.CFRelease(self.surface)
        self.shared = self.surface = None

    def resize(self, w: int, h: int) -> None:
        """Matches the layer's drawables and `fbo` to the window's size (in pixels); cheap when it hasn't changed."""
        if (w, h) == (self.w, self.h) or w <= 0 or h <= 0:
            return
        GL, m = self.GL, self.m
        self._detach()
        self.surface = self._surface(w, h)
        # OpenGL's side of the shared texture: a rectangle texture on the IOSurface, drawn into through back_fbo
        GL.glBindTexture(GL_TEXTURE_RECTANGLE, self.back_tex)
        err = m.gl.CGLTexImageIOSurface2D(m.gl.CGLGetCurrentContext(), GL_TEXTURE_RECTANGLE, GL_RGBA16F, w, h, GL_RGBA,
                                          GL_HALF_FLOAT, self.surface, 0)
        GL.glBindTexture(GL_TEXTURE_RECTANGLE, 0)
        if err:
            raise OSError(f"OpenGL can't draw into a half-float IOSurface (CGL error {err})")
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.back_fbo)
        GL.glFramebufferTexture2D(GL.GL_DRAW_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL_TEXTURE_RECTANGLE,
                                  self.back_tex, 0)
        # Metal's side
        desc = m.send(m.cls("MTLTextureDescriptor"), "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
                      MTL_PIXEL_FORMAT_RGBA16FLOAT, w, h, False, argtypes=[c_ulong, c_ulong, c_ulong, c_bool])
        m.send(desc, "setUsage:", MTL_TEXTURE_USAGE_SHADER_READ, restype=None, argtypes=[c_ulong])
        self.shared = m.send(self.device, "newTextureWithDescriptor:iosurface:plane:", desc, self.surface, 0,
                             argtypes=[c_void_p, c_void_p, c_ulong])
        if not self.shared:
            raise OSError("Metal couldn't use the IOSurface as a texture")
        scale = m.send(self.window, "backingScaleFactor", restype=c_double)  # 2 on a Retina display
        m.send(self.layer, "setContentsScale:", scale if scale > 0 else 1.0, restype=None, argtypes=[c_double])
        m.send(self.layer, "setDrawableSize:", CGSize(w, h), restype=None, argtypes=[CGSize])
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_HALF_FLOAT, None)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_DRAW_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.tex, 0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)  # black until the first frame, not whatever the memory held
        self.w, self.h = w, h

    def present(self, vsync: bool, check: bool = False, tear: bool = True) -> None:
        """Copies `fbo` into the shared texture (upright) and shows it. vsync off: the layer hands frames over as they
        come and macOS shows the newest at each refresh (it never tears, whatever `tear` says)."""
        GL, m = self.GL, self.m
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.back_fbo)
        if check and GL.glCheckFramebufferStatus(GL.GL_DRAW_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise OSError("the shared texture can't be drawn into")
        GL.glBlitFramebuffer(0, 0, self.w, self.h, 0, self.h, self.w, 0, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        (GL.glFinish if FINISH else GL.glFlush)()  # OpenGL's drawing is on its way before Metal reads the texture
        pool = m.objc.objc_autoreleasePoolPush()
        try:
            if vsync != self._vsync:
                m.send(self.layer, "setDisplaySyncEnabled:", bool(vsync), restype=None, argtypes=[c_bool])
                self._vsync = vsync
            drawable = m.send(self.layer, "nextDrawable")
            if not drawable:
                self.skipped += 1  # none free within a second (the window is hidden, say): this frame isn't shown
                if check:
                    raise OSError("the Metal layer gave no drawable")
                return
            target = m.send(drawable, "texture")
            size = (m.send(target, "width", restype=c_ulong), m.send(target, "height", restype=c_ulong))
            buffer = m.send(self.queue, "commandBuffer")
            if size == (self.w, self.h):
                blit = m.send(buffer, "blitCommandEncoder")
                m.send(blit, "copyFromTexture:toTexture:", self.shared, target, restype=None,
                       argtypes=[c_void_p, c_void_p])
                m.send(blit, "endEncoding", restype=None)
            else:
                self.skipped += 1  # a drawable from before a resize: the next one fits
            m.send(buffer, "presentDrawable:", drawable, restype=None, argtypes=[c_void_p])
            m.send(buffer, "commit", restype=None)
            self.presents += 1
        finally:
            m.objc.objc_autoreleasePoolPop(pool)

    def read_back(self):
        """The shared texture as Metal shows it (rows top-down), as float16 BGR PQ values. Waits for the GPU: for
        testing only, after present()."""
        import numpy as np
        m = self.m
        self.GL.glFinish()
        m.iosurface.IOSurfaceLock(self.surface, IOSURFACE_LOCK_READ_ONLY, None)
        try:
            stride = m.iosurface.IOSurfaceGetBytesPerRow(self.surface)
            buf = (ctypes.c_ubyte * (stride * self.h)).from_address(m.iosurface.IOSurfaceGetBaseAddress(self.surface))
            rgba = np.frombuffer(buf, np.float16).reshape(self.h, stride // 8, 4)[:, :self.w]
            return rgba[..., 2::-1].copy()
        finally:
            m.iosurface.IOSurfaceUnlock(self.surface, IOSURFACE_LOCK_READ_ONLY, None)

    def headroom(self) -> float:
        """How many times SDR white the window's display shows right now (above 1 while HDR is on screen)."""
        m = self.m
        screen = m.send(self.window, "screen") or m.send(m.cls("NSScreen"), "mainScreen")
        if not screen:
            return 1.0
        return float(m.send(screen, "maximumExtendedDynamicRangeColorComponentValue", restype=c_double))

    def close(self) -> None:
        GL = self.GL
        try:
            self._detach()
            if self.layer:
                self.m.send(self.layer, "release", restype=None)
            if self.queue:
                self.m.send(self.queue, "release", restype=None)
            if self.device:
                self.m.send(self.device, "release", restype=None)
        except Exception:  # noqa: BLE001 - closing: free what we can
            pass
        self.layer = self.queue = self.device = None
        for fb in (self.fbo, self.back_fbo):
            if fb:
                GL.glDeleteFramebuffers(1, [fb])
        for tex in (self.tex, self.back_tex):
            if tex:
                GL.glDeleteTextures([tex])
        self.fbo = self.back_fbo = self.tex = self.back_tex = None
