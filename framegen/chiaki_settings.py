"""chiaki-ng's PS5 video codec, kept in step with SmoovPlay's HDR setting (settings "hdr", framegen/hdr.py).

chiaki-ng (Qt's QSettings) keeps its settings in the registry, under HKEY_CURRENT_USER\\Software\\Chiaki\\Chiaki\\
settings, as text: codec_local_ps5 and codec_remote_ps5 (a PS5 at home, and over the internet) are "h264", "h265" or
"h265_hdr"; without them, chiaki-ng uses H.265. It reads them when it connects, so a change here applies to the next
stream, whether chiaki-ng is open or not. run.py calls match_codec() before it waits for chiaki-ng, which the
launcher starts only then.

  Auto      H.265 HDR when the display SmoovPlay plays on has Windows' HDR on and the card is NVIDIA's (SmoovPlay's
            HDR needs CUDA): an HDR stream then gets HDR output. H.264 is left alone: a player who picked it chose
            it on purpose.
  On        (shown in SDR, or HDR output) H.265 HDR, on an NVIDIA card.
  Off       chiaki-ng's codec is left as the player set it.
It only ever switches to H.265 HDR, never back: SmoovPlay fits an HDR stream to a display without HDR anyway, and
chiaki-ng's settings are shared with any separate chiaki-ng install, so switching back could undo a choice made there
on purpose. With On, H.264 is changed too, as HDR needs H.265. FRAMEGEN_CHIAKI_CODEC=0 leaves chiaki-ng's settings
alone.

On a Mac chiaki-ng keeps the same settings in its preferences (the domain com.chiaki.Chiaki, where Qt names them
"settings.codec_local_ps5" and "settings.codec_remote_ps5"), and the rules are the same. A display with HDR on is one
that can go past SDR white (framegen/edr_present.py), and SmoovPlay's HDR runs on Apple's GPU, so `nvidia` is true
there. They are read and written with macOS's own `defaults`.
"""
from __future__ import annotations

import os
import subprocess
import sys

KEY = r"Software\Chiaki\Chiaki\settings"
NAMES = ("codec_local_ps5", "codec_remote_ps5")
MAC_DOMAIN, MAC_PREFIX = "com.chiaki.Chiaki", "settings."
DEFAULTS = "/usr/bin/defaults"
HDR, PLAIN = "h265_hdr", "h265"
LABELS = {"h264": "H.264", "h265": "H.265", "h265_hdr": "H.265 HDR"}


def wanted(hdr_setting: str, current: str | None, hdr_display: bool, nvidia: bool) -> str | None:
    """The PS5 codec chiaki-ng should switch to, or None to leave `current` as it is (None: not set, so H.265)."""
    if hdr_setting == "auto" and current == "h264":
        return None
    if hdr_setting != "off" and nvidia and (hdr_setting in ("sdr", "hdr10") or hdr_display):
        return HDR if (current or PLAIN) != HDR else None
    return None


def _hdr_display(device: str | None = None) -> bool:
    if sys.platform == "darwin":
        from .edr_present import display_edr
        d = display_edr()
        return bool(d and d["hdr"])
    try:
        from .dxgi_present import display_hdr
        d = display_hdr(device=device)
        return bool(d and d["hdr"])
    except Exception:  # noqa: BLE001 - unknown: as without HDR
        return False


def _mac_read(domain: str) -> dict[str, str | None]:
    """chiaki-ng's PS5 codecs from its preferences on a Mac ({name: value, or None if it isn't set})."""
    out: dict[str, str | None] = {}
    for name in NAMES:
        r = subprocess.run([DEFAULTS, "read", domain, MAC_PREFIX + name], capture_output=True, text=True, timeout=10)
        out[name] = r.stdout.strip() or None if r.returncode == 0 else None  # (it fails when the key isn't there)
    return out


def _mac_match(hdr_setting: str, nvidia: bool, domain: str) -> str | None:
    """match_codec on a Mac."""
    hdr_display = nvidia and hdr_setting == "auto" and _hdr_display()
    try:
        current = _mac_read(domain)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[chiaki] couldn't read chiaki-ng's codec setting ({e}); pick it in chiaki-ng's Stream settings")
        return None
    changes = {name: new for name in NAMES if (new := wanted(hdr_setting, current[name], hdr_display, nvidia))}
    if not changes:
        return None
    try:
        for name, new in changes.items():
            subprocess.run([DEFAULTS, "write", domain, MAC_PREFIX + name, "-string", new], check=True,
                           capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[chiaki] couldn't set chiaki-ng's codec ({e}); pick it in chiaki-ng's Stream settings")
        return None
    was = current[next(iter(changes))] or PLAIN
    why = "this display has HDR on" if hdr_display else "SmoovPlay's HDR is on"
    print(f"[chiaki] chiaki-ng's PS5 codec set to {LABELS[HDR]} (was {LABELS.get(was, was)}), as {why}; "
          "it takes effect when chiaki-ng connects")
    return HDR


def match_codec(hdr_setting: str, nvidia: bool, key: str | None = None, device: str | None = None) -> str | None:
    """Sets chiaki-ng's PS5 codec for SmoovPlay's HDR setting (see the module docstring), and says so. Returns the
    codec it set, or None if nothing changed. key: the registry key, or on a Mac the preferences domain (tests use
    their own); it's only made (when chiaki-ng hasn't run yet) if there's something to write. device: the display
    SmoovPlay plays on (a GDI name, "\\\\.\\DISPLAY1"), else the main one."""
    if os.environ.get("FRAMEGEN_CHIAKI_CODEC", "") == "0" or hdr_setting == "off":
        return None
    if sys.platform == "darwin":
        return _mac_match(hdr_setting, nvidia, key or MAC_DOMAIN)
    if sys.platform != "win32":
        return None
    key = key or KEY
    hdr_display = nvidia and hdr_setting == "auto" and _hdr_display(device)
    import winreg
    current: dict[str, str | None] = {name: None for name in NAMES}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            for name in NAMES:
                try:
                    value = winreg.QueryValueEx(k, name)[0]
                    current[name] = value if isinstance(value, str) else None
                except FileNotFoundError:
                    pass
    except FileNotFoundError:
        pass  # chiaki-ng hasn't run yet: H.265, its default
    except OSError as e:
        print(f"[chiaki] couldn't read chiaki-ng's codec setting ({e}); pick it in chiaki-ng's Stream settings")
        return None
    changes = {name: new for name in NAMES if (new := wanted(hdr_setting, current[name], hdr_display, nvidia))}
    if not changes:
        return None
    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_WRITE) as k:
            for name, new in changes.items():
                winreg.SetValueEx(k, name, 0, winreg.REG_SZ, new)
    except OSError as e:
        print(f"[chiaki] couldn't set chiaki-ng's codec ({e}); pick it in chiaki-ng's Stream settings")
        return None
    was = current[next(iter(changes))] or PLAIN
    why = "this display has Windows' HDR on" if hdr_display else "SmoovPlay's HDR is on"
    print(f"[chiaki] chiaki-ng's PS5 codec set to {LABELS[HDR]} (was {LABELS.get(was, was)}), as {why}; "
          "it takes effect when chiaki-ng connects")
    return HDR
