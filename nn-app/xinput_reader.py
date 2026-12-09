"""Read a physical Xbox controller via the Windows XInput API (ctypes).

No third-party dependency: XInput ships with Windows. This returns the
*raw* stick values (int16 / 32767) with no deadzone applied by us, which
is exactly what we need to measure a damaged pot's true rest point.
(Windows/SDL may apply their own deadzone in some stacks; XInputGetState
itself returns raw axis values.)
"""

import ctypes

# XInput button bit masks (wButtons)
BTN_DPAD_UP = 0x0001
BTN_DPAD_DOWN = 0x0002
BTN_DPAD_LEFT = 0x0004
BTN_DPAD_RIGHT = 0x0008
BTN_START = 0x0010
BTN_BACK = 0x0020
BTN_LEFT_THUMB = 0x0040
BTN_RIGHT_THUMB = 0x0080
BTN_LEFT_SHOULDER = 0x0100
BTN_RIGHT_SHOULDER = 0x0200
BTN_GUIDE = 0x0400
BTN_A = 0x1000
BTN_B = 0x2000
BTN_X = 0x4000
BTN_Y = 0x8000

ERROR_DEVICE_NOT_CONNECTED = 1167


class _Gamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _State(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", _Gamepad),
    ]


def _load_xinput():
    for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
        try:
            return ctypes.WinDLL(name)
        except OSError:
            continue
    raise RuntimeError(
        "Could not load any XInput DLL (xinput1_4 / xinput1_3 / xinput9_1_0)."
    )


class XboxReader:
    def __init__(self):
        self._dll = _load_xinput()
        self._dll.XInputGetState.argtypes = [ctypes.c_ulong, ctypes.POINTER(_State)]
        self._dll.XInputGetState.restype = ctypes.c_ulong

    def get_state(self, index):
        """Return a plain dict for pad `index` (0-3), or None if absent."""
        state = _State()
        rc = self._dll.XInputGetState(index, ctypes.byref(state))
        if rc != 0:  # ERROR_DEVICE_NOT_CONNECTED or similar
            return None
        g = state.Gamepad

        def axis(v):
            # int16 -> -1..1 (note -32768/32767 is slightly < -1; clamp)
            return max(-1.0, min(1.0, v / 32767.0))

        return {
            "buttons": g.wButtons,
            "left_trigger": g.bLeftTrigger / 255.0,
            "right_trigger": g.bRightTrigger / 255.0,
            "lx": axis(g.sThumbLX),
            "ly": axis(g.sThumbLY),
            "rx": axis(g.sThumbRX),
            "ry": axis(g.sThumbRY),
            "packet": state.dwPacketNumber,
        }

    def find_first(self):
        """Return (index, state) of the first connected pad, else (None, None)."""
        for i in range(4):
            s = self.get_state(i)
            if s is not None:
                return i, s
        return None, None
