import ctypes


class _Gamepad(ctypes.Structure):
    _fields_ = [("wButtons", ctypes.c_ushort), ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


class _State(ctypes.Structure):
    _fields_ = [("dwPacketNumber", ctypes.c_ulong), ("Gamepad", _Gamepad)]


class XboxReader:
    __slots__ = ("_dll",)

    def __init__(self):
        for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                self._dll = ctypes.WinDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError(
                "Could not load any XInput DLL (xinput1_4 / xinput1_3 / xinput9_1_0).")
        self._dll.XInputGetState.argtypes = [ctypes.c_ulong, ctypes.POINTER(_State)]
        self._dll.XInputGetState.restype = ctypes.c_ulong

    def get_state(self, index):
        state = _State()
        if self._dll.XInputGetState(index, ctypes.byref(state)) != 0:
            return None
        g = state.Gamepad
        return {"buttons": g.wButtons,
                "left_trigger": g.bLeftTrigger / 255.0,
                "right_trigger": g.bRightTrigger / 255.0,
                "lx": max(-1.0, min(1.0, g.sThumbLX / 32767.0)),
                "ly": max(-1.0, min(1.0, g.sThumbLY / 32767.0)),
                "rx": max(-1.0, min(1.0, g.sThumbRX / 32767.0)),
                "ry": max(-1.0, min(1.0, g.sThumbRY / 32767.0)),
                "packet": state.dwPacketNumber}
