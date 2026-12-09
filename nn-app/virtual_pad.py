"""Forward the corrected state to a virtual Xbox 360 pad via ViGEmBus.

Uses the `vgamepad` package, which talks to the free ViGEmBus kernel
driver (https://github.com/ViGEm/ViGEmBus). If the driver is not
installed this raises a clear RuntimeError instead of crashing oddly,
so the GUI can still run as a tester/calibrator.
"""

import xinput_reader as xi


class VirtualPadError(RuntimeError):
    pass


class VirtualPad:
    def __init__(self):
        try:
            import vgamepad as vg
        except ImportError as e:
            raise VirtualPadError(
                "The 'vgamepad' package is not installed.\n"
                "Run:  pip install -r requirements.txt\n"
                f"({e})"
            ) from e
        self._vg = vg
        try:
            self._pad = vg.VX360Gamepad()
            # Send a neutral frame immediately: a freshly plugged virtual
            # pad must never expose a stale/default report (axes at an
            # extreme) to whatever enumerates it first. The +0.05 blip
            # matters: vgamepad's constructor already sent an all-zero
            # report, and identical repeat reports are swallowed by the
            # driver, leaving its initial biased report in place
            # (measured: -0.10/-0.06 until the value first changes).
            # A microseconds-long blip no game poll can land inside,
            # followed by neutral, forces a true 0,0,0,0 state.
            _raw0 = {"buttons": 0, "left_trigger": 0.0,
                     "right_trigger": 0.0, "lx": 0.0, "ly": 0.0,
                     "rx": 0.0, "ry": 0.0}
            self.update(_raw0, {"lx": 0.05, "ly": 0.05,
                                "rx": 0.05, "ry": 0.05})
            self.update(_raw0, {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0})
        except Exception as e:  # ViGEmClient/ViGEmBus missing or not started
            raise VirtualPadError(
                "Could not create a virtual pad. Is the free ViGEmBus "
                "driver installed?\n"
                "Install it from https://github.com/ViGEm/ViGEmBus "
                "(releases -> ViGEmBus_*.msi, run as Administrator), "
                "then restart this program.\n"
                f"({type(e).__name__}: {e})"
            ) from e

    def update(self, raw, corrected):
        """raw: state dict from XboxReader. corrected: dict lx/ly/rx/ry in -1..1."""
        vg = self._vg
        pad = self._pad
        B = vg.XUSB_BUTTON

        pad.reset()

        def press(mask, button):
            if raw["buttons"] & mask:
                pad.press_button(button=button)

        press(xi.BTN_DPAD_UP, B.XUSB_GAMEPAD_DPAD_UP)
        press(xi.BTN_DPAD_DOWN, B.XUSB_GAMEPAD_DPAD_DOWN)
        press(xi.BTN_DPAD_LEFT, B.XUSB_GAMEPAD_DPAD_LEFT)
        press(xi.BTN_DPAD_RIGHT, B.XUSB_GAMEPAD_DPAD_RIGHT)
        press(xi.BTN_START, B.XUSB_GAMEPAD_START)
        press(xi.BTN_BACK, B.XUSB_GAMEPAD_BACK)
        press(xi.BTN_LEFT_THUMB, B.XUSB_GAMEPAD_LEFT_THUMB)
        press(xi.BTN_RIGHT_THUMB, B.XUSB_GAMEPAD_RIGHT_THUMB)
        press(xi.BTN_LEFT_SHOULDER, B.XUSB_GAMEPAD_LEFT_SHOULDER)
        press(xi.BTN_RIGHT_SHOULDER, B.XUSB_GAMEPAD_RIGHT_SHOULDER)
        press(xi.BTN_A, B.XUSB_GAMEPAD_A)
        press(xi.BTN_B, B.XUSB_GAMEPAD_B)
        press(xi.BTN_X, B.XUSB_GAMEPAD_X)
        press(xi.BTN_Y, B.XUSB_GAMEPAD_Y)
        # Note: the Guide/Xbox button cannot be sent to a virtual pad
        # through ViGEm; it is intentionally not forwarded.

        pad.left_trigger(value=int(round(raw["left_trigger"] * 255)))
        pad.right_trigger(value=int(round(raw["right_trigger"] * 255)))

        def to_i16(v):
            return int(round(max(-1.0, min(1.0, v)) * 32767))

        pad.left_joystick(
            x_value=to_i16(corrected["lx"]), y_value=to_i16(corrected["ly"])
        )
        pad.right_joystick(
            x_value=to_i16(corrected["rx"]), y_value=to_i16(corrected["ry"])
        )
        pad.update()

    @property
    def index(self):
        """ViGEmBus target index. NOT reliably the XInput user slot —
        detect the actual slot by enumerating pads before/after creation
        (see App._detect_virtual_index)."""
        try:
            return self._pad.get_index()
        except Exception:
            return None

    def close(self):
        try:
            self._pad.reset()
            self._pad.update()
        except Exception:
            pass
