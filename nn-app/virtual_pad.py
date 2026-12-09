import ctypes
import time
from ctypes import wintypes as wt


class VirtualPadError(RuntimeError):
    pass


_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def _ioctl(k32, transferred, handle, code, buf, size, out=None, out_size=0):
    return k32.DeviceIoControl(
        handle, code, ctypes.byref(buf), size,
        ctypes.byref(out) if out is not None else None, out_size,
        ctypes.byref(transferred), None)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


_GUID_VIGEM = _GUID(0x96E42B22, 0xF5E9, 0x42F8,
                    (ctypes.c_ubyte * 8)(0xB0, 0x43, 0xED, 0x0F, 0x93, 0x2F, 0x01, 0x4F))


class _SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", _GUID),
                ("Flags", wt.DWORD), ("Reserved", ctypes.c_size_t)]


class _VIGEM_CHECK_VERSION(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("Version", wt.ULONG)]


class _VIGEM_PLUGIN_TARGET(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("SerialNo", wt.ULONG), ("TargetType", ctypes.c_uint),
                ("VendorId", wt.USHORT), ("ProductId", wt.USHORT)]


class _VIGEM_TARGET_SERIAL(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("SerialNo", wt.ULONG)]


class _XUSB_REPORT(ctypes.Structure):
    _fields_ = [("wButtons", wt.USHORT), ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


class _XUSB_SUBMIT_REPORT(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("SerialNo", wt.ULONG), ("Report", _XUSB_REPORT)]


class _XUSB_GET_USER_INDEX(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("SerialNo", wt.ULONG), ("UserIndex", wt.ULONG)]


_setupapi = None
_kernel32 = None


def _init_winapi():
    global _setupapi, _kernel32
    if _setupapi is not None:
        return _setupapi, _kernel32
    setupapi = ctypes.WinDLL("setupapi.dll", use_last_error=True)
    setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(_GUID), wt.LPCWSTR, wt.HWND, wt.DWORD]
    setupapi.SetupDiGetClassDevsW.restype = ctypes.c_void_p
    setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_GUID), wt.DWORD,
        ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA)]
    setupapi.SetupDiEnumDeviceInterfaces.restype = wt.BOOL
    setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA), ctypes.c_void_p,
        wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    setupapi.SetupDiGetDeviceInterfaceDetailW.restype = wt.BOOL
    setupapi.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
    setupapi.SetupDiDestroyDeviceInfoList.restype = wt.BOOL
    kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    kernel32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p,
                                     wt.DWORD, wt.DWORD, ctypes.c_void_p]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.DeviceIoControl.argtypes = [ctypes.c_void_p, wt.DWORD, ctypes.c_void_p, wt.DWORD,
                                         ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                                         ctypes.c_void_p]
    kernel32.DeviceIoControl.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wt.BOOL
    _setupapi, _kernel32 = setupapi, kernel32
    return setupapi, kernel32


def _open_vigem_bus():
    setupapi, kernel32 = _init_winapi()
    dev_info = setupapi.SetupDiGetClassDevsW(
        ctypes.byref(_GUID_VIGEM), None, None, 0x12)
    if not dev_info or dev_info == _INVALID_HANDLE_VALUE:
        raise VirtualPadError("SetupDiGetClassDevsW failed looking for ViGEmBus.")
    detail_cb_size = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
    last_err = "ViGEmBus device not found"
    try:
        iface = _SP_DEVICE_INTERFACE_DATA()
        iface.cbSize = ctypes.sizeof(iface)
        member_idx = 0
        while setupapi.SetupDiEnumDeviceInterfaces(
                dev_info, None, ctypes.byref(_GUID_VIGEM), member_idx, ctypes.byref(iface)):
            member_idx += 1
            req_size = wt.DWORD(0)
            setupapi.SetupDiGetDeviceInterfaceDetailW(
                dev_info, ctypes.byref(iface), None, 0, ctypes.byref(req_size), None)
            if req_size.value < 8:
                continue
            buf = ctypes.create_string_buffer(req_size.value)
            ctypes.cast(buf, ctypes.POINTER(wt.DWORD))[0] = detail_cb_size
            if not setupapi.SetupDiGetDeviceInterfaceDetailW(
                    dev_info, ctypes.byref(iface), buf, req_size.value,
                    ctypes.byref(req_size), None):
                continue
            device_path = ctypes.wstring_at(ctypes.addressof(buf) + 4)
            handle = kernel32.CreateFileW(
                device_path, 0xC0000000, 0x3, None, 3, 0xA0000080, None)
            if not handle or handle == _INVALID_HANDLE_VALUE:
                last_err = f"CreateFileW failed (win32 error {ctypes.get_last_error()})"
                continue
            ver = _VIGEM_CHECK_VERSION(Size=ctypes.sizeof(_VIGEM_CHECK_VERSION), Version=0x0001)
            transferred = wt.DWORD(0)
            if _ioctl(kernel32, transferred, handle, 0x2AA00C, ver, ver.Size):
                return handle
            last_err = f"ViGEmBus version mismatch (win32 error {ctypes.get_last_error()})"
            kernel32.CloseHandle(handle)
    finally:
        setupapi.SetupDiDestroyDeviceInfoList(dev_info)
    raise VirtualPadError(
        "Could not create a virtual pad. Is the free ViGEmBus driver installed?\n"
        "Install it from https://github.com/nefarius/ViGEmBus/releases "
        "(ViGEmBus_*.exe, run as Administrator), then restart this program.\n"
        f"({last_err})")


class VirtualPad:
    __slots__ = ("_handle", "_serial", "_k32", "_transferred", "_pkt")

    def __init__(self):
        self._handle = None
        self._serial = None
        _, self._k32 = _init_winapi()
        self._transferred = wt.DWORD(0)
        handle = _open_vigem_bus()
        try:
            serial = self._plug_in_x360(handle)
        except Exception:
            self._k32.CloseHandle(handle)
            raise
        self._handle = handle
        self._serial = serial
        self._pkt = _XUSB_SUBMIT_REPORT(Size=ctypes.sizeof(_XUSB_SUBMIT_REPORT), SerialNo=serial)
        time.sleep(0.03)
        r = self._pkt.Report
        ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
        r.sThumbLX = r.sThumbLY = r.sThumbRX = r.sThumbRY = int(round(0.05 * 32767))
        self._submit()
        time.sleep(0.005)
        ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
        self._submit()

    def _plug_in_x360(self, handle):
        for serial in range(1, 17):
            plugin = _VIGEM_PLUGIN_TARGET(
                Size=ctypes.sizeof(_VIGEM_PLUGIN_TARGET), SerialNo=serial,
                TargetType=0, VendorId=0x045E, ProductId=0x028E)
            if not _ioctl(self._k32, self._transferred, handle, 0x2AA004, plugin, plugin.Size):
                continue
            wait = _VIGEM_TARGET_SERIAL(Size=ctypes.sizeof(_VIGEM_TARGET_SERIAL), SerialNo=serial)
            if _ioctl(self._k32, self._transferred, handle, 0x2AA010, wait, wait.Size) \
                    or ctypes.get_last_error() == 87:
                return serial
            _ioctl(self._k32, self._transferred, handle, 0x2AA008, wait, wait.Size)
            raise VirtualPadError(
                f"ViGEmBus target failed to become ready (win32 error {ctypes.get_last_error()}).")
        raise VirtualPadError("No free ViGEmBus target slots available.")

    def _submit(self):
        _ioctl(self._k32, self._transferred, self._handle, 0x2AA808, self._pkt, self._pkt.Size)

    def update(self, raw, corrected):
        if self._handle is None:
            return
        r = self._pkt.Report
        r.wButtons = int(raw["buttons"]) & 0xF3FF
        r.bLeftTrigger = int(round(_clamp(raw["left_trigger"], 0.0, 1.0) * 255))
        r.bRightTrigger = int(round(_clamp(raw["right_trigger"], 0.0, 1.0) * 255))
        r.sThumbLX = int(round(_clamp(corrected["lx"], -1.0, 1.0) * 32767))
        r.sThumbLY = int(round(_clamp(corrected["ly"], -1.0, 1.0) * 32767))
        r.sThumbRX = int(round(_clamp(corrected["rx"], -1.0, 1.0) * 32767))
        r.sThumbRY = int(round(_clamp(corrected["ry"], -1.0, 1.0) * 32767))
        self._submit()

    @property
    def index(self):
        if self._handle is None or self._serial is None:
            return None
        req = _XUSB_GET_USER_INDEX(
            Size=ctypes.sizeof(_XUSB_GET_USER_INDEX), SerialNo=self._serial, UserIndex=0)
        ok = _ioctl(self._k32, self._transferred, self._handle, 0x2AE81C,
                    req, req.Size, req, req.Size)
        return int(req.UserIndex) if ok else None

    def close(self):
        if self._handle is None:
            return
        handle, serial = self._handle, self._serial
        self._handle = None
        self._serial = None
        try:
            r = self._pkt.Report
            ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
            _ioctl(self._k32, self._transferred, handle, 0x2AA808, self._pkt, self._pkt.Size)
        except Exception:
            pass
        try:
            if serial is not None:
                unplug = _VIGEM_TARGET_SERIAL(
                    Size=ctypes.sizeof(_VIGEM_TARGET_SERIAL), SerialNo=serial)
                _ioctl(self._k32, self._transferred, handle, 0x2AA008, unplug, unplug.Size)
        except Exception:
            pass
        try:
            self._k32.CloseHandle(handle)
        except Exception:
            pass

    def __del__(self):
        self.close()
