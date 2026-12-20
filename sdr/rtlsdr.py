"""Minimal ctypes wrapper around librtlsdr (the system library from the rtl-sdr package). No extra Python packages.
Receive only. All calls raise RtlError with a readable message instead of returning codes."""
import ctypes
import ctypes.util
import queue
import threading

# rtlsdr_read_async's callback: (buffer, length, context)
_CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32, ctypes.c_void_p)
STREAM_BUFS = 12                 # USB transfers the library keeps queued, so no samples are lost between reads

TUNERS = {0: "unknown", 1: "E4000", 2: "FC0012", 3: "FC0013", 4: "FC2580", 5: "R820T", 6: "R828D"}


class RtlError(Exception):
    pass


def _load():
    name = ctypes.util.find_library("rtlsdr") or "librtlsdr.so.0"
    try:
        lib = ctypes.CDLL(name)
    except OSError as e:
        raise RtlError("librtlsdr not found (install the rtl-sdr package): %s" % e)
    c_dev = ctypes.c_void_p
    lib.rtlsdr_get_device_count.restype = ctypes.c_uint32
    lib.rtlsdr_get_device_usb_strings.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.rtlsdr_open.argtypes = [ctypes.POINTER(c_dev), ctypes.c_uint32]
    for fn, args in (("rtlsdr_close", [c_dev]), ("rtlsdr_reset_buffer", [c_dev]), ("rtlsdr_get_tuner_type", [c_dev]),
                     ("rtlsdr_set_sample_rate", [c_dev, ctypes.c_uint32]),
                     ("rtlsdr_set_center_freq", [c_dev, ctypes.c_uint32]),
                     ("rtlsdr_set_tuner_gain_mode", [c_dev, ctypes.c_int]),
                     ("rtlsdr_set_tuner_gain", [c_dev, ctypes.c_int]),
                     ("rtlsdr_set_agc_mode", [c_dev, ctypes.c_int]),
                     ("rtlsdr_set_direct_sampling", [c_dev, ctypes.c_int]),
                     ("rtlsdr_read_sync", [c_dev, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)])):
        getattr(lib, fn).argtypes = args
        getattr(lib, fn).restype = ctypes.c_int
    lib.rtlsdr_read_async.argtypes = [c_dev, _CB, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.rtlsdr_read_async.restype = ctypes.c_int
    lib.rtlsdr_cancel_async.argtypes = [c_dev]
    lib.rtlsdr_cancel_async.restype = ctypes.c_int
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def device_strings(index):
    m, p, s = ctypes.create_string_buffer(256), ctypes.create_string_buffer(256), ctypes.create_string_buffer(256)
    if lib().rtlsdr_get_device_usb_strings(index, m, p, s) != 0:
        return None
    return tuple(b.value.decode("utf-8", "replace") for b in (m, p, s))


def count():
    return lib().rtlsdr_get_device_count()


def find_index(serial=None, reserved=None):
    """Index of the first dongle (or the one with this serial), skipping any serials in `reserved` (none by default:
    the SDR app uses whatever dongle is plugged in). None when there is no match."""
    if reserved is None:
        reserved = ()
    for i in range(count()):
        st = device_strings(i)
        if st and (serial in (None, "") or st[2] == serial) and (serial or st[2] not in reserved):
            return i
    return None


class Device:
    def __init__(self, index=0):
        self._lib = lib()
        self.h = ctypes.c_void_p()
        st = device_strings(index) or ("", "", "")
        r = self._lib.rtlsdr_open(ctypes.byref(self.h), index)
        if r != 0:
            hint = " (busy: another program has it, or no permission - is the user in plugdev?)" if r in (-1, -3, -6) else ""
            raise RtlError("could not open the dongle, error %d%s" % (r, hint))
        self.tuner = TUNERS.get(self._lib.rtlsdr_get_tuner_type(self.h), "unknown")
        self.serial = st[2]
        # A Blog V4 reaches HF through its own upconverter (the library handles it). Any other dongle reaches HF by
        # direct sampling of the Q branch (the V3's HF input), which the receiver switches on below 24 MHz.
        self.hf_direct = "blog v4" not in st[1].lower()

    def set_direct_sampling(self, mode):
        """0 off (normal tuner), 2 = Q branch (HF on a V3 and similar)."""
        self._chk("direct sampling", self._lib.rtlsdr_set_direct_sampling(self.h, int(mode)))

    def _chk(self, what, r):
        if r < 0:
            raise RtlError("%s failed (%d)" % (what, r))

    def set_sample_rate(self, hz):
        self._chk("set sample rate", self._lib.rtlsdr_set_sample_rate(self.h, int(hz)))
        self._rate = int(hz)

    def set_center_freq(self, hz):
        self._chk("set frequency", self._lib.rtlsdr_set_center_freq(self.h, int(hz)))

    def set_gain_auto(self):
        self._chk("gain mode", self._lib.rtlsdr_set_tuner_gain_mode(self.h, 0))
        self._chk("agc", self._lib.rtlsdr_set_agc_mode(self.h, 0))

    def set_gain_db(self, db):
        self._chk("gain mode", self._lib.rtlsdr_set_tuner_gain_mode(self.h, 1))
        self._chk("gain", self._lib.rtlsdr_set_tuner_gain(self.h, int(round(db * 10))))

    def reset_buffer(self):
        """Drop everything read so far (after a retune: none of it is from the new frequency). While streaming at the
        same rate the stream keeps running (restarting it leaves a gap you hear): what is queued is dropped, and the
        next transfer too, as it was partly filled before the retune. A new rate restarts the stream (new sizes)."""
        s = self._stream
        if s is not None and s["rate"] == self._rate:
            while True:
                try:
                    item = s["q"].get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, tuple):                 # the stream ended (unplugged): read() reports it
                    s["q"].put(item)
                    break
            s["pending"].clear()
            s["skip"] = s["buf_len"]
            return
        self._stop_stream()
        self._chk("reset buffer", self._lib.rtlsdr_reset_buffer(self.h))

    # Reading. One read at a time (read_sync) loses samples: while the app handles one block nobody collects the
    # next, the dongle's small buffer overflows, and each loss is a jump in the sound (a click) and leaves the
    # sound card short (gaps). Measured at 1.92 Msps on a Pi 400: 0.3 % lost alone, 5 % with the app busy. So the
    # library streams instead (read_async, several USB transfers always queued; nothing lost under load), from
    # its own thread, into a queue that read() takes from.
    _stream = None
    _rate = None

    def _start_stream(self, nbytes):
        buf_len = max(16384, min(65536, nbytes // 512 * 512))
        q = queue.Queue()

        def cb(buf, ln, ctx):
            q.put(ctypes.string_at(buf, ln))

        cfn = _CB(cb)                                       # kept referenced for as long as the stream runs

        def run():
            r = self._lib.rtlsdr_read_async(self.h, cfn, None, STREAM_BUFS, buf_len)
            q.put(("end", r))

        t = threading.Thread(target=run, daemon=True, name="rtlsdr-stream")
        self._stream = {"q": q, "t": t, "cb": cfn, "pending": bytearray(), "rate": self._rate, "buf_len": buf_len,
                        "skip": 0}
        t.start()

    def _stop_stream(self):
        s, self._stream = self._stream, None
        if s is None:
            return
        for _ in range(20):                                 # cancel only works once the stream is running: retry
            self._lib.rtlsdr_cancel_async(self.h)
            s["t"].join(0.1)
            if not s["t"].is_alive():
                break

    def read(self, nbytes):
        """Blocking read of nbytes of raw 8-bit I/Q (I, Q, I, Q ...). Returns bytes; raises when the dongle is gone."""
        if self._stream is None:
            self._start_stream(nbytes)
        s = self._stream
        while len(s["pending"]) < nbytes:
            try:
                item = s["q"].get(timeout=2.0)
            except queue.Empty:
                self._stop_stream()
                raise RtlError("no data for 2 s - dongle unplugged?")
            if isinstance(item, tuple):
                self._stream = None
                raise RtlError("read failed (%d) - dongle unplugged?" % item[1])
            if s["skip"]:                                   # right after a retune: still the old frequency
                cut = min(s["skip"], len(item))
                s["skip"] -= cut
                item = item[cut:]
            s["pending"] += item
        out = bytes(s["pending"][:nbytes])
        del s["pending"][:nbytes]
        return out

    def close(self):
        if self.h:
            self._stop_stream()
            self._lib.rtlsdr_close(self.h)
            self.h = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
