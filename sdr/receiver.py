"""Receiver pipeline. A reader thread (USB only, never stalls) hands every block to two bounded queues that drop the
oldest block when full: one feeds the spectrum thread (averaged FFT at a fixed row rate), the other the audio thread
(FM demodulator -> audio output). Survives the dongle being unplugged and plugged back in."""
import collections
import math
import queue
import threading
import time

import numpy as np

import audio as audio_mod
import demod
import rtlsdr
import spectrum

RATE = demod.IN_RATE          # 1.92 Msps: full tier
RATE_LIGHT = 960_000          # light tier (Pi Zero 2 W): half the data, same 48 kHz audio
BLOCK_BYTES = 131072          # 65536 complex samples, about 34 ms at 1.92 Msps
AM_RATE = demod.AM.RATE       # AM listens at 240 ksps: the tuner's own filter then removes the out-of-band junk
AM_OFFSET = demod.AM.OFFSET   # and the dongle is tuned this far above the station, so its DC spike is not on the carrier
WX_RATE = demod.NBFM.RATE     # weather radio: 240 ksps, and one fixed center for all seven channels (162.400 to 162.550
WX_CENTER = 162_487_500       # MHz): the middle of the gap between WX4 and WX5, so the view holds every channel and the
                              # dongle never retunes when the channel changes
# AM, ham/CB FM ("nfm" ham +-5 kHz, "cbfm" CB +-2 kHz) and SSB all listen at 240 ksps with the dongle 30 kHz above
OFFSET_MODES = ("am", "nfm", "cbfm", "usb", "lsb")
DIRECT_BELOW = 24_000_000     # a dongle without the V4's upconverter uses direct sampling (Q branch) below this
MODES = ("fm", "wx") + OFFSET_MODES


def center_for(mode, freq):
    """Where the dongle is tuned for a station at freq in this mode."""
    if mode in OFFSET_MODES:
        return freq + AM_OFFSET
    if mode == "wx":
        return WX_CENTER
    return freq


def log(*a):
    print("[rx %s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def offer(q, item):
    """Put item on a bounded queue; when full, drop the oldest. Returns 1 if something was dropped."""
    dropped = 0
    try:
        q.put_nowait(item)
        return 0
    except queue.Full:
        try:
            q.get_nowait()
            dropped = 1
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass
        return dropped


class Receiver:
    def __init__(self, rate=RATE, fft_n=1024, row_hz=15, device_factory=None, max_rows=8, audio=None,
                 enable_audio=False):
        self.rate, self.row_interval = rate, 1.0 / row_hz
        self.spec = spectrum.Spectrum(fft_n)
        self._factory = device_factory or self._open_real
        self._lock = threading.Lock()
        self._want = {"freq": 100_000_000, "gain": None, "mode": "fm"}    # gain None = auto, else dB; mode: MODES
        self._dirty = True
        self._q = queue.Queue(maxsize=3)
        self._aq = queue.Queue(maxsize=10)                   # about a third of a second of radio
        self._rows = collections.deque(maxlen=max_rows)      # (center_hz, row_db)
        self._stop = threading.Event()
        self._threads = []
        self.status = "starting"
        self.tuner = ""
        self.stats = {"blocks": 0, "dropped": 0, "rows": 0, "fft_ms": 0.0, "reopens": 0, "max_abs": 0.0,
                      "audio_ms": 0.0, "audio_dropped": 0, "level_db": -120.0, "power_db": -120.0, "gate": True}
        # audio controls (any thread may change them)
        self.volume, self.muted, self.squelch_db = 0.5, False, None
        self.audio = audio if audio is not None else (audio_mod.AudioOut() if enable_audio else None)
        self.rates = dict({"fm": rate, "wx": WX_RATE}, **{m: AM_RATE for m in OFFSET_MODES})   # dongle rate per mode
        self.row_rate = rate                                          # sample rate of the latest spectrum row
        self._dev_rate = None                                         # what the open dongle is set to
        self._dev_center = None                                       # where the open dongle is tuned
        self._dev_ds = None                                           # its direct-sampling mode (dongles without HF)
        self.direct = False                                           # True while HF comes by direct sampling
        self.demods = ({"fm": demod.WFM(in_rate=rate), "am": demod.AM(in_rate=AM_RATE, offset_hz=AM_OFFSET),
                        "wx": demod.NBFM(in_rate=WX_RATE),
                        "nfm": demod.NBFM(in_rate=AM_RATE, shift_hz=AM_OFFSET, remove_dc=False, deviation=5_000,
                                          cutoff=8_000, transition=4_000, audio_cutoff=3_000),
                        "cbfm": demod.NBFM(in_rate=AM_RATE, shift_hz=AM_OFFSET, remove_dc=False, deviation=2_000,
                                           cutoff=5_000, transition=3_500, audio_cutoff=3_000),
                        "usb": demod.SSB(upper=True, in_rate=AM_RATE, offset_hz=AM_OFFSET),
                        "lsb": demod.SSB(upper=False, in_rate=AM_RATE, offset_hz=AM_OFFSET)}
                       if self.audio is not None else {})
        self.wfm = self.demods.get("fm")

    def block_for(self, mode):
        """Bytes per read: always about 34 ms of radio."""
        return max(BLOCK_BYTES * self.rates[mode] // RATE, 16384)

    # ---- control (any thread) ----
    def set_freq(self, hz):
        with self._lock:
            self._want["freq"] = int(hz)
            self._dirty = True

    def set_mode(self, mode, freq=None):
        """Switch the demodulator (one of MODES), optionally with a new frequency in the same step, so the radio
        data that follows is always decoded with the mode it was tuned for."""
        if mode not in MODES:
            raise ValueError("mode must be one of " + ", ".join(MODES))
        with self._lock:
            self._want["mode"] = mode
            if freq is not None:
                self._want["freq"] = int(freq)
            self._dirty = True

    def set_gain(self, db):
        """None = automatic gain, else a number in dB (the tuner snaps to the nearest step)."""
        with self._lock:
            self._want["gain"] = db
            self._dirty = True

    def want(self):
        with self._lock:
            return dict(self._want)

    def audio_status(self):
        return self.audio.status if self.audio is not None else "off"

    def start(self):
        fns = [self._reader, self._fft]
        if self.audio is not None:
            self.audio.start()
            fns.append(self._audio)
        for fn in fns:
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        if self.audio is not None:
            self.audio.stop()

    def take_rows(self):
        with self._lock:
            out = list(self._rows)
            self._rows.clear()
        return out

    # ---- internals ----
    @staticmethod
    def _open_real():
        idx = rtlsdr.find_index()
        if idx is None:
            return None
        return rtlsdr.Device(idx)

    def _apply(self, dev):
        """Put the dongle where the wanted station is. Returns the wanted settings plus "center", where the dongle
        is actually tuned (AM: AM_OFFSET above the station; weather: one fixed center for all channels), "rate", and
        "moved": True when the dongle was retuned or its rate changed (the buffered samples are then stale).
        Changing the weather channel only changes the digital shift, so the dongle is left alone."""
        w = self.want()
        w["rate"] = self.rates[w["mode"]]
        w["center"] = center_for(w["mode"], w["freq"])
        w["moved"] = False
        if getattr(dev, "hf_direct", False):             # not a V4: HF by direct sampling, set before the tuning
            ds = 2 if w["center"] < DIRECT_BELOW else 0
            if ds != self._dev_ds:
                dev.set_direct_sampling(ds)
                self._dev_ds = ds
                self._dev_center = None                  # the new path has to be tuned again
                w["moved"] = True
                log("direct sampling", "on (HF input)" if ds else "off")
        self.direct = bool(self._dev_ds)
        if w["rate"] != self._dev_rate:
            dev.set_sample_rate(w["rate"])
            self._dev_rate = w["rate"]
            w["moved"] = True
        if w["center"] != self._dev_center:
            dev.set_center_freq(w["center"])
            self._dev_center = w["center"]
            w["moved"] = True
        if w["gain"] is None:
            dev.set_gain_auto()
        else:
            dev.set_gain_db(w["gain"])
        return w

    def _reader(self):
        dev = None
        center = freq = 0
        mode, rate = "fm", self.rate
        while not self._stop.is_set():
            if dev is None:
                try:
                    dev = self._factory()
                    if dev is None:
                        self.status = "no dongle"
                        self._stop.wait(1.0)
                        continue
                    self._dev_rate = self._dev_center = self._dev_ds = None   # a fresh dongle: set everything again
                    w = self._apply(dev)
                    center, mode, rate, freq = w["center"], w["mode"], w["rate"], w["freq"]
                    dev.reset_buffer()
                    self.tuner = getattr(dev, "tuner", "")
                    self.status = "receiving"
                    self.stats["reopens"] += 1
                    log("dongle open, tuner", self.tuner, "serial", getattr(dev, "serial", "-") or "-",
                        "HF by", "direct sampling" if getattr(dev, "hf_direct", False) else "upconverter", "rate", rate)
                except Exception as e:                       # noqa: BLE001 - keep the loop alive, report it
                    log("open failed:", e)
                    self.status = "dongle error: %s" % e
                    if dev is not None:
                        try:
                            dev.close()
                        except Exception:                    # noqa: BLE001
                            pass
                    dev = None
                    self._stop.wait(1.5)
                    continue
            try:
                if self._dirty:
                    with self._lock:
                        self._dirty = False
                    w = self._apply(dev)
                    center, mode, rate, freq = w["center"], w["mode"], w["rate"], w["freq"]
                    if w["moved"]:
                        dev.reset_buffer()
                raw = dev.read(self.block_for(mode))
            except Exception as e:                           # noqa: BLE001 - unplug, USB reset ...
                log("read failed:", e)
                self.status = "dongle lost"
                try:
                    dev.close()
                except Exception:                            # noqa: BLE001
                    pass
                dev = None
                self._stop.wait(1.0)
                continue
            if len(raw) < 1024:
                continue
            self.stats["blocks"] += 1
            self.stats["dropped"] += offer(self._q, (center, raw, rate))
            if self.audio is not None:
                self.stats["audio_dropped"] += offer(self._aq, (center, raw, mode, freq))
        if dev is not None:
            try:
                dev.close()
            except Exception:                                # noqa: BLE001
                pass
        log("reader stopped")

    def _fft(self):
        nxt = 0.0
        while not self._stop.is_set():
            try:
                center, raw, rate = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            now = time.time()
            if now < nxt:                                    # keep to the row rate; skipped blocks cost nothing
                continue
            nxt = now + self.row_interval
            t0 = time.perf_counter()
            iq = spectrum.iq_from_bytes(raw)
            row = self.spec.power_db(iq)
            if row is None:
                continue
            self.stats["fft_ms"] = 0.9 * self.stats["fft_ms"] + 0.1 * (time.perf_counter() - t0) * 1000
            self.stats["rows"] += 1
            self.stats["max_abs"] = float(max(abs(iq.real).max(), abs(iq.imag).max()))
            with self._lock:
                self.row_rate = rate
                self._rows.append((center, row))
        log("fft stopped")

    def _audio(self):
        last = None
        while not self._stop.is_set():
            try:
                center, raw, mode, freq = self._aq.get(timeout=0.2)
            except queue.Empty:
                continue
            dm = self.demods[mode]
            if (center, mode, freq) != last:                 # retuned / new band / new channel: the filters remember
                dm.reset()                                   # the old one, and the digital shift may have changed
                dm.tune(center, freq)
                last = (center, mode, freq)
            t0 = time.perf_counter()
            a = dm.process(spectrum.iq_from_bytes(raw))
            if len(a) == 0:
                continue
            gate = self.squelch_db is None or dm.power_db >= self.squelch_db
            vol = 0.0 if self.muted else self.volume
            self.audio.write(demod.to_pcm16(a, vol, gate))
            st = self.stats
            st["audio_ms"] = 0.9 * st["audio_ms"] + 0.1 * (time.perf_counter() - t0) * 1000
            peak = float(np.abs(a).max()) * vol if gate else 0.0
            st["level_db"] = 20.0 * math.log10(peak + 1e-6)
            st["power_db"], st["gate"] = dm.power_db, gate
        log("audio stopped")
