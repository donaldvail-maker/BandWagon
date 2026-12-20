"""Receiver pipeline. A reader thread (USB only, never stalls) hands every block to two bounded queues that drop the
oldest block when full: one feeds the spectrum thread (averaged FFT at a fixed row rate), the other the audio thread
(FM demodulator -> audio output). Survives the dongle being unplugged and plugged back in."""
import collections
import math
import queue
import threading
import time

import numpy as np

import aprs as aprs_mod
import audio as audio_mod
import cleaner as cleaner_mod
import sensors as sensors_mod
import demod
import same as same_mod
import rds as rds_mod
import rtlsdr
import spectrum
import tones as tones_mod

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
MODES = ("fm", "wx") + OFFSET_MODES + ("ism",)   # ism: wireless sensors, the raw data goes to rtl_433
# Wide view (the ham and shortwave bands): the dongle runs at the full rate so the picture shows the whole band, and the
# software narrows down to the station (shift, filter, keep every 8th sample) before the usual 240 ksps demodulator.
# The dongle stays where it is while the station is inside the view and clear of the dongle's DC spike.
WIDE_GUARD = 10_000           # keep the station at least this far from the dongle's center (its DC spike)
WIDE_EDGE = 0.40              # and inside this fraction of the rate either side of it (the edges roll off)
TONE_MODES = ("nfm", "cbfm")  # narrowband FM: two-way radios, which send CTCSS tones or DCS codes
CLEAN_MODES = ("am", "usb", "lsb")    # noise reduction and the notch work on these
REC_LEVEL = 0.5              # recordings are saved at this volume (half scale), whatever the volume control says
KEEP = object()              # set_mode(view=KEEP): leave the view as it is


def wide_center(freq, view, rate, current=None):
    """Where to tune the dongle in the wide view for a station at freq in the band view=(lo, hi). A band that fits
    is shown whole (the dongle in its middle); a wider one follows the station, retuning only when it leaves the view."""
    lo, hi = view
    reach = WIDE_EDGE * rate

    def fits(c):
        return WIDE_GUARD <= abs(freq - c) <= reach
    if hi - lo <= 2 * reach - 2 * WIDE_GUARD:
        c = (lo + hi) // 2 // 1000 * 1000
        return c if fits(c) else int(freq + 2 * WIDE_GUARD)
    if current is not None and fits(current):
        return current
    return int(freq + AM_OFFSET)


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
        self._want = {"freq": 100_000_000, "gain": None, "mode": "fm", "view": None}   # gain None = auto, else dB;
        # mode: MODES; view: None, or the band (lo, hi) to show whole (wide view, offset modes only)
        self._pre = None                                     # wide view: (rate, shift mixer, decimator to 240 ksps)
        self._dirty = True
        self._q = queue.Queue(maxsize=3)
        self._aq = queue.Queue(maxsize=10)                   # about a third of a second of radio
        self._rows = collections.deque(maxlen=max_rows)      # (center_hz, row_db)
        self._stop = threading.Event()
        self._threads = []
        self.status = "starting"
        self.tuner = ""
        self.stats = {"blocks": 0, "dropped": 0, "rows": 0, "fft_ms": 0.0, "reopens": 0, "max_abs": 0.0,
                      "audio_ms": 0.0, "audio_dropped": 0, "level_db": -120.0, "power_db": -120.0, "gate": True,
                      "clip_pct": 0.0, "adc_level": 0.0}   # adc_level: mean distance from the converter's middle,
        # 0-127, smoothed: how much of the converter's range the signal uses (auto gain aims for the middle of it)
        # audio controls (any thread may change them)
        self.volume, self.muted, self.squelch_db = 0.5, False, None
        self.recorder = None                                 # a recorder.Recorder: what is heard is also saved
        self.player = None                                   # a recorder.Player: played instead of the radio
        self.audio = audio if audio is not None else (audio_mod.AudioOut() if enable_audio else None)
        self.rates = dict({"fm": rate, "wx": WX_RATE, "ism": sensors_mod.RATE},
                          **{m: AM_RATE for m in OFFSET_MODES})                    # dongle rate per mode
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
        self.tones = tones_mod.ToneDetector() if self.wfm is not None else None   # CTCSS/DCS on narrowband FM
        self.cleaner = cleaner_mod.Cleaner()                 # noise reduction and notch for AM and SSB
        self.same = same_mod.SameDecoder() if self.wfm is not None else None      # NOAA weather alerts
        self.rds = rds_mod.RdsDecoder() if self.wfm is not None else None     # station name and text on FM
        if self.wfm is not None:
            self.wfm.rds = self.rds
        self.aprs = aprs_mod.Aprs() if self.wfm is not None else None             # APRS packets on narrowband FM
        self.sensors = sensors_mod.Sensors() if self.wfm is not None else None    # wireless sensors (rtl_433)

    @staticmethod
    def block_for(rate):
        """Bytes per read: always about 34 ms of radio."""
        n = max(BLOCK_BYTES * rate // RATE, 16384)
        return n - n % 512                       # whole USB packets: the dongle refuses anything else (error -8)

    # ---- control (any thread) ----
    def set_freq(self, hz):
        with self._lock:
            self._want["freq"] = int(hz)
            self._dirty = True

    def set_mode(self, mode, freq=None, view=KEEP):
        """Switch the demodulator (one of MODES), optionally with a new frequency in the same step, so the radio
        data that follows is always decoded with the mode it was tuned for. view: the band (lo, hi) to show whole,
        None for the normal narrow view, KEEP to leave it."""
        if mode not in MODES:
            raise ValueError("mode must be one of " + ", ".join(MODES))
        with self._lock:
            self._want["mode"] = mode
            if freq is not None:
                self._want["freq"] = int(freq)
            if view is not KEEP:
                self._want["view"] = tuple(view) if view else None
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
        if self.sensors is not None:
            self.sensors.stop()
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
        wide = w["view"] is not None and w["mode"] in OFFSET_MODES
        w["rate"] = self.rate if wide else self.rates[w["mode"]]
        w["center"] = (wide_center(w["freq"], w["view"], self.rate,
                                   self._dev_center if self._dev_rate == self.rate else None)
                       if wide else center_for(w["mode"], w["freq"]))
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
                raw = dev.read(self.block_for(rate))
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
            # share of samples at the converter's limit (0 or 255), smoothed over about half a second: a few clipped
            # samples are harmless, a steady share is overload
            b = np.frombuffer(raw, dtype=np.uint8)
            clip = float(np.count_nonzero((b == 0) | (b == 255))) * 100.0 / max(len(b), 1)
            self.stats["clip_pct"] = 0.8 * self.stats["clip_pct"] + 0.2 * clip
            lvl = float(np.mean(np.abs(b[::8].astype(np.int16) - 127)))
            self.stats["adc_level"] = 0.8 * self.stats["adc_level"] + 0.2 * lvl
            self.stats["dropped"] += offer(self._q, (center, raw, rate))
            if self.audio is not None:
                self.stats["audio_dropped"] += offer(self._aq, (center, raw, mode, freq, rate))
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

    def _wide_pre(self, rate):
        """The wide view's first stage at this rate: a shift, then a low-pass and every (rate / 240 k)-th sample. The
        station sits 30 kHz below the middle (+-8 kHz at most), so the filter has to be flat to 40 kHz and stop only
        what would fold back onto it after keeping 1 in 8: 200 kHz and up. Everything else the demodulator filters
        out itself. That allows a short filter (about 40 taps)."""
        if self._pre is None or self._pre[0] != rate:
            taps = demod.lowpass(int(3.3 * rate / 160_000) | 1, 120_000, rate)
            self._pre = (rate, demod.Mixer(rate), demod.FirDecimator(taps, rate // AM_RATE, np.complex64))
        return self._pre

    def _audio(self):
        last = None
        while not self._stop.is_set():
            try:
                center, raw, mode, freq, rate = self._aq.get(timeout=0.2)
            except queue.Empty:
                continue
            if mode == "ism":                                # wireless sensors: the raw data goes to rtl_433, and the
                if self.sensors is not None:                 # speaker gets silence (it stays open, no clicks)
                    if self.sensors.ensure(rate, freq):
                        log("rtl_433 started on", freq)
                    elif self.sensors.proc is None and last != (center, mode, freq, rate):
                        log("sensors:", self.sensors.status)
                    self.sensors.feed(raw)
                last = (center, mode, freq, rate)
                self.audio.write(bytes(2 * (len(raw) // 2 * demod.OUT_RATE // rate)))
                self.stats["level_db"], self.stats["gate"] = -120.0, False
                continue
            if self.sensors is not None and self.sensors.proc is not None:
                self.sensors.stop()                          # left the sensor band
            dm = self.demods[mode]
            wide = mode in OFFSET_MODES and rate != AM_RATE
            if (center, mode, freq, rate) != last:           # retuned / new band / new channel: the filters remember
                dm.reset()                                   # the old one, and the digital shift may have changed
                if wide:                                     # first bring the data to what a 240 ksps dongle tuned
                    pre = self._wide_pre(rate)               # AM_OFFSET above the station would give. The fast
                    want = center - freq - AM_OFFSET         # shift is rounded to whole kHz (a short table at the
                    coarse = int(round(want / 1000.0)) * 1000    # full rate); the slow one takes the rest
                    pre[1].set_shift(coarse)
                    pre[1].reset()
                    pre[2].reset()
                    dm.tune(freq + AM_OFFSET + (want - coarse), freq)
                else:
                    dm.tune(center, freq)
                if self.tones is not None and (last is None or last[1:3] != (mode, freq)):
                    self.tones.reset()                       # another channel: its tone is not this one's
                if last is None or last[1] != mode:
                    self.cleaner.reset()                     # another kind of signal: learn its noise again
                    if self.same is not None:
                        self.same.reset()
                last = (center, mode, freq, rate)
            t0 = time.perf_counter()
            iq = spectrum.iq_from_bytes(raw)
            if wide:
                iq = self._pre[2].process(self._pre[1].process(iq))
            a = dm.process(iq)
            if len(a) == 0:
                continue
            gate = self.squelch_db is None or dm.power_db >= self.squelch_db
            vol = 0.0 if self.muted else self.volume
            if self.tones is not None and mode in TONE_MODES:
                self.tones.feed(a)
            if self.same is not None and mode == "wx":
                self.same.feed(a)
            if self.aprs is not None and mode == "nfm":     # APRS anywhere on narrowband FM (144.390 MHz above all)
                self.aprs.feed(a)
            if mode in CLEAN_MODES:
                a = self.cleaner.process(a)
            rec = self.recorder
            if rec is not None and rec.active:               # saved at a fixed level, whatever the volume
                rec.write(demod.to_pcm16(a, REC_LEVEL, gate))
            pl = self.player
            played = pl.read(len(a)) if pl is not None else None
            if played is not None:                           # a recording plays instead of the radio, at the volume
                p = np.frombuffer(played, dtype="<i2").astype(np.float32) * (vol / REC_LEVEL)
                self.audio.write(np.clip(p, -32767, 32767).astype("<i2").tobytes())
            else:
                if pl is not None:
                    self.player = None                       # finished
                self.audio.write(demod.to_pcm16(a, vol, gate))
            st = self.stats
            st["audio_ms"] = 0.9 * st["audio_ms"] + 0.1 * (time.perf_counter() - t0) * 1000
            peak = float(np.abs(a).max()) * vol if gate else 0.0
            st["level_db"] = 20.0 * math.log10(peak + 1e-6)
            st["power_db"], st["gate"] = dm.power_db, gate
        log("audio stopped")
