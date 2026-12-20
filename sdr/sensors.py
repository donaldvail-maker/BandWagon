"""Wireless sensors on 315, 433.92 and 915 MHz (weather stations, thermometers, tyre pressure, doorbells, remotes),
decoded by rtl_433. BandWagon keeps the dongle: the raw radio data it reads is piped into rtl_433 (it reads the same
8-bit format the dongle gives), and rtl_433's JSON lines come back as a table of the devices heard."""
import json
import queue
import shutil
import subprocess
import threading
import time

import aprs                        # its append_log: the same capped log file

RATE = 250_000                     # what rtl_433 is made for
EXE = "rtl_433"
SKIP = {"time", "model", "id", "channel", "mic", "protocol", "rssi", "snr", "noise", "mod", "freq", "freq1", "freq2",
        "subtype", "battery_ok", "sequence_num", "message_type", "flags", "raw", "checksum"}


def _f(c):
    return c * 9.0 / 5.0 + 32.0


def readings(d):
    """The useful values of one rtl_433 message, as short text: temperature in F (C), humidity, wind, rain,
    pressure, then whatever else it sent (button, state, code ...), and "battery low" when it says so."""
    out = []
    if "temperature_F" in d:
        out.append("%.1f F" % d["temperature_F"])
    elif "temperature_C" in d:
        out.append("%.1f F (%.1f C)" % (_f(d["temperature_C"]), d["temperature_C"]))
    if "humidity" in d:
        out.append("%d %%" % d["humidity"])
    for k, mul in (("wind_avg_mi_h", 1.0), ("wind_avg_km_h", 0.621371), ("wind_avg_m_s", 2.23694)):
        if k in d:
            out.append("wind %.0f mph" % (d[k] * mul) + (" %d deg" % d["wind_dir_deg"] if "wind_dir_deg" in d else ""))
            break
    for k, mul in (("wind_max_mi_h", 1.0), ("wind_max_km_h", 0.621371), ("wind_max_m_s", 2.23694)):
        if k in d:
            out.append("gust %.0f" % (d[k] * mul))
            break
    if "rain_in" in d:
        out.append("rain %.2f in" % d["rain_in"])
    elif "rain_mm" in d:
        out.append("rain %.2f in" % (d["rain_mm"] / 25.4))
    if "pressure_PSI" in d:
        out.append("%.1f psi" % d["pressure_PSI"])
    elif "pressure_kPa" in d:
        out.append("%.1f psi" % (d["pressure_kPa"] * 0.145038))
    elif "pressure_hPa" in d:
        out.append("%.0f hPa" % d["pressure_hPa"])
    used = {"temperature_F", "temperature_C", "humidity", "wind_dir_deg", "rain_in", "rain_mm", "pressure_PSI",
            "pressure_kPa", "pressure_hPa", "wind_avg_mi_h", "wind_avg_km_h", "wind_avg_m_s", "wind_max_mi_h",
            "wind_max_km_h", "wind_max_m_s"}
    for k, v in d.items():
        if k in SKIP or k in used or isinstance(v, (dict, list)):
            continue
        out.append("%s %s" % (k.replace("_", " "), v))
    if d.get("battery_ok") == 0:
        out.append("battery low")
    return "   ".join(out)


def key_of(d):
    return "%s|%s|%s" % (d.get("model", "?"), d.get("id", ""), d.get("channel", ""))


class Sensors:
    """Start it on a frequency, feed it the dongle's raw bytes; devices fills with what is heard."""

    def __init__(self, log_path=None, exe=EXE, keep=100):
        self.log_path = log_path
        self.exe = exe
        self.keep = keep
        self.devices = {}                       # key -> {"model", "id", "channel", "time", "count", "text", "freq", "rssi"}
        self.messages = 0
        self.proc = None
        self.freq = None
        self.rate = None
        self.q = queue.Queue(maxsize=30)        # about a second of radio
        self.dropped = 0
        self.status = "off"
        self._lock = threading.Lock()

    def available(self):
        return shutil.which(self.exe) is not None

    def ensure(self, rate, freq):
        """Running for this rate and frequency (rtl_433 picks its detectors by frequency: above 800 MHz it expects the
        FSK sensors used there). Returns True when it (re)started rtl_433."""
        if self.proc is not None and self.proc.poll() is None and (rate, freq) == (self.rate, self.freq):
            return False
        self.stop()
        if not self.available():
            self.status = "rtl_433 is not installed"
            return False
        self.rate, self.freq = rate, freq
        self.q = queue.Queue(maxsize=30)
        self.proc = subprocess.Popen([self.exe, "-r", "cu8:-", "-s", str(rate), "-f", str(freq), "-F", "json",
                                      "-M", "level", "-M", "protocol"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.status = "listening"
        threading.Thread(target=self._writer, args=(self.proc, self.q), daemon=True).start()
        threading.Thread(target=self._reader, args=(self.proc, freq), daemon=True).start()
        return True

    def feed(self, raw):
        if self.proc is None:
            return
        try:
            self.q.put_nowait(raw)
        except queue.Full:                      # rtl_433 is behind: the oldest block goes
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(raw)
            except queue.Full:
                pass

    def stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            self.q.put_nowait(None)             # the writer closes rtl_433's input: it finishes and exits
        except queue.Full:
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
        self.status = "off"

    @staticmethod
    def _writer(p, q):
        try:
            while True:
                raw = q.get()
                if raw is None:
                    break
                p.stdin.write(raw)
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            p.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _reader(self, p, freq):
        for line in p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and "model" in d:
                self.add(d, freq)

    def add(self, d, freq=None, now=None):
        now = time.time() if now is None else now
        k = key_of(d)
        with self._lock:
            old = self.devices.get(k)
            self.devices[k] = {"model": str(d.get("model")), "id": d.get("id", ""), "channel": d.get("channel", ""),
                               "time": now, "count": (old["count"] + 1) if old else 1, "text": readings(d),
                               "freq": freq or self.freq, "rssi": d.get("rssi")}
            self.messages += 1
            if len(self.devices) > self.keep:
                del self.devices[min(self.devices, key=lambda x: self.devices[x]["time"])]
        if self.log_path:
            aprs.append_log(self.log_path, "%d %s" % (now, json.dumps(d, separators=(",", ":"))))

    def newest(self, n=12):
        with self._lock:
            return sorted(self.devices.values(), key=lambda v: -v["time"])[:n]
