"""APRS on 144.390 MHz: the position reports, weather and short messages hams, trackers and weather stations send.
Fed the narrowband FM audio (48 kHz).

AFSK 1200 (Bell 202: 1200 Hz and 2200 Hz): each tone's strength over one bit, the difference brought to 12 kHz
(10 samples a bit); a software clock that locks onto the tone changes picks the middle of each bit; NRZI (no change =
1); HDLC frames between 0x7E flags, stuffed zeros removed, checked with their CRC; AX.25 addresses; then the APRS
formats: plain and compressed positions, Mic-E (most radios and trackers), objects, status, messages, weather."""
import os
import re
import time

import numpy as np

IN_RATE = 48_000
BAUD = 1200
MARK, SPACE = 1200.0, 2200.0
DEC = 4
RATE = IN_RATE // DEC                  # 12 kHz: 10 samples a bit
STEP = BAUD / RATE
BLOCK = IN_RATE // 20                  # 50 ms
MIN_BYTES = 18                        # 7 + 7 address bytes, control, PID, FCS
MAX_BYTES = 330


def crc_x25(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


# ---- sending side (used by the tests) ----
def ax25_frame(src, dest, path, info):
    def addr(call, last):
        name, _, ssid = call.partition("-")
        b = bytes((ord(c) << 1) for c in name.ljust(6)[:6])
        return b + bytes([0x60 | ((int(ssid or 0) & 15) << 1) | (1 if last else 0)])
    calls = [dest, src] + list(path)
    body = b"".join(addr(c, i == len(calls) - 1) for i, c in enumerate(calls)) + b"\x03\xf0" + info.encode("latin-1")
    fcs = crc_x25(body)
    return body + bytes([fcs & 0xFF, fcs >> 8])


def afsk(frame, rate=IN_RATE, flags=30, baud=BAUD):
    """A frame as the tones a radio sends: flags, the frame with stuffing, flags; NRZI; continuous-phase AFSK."""
    bits = []
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    bits += flag * flags
    ones = 0
    for byte in frame:
        for i in range(8):
            b = (byte >> i) & 1
            bits.append(b)
            ones = ones + 1 if b else 0
            if ones == 5:
                bits.append(0)
                ones = 0
    bits += flag * 3
    level, tones = 1, []
    for b in bits:
        if b == 0:
            level ^= 1
        tones.append(level)
    n = int(len(tones) * rate / baud)
    k = np.minimum((np.arange(n) * baud / rate).astype(int), len(tones) - 1)
    f = np.where(np.array(tones)[k] == 1, MARK, SPACE)
    return np.sin(2 * np.pi * np.cumsum(f) / rate).astype(np.float32)


# ---- receiving side ----
class Demod:
    """Audio in, frames (bytes, CRC good) out through the callback."""

    def __init__(self, on_frame):
        self.on_frame = on_frame
        t = np.arange(IN_RATE) / IN_RATE
        self.lo_m = np.exp(-2j * np.pi * MARK * t).astype(np.complex64)
        self.lo_s = np.exp(-2j * np.pi * SPACE * t).astype(np.complex64)
        self.box = IN_RATE // BAUD                     # 40 samples: one bit
        self.reset()

    def reset(self):
        self.pos = 0
        self.tail_m = np.zeros(0, dtype=np.complex64)
        self.tail_s = np.zeros(0, dtype=np.complex64)
        self.rest = np.zeros(0, dtype=np.float32)
        self.inbuf = np.zeros(0, dtype=np.float32)
        self.peak_m = self.peak_s = 1e-3               # each tone's level when it is on: radios send them unequal
        self.prev = 0.0
        self.phase = 0.0
        self.last = 0
        self.ones = 0
        self.bits = []

    def feed(self, audio):
        """Taken in pieces of BLOCK samples (50 ms, 60 bits): long enough that both tones are in every piece of a
        packet (a tone change comes at least every 7 bits), so each tone's level is measured on its own."""
        self.inbuf = np.concatenate([self.inbuf, audio.astype(np.float32, copy=False)])
        while len(self.inbuf) >= BLOCK:
            self._block(self.inbuf[:BLOCK])
            self.inbuf = self.inbuf[BLOCK:]

    def _block(self, a):
        n = len(a)
        idx = (self.pos + np.arange(n)) % IN_RATE
        self.pos = (self.pos + n) % IN_RATE
        m = np.concatenate([self.tail_m, a * self.lo_m[idx]])
        s = np.concatenate([self.tail_s, a * self.lo_s[idx]])
        b = self.box
        if len(m) < b:
            self.tail_m, self.tail_s = m, s
            return
        cm = np.concatenate([[0], np.cumsum(m)])
        cs = np.concatenate([[0], np.cumsum(s)])
        em = np.abs(cm[b:] - cm[:-b])
        es = np.abs(cs[b:] - cs[:-b])
        self.tail_m, self.tail_s = m[-(b - 1):], s[-(b - 1):]
        # each tone's "on" level: near the top of this block, smoothed with the last blocks
        self.peak_m = 0.5 * self.peak_m + 0.5 * float(np.percentile(em, 95))
        self.peak_s = 0.5 * self.peak_s + 0.5 * float(np.percentile(es, 95))
        d = em / (self.peak_m + 1e-9) - es / (self.peak_s + 1e-9)
        d = np.concatenate([self.rest, d.astype(np.float32)])
        kk = len(d) // DEC * DEC
        self.rest = d[kk:]
        self._clock(d[:kk:DEC].tolist())

    def _clock(self, d):
        prev, phase = self.prev, self.phase
        for v in d:
            if (v > 0) != (prev > 0):                  # a tone change: that is a bit edge (phase 0)
                phase -= 0.4 * (phase if phase < 0.5 else phase - 1.0)
            was = phase
            phase += STEP
            if was < 0.5 <= phase:                     # the middle of a bit
                s = 1 if v > 0 else 0
                self._bit(1 if s == self.last else 0)
                self.last = s
            if phase >= 1.0:
                phase -= 1.0
            prev = v
        self.prev, self.phase = prev, phase

    def _bit(self, b):
        if b:
            self.ones += 1
            self.bits.append(1)
            if self.ones > 6:                          # not a frame: wait for the next flag
                self.bits = []
            return
        if self.ones == 5:                             # a stuffed zero
            self.ones = 0
            return
        if self.ones == 6:                             # a flag ends what came before it
            data = self.bits[:-7]
            self.bits, self.ones = [], 0
            if len(data) % 8 == 0 and MIN_BYTES * 8 <= len(data) <= MAX_BYTES * 8:
                arr = np.packbits(np.array(data, dtype=np.uint8).reshape(-1, 8), axis=1, bitorder="little")
                frame = arr.ravel().tobytes()
                if crc_x25(frame[:-2]) == frame[-2] | (frame[-1] << 8):
                    self.on_frame(frame[:-2])
            return
        self.ones = 0
        self.bits.append(0)
        if len(self.bits) > MAX_BYTES * 8 + 16:
            self.bits = []


def parse_ax25(frame):
    """(source, destination, path, info) from a frame without its FCS, or None."""
    calls, i = [], 0
    while i + 7 <= len(frame):
        a = frame[i:i + 7]
        name = "".join(chr(c >> 1) for c in a[:6]).strip()
        ssid = (a[6] >> 1) & 15
        call = name + ("-%d" % ssid if ssid else "")
        if a[6] & 0x80 and len(calls) >= 2:
            call += "*"                                # a digipeater that has repeated it
        calls.append(call)
        i += 7
        if a[6] & 1:
            break
    if len(calls) < 2 or i + 2 > len(frame) or frame[i] != 0x03 or frame[i + 1] != 0xF0:
        return None
    if not all(re.match(r"^[A-Z0-9]{1,6}(-\d{1,2})?\*?$", c) for c in calls):
        return None
    return calls[1], calls[0], calls[2:], frame[i + 2:].decode("latin-1")


# ---- APRS ----
SYMBOLS = {"/>": "car", "/k": "truck", "/u": "truck", "/v": "van", "/j": "jeep", "/<": "motorcycle", "/b": "bicycle",
           "/[": "walker", "/-": "house", "/_": "weather", "\\_": "weather", "/#": "digipeater", "\\#": "digipeater",
           "/&": "gateway", "\\&": "gateway", "/r": "repeater", "/'": "plane", "/^": "plane", "/s": "boat",
           "/Y": "sailboat", "/R": "RV", "/a": "ambulance", "/f": "fire truck", "/U": "bus", "/O": "balloon",
           "/=": "train", "/y": "house (yagi)", "/n": "node", "/o": "EOC", "/l": "laptop", "/$": "phone"}
POS = re.compile(r"(\d{2})([\d ]{2}\.[\d ]{2})([NS])(.)(\d{3})([\d ]{2}\.[\d ]{2})([EW])(.)")


def _b91(s):
    v = 0
    for c in s:
        v = v * 91 + (ord(c) - 33)
    return v


def _num(s):
    return float(s.replace(" ", "0"))


def _weather(text):
    """Weather fields from an APRS weather report: wind direction/speed, gust, temperature, rain, humidity, pressure."""
    w = {}
    m = re.match(r"^(\d{3}|\.{3})/(\d{3}|\.{3})", text)
    if m and m.group(1)[0] != ".":
        w["wind_dir"], w["wind_mph"] = int(m.group(1)), int(m.group(2)) if m.group(2)[0] != "." else None
    for key, pat in (("gust_mph", r"g(\d{3})"), ("temp_f", r"t(-?\d{2,3})"), ("rain_1h", r"r(\d{3})"),
                     ("humidity", r"h(\d{2})"), ("pressure", r"b(\d{5})")):
        mm = re.search(pat, text)
        if mm:
            w[key] = int(mm.group(1))
    if "humidity" in w and w["humidity"] == 0:
        w["humidity"] = 100
    if "pressure" in w:
        w["pressure"] = w["pressure"] / 10.0                      # mbar
    return w if ("temp_f" in w or "wind_mph" in w) else {}


def _position(body):
    """Plain or compressed position at the start of body: (lat, lon, symbol, rest) or None."""
    m = POS.match(body)
    if m:
        lat = int(m.group(1)) + _num(m.group(2)) / 60.0
        lon = int(m.group(5)) + _num(m.group(6)) / 60.0
        lat = -lat if m.group(3) == "S" else lat
        lon = -lon if m.group(7) == "W" else lon
        return lat, lon, m.group(4) + m.group(8), body[m.end():]
    if len(body) >= 13 and (body[0] in "/\\" or body[0].isalpha()) and all(33 <= ord(c) <= 124 for c in body[1:9]):
        lat = 90.0 - _b91(body[1:5]) / 380926.0
        lon = -180.0 + _b91(body[5:9]) / 190463.0
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon, body[0] + body[9], body[13:]
    return None


def _mic_e(dest, info):
    d = dest.split("-")[0].ljust(6)[:6]
    digits = []
    for c in d:
        if c.isdigit():
            digits.append(int(c))
        elif "A" <= c <= "J":
            digits.append(ord(c) - ord("A"))
        elif "P" <= c <= "Y":
            digits.append(ord(c) - ord("P"))
        elif c in "KLZ ":
            digits.append(0)
        else:
            return None
    lat = digits[0] * 10 + digits[1] + (digits[2] * 10 + digits[3] + (digits[4] * 10 + digits[5]) / 100.0) / 60.0
    north = "P" <= d[3] <= "Z"
    lon_off = 100 if "P" <= d[4] <= "Z" else 0
    west = "P" <= d[5] <= "Z"
    if len(info) < 9:
        return None
    deg = ord(info[1]) - 28 + lon_off
    if 180 <= deg <= 189:
        deg -= 80
    elif 190 <= deg <= 199:
        deg -= 190
    mins = ord(info[2]) - 28
    if mins >= 60:
        mins -= 60
    hund = ord(info[3]) - 28
    lon = deg + (mins + hund / 100.0) / 60.0
    sp = (ord(info[4]) - 28) * 10 + (ord(info[5]) - 28) // 10
    if sp >= 800:
        sp -= 800
    comment = info[9:]
    comment = re.sub(r"^[`'].*?\}|^.{3}\}", "", comment) if "}" in comment[:5] else comment
    if not (0 <= lat <= 90 and 0 <= lon <= 180):
        return None
    return {"lat": lat if north else -lat, "lon": -lon if west else lon, "symbol": info[8] + info[7],
            "speed_mph": round(sp * 1.15078), "comment": comment.strip(" \r\n")}


def parse(src, dest, path, info, now=None):
    """One APRS packet as a dict: who (call or object name), kind, lat/lon (or None), symbol, comment, weather, text."""
    now = time.time() if now is None else now
    out = {"who": src, "from": src, "time": now, "lat": None, "lon": None, "symbol": "", "comment": "", "wx": {},
           "text": "", "kind": "other", "raw": "%s>%s%s:%s" % (src, dest, "".join("," + p for p in path), info)}
    if not info:
        return out
    t, body = info[0], info[1:]
    if t in "!=/@":
        if t in "/@":
            body = body[7:]
        p = _position(body)
        if p:
            out["lat"], out["lon"], out["symbol"], rest = p
            out["kind"] = "position"
            if out["symbol"][1:] == "_":
                out["wx"] = _weather(rest)
                out["kind"] = "weather"
            out["comment"] = rest.strip(" \r\n")[:60]
    elif t in "`'" or t == "\x1c" or t == "\x1d":
        p = _mic_e(dest, info)
        if p:
            out.update(p)
            out["kind"] = "position"
            out["comment"] = out["comment"][:60]
    elif t == ";" and len(body) >= 17:
        out["who"] = body[:9].strip()
        out["kind"] = "object"
        p = _position(body[17:])
        if p:
            out["lat"], out["lon"], out["symbol"], rest = p
            out["comment"] = rest.strip(" \r\n")[:60]
            if out["symbol"][1:] == "_":
                out["wx"] = _weather(rest)
    elif t == "_":
        out["wx"] = _weather(body[8:].replace("c", "", 1).replace("s", "/", 1))
        out["kind"] = "weather"
    elif t == ">":
        out["kind"], out["comment"] = "status", body.strip(" \r\n")[:60]
    elif t == ":" and len(body) >= 10 and body[9] == ":":
        out["kind"], out["text"] = "message", "to %s: %s" % (body[:9].strip(), body[10:].strip(" \r\n")[:60])
    elif t == "T":
        out["kind"] = "telemetry"
    return out


def describe(sym):
    return SYMBOLS.get(sym, "")


LOG_MAX = 2_000_000


def append_log(path, line):
    """One line onto a log file; past LOG_MAX bytes the file becomes path.1 (the one before goes) and a new one starts."""
    try:
        if os.path.getsize(path) > LOG_MAX:
            os.replace(path, path + ".1")
    except OSError:
        pass
    try:
        with open(path, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


class Aprs:
    """Audio in; a table of the stations heard, newest first, and every packet to a log file."""

    def __init__(self, log_path=None, keep=200):
        self.log_path = log_path
        self.keep = keep
        self.stations = {}                             # who -> latest dict (with "count")
        self.packets = 0
        self.demod = Demod(self._frame)

    def reset(self):
        self.demod.reset()

    def feed(self, audio):
        self.demod.feed(audio)

    def _frame(self, frame):
        a = parse_ax25(frame)
        if a is None:
            return
        p = parse(*a)
        self.packets += 1
        old = self.stations.get(p["who"])
        if old is not None:
            p["count"] = old.get("count", 1) + 1
            if p["lat"] is None and old.get("lat") is not None:       # a status after a position: keep the position
                p["lat"], p["lon"], p["symbol"] = old["lat"], old["lon"], old["symbol"]
            if not p["wx"] and old.get("wx"):
                p["wx"] = old["wx"]
        else:
            p["count"] = 1
        self.stations[p["who"]] = p
        if len(self.stations) > self.keep:
            oldest = min(self.stations, key=lambda k: self.stations[k]["time"])
            del self.stations[oldest]
        if self.log_path:
            append_log(self.log_path, "%d %s" % (p["time"], p["raw"].replace("\n", " ").replace("\r", "")))

    def newest(self, n=12):
        return sorted(self.stations.values(), key=lambda p: -p["time"])[:n]
