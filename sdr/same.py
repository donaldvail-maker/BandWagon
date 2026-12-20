"""NOAA Weather Radio alerts (SAME): before every alert, test and all-clear, the station sends a short digital header
three times: what it is (Tornado Warning, Required Weekly Test...), who sent it, the counties (FIPS codes), how long it
lasts and when it was issued. After the spoken message, "NNNN" three times ends it.

Fed the weather channel's audio (48 kHz). AFSK at 520.83 bit/s: 2083.3 Hz is a 1, 1562.5 Hz a 0; 8-bit bytes, first bit
first, after 16 bytes of 0xAB. Each bit's tone is measured over one bit time; the last 5 s are kept at 6 kHz and looked
at every second, at 12 bit phases, for "ZCZC-" or "NNNN"; a header is believed when it reads as a whole valid one."""
import re
import time

import numpy as np

IN_RATE = 48_000
BAUD = 3125 / 6.0                      # 520.83 bit/s
MARK, SPACE = 2083.333, 1562.5
DEC = 8                                # 6 kHz after the bit filter
RATE = IN_RATE // DEC
SPB = RATE / BAUD                      # 11.52 samples a bit
KEEP_S = 5.0
EVERY_S = 1.0
HEADER = re.compile(r"ZCZC-([A-Z]{3})-([A-Z?]{3})-(\d{6}(?:-\d{6}){0,30})\+(\d{4})-(\d{7})-([^-]{1,8})-")
EVENTS = {
    "ADR": "Administrative Message", "AVA": "Avalanche Watch", "AVW": "Avalanche Warning",
    "BZW": "Blizzard Warning", "CAE": "Child Abduction Emergency", "CDW": "Civil Danger Warning",
    "CEM": "Civil Emergency Message", "CFA": "Coastal Flood Watch", "CFW": "Coastal Flood Warning",
    "DMO": "Practice/Demo Warning", "DSW": "Dust Storm Warning", "EAN": "Emergency Action Notification",
    "EQW": "Earthquake Warning", "EVI": "Evacuation Immediate", "EWW": "Extreme Wind Warning",
    "FFA": "Flash Flood Watch", "FFS": "Flash Flood Statement", "FFW": "Flash Flood Warning",
    "FLA": "Flood Watch", "FLS": "Flood Statement", "FLW": "Flood Warning", "FRW": "Fire Warning",
    "HLS": "Hurricane Statement", "HMW": "Hazardous Materials Warning", "HUA": "Hurricane Watch",
    "HUW": "Hurricane Warning", "HWA": "High Wind Watch", "HWW": "High Wind Warning",
    "LAE": "Local Area Emergency", "LEW": "Law Enforcement Warning", "NMN": "Network Message Notification",
    "NPT": "National Periodic Test", "NUW": "Nuclear Power Plant Warning", "RHW": "Radiological Hazard Warning",
    "RMT": "Required Monthly Test", "RWT": "Required Weekly Test", "SMW": "Special Marine Warning",
    "SPS": "Special Weather Statement", "SPW": "Shelter in Place Warning", "SQW": "Snow Squall Warning",
    "SSA": "Storm Surge Watch", "SSW": "Storm Surge Warning", "SVA": "Severe Thunderstorm Watch",
    "SVR": "Severe Thunderstorm Warning", "SVS": "Severe Weather Statement", "TOA": "Tornado Watch",
    "TOE": "911 Telephone Outage Emergency", "TOR": "Tornado Warning", "TRA": "Tropical Storm Watch",
    "TRW": "Tropical Storm Warning", "TSA": "Tsunami Watch", "TSW": "Tsunami Warning",
    "VOW": "Volcano Warning", "WSA": "Winter Storm Watch", "WSW": "Winter Storm Warning",
}
ORGS = {"WXR": "National Weather Service", "EAS": "Broadcast station", "CIV": "Civil authorities",
        "PEP": "Primary Entry Point"}
TESTS = ("RWT", "RMT", "NPT", "DMO")


def describe(header):
    """A parsed header as a dict, or None if it is not a valid one."""
    m = HEADER.match(header)
    if not m:
        return None
    org, ev, areas, dur, issued, sender = m.groups()
    areas = areas.split("-")
    return {"header": m.group(0), "org": org, "org_name": ORGS.get(org, org), "event": ev,
            "event_name": EVENTS.get(ev, ev), "areas": areas, "hours": int(dur[:2]), "minutes": int(dur[2:]),
            "day": int(issued[:3]), "hhmm": issued[3:], "sender": sender.strip(), "test": ev in TESTS,
            "warning": "Warning" in EVENTS.get(ev, "") or ev in ("EAN", "EVI", "CEM", "CAE", "LAE", "TOE"),
            "received": time.time()}


def afsk(text, rate=IN_RATE, preamble=16, phase=0.0):
    """The tones a station sends for text (used by the tests)."""
    data = bytes([0xAB] * preamble) + text.encode("ascii")
    bits = [(b >> i) & 1 for b in data for i in range(8)]
    n = int(len(bits) * rate / BAUD)
    t = np.arange(n)
    k = np.minimum((t * BAUD / rate).astype(int), len(bits) - 1)
    f = np.where(np.array(bits)[k] == 1, MARK, SPACE)
    return np.sin(2 * np.pi * np.cumsum(f) / rate + phase).astype(np.float32)


class SameDecoder:
    def __init__(self):
        t = np.arange(IN_RATE) / IN_RATE
        self.lo_m = np.exp(-2j * np.pi * MARK * t).astype(np.complex64)     # one second of each tone, reused
        self.lo_s = np.exp(-2j * np.pi * SPACE * t).astype(np.complex64)
        self.box = int(round(IN_RATE / BAUD))                              # 92 samples: one bit
        self.alerts = []                                                   # newest first
        self.ended = 0.0                                                   # when the last "NNNN" came
        self.reset()

    def reset(self):
        self.pos = 0                                                       # place in the one-second tables
        self.tail_m = np.zeros(0, dtype=np.complex64)
        self.tail_s = np.zeros(0, dtype=np.complex64)
        self.rest = np.zeros(0, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)
        self.since = 0
        self.seen = {}                                                     # header -> when, so 3 copies = 1 alert

    def feed(self, audio):
        a = audio.astype(np.float32, copy=False)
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
        d = (em - es) / (em + es + 1e-9)                                   # +1 mark, -1 space, ~0 nothing
        d = np.concatenate([self.rest, d])
        k = len(d) // DEC * DEC
        self.rest = d[k:]
        self.buf = np.concatenate([self.buf, d[:k:DEC]])[-int(KEEP_S * RATE):]
        self.since += k // DEC
        if self.since >= EVERY_S * RATE and len(self.buf) > 2 * RATE:
            self.since = 0
            self._look()

    def _look(self):
        x = self.buf
        now = time.time()
        for k in [k for k, t in self.seen.items() if now - t > 180]:
            del self.seen[k]
        found = set()
        for ph in np.arange(0, SPB, 1.0):
            at = np.arange(ph, len(x) - 1, SPB)
            bits = (np.interp(at, np.arange(len(x)), x) > 0).astype(np.uint8)
            for off in range(8):
                bb = bits[off:]
                bb = bb[:len(bb) // 8 * 8]
                data = np.packbits(bb.reshape(-1, 8), axis=1, bitorder="little").ravel().tobytes()
                for mark in (b"ZCZC-", b"NNNN"):
                    i = data.find(mark)
                    while i >= 0:
                        found.add(data[i:i + 260] if mark == b"ZCZC-" else b"NNNN")
                        i = data.find(mark, i + 1)
        for raw in found:
            if raw == b"NNNN":
                if now - self.ended > 60:
                    self.ended = now
                continue
            txt = raw.decode("ascii", "replace")
            info = describe(txt)
            if info is None or info["header"] in self.seen:
                continue
            self.seen[info["header"]] = now
            self.alerts.insert(0, info)
            del self.alerts[20:]

    @property
    def latest(self):
        return self.alerts[0] if self.alerts else None
