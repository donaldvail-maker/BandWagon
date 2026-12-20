"""A simulated RTL-SDR for testing and demos without hardware (SDR_SIMULATE=1). Tuned below 30 MHz it plays an AM
band as the app sees it (tuned 30 kHz above the station): the station (1 kHz and 440 Hz tones), a neighbour 10 kHz up
(600 Hz), an unmodulated carrier 50 kHz down, and the dongle's strong DC spike at the center. Tuned to the weather
band (162.0 to 163.0 MHz) it plays what the app sees there: two narrowband-FM channels, WX3 (162.450 MHz: 1 kHz and
440 Hz tones) and a weaker WX7 (162.550 MHz: 600 Hz), the rest empty, and the DC spike. Tuned anywhere else it plays
one broadcast-FM station (1 kHz and 440 Hz tones). Everything loops once a second with whole
cycles of every tone, so the loop is seamless, and each signal is built once per tuning, so reading it costs almost
nothing and does not distort CPU measurements."""
import time

import numpy as np


def kind_of(freq):
    """Which simulated scene a center frequency belongs to."""
    if freq < 30_000_000:
        return "am"
    if 162_000_000 <= freq <= 163_000_000:
        return "wx"
    if 462_000_000 <= freq <= 468_000_000:
        return "gmrs"
    if 144_000_000 <= freq <= 148_000_000:
        return "aprs"
    if any(abs(freq - f) < 1_000_000 for f in SENSOR_FREQS):
        return "ism"
    return "fm"


GMRS_CH1 = 462_562_500            # simulated two-way radio: voice (1 kHz) with a 100.0 Hz CTCSS tone
APRS_FREQ = 144_390_000           # simulated APRS station: one position report a second
SENSOR_FREQS = (315_000_000, 433_920_000, 915_000_000)   # simulated thermometer: one reading a second


def aprs_frame():
    import aprs
    return aprs.ax25_frame("N0CALL-9", "APRS", ["WIDE1-1"], "!4903.50N/07201.75W>Simulated tracker")


def nexus_bits(ident=0x5A, channel=1, temp_c=21.5, humidity=48):
    """A Nexus-type outdoor thermometer's 36 bits (a common 433 MHz sensor): id, battery, channel, temperature in
    tenths of a degree C, 0xF, humidity."""
    t = int(round(temp_c * 10)) & 0xFFF
    b = [ident, 0x80 | ((channel - 1) << 4) | (t >> 8), t & 0xFF, 0xF0 | (humidity >> 4), (humidity & 0xF) << 4]
    return [(b[i // 8] >> (7 - i % 8)) & 1 for i in range(36)]


def ook_ppm(bits, rate, rows=8):
    """On/off keying the way those sensors send: a 500 us pulse, then a 1 ms (0) or 2 ms (1) gap; the 36 bits
    repeated, 4 ms apart. Returns the on/off envelope (0 or 1) at rate."""
    us = rate / 1e6
    out = []
    for _ in range(rows):
        for b in bits:
            out += [1] * int(500 * us) + [0] * int((2000 if b else 1000) * us)
        out += [1] * int(500 * us) + [0] * int(4000 * us)
    return np.array(out, dtype=np.float64)


class SimDevice:
    tuner = "SIM"

    def __init__(self, realtime=True):
        self.realtime = realtime
        self.rate = 1_920_000
        self.freq = 100_000_000
        self.buf = b""
        self.pos = 0
        self.t0 = None
        self.sent = 0

    def _build(self):
        n = self.rate                                           # exactly one second
        t = np.arange(n) / self.rate
        rs = np.random.RandomState(7)
        noise = 0.01 * (rs.randn(n) + 1j * rs.randn(n))
        kind = kind_of(self.freq)
        if kind == "wx":                                        # weather band, center at 162.4875 MHz
            def nbfm(off, tones, amp):                          # tones: (hz, deviation in hz); a whole second loops
                ph = 2 * np.pi * off * t - sum(dev / f * np.cos(2 * np.pi * f * t) for f, dev in tones)
                return amp * np.exp(1j * ph)
            z = (nbfm(-37_500.0, [(1000.0, 2400.0), (440.0, 1200.0)], 0.30)      # WX3
                 + nbfm(62_500.0, [(600.0, 3000.0)], 0.10)                       # WX7, weaker
                 + 0.25 + noise)                                                 # the dongle's DC offset
        elif kind == "gmrs":                                    # GMRS channel 1, wherever the dongle is tuned
            off = float(GMRS_CH1 - self.freq)
            if abs(off) < self.rate / 2:
                ph = 2 * np.pi * off * t + 2 * np.pi * 2500.0 / 1000.0 * np.sin(2 * np.pi * 1000.0 * t) \
                    + 2 * np.pi * 500.0 / 100.0 * np.sin(2 * np.pi * 100.0 * t)
                z = 0.3 * np.exp(1j * ph) + noise
            else:
                z = noise
        elif kind == "aprs":                                    # 2 m: an APRS packet at the start of every second
            import aprs
            off = float(APRS_FREQ - self.freq)
            z = noise
            if abs(off) < self.rate / 2:
                a = aprs.afsk(aprs_frame(), rate=self.rate, flags=40)
                ph = 2 * np.pi * off * t
                ph[:len(a)] += 2 * np.pi * 3000.0 * np.cumsum(a) / self.rate       # 3 kHz deviation
                on = np.zeros(n)
                on[:len(a) + self.rate // 20] = 1.0                                  # the carrier only while sending
                z = 0.3 * on * np.exp(1j * ph) + noise
        elif kind == "ism":                                     # a thermometer 40 kHz above the nearest sensor channel
            near = min(SENSOR_FREQS, key=lambda f: abs(f - self.freq))
            off = float(near + 40_000 - self.freq)
            env = np.zeros(n)
            e = ook_ppm(nexus_bits(), self.rate)[:n]
            env[:len(e)] = e
            z = 0.4 * env * np.exp(2j * np.pi * off * t) + noise
        elif kind == "am":                                      # AM band
            def am(off, tones, amp):
                env = 1.0 + sum(m * np.sin(2 * np.pi * f * t) for f, m in tones)
                return amp * env * np.exp(2j * np.pi * off * t)
            # the dongle is tuned 30 kHz above the tuned station, so that station sits at -30 kHz; the dongle's own
            # DC spike (much stronger than a weak station) sits at the center
            s = -30_000.0
            z = (am(s, [(1000.0, 0.4), (440.0, 0.2)], 0.25) + am(s + 10_000.0, [(600.0, 0.5)], 0.20)
                 + am(s - 50_000.0, [], 0.15) + 0.3 + noise)
        else:                                                   # broadcast FM
            msg = 0.45 * np.sin(2 * np.pi * 1000.0 * t) + 0.25 * np.sin(2 * np.pi * 440.0 * t)
            z = 0.5 * np.exp(2j * np.pi * 75_000.0 * np.cumsum(msg) / self.rate) + noise
        out = np.empty(2 * n, dtype=np.uint8)
        out[0::2] = np.clip(np.round(z.real * 127.5 + 127.5), 0, 255)
        out[1::2] = np.clip(np.round(z.imag * 127.5 + 127.5), 0, 255)
        self.buf = out.tobytes()
        self.pos = 0

    def set_sample_rate(self, hz):
        self.rate = int(hz)
        self._build()

    def set_center_freq(self, hz):
        was = kind_of(self.freq)
        self.freq = int(hz)
        if kind_of(self.freq) != was or not self.buf or was in ("gmrs", "aprs", "ism"):   # GMRS, APRS, sensors:
            # where the signal sits depends on the tuning
            self._build()

    def set_gain_auto(self): pass
    def set_gain_db(self, db): pass

    def reset_buffer(self):
        self.t0, self.sent = None, 0

    def close(self): pass

    def read(self, nbytes):
        if self.realtime:
            now = time.time()
            if self.t0 is None:
                self.t0, self.sent = now, 0
            due = self.t0 + self.sent / (self.rate * 2.0)       # when this block would have arrived
            if due > now:
                time.sleep(due - now)
        self.sent += nbytes
        out = bytearray()
        while len(out) < nbytes:
            take = min(nbytes - len(out), len(self.buf) - self.pos)
            out += self.buf[self.pos:self.pos + take]
            self.pos = (self.pos + take) % len(self.buf)
        return bytes(out)
