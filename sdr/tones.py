"""CTCSS and DCS: the sub-audible tone or digital code a two-way radio sends under the voice (GMRS/FRS, MURS, ham FM
repeaters). Fed the narrowband FM audio (48 kHz); says which tone or code is on the channel, so it can be set on a
radio. Listening is not affected: the receiver plays everything either way.

Both live below 300 Hz: the audio is averaged down to 4.8 kHz and low-passed at 300 Hz, the last 2 s kept, and looked
at every half second. CTCSS: the strength at each of the 50 standard tones against the quiet frequencies between them.
DCS (134.4 bit/s, a 23-bit word sent over and over): bits by the clock found from the zero crossings, the word that
repeats, then the rotation whose fixed bits and code are a standard DCS code."""
import numpy as np

import demod

IN_RATE = 48_000
DECIM = 10
RATE = IN_RATE // DECIM                     # 4.8 kHz
WINDOW_S = 2.0
EVERY_S = 0.5
CTCSS = [67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2, 110.9, 114.8,
         118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 150.0, 151.4, 156.7, 159.8, 162.2, 165.5, 167.9, 171.3,
         173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5, 206.5, 210.7, 218.1, 225.7, 229.1,
         233.6, 241.8, 250.3, 254.1]
TONE_DB = 12.0                              # a tone this far above the quiet frequencies around it
DCS_CODES = [int(c, 8) for c in (
    "023 025 026 031 032 036 043 047 051 053 054 065 071 072 073 074 114 115 116 122 125 131 132 134 143 145 152 155 "
    "156 162 165 172 174 205 212 223 225 226 243 244 245 246 251 252 255 261 263 265 266 271 274 306 311 315 325 331 "
    "332 343 346 351 356 364 365 371 411 412 413 423 431 432 445 446 452 454 455 462 464 465 466 503 506 516 523 526 "
    "532 546 565 606 612 624 627 631 632 654 662 664 703 712 723 731 732 734 743 754").split()]
DCS_SET = set(DCS_CODES)
DCS_BAUD = 134.4
GOLAY = 0xC75                               # x^11 + x^10 + x^6 + x^5 + x^4 + x^2 + 1


def golay_parity(data12):
    r = data12 << 11
    for i in range(22, 10, -1):
        if (r >> i) & 1:
            r ^= GOLAY << (i - 11)
    return r


def dcs_word(code):
    """The 23 bits a radio sends for a DCS code (octal digits as an int), first bit sent = bit 0."""
    data = (0b100 << 9) | code
    return data | (golay_parity(data) << 12)


def _quiet_freqs():
    """Frequencies between the standard tones, for the noise level."""
    out = []
    for a, b in zip(CTCSS, CTCSS[1:]):
        if b - a > 2.5:
            out.append((a + b) / 2)
    return np.array(out)


class ToneDetector:
    def __init__(self):
        self.lp = demod.FirDecimator(demod.lowpass(101, 300, RATE), 1, np.float32)
        n = int(WINDOW_S * RATE)
        t = np.arange(n) / RATE
        w = np.hanning(n)
        self.k_tone = (np.exp(-2j * np.pi * np.outer(CTCSS, t)) * w).astype(np.complex64)
        self.k_quiet = (np.exp(-2j * np.pi * np.outer(_quiet_freqs(), t)) * w).astype(np.complex64)
        self.n = n
        self.reset()

    def reset(self):
        self.lp.reset()
        self.rest = np.zeros(0, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)
        self.since = 0
        self.last = None                    # what the last look found
        self.hits = 0
        self.misses = 0
        self.code = ""                      # what the screen shows: "CTCSS 100.0 Hz", "DCS 023", or ""

    def feed(self, audio):
        x = np.concatenate([self.rest, audio.astype(np.float32, copy=False)])
        k = len(x) // DECIM * DECIM
        self.rest = x[k:]
        if k == 0:
            return
        y = self.lp.process(x[:k].reshape(-1, DECIM).mean(axis=1))
        self.buf = np.concatenate([self.buf, y])[-self.n:]
        self.since += len(y)
        if len(self.buf) >= self.n and self.since >= EVERY_S * RATE:
            self.since = 0
            self._look()

    def _look(self):
        x = self.buf - self.buf.mean()
        found = self.dcs(x) or self.ctcss(x)      # DCS first: its repeating word has lines in the tone range too
        if found and found == self.last:
            self.hits += 1
        elif found:
            self.hits = 1
        self.last = found
        if found and self.hits >= 2:
            self.code, self.misses = found, 0
        elif not found:
            self.misses += 1
            if self.misses >= 3:
                self.code = ""

    def ctcss(self, x):
        p = np.abs(self.k_tone @ x) ** 2
        q = np.abs(self.k_quiet @ x) ** 2
        i = int(np.argmax(p))
        floor = float(np.median(q)) + 1e-12
        if 10 * np.log10(p[i] / floor) < TONE_DB:
            return None
        return "CTCSS %.1f Hz" % CTCSS[i]

    def dcs(self, x):
        T = RATE / DCS_BAUD
        s = x > 0
        cross = np.nonzero(s[1:] != s[:-1])[0] + 0.5
        if len(cross) < 40:
            return None
        ang = 2 * np.pi * (cross % T) / T
        c = np.exp(1j * ang).mean()
        if abs(c) < 0.5:                                         # crossings not on a clock: not DCS
            return None
        phase = (np.angle(c) % (2 * np.pi)) / (2 * np.pi) * T
        at = np.arange(phase + T / 2, len(x) - 1, T).astype(int)
        bits = s[at].astype(np.uint8)
        if len(bits) < 23 * 4:
            return None
        if np.mean(bits[23:] == bits[:-23]) < 0.9:                # not repeating every 23 bits
            return None
        reps = len(bits) // 23
        word_bits = (bits[:reps * 23].reshape(reps, 23).mean(axis=0) > 0.5).astype(int)
        best = None
        for inv in (0, 1):
            wb = word_bits ^ inv
            for r in range(23):
                rb = np.roll(wb, -r)
                w = int(sum(int(b) << k for k, b in enumerate(rb)))
                data = w & 0xFFF
                if data >> 9 != 0b100 or (data & 0x1FF) not in DCS_SET:
                    continue
                good = (w >> 12) == golay_parity(data)
                key = (not good, inv, data & 0x1FF)      # some codes are others turned over: say the normal one
                if best is None or key < best[0]:
                    best = (key, data & 0x1FF, inv)
        if best is None:
            return None
        return "DCS %03o%s" % (best[1], "I" if best[2] else "")
