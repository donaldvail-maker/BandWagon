"""RDS decoder: the station name (PS), RadioText and program type that most US FM stations send on a 57 kHz subcarrier.
Fed the FM demodulator's composite signal (240 ksps, 1.0 = 75 kHz deviation), block by block. NumPy for the signal
work; the bits (about 1188 a second) in plain Python.

57 kHz -> 0 Hz -> low-pass, /10 -> 24 ksps -> carrier phase from the squared signal (BPSK) -> resample to 19 ksps
(16 samples a bit) -> biphase matched filter -> bit timing from the phase with the most energy -> differential decode
-> 26-bit blocks found by their checkword (offset words A B C C' D) -> groups 0A/0B (name), 2A/2B (text)."""
import numpy as np

import demod

MID_RATE = demod.MID_RATE                  # 240 ksps in
SUB = 57_000
RATE1 = 24_000
RATE2 = 19_000                             # 16 samples a bit
SPB = 16
POLY = 0x5B9                               # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
OFFSETS = {0x0FC: 0, 0x198: 1, 0x168: 2, 0x350: 2, 0x1B4: 3}       # A, B, C, C', D -> place in the group
OFFSET_WORD = {"A": 0x0FC, "B": 0x198, "C": 0x168, "Cp": 0x350, "D": 0x1B4}
PTY = ["", "News", "Information", "Sports", "Talk", "Rock", "Classic Rock", "Adult Hits", "Soft Rock", "Top 40",
       "Country", "Oldies", "Soft", "Nostalgia", "Jazz", "Classical", "R&B", "Soft R&B", "Language", "Religious Music",
       "Religious Talk", "Personality", "Public", "College", "", "", "", "", "", "Weather", "Emergency Test",
       "Emergency"]
CHUNK = 96                                 # carrier phase measured every 4 ms


def syndrome(word):
    """Remainder of a 26-bit block divided by the RDS polynomial: the offset word if the block came through intact."""
    for i in range(25, 9, -1):
        if (word >> i) & 1:
            word ^= POLY << (i - 10)
    return word


def block(data, offset):
    """A 16-bit word as the station sends it: data, then checkword plus offset (used by the tests)."""
    return (data << 10) | (syndrome(data << 10) ^ OFFSET_WORD[offset])


def _char(c):
    return chr(c) if 0x20 <= c < 0x7F else " "


class RdsDecoder:
    def __init__(self):
        self.mixer = demod.Mixer(MID_RATE, -SUB)
        self.dec1 = demod.FirDecimator(demod.lowpass(67, 6_000, MID_RATE), MID_RATE // RATE1, np.complex64)
        self.lp2 = demod.FirDecimator(demod.lowpass(57, 2_600, RATE1), 1, np.complex64)
        self.reset()

    def reset(self):
        """A new station: forget everything."""
        self.mixer.reset()
        self.dec1.reset()
        self.lp2.reset()
        self.z2 = 0j                        # smoothed squared signal (its angle is twice the carrier phase)
        self.phase2 = None                  # unwrapped angle of z2
        self.carry = np.zeros(0, dtype=np.complex64)
        self.rbuf = np.zeros(0, dtype=np.float32)
        self.t = 0.0                        # resampler position in rbuf
        self.mhist = np.zeros(SPB - 1, dtype=np.float32)
        self.n = 0                          # 19 ksps samples so far
        self.energy = np.zeros(SPB)
        self.last_sym = 0
        self.reg = 0
        self.nbits = 0
        self.synced = False
        self.expect = 0                     # place in the group of the next block (once synced)
        self.next_at = 0                    # bit count at which that block is complete
        self.bad = 0
        self.group = [None] * 4
        self.cand = {}                      # bit count -> place, while looking for sync
        self.pi = None
        self.pty = 0
        self._ps = [" "] * 8
        self._ps_seen = [None] * 4          # last pair seen for each of the 4 places
        self._ps_ok = [False] * 4
        self._rt = [" "] * 64
        self._rt_ab = None
        self._rt_got = [False] * 16
        self._rt_end = None
        self.ps = ""                        # what the screen shows
        self.rt = ""
        self.groups = 0

    # ---- signal ----
    def feed(self, mpx):
        """mpx: float32 composite at 240 ksps."""
        z = self.dec1.process(self.mixer.process(mpx.astype(np.complex64)))
        z = self.lp2.process(z)
        if len(z) == 0:
            return
        z = np.concatenate([self.carry, z])
        n = len(z) // CHUNK * CHUNK
        self.carry = z[n:]
        if n == 0:
            return
        z = z[:n]
        sq = (z * z).reshape(-1, CHUNK).sum(axis=1)
        ph = np.empty(len(sq))
        acc = self.z2
        for i, s in enumerate(sq):                       # one-pole smoothing over about 16 ms
            acc = 0.75 * acc + 0.25 * complex(s)
            ph[i] = np.angle(acc)
        self.z2 = acc
        prev = ph[0] if self.phase2 is None else self.phase2
        ph = np.unwrap(np.concatenate([[prev], ph]))[1:]
        self.phase2 = ph[-1]
        rot = np.exp(-0.5j * np.repeat(ph, CHUNK)).astype(np.complex64)
        r = (z * rot).real.astype(np.float32)
        self._resample(r)

    def _resample(self, r):
        buf = np.concatenate([self.rbuf, r])
        step = RATE1 / float(RATE2)
        k = int((len(buf) - 1 - self.t) // step) + 1 if len(buf) - 1 >= self.t else 0
        if k <= 0:
            self.rbuf = buf
            return
        ts = self.t + step * np.arange(k)
        s = np.interp(ts, np.arange(len(buf)), buf).astype(np.float32)
        self.t = ts[-1] + step
        drop = int(self.t)
        self.rbuf, self.t = buf[drop:], self.t - drop
        self._bits(s)

    def _bits(self, s):
        x = np.concatenate([self.mhist, s])
        self.mhist = x[-(SPB - 1):]
        c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
        half = SPB // 2
        # mf[j]: first half of the bit ending at sample j minus its second half
        end = np.arange(SPB, len(x) + 1)
        mf = (c[end - half] - c[end - SPB]) - (c[end] - c[end - half])
        idx = (self.n + np.arange(len(mf))) % SPB         # the sample's place within a bit
        self.n += len(mf)
        self.energy *= 0.92
        np.add.at(self.energy, idx, np.abs(mf) / max(len(mf) / SPB, 1.0))
        best = int(np.argmax(self.energy))
        for v in mf[idx == best]:
            sym = 1 if v > 0 else 0
            self._bit(sym ^ self.last_sym)
            self.last_sym = sym

    # ---- bits ----
    def _bit(self, b):
        self.reg = ((self.reg << 1) | b) & 0x3FFFFFF
        self.nbits += 1
        if not self.synced:
            place = OFFSETS.get(syndrome(self.reg))
            if place is None:
                return
            for back in (26, 52, 78):                        # an earlier block in the right place: in sync
                p = self.cand.get(self.nbits - back)
                if p is not None and (p + back // 26) % 4 == place:
                    self.synced, self.bad = True, 0
                    self.expect, self.next_at = place, self.nbits
                    break
            self.cand[self.nbits] = place
            for k in [k for k in self.cand if k < self.nbits - 100]:
                del self.cand[k]
            if not self.synced:
                return
        if self.nbits < self.next_at:
            return
        place = OFFSETS.get(syndrome(self.reg))
        ok = place == self.expect
        self.bad = max(self.bad - 1, 0) if ok else self.bad + 2
        if self.bad > 20:                                      # lost it: look again
            self.synced, self.cand = False, {}
            self.group = [None] * 4
            return
        if self.expect == 0:
            self.group = [None] * 4
        self.group[self.expect] = (self.reg >> 10) if ok else None
        if self.expect == 3:
            self._group(self.group)
        self.expect = (self.expect + 1) % 4
        self.next_at = self.nbits + 26

    def _group(self, g):
        a, b, c, d = g
        if b is None:
            return
        if a is not None:
            self.pi = a
        elif g[2] is not None and (b >> 11) & 1:                # version B repeats PI in block C
            self.pi = c
        self.groups += 1
        gtype, ver_b = b >> 12, (b >> 11) & 1
        self.pty = (b >> 5) & 0x1F
        if gtype == 0 and d is not None:
            seg = b & 3
            pair = (_char(d >> 8), _char(d & 0xFF))
            if self._ps_seen[seg] == pair:                     # the same twice running: believe it
                self._ps[2 * seg], self._ps[2 * seg + 1] = pair
                self._ps_ok[seg] = True
                if all(self._ps_ok):
                    self.ps = "".join(self._ps).strip()
            self._ps_seen[seg] = pair
        elif gtype == 2:
            ab = (b >> 4) & 1
            if ab != self._rt_ab:                              # new text
                self._rt_ab = ab
                self._rt, self._rt_got, self._rt_end = [" "] * 64, [False] * 16, None
            seg = b & 0xF
            chars = []
            if not ver_b:
                if c is None or d is None:
                    return
                chars = [c >> 8, c & 0xFF, d >> 8, d & 0xFF]
                pos = 4 * seg
            else:
                if d is None:
                    return
                chars = [d >> 8, d & 0xFF]
                pos = 2 * seg
            for i, ch in enumerate(chars):
                if ch == 0x0D and self._rt_end is None:
                    self._rt_end = pos + i
                if pos + i < 64:
                    self._rt[pos + i] = _char(ch)
            self._rt_got[seg] = True
            size = 4 if not ver_b else 2
            end = self._rt_end if self._rt_end is not None else 64
            need = -(-end // size)
            if all(self._rt_got[:need]):
                self.rt = "".join(self._rt[:end]).strip()

    @property
    def pty_name(self):
        return PTY[self.pty] if 0 <= self.pty < len(PTY) else ""
