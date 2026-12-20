"""Audio clean-up for AM and SSB (shortwave, ham, CB): noise reduction and an automatic notch, each switched on and off
on its own. Works on the 48 kHz audio in 10.7 ms frames (512 samples, half overlapping, root-Hann windows in and out
that add up to one); all the frames of a block go through one FFT call. It adds 16 ms of delay (768 samples).

Noise reduction: each frequency's level is smoothed over a few frames; the noise level is the lowest that has been over
the last ~1.5 s (speech comes and goes, the hiss stays), and each frequency is turned down by how little it stands above
it (spectral subtraction, smoothed so it does not warble), never below -18 dB.
Notch: a whistle (another station's carrier beating against this one) is a frequency that stays loud and steady while
speech moves around: any frequency 12 dB above its neighbours for most of the last 0.4 s is cut by 30 dB."""
import numpy as np

N = 512
HOP = N // 2
BINS = N // 2 + 1
FLOOR = 10 ** (-18 / 20.0)             # noise reduction never cuts deeper than this
CHUNK = 20                             # frames per chunk of the rolling minimum
CHUNKS = 14                            # 14 x 20 frames: ~1.5 s
BIAS = 2.5                             # the smoothed minimum sits this far under the average noise
OVER = 1.5                             # subtract a little more than the noise estimate
NOTCH_DB = 12.0
NOTCH_KEEP = 0.75
NOTCH_CUT = 10 ** (-30 / 20.0)
NEAR = 9                               # neighbours either side for the notch's reference level


class Cleaner:
    def __init__(self):
        self.win = np.sqrt(np.hanning(N + 1)[:N]).astype(np.float32)
        self.nr = False
        self.notch = False
        self.reset()

    def reset(self):
        self.inbuf = np.zeros(0, dtype=np.float32)
        self.outq = np.zeros(N, dtype=np.float32)
        self.prev = np.zeros(HOP, dtype=np.float32)
        self.hist = np.zeros(HOP, dtype=np.float32)
        self.ps = None                                              # smoothed power per bin
        self.mins = []
        self.chunk_min = np.full(BINS, np.inf)
        self.chunk_n = 0
        self.gain = np.ones(BINS, dtype=np.float32)
        self.loud = np.zeros(BINS, dtype=np.float32)
        self.notched = []

    @property
    def active(self):
        return self.nr or self.notch

    def process(self, a):
        """a: float32 audio at 48 kHz. Returns the same number of samples, cleaned (768 samples later)."""
        if not self.active:
            return a
        x = np.concatenate([self.inbuf, a.astype(np.float32, copy=False)])
        nf = len(x) // HOP
        self.inbuf = x[nf * HOP:]
        if nf:
            seq = np.concatenate([self.hist, x[:nf * HOP]])
            self.hist = x[(nf - 1) * HOP:nf * HOP].copy()
            frames = np.lib.stride_tricks.sliding_window_view(seq, N)[::HOP][:nf] * self.win
            spec = np.fft.rfft(frames, axis=1)
            spec *= self._gains(spec.real ** 2 + spec.imag ** 2)
            y = np.fft.irfft(spec, N, axis=1).astype(np.float32) * self.win
            out = np.empty(nf * HOP, dtype=np.float32)
            heads, tails = y[:, :HOP], y[:, HOP:]
            out[:HOP] = self.prev + heads[0]
            if nf > 1:
                out[HOP:] = (tails[:-1] + heads[1:]).ravel()
            self.prev = tails[-1].copy()
        else:
            out = np.zeros(0, dtype=np.float32)
        q = np.concatenate([self.outq, out])
        if len(q) < len(a):
            q = np.concatenate([np.zeros(len(a) - len(q), dtype=np.float32), q])
        self.outq = q[len(a):]
        return q[:len(a)]

    def _gains(self, P):
        """P: power, frames x bins. Returns the gains, frames x bins."""
        G = np.ones_like(P, dtype=np.float32)
        if self.notch:
            db = 10 * np.log10(P + 1e-20)
            pad = np.pad(db, ((0, 0), (NEAR, NEAR)), mode="edge")
            c = np.cumsum(pad, axis=1)
            c = np.pad(c, ((0, 0), (1, 0)))
            tot = c[:, 2 * NEAR + 1:] - c[:, :-(2 * NEAR + 1)]
            ref = (tot - db) / (2 * NEAR)                                # mean of the neighbours, in dB
            peaks = (db - ref > NOTCH_DB) & (db > db.max(axis=1, keepdims=True) - 40)
        for i in range(len(P)):
            p = P[i]
            if self.nr:
                self.ps = p.copy() if self.ps is None else 0.7 * self.ps + 0.3 * p
                self.chunk_min = np.minimum(self.chunk_min, self.ps)
                self.chunk_n += 1
                if self.chunk_n >= CHUNK:
                    self.mins = (self.mins + [self.chunk_min])[-CHUNKS:]
                    self.mins_min = np.min(self.mins, axis=0)
                    self.chunk_min = np.full(BINS, np.inf)
                    self.chunk_n = 0
                floor_now = np.minimum(self.mins_min, self.chunk_min) if self.mins else self.chunk_min
                noise = floor_now * BIAS
                want = np.maximum(1.0 - OVER * noise / (self.ps + 1e-20), FLOOR)
                self.gain = (0.5 * self.gain + 0.5 * want).astype(np.float32)
                G[i] *= self.gain
            if self.notch:
                self.loud = 0.95 * self.loud + 0.05 * peaks[i]
                cut = self.loud > NOTCH_KEEP
                cut[:3] = False
                if cut.any():
                    wide = cut | np.roll(cut, 1) | np.roll(cut, -1)
                    G[i][wide] *= NOTCH_CUT
        self.notched = list(np.nonzero(self.loud > NOTCH_KEEP)[0]) if self.notch else []
        return G
