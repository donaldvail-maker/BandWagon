"""Broadcast FM, AM, narrowband FM (weather radio, ham, CB) and SSB (USB/LSB) demodulators, all mono. NumPy only. Stateful: feed them
consecutive blocks of complex I/Q. All have the same interface: tune(center_hz, station_hz), reset(), process(iq), and
a power_db attribute (channel power, dB re full scale).
FM: 1.92 Msps in -> low-pass + /8 -> 240 ksps -> FM discriminator -> audio low-pass + /5 -> 48 kHz mono out.
AM: 240 ksps in, station 30 kHz below the center -> shift to 0 Hz -> channel filter + /5 -> envelope with carrier AGC ->
48 kHz mono out.
Weather (NBFM): 240 ksps in, any of the 7 channels inside the view -> remove the dongle's DC offset -> shift the channel
to 0 Hz -> channel filter + /5 -> FM discriminator at 48 ksps (+-5 kHz deviation) -> 4 kHz audio low-pass."""
import math

import numpy as np

IN_RATE = 1_920_000
MID_RATE = 240_000
OUT_RATE = 48_000
DEVIATION = 75_000.0            # +-75 kHz is 100 % modulation in broadcast FM


def lowpass(numtaps, cutoff, fs):
    n = np.arange(numtaps) - (numtaps - 1) / 2.0
    h = np.sinc(2.0 * cutoff / fs * n) * np.hamming(numtaps)
    return (h / h.sum()).astype(np.float32)


class FirDecimator:
    """FIR low-pass + keep every `decim`-th sample, carrying state so block boundaries are seamless.

    Polyphase form: lay the samples out in rows of `decim`; one matrix product with the tap matrix H[m, r] =
    tap(m*decim + r) gives every partial sum P[m, row], and output k is the sum over m of P[m, k+m]. That is one
    well-shaped BLAS call plus n_m contiguous vector adds, instead of one strided pass per tap. dtype is
    complex64 (I and Q filtered separately, same taps) or float32."""

    def __init__(self, taps, decim, dtype):
        self.decim, self.dtype = decim, np.dtype(dtype)
        self.ch = 2 if self.dtype == np.complex64 else 1
        n_m = -(-len(taps) // decim)                                  # groups of `decim` taps, zero-padded
        padded = np.zeros(n_m * decim, dtype=np.float32)
        padded[:len(taps)] = taps
        self.n_m, self.n_taps = n_m, n_m * decim
        self.H = np.ascontiguousarray(padded.reshape(n_m, decim))     # H[m, r] = tap(m*decim + r)
        self.reset()

    def reset(self):
        self.state = [np.zeros(0, dtype=np.float32) for _ in range(self.ch)]

    def _one(self, i, x):
        buf = np.concatenate([self.state[i], x])
        n_out = (len(buf) - self.n_taps) // self.decim + 1
        if n_out <= 0:
            self.state[i] = buf
            return None
        rows = buf[:(n_out + self.n_m - 1) * self.decim].reshape(n_out + self.n_m - 1, self.decim)
        p = self.H @ rows.T                      # (n_m, rows): each group's partial sums are contiguous
        y = p[0, 0:n_out].copy()
        for m in range(1, self.n_m):
            y += p[m, m:m + n_out]
        self.state[i] = buf[n_out * self.decim:]
        return y

    def process(self, x):
        if self.ch == 1:
            y = self._one(0, x.astype(np.float32, copy=False))
            return np.zeros(0, dtype=np.float32) if y is None else y
        f = x.view(np.float32)
        yr, yi = self._one(0, f[0::2]), self._one(1, f[1::2])
        if yr is None:
            return np.zeros(0, dtype=np.complex64)
        out = np.empty(len(yr), dtype=np.complex64)
        out.real, out.imag = yr, yi
        return out


class Mixer:
    """Multiplies complex blocks by exp(+j 2 pi shift n / rate), carrying on across blocks: a station that sits `shift`
    Hz below the center of the view is brought to 0 Hz (negative: it sat above the center). The multiplier repeats
    every rate / gcd(rate, shift) samples (96 for every weather channel at 240 ksps), so it is a table look-up; an odd
    shift with a very long period is computed directly instead."""
    TABLE_MAX = 1 << 16

    def __init__(self, rate, shift_hz=0):
        self.rate = int(rate)
        self.shift = None
        self.set_shift(shift_hz)

    def set_shift(self, hz):
        hz = int(round(hz))
        if hz == self.shift:
            return
        self.shift, self.idx, self.table = hz, 0, None
        self.period = self.rate // math.gcd(self.rate, abs(hz)) if hz else 1
        if hz and self.period <= self.TABLE_MAX:
            self.table = np.exp(2j * np.pi * hz * np.arange(self.period) / self.rate).astype(np.complex64)

    def reset(self):
        self.idx = 0

    def process(self, iq):
        if not self.shift:
            return iq
        i = (self.idx + np.arange(len(iq))) % self.period
        self.idx = (self.idx + len(iq)) % self.period
        if self.table is not None:
            return iq * self.table[i]
        return iq * np.exp(2j * np.pi * (self.shift / self.rate) * i).astype(np.complex64)


class WFM:
    def __init__(self, deemph_us=75.0, in_rate=IN_RATE):
        assert in_rate % MID_RATE == 0 and MID_RATE % OUT_RATE == 0
        self.in_rate = in_rate
        # the transition width is about 3.3 * rate / taps, so half the rate needs only half the taps (49 at 960 kHz
        # selects exactly as sharply as 97 at 1.92 MHz) and costs half the multiplies
        taps1 = (97 * in_rate // IN_RATE) | 1
        self.stage1 = FirDecimator(lowpass(taps1, 100_000, in_rate), in_rate // MID_RATE, np.complex64)
        self.stage2 = FirDecimator(lowpass(201, 15_000, MID_RATE), MID_RATE // OUT_RATE, np.float32)
        a = float(np.exp(-1.0 / (OUT_RATE * deemph_us * 1e-6)))
        k = (1.0 - a) * a ** np.arange(32)
        self.deemph = (k / k.sum()).astype(np.float32)
        self.scale = MID_RATE / (2.0 * np.pi * DEVIATION)        # radians per sample -> 1.0 at +-75 kHz
        self.rds = None                                          # an rds.RdsDecoder, fed the composite signal
        self.reset()

    def tune(self, center_hz, station_hz):
        """Broadcast FM is received at the center of the view: nothing to shift."""

    def reset(self):
        if self.rds is not None:
            self.rds.reset()
        self.stage1.reset()
        self.stage2.reset()
        self.prev = np.complex64(0)
        self.de_tail = np.zeros(len(self.deemph) - 1, dtype=np.float32)
        self.dc = 0.0
        self.power_db = -120.0

    def process(self, iq):
        """iq: complex64 block at IN_RATE. Returns float32 audio at OUT_RATE (about -1..1), and sets power_db
        (channel power in dB relative to full scale, measured after the channel filter)."""
        x1 = self.stage1.process(iq)
        if len(x1) == 0:
            return np.zeros(0, dtype=np.float32)
        self.power_db = float(10.0 * np.log10(float((x1.real ** 2 + x1.imag ** 2).mean()) + 1e-12))
        ext = np.concatenate([[self.prev], x1])
        self.prev = x1[-1]
        d = (np.angle(ext[1:] * np.conj(ext[:-1])) * self.scale).astype(np.float32)
        if self.rds is not None:
            self.rds.feed(d)
        a = self.stage2.process(d)
        if len(a) == 0:
            return a
        buf = np.concatenate([self.de_tail, a])
        out = np.convolve(buf, self.deemph, mode="valid").astype(np.float32)
        self.de_tail = buf[-(len(self.deemph) - 1):]
        k = 1.0 - float(np.exp(-len(out) / (OUT_RATE * 0.4)))     # ~0.4 s time constant, whatever the block size
        self.dc += k * (float(out.mean()) - self.dc)              # DC from a slightly mistuned carrier
        return out - np.float32(self.dc)


class AM:
    """AM broadcast (mono) demodulator, same interface as WFM, sized for a US channel: 10 kHz wide, audio to 5 kHz.

    The dongle is tuned OFFSET Hz above the station (its own DC spike then sits OFFSET away from the carrier instead
    of on top of it, where its AGC would lock onto the spike and flatten the real station). This class shifts the
    station back to 0 Hz, then one channel filter takes 240 ksps down to 48 ksps (-6 dB at 5 kHz, down 50 dB by
    7 kHz: the neighbouring channels 10 kHz away and the DC spike 30 kHz away are rejected by 30+ dB), then an
    envelope detector. The carrier level is tracked with a slow average (about 0.5 s) and divided out, which is both
    the DC removal and the AGC: a station comes out at the same loudness whatever its signal strength, 100 percent
    modulation reaches +-AM_GAIN."""
    RATE = 240_000                  # the sample rate AM runs at
    OFFSET = 30_000                 # the dongle is tuned this far above the station (a whole 8 samples per cycle)

    def __init__(self, in_rate=RATE, offset_hz=OFFSET):
        assert in_rate % OUT_RATE == 0
        self.in_rate = in_rate
        self.mixer = Mixer(in_rate, offset_hz)
        taps = int(3.3 * in_rate / 3500) | 1                        # a 3.5 kHz transition (3.3 kHz at 240 ksps)
        self.stage = FirDecimator(lowpass(taps, 5_000, in_rate), in_rate // OUT_RATE, np.complex64)
        self.reset()

    @property
    def offset(self):
        return self.mixer.shift

    def tune(self, center_hz, station_hz):
        """The dongle is tuned at center_hz, the station is at station_hz: shift it to 0 Hz."""
        self.mixer.set_shift(center_hz - station_hz)

    def reset(self):
        self.stage.reset()
        self.mixer.reset()
        self.carrier = None
        self.power_db = -120.0

    AM_GAIN = 1.0

    def process(self, iq):
        """iq: complex64 block at in_rate. Returns float32 audio at OUT_RATE (+-1 at 100 percent modulation) and
        sets power_db (channel power in dB re full scale, after the channel filter)."""
        x = self.stage.process(self.mixer.process(iq))                  # station at -offset -> 0 Hz, then the channel
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        env = np.abs(x)
        self.power_db = float(10.0 * np.log10(float((env * env).mean()) + 1e-12))
        level = float(env.mean())
        if self.carrier is None:
            self.carrier = level
        else:
            k = 1.0 - float(np.exp(-len(env) / (OUT_RATE * 0.5)))   # ~0.5 s whatever the block size
            self.carrier += k * (level - self.carrier)
        c = max(self.carrier, 1e-5)
        return ((env / np.float32(c) - np.float32(1.0)) * np.float32(self.AM_GAIN)).astype(np.float32)


class NBFM:
    """Narrowband FM demodulator for NOAA Weather Radio: seven channels 25 kHz apart (162.400 to 162.550 MHz), +-5 kHz
    deviation, voice and tones to about 4 kHz.

    The dongle stays tuned at one fixed center and the view (240 kHz) holds all seven channels, so changing channel
    only changes the digital shift (tune). The center is chosen in the gap between two channels, but that gap is only
    12.5 kHz from the nearest one, so the dongle's own DC offset (a constant added to every sample) is subtracted
    first, otherwise a weak channel next to the center would be swamped by it. One channel filter then takes
    240 ksps down to 48 ksps (-6 dB at 12 kHz, flat to 8.5 kHz, down 50 dB by 15.5 kHz, so the channels 25 kHz away
    are rejected by 50 dB), the discriminator runs at 48 ksps (+-1.0 at +-5 kHz deviation), and a 4 kHz low-pass
    keeps the audio and drops the discriminator noise. A slow DC tracker (0.4 s) removes the offset a mistuned
    carrier leaves in the audio."""
    RATE = 240_000                  # the sample rate the weather band runs at
    DEVIATION = 5_000.0             # +-5 kHz is 100 percent
    AUDIO_CUTOFF = 4_000
    DC_SECONDS = 0.5                # time constant of the I/Q DC-offset estimate

    def __init__(self, in_rate=RATE, shift_hz=0, remove_dc=True, deviation=DEVIATION, cutoff=12_000,
                 transition=7_000, audio_cutoff=AUDIO_CUTOFF):
        """The defaults are the weather channel. Ham FM and CB FM use the same demodulator with their own deviation
        (100 percent), channel filter (-6 dB at cutoff, `transition` wide) and audio low-pass."""
        assert in_rate % OUT_RATE == 0
        self.in_rate, self.remove_dc = in_rate, remove_dc
        self.mixer = Mixer(in_rate, shift_hz)
        taps = int(3.3 * in_rate / transition) | 1                  # weather: 8.5 kHz flat, 15.5 kHz stop
        self.stage = FirDecimator(lowpass(taps, cutoff, in_rate), in_rate // OUT_RATE, np.complex64)
        self.audio_taps = lowpass(97, audio_cutoff, OUT_RATE)
        self.scale = OUT_RATE / (2.0 * np.pi * float(deviation))   # radians per sample -> 1.0 at full deviation
        self.reset()

    def tune(self, center_hz, station_hz):
        """The dongle is tuned at center_hz, the channel is at station_hz: shift it to 0 Hz."""
        self.mixer.set_shift(center_hz - station_hz)

    def reset(self):
        self.stage.reset()
        self.mixer.reset()
        self.prev = np.complex64(0)
        self.tail = np.zeros(len(self.audio_taps) - 1, dtype=np.float32)
        self.iq_dc = None
        self.dc = 0.0
        self.power_db = -120.0

    def process(self, iq):
        """iq: complex64 block at in_rate. Returns float32 audio at OUT_RATE (+-1 at +-5 kHz deviation) and sets
        power_db (channel power in dB re full scale, after the channel filter)."""
        if self.remove_dc and len(iq):
            m = complex(iq.mean())
            if self.iq_dc is None:
                self.iq_dc = m
            else:
                self.iq_dc += (1.0 - math.exp(-len(iq) / (self.in_rate * self.DC_SECONDS))) * (m - self.iq_dc)
            iq = iq - np.complex64(self.iq_dc)
        x = self.stage.process(self.mixer.process(iq))
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        self.power_db = float(10.0 * np.log10(float((x.real ** 2 + x.imag ** 2).mean()) + 1e-12))
        ext = np.concatenate([[self.prev], x])
        self.prev = x[-1]
        d = (np.angle(ext[1:] * np.conj(ext[:-1])) * self.scale).astype(np.float32)
        buf = np.concatenate([self.tail, d])
        out = np.convolve(buf, self.audio_taps, mode="valid").astype(np.float32)
        self.tail = buf[-(len(self.audio_taps) - 1):]
        k = 1.0 - math.exp(-len(out) / (OUT_RATE * 0.4))             # ~0.4 s whatever the block size
        self.dc += k * (float(out.mean()) - self.dc)
        return out - np.float32(self.dc)


class SSB:
    """Single-sideband voice (USB or LSB) for the ham bands, same interface as AM. The dial frequency is where the
    suppressed carrier would be: USB voice sits 300 to 2700 Hz above it, LSB the same distance below.

    The dongle is tuned OFFSET Hz above the dial (as for AM, so its DC spike is far outside the channel). The middle
    of the voice band (dial +1500 Hz for USB, -1500 Hz for LSB) is shifted to 0 Hz, one filter takes 240 ksps down to
    48 ksps, then a sharp complex low-pass at 48 ksps keeps only +-1250 Hz around 0, that is the wanted sideband
    (about 250 to 2750 Hz of audio); the other sideband lands 1500 Hz or more away and is rejected by about 50 dB.
    The voice band is then shifted back so the dial is at 0 Hz, and the real part is the audio. An AGC (instant
    attack, about 1.5 s decay) brings the loudest recent peak to TARGET."""
    RATE = 240_000
    OFFSET = 30_000
    LOW, HIGH = 300, 2700           # the voice band, Hz from the dial
    AGC_DECAY = 1.5                 # seconds
    TARGET = 0.5

    def __init__(self, upper=True, in_rate=RATE, offset_hz=OFFSET):
        assert in_rate % OUT_RATE == 0
        self.upper, self.in_rate = upper, in_rate
        self.sign = 1 if upper else -1
        self.mid = (self.LOW + self.HIGH) // 2                        # 1500 Hz
        self.mixer = Mixer(in_rate, offset_hz - self.sign * self.mid)
        taps = int(3.3 * in_rate / 3500) | 1                          # same first filter as AM: 5 kHz, 3.5 kHz wide
        self.stage = FirDecimator(lowpass(taps, 5_000, in_rate), in_rate // OUT_RATE, np.complex64)
        half = (self.HIGH - self.LOW) / 2.0 + 50.0                    # -6 dB at 1250 Hz from the middle
        self.side_taps = lowpass(int(3.3 * OUT_RATE / 400) | 1, half, OUT_RATE)    # a 400 Hz transition
        self.back = Mixer(OUT_RATE, self.sign * self.mid)
        self.reset()

    def tune(self, center_hz, station_hz):
        """The dongle is tuned at center_hz, the dial is station_hz: put the middle of the voice band at 0 Hz."""
        self.mixer.set_shift(center_hz - station_hz - self.sign * self.mid)

    def reset(self):
        self.stage.reset()
        self.mixer.reset()
        self.back.reset()
        self.tail = np.zeros(len(self.side_taps) - 1, dtype=np.complex64)
        self.level = None
        self.power_db = -120.0

    def process(self, iq):
        """iq: complex64 block at in_rate. Returns float32 audio at OUT_RATE and sets power_db (power in the voice
        band, dB re full scale)."""
        x = self.stage.process(self.mixer.process(iq))
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        buf = np.concatenate([self.tail, x])
        y = np.empty(len(x), dtype=np.complex64)
        y.real = np.convolve(buf.real, self.side_taps, mode="valid")
        y.imag = np.convolve(buf.imag, self.side_taps, mode="valid")
        self.tail = buf[-(len(self.side_taps) - 1):]
        self.power_db = float(10.0 * np.log10(float((y.real ** 2 + y.imag ** 2).mean()) + 1e-12))
        a = self.back.process(y).real.astype(np.float32)
        peak = float(np.abs(a).max())
        decay = math.exp(-len(a) / (OUT_RATE * self.AGC_DECAY))
        self.level = peak if self.level is None else max(peak, self.level * decay)
        return (a * np.float32(self.TARGET / max(self.level, 1e-6))).astype(np.float32)


def to_pcm16(audio, volume=0.5, gate_open=True):
    """float audio -> little-endian int16 bytes, with volume and a hard limit. Silent when the gate is closed."""
    if not gate_open:
        return bytes(len(audio) * 2)
    return (np.clip(audio * volume, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
