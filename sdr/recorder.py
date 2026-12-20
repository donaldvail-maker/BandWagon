"""Recordings: what the receiver hears, saved as WAV files in the app's data folder (recordings/), and played back
through the same audio output. 16 kHz mono (voice and most music sound fine; about 2 MB a minute). One recording stops
at MAX_SECONDS; the oldest are deleted once all of them pass MAX_BYTES."""
import os
import threading
import time
import wave

import numpy as np

IN_RATE = 48000       # the receiver's audio
OUT_RATE = 16000
MAX_SECONDS = 600
MAX_BYTES = 300 * 1024 * 1024


def name_for(t, band, freq):
    """20261220-141503_gmrs_462562500.wav"""
    return "%s_%s_%d.wav" % (time.strftime("%Y%m%d-%H%M%S", time.localtime(t)), band, int(freq))


def to_16k(pcm48):
    """48 kHz int16 bytes -> 16 kHz int16 bytes (the mean of each 3 samples: a gentle low-pass first)."""
    a = np.frombuffer(pcm48, dtype="<i2")
    n = len(a) // 3 * 3
    return a[:n].reshape(-1, 3).mean(axis=1).round().astype("<i2").tobytes()


def listing(folder):
    """The recordings, newest first: [(name, bytes)]."""
    try:
        names = [n for n in os.listdir(folder) if n.endswith(".wav")]
    except OSError:
        return []
    out = []
    for n in sorted(names, reverse=True):
        try:
            out.append((n, os.path.getsize(os.path.join(folder, n))))
        except OSError:
            pass
    return out


def prune(folder, max_bytes=MAX_BYTES, keep=None):
    """Delete the oldest recordings until the rest fit in max_bytes (never the one named keep)."""
    files = listing(folder)
    total = sum(b for _, b in files)
    for n, b in reversed(files):
        if total <= max_bytes:
            break
        if n == keep:
            continue
        try:
            os.remove(os.path.join(folder, n))
            total -= b
        except OSError:
            pass


class Recorder:
    """Writes one recording at a time. The audio thread calls write(); the app calls start() and stop()."""

    def __init__(self, folder, max_seconds=MAX_SECONDS, max_bytes=MAX_BYTES):
        self.folder, self.max_seconds, self.max_bytes = folder, max_seconds, max_bytes
        self._lock = threading.Lock()
        self._w = None
        self.name = None
        self.started = None
        self.frames = 0

    @property
    def active(self):
        return self._w is not None

    def start(self, band, freq, now=None):
        """Begin a new recording (ending any open one). Returns its file name, or None if it cannot be written."""
        self.stop()
        now = time.time() if now is None else now
        try:
            os.makedirs(self.folder, exist_ok=True)
            name = name_for(now, band, freq)
            w = wave.open(os.path.join(self.folder, name), "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(OUT_RATE)
        except OSError:
            return None
        with self._lock:
            self._w, self.name, self.started, self.frames = w, name, now, 0
        return name

    def write(self, pcm48):
        with self._lock:
            if self._w is None:
                return
            data = to_16k(pcm48)
            self._w.writeframes(data)
            self.frames += len(data) // 2
            full = self.frames >= self.max_seconds * OUT_RATE
        if full:
            self.stop()

    def stop(self):
        """End the recording. Returns (name, seconds) of the one that was open, or None."""
        with self._lock:
            w, name, frames = self._w, self.name, self.frames
            self._w = None
        if w is None:
            return None
        try:
            w.close()
        except OSError:
            pass
        prune(self.folder, self.max_bytes, keep=name)
        return name, frames / float(OUT_RATE)


class Player:
    """Plays a recording back: read(n) gives the next n samples at 48 kHz (int16 bytes), or None when it is done."""

    def __init__(self, path):
        self.w = wave.open(path, "rb")
        self.rate = self.w.getframerate()
        self.name = os.path.basename(path)
        self.seconds = self.w.getnframes() / float(self.rate)

    def read(self, n48):
        k = max(n48 * self.rate // IN_RATE, 1)
        data = self.w.readframes(k)
        if not data:
            self.close()
            return None
        a = np.frombuffer(data, dtype="<i2")
        if self.rate != IN_RATE:
            a = np.repeat(a, IN_RATE // self.rate)                # 16 kHz -> 48 kHz: each sample three times
        return a.astype("<i2").tobytes()

    def close(self):
        try:
            self.w.close()
        except Exception:                                          # noqa: BLE001
            pass
