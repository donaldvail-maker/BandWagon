"""The scanner: steps through a band's channels (or its frequencies, one step apart), stops on a signal, listens while
it lasts, and moves on once it has been quiet for a moment. Pure logic: the app feeds it every spectrum row and does
what it says. Receive only.

A frequency is busy when the strongest point within its window stands STOP_DB over the noise (the row's median: the
rows are averages of many FFTs, so noise alone stays within 2-3 dB of it). Once busy, it stops on the channel or step
nearby where the signal is centred (the most power within its window), so a strong signal spilling into the next
channel's window does not stop it one channel off."""
import numpy as np

STOP_DB = 8.0         # a frequency counts as busy when its peak stands this far above the noise
HOLD_DB = 5.0         # while stopped, the signal counts as still there down to this
CONFIRM_ROWS = 2      # busy on this many fresh rows in a row before it stops (one noisy row is not enough)
SETTLE_ROWS = 1       # rows skipped after the dongle moves (the tuner settles)
HANG_S = 2.0          # quiet this long while stopped: move on
PER_ROW = 4096        # frequencies checked from one row while they are all in the same view
DC_GUARD = 3_000      # the dongle's own DC spike: bins this close to its center are never counted


class RowLevels:
    """One spectrum row (dB bins, lowest frequency first, the middle bin at center), ready to say how far any part of
    it stands above the noise (the median bin). Bins next to the dongle's center (its DC spike) are never counted."""

    def __init__(self, row_db, center, rate):
        row = np.asarray(row_db, dtype=np.float64)
        n = len(row)
        self.n, self.df = n, rate / n
        self.f0 = center - (n // 2) * self.df
        keep = np.abs((np.arange(n) - n // 2) * self.df) >= DC_GUARD
        self.noise = float(np.median(row))
        self.row = np.where(keep, row, -999.0)
        p = np.where(keep, 10.0 ** (row / 10.0), 0.0)
        self.cp = np.concatenate(([0.0], np.cumsum(p)))
        self.ck = np.concatenate(([0], np.cumsum(keep)))

    def _span(self, freq, half):
        half = max(half, self.df / 2)
        a = max(int(np.ceil((freq - half - self.f0) / self.df)), 0)
        b = min(int(np.floor((freq + half - self.f0) / self.df)), self.n - 1)
        return (a, b) if a <= b and self.ck[b + 1] > self.ck[a] else None

    def peak(self, freq, half):
        """dB over the noise of the strongest bin within +-half of freq; None if no bin is left."""
        s = self._span(freq, half)
        return None if s is None else float(self.row[s[0]:s[1] + 1].max()) - self.noise

    def mean(self, freq, half):
        """dB over the noise of the mean power within +-half of freq; None if no bin is left."""
        s = self._span(freq, half)
        if s is None:
            return None
        a, b = s
        return float(10.0 * np.log10((self.cp[b + 1] - self.cp[a]) / (self.ck[b + 1] - self.ck[a]))) - self.noise


def level_db(row_db, center, rate, freq, half):
    """The peak level for a single question."""
    return RowLevels(row_db, center, rate).peak(freq, half)


DWELL_S = 0.35       # list scan: rows this soon after tuning are ignored (band, mode and dongle may all change)


class ListScan:
    """Scans a list of saved frequencies (favourites), which may be on different bands and modes: the app tunes to
    entry i, calls tuned(), and feeds the level at that frequency from every row after. It stops on a signal the same
    way the band scanner does, and goes on 2 s after it ends."""

    def __init__(self, n, start=0):
        self.n, self.i = n, start % n
        self.tuned_at = None
        self.held = False
        self.quiet_since = None
        self.confirm = 0

    def tuned(self, now):
        self.tuned_at, self.confirm = now, 0

    def feed(self, level, now, stop_db=STOP_DB):
        """level: dB over the noise at the entry's frequency (None if unknown). Returns None, "hold" when it stops on
        a signal, or "next" when the app should tune to entry i (already advanced)."""
        if self.tuned_at is None or now - self.tuned_at < DWELL_S:
            return None
        if self.held:
            if level is not None and level >= HOLD_DB:
                self.quiet_since = None
                return None
            if self.quiet_since is None:
                self.quiet_since = now
            if now - self.quiet_since < HANG_S:
                return None
            self.held, self.quiet_since = False, None
        elif level is not None and level >= stop_db:
            self.confirm += 1
            if self.confirm >= CONFIRM_ROWS:
                self.held, self.confirm = True, 0
                return "hold"
            return None
        self.i = (self.i + 1) % self.n
        self.tuned_at = None
        return "next"


class Scanner:
    """freqs: what to scan, in order. start: the frequency now tuned (the scan begins with the next one, and does not
    stop on that one again). where(f, c): where the dongle sits for f, given it is at c now (a row from elsewhere is not
    about f). offset / half: the part of the spectrum a station at f fills (f + offset +- half). reach: how far from
    where it found a signal it looks for that signal's centre."""

    def __init__(self, freqs, start, where, half, offset=0, stop_db=STOP_DB, reach=None):
        self.freqs = sorted(freqs)
        self.where, self.half, self.offset, self.stop_db = where, half, offset, stop_db
        gaps = np.diff(self.freqs) if len(self.freqs) > 1 else [2 * half]
        self.reach = reach if reach is not None else 2 * int(min(gaps))
        self.i = next((k for k, f in enumerate(self.freqs) if f > start), 0)
        self.last = start            # the one it stopped on last: not stopped on again until another one
        self.held = False            # stopped on a signal
        self.quiet_since = None
        self.fresh = 0               # rows seen at the right place since the last move
        self.confirm = 0             # fresh rows in a row the current frequency has been busy

    @property
    def freq(self):
        return self.freqs[self.i]

    def _next(self):
        self.i = (self.i + 1) % len(self.freqs)
        self.confirm = 0
        if self.last is not None and abs(self.freq - self.last) > self.reach:
            self.last = None                             # well past it (or round again): it may stop there next time

    def _centre(self, levels, f):
        """The channel / step near f where the signal is centred: the most power within its window."""
        best, best_lv = f, levels.mean(f + self.offset, self.half)
        for g in self.freqs[max(self.i - 64, 0):self.i + 64]:
            if g != f and abs(g - f) <= self.reach:
                lv = levels.mean(g + self.offset, self.half)
                if lv is not None and (best_lv is None or lv > best_lv):
                    best, best_lv = g, lv
        return best

    def feed(self, center, rate, row, now):
        """One spectrum row. Returns None, ("tune", f) to go on to f, ("hold", f, level) when it stops on a signal at
        f, or ("resume", f) when that signal has ended and it moves on to f."""
        if self.where(self.freq, center) != center:
            self.fresh = 0
            return None                                  # a row from before the last retune
        self.fresh += 1
        if self.fresh <= SETTLE_ROWS:
            return None
        levels = RowLevels(row, center, rate)
        if self.held:
            lv = levels.peak(self.freq + self.offset, self.half)
            if lv is not None and lv >= HOLD_DB:
                self.quiet_since = None
                return None
            if self.quiet_since is None:
                self.quiet_since = now
            if now - self.quiet_since < HANG_S:
                return None
            self.held, self.quiet_since = False, None
            self._next()
            self.fresh = 0 if self.where(self.freq, center) != center else self.fresh
            return ("resume", self.freq)
        moved = False
        for _ in range(PER_ROW):
            lv = levels.peak(self.freq + self.offset, self.half)
            if lv is not None and lv >= self.stop_db:
                self.confirm += 1
                if self.confirm < CONFIRM_ROWS:
                    return ("tune", self.freq) if moved else None     # look again on the next row, here
                target = self._centre(levels, self.freq)
                self.confirm = 0
                if target != self.last:
                    self.i = self.freqs.index(target)
                    self.held, self.last = True, target
                    self.fresh = 0 if self.where(target, center) != center else self.fresh
                    return ("hold", target, lv)
                # the one it last stopped on, spilling over: go on past it
            self._next()
            moved = True
            if self.where(self.freq, center) != center:   # the next one needs the dongle moved
                self.fresh = 0
                return ("tune", self.freq)
        return ("tune", self.freq)
