"""The scanner: steps through a band's channels (or its frequencies, one step apart), stops on a signal, listens while
it lasts, and moves on once it has been quiet for a moment. Pure logic: the app feeds it every spectrum row and does
what it says. Receive only."""
import numpy as np

STOP_DB = 10.0        # a frequency counts as busy when it stands this far above the noise
CONFIRM_ROWS = 3      # ... on this many fresh rows in a row (one noisy row is not enough)
SETTLE_ROWS = 1       # rows skipped after the dongle moves (the tuner settles)
HANG_S = 2.0          # quiet this long while stopped: move on
PER_ROW = 4096        # frequencies checked from one row while they are all in the same view
DC_GUARD = 3_000      # the dongle's own DC spike: bins this close to its center are never counted


class RowLevels:
    """One spectrum row, ready to say how far any part of it stands above the noise. The noise is the row's average
    noise power (its median bin power / ln 2: most bins hold only noise), so a lone noise bin seldom reaches STOP_DB
    (one in 20 000 at 10 dB). Bins next to the dongle's center (its DC spike) are never counted."""

    def __init__(self, row_db, center, rate):
        row = np.asarray(row_db, dtype=np.float64)
        n = len(row)
        self.n, self.df = n, rate / n
        self.f0 = center - (n // 2) * self.df
        p = 10.0 ** (row / 10.0)
        keep = np.abs((np.arange(n) - n // 2) * self.df) >= DC_GUARD
        self.cp = np.concatenate(([0.0], np.cumsum(np.where(keep, p, 0.0))))
        self.ck = np.concatenate(([0], np.cumsum(keep)))
        self.noise = float(10.0 * np.log10(np.median(p) / np.log(2.0)))

    def level(self, freq, half):
        """dB above the noise of the power within +-half of freq; None if no bin is left."""
        half = max(half, self.df / 2)
        a = max(int(np.ceil((freq - half - self.f0) / self.df)), 0)
        b = min(int(np.floor((freq + half - self.f0) / self.df)), self.n - 1)
        if a > b or self.ck[b + 1] == self.ck[a]:
            return None
        return float(10.0 * np.log10((self.cp[b + 1] - self.cp[a]) / (self.ck[b + 1] - self.ck[a]))) - self.noise


def level_db(row_db, center, rate, freq, half):
    """RowLevels for a single question."""
    return RowLevels(row_db, center, rate).level(freq, half)


class Scanner:
    """freqs: what to scan, in order. start: the frequency now tuned (the scan begins with the next one). where(f, c):
    where the dongle sits for f, given it is at c now (a row from elsewhere is not about f). offset / half: the part
    of the spectrum a station at f fills (f + offset +- half)."""

    def __init__(self, freqs, start, where, half, offset=0, stop_db=STOP_DB):
        self.freqs = list(freqs)
        self.where, self.half, self.offset, self.stop_db = where, half, offset, stop_db
        self.i = next((k for k, f in enumerate(self.freqs) if f > start), 0)
        self.held = False            # stopped on a signal
        self.quiet_since = None
        self.fresh = 0               # rows seen at the right place since the last move
        self.confirm = []            # levels while checking a frequency that looked busy

    @property
    def freq(self):
        return self.freqs[self.i]

    def _next(self):
        self.i = (self.i + 1) % len(self.freqs)
        self.confirm = []

    def feed(self, center, rate, row, now):
        """One spectrum row. Returns None, ("tune", f) to go on to f, ("hold", f, level) when it stops on a signal at
        f, or ("resume", f) when that signal has ended and it moves on to f."""
        if self.where(self.freq, center) != center:
            self.fresh = 0
            return None                                  # a row from before the last retune
        self.fresh += 1
        if self.fresh <= SETTLE_ROWS:
            return None
        moved = False
        levels = RowLevels(row, center, rate)
        for _ in range(PER_ROW):
            lv = levels.level(self.freq + self.offset, self.half)
            busy = lv is not None and lv >= self.stop_db
            if self.held:
                if busy:
                    self.quiet_since = None
                    return None
                if self.quiet_since is None:
                    self.quiet_since = now
                if now - self.quiet_since < HANG_S:
                    return None
                self.held, self.quiet_since = False, None
                self._next()
                self.fresh = 0
                return ("resume", self.freq)
            if busy:                                      # busy on every one of CONFIRM_ROWS fresh rows: stop here
                self.confirm.append(lv)
                if len(self.confirm) < CONFIRM_ROWS:
                    return ("tune", self.freq) if moved else None     # wait for the next row, here
                avg = float(np.mean(self.confirm))
                self.held, self.confirm = True, []
                return ("hold", self.freq, avg)
            self._next()
            moved = True
            if self.where(self.freq, center) != center:   # the next one needs the dongle moved
                self.fresh = 0
                return ("tune", self.freq)
        return ("tune", self.freq)
