"""The activity log: every signal the scanner stopped on, with when, where, how strong and for how long. Kept as a
small CSV file in the app's data folder (newest last) and read back newest first."""
import csv
import os
import time

KEEP = 200            # entries read back (and shown); the file is cut back to this when it grows to twice that
FIELDS = ("time", "band", "freq", "level", "secs")


def read(path, n=KEEP):
    """The last n entries, newest first, as dicts (time: epoch seconds, freq: Hz, level: dB, secs: seconds)."""
    out = []
    try:
        with open(path, newline="") as f:
            for row in csv.reader(f):
                try:
                    out.append({"t": float(row[0]), "band": row[1], "freq": int(row[2]), "level": float(row[3]),
                                "secs": float(row[4])})
                except (IndexError, ValueError):
                    continue
    except OSError:
        return []
    return out[::-1][:n]


def append(path, rec):
    """Add one entry; cut the file back to the last KEEP entries now and then."""
    try:
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(["%.0f" % rec["t"], rec["band"], int(rec["freq"]), "%.1f" % rec["level"],
                                    "%.1f" % rec["secs"]])
        if os.path.getsize(path) > KEEP * 24 and sum(1 for _ in open(path)) > 2 * KEEP:
            keep = read(path, KEEP)[::-1]
            tmp = path + ".tmp"
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                for r in keep:
                    w.writerow(["%.0f" % r["t"], r["band"], r["freq"], "%.1f" % r["level"], "%.1f" % r["secs"]])
            os.replace(tmp, path)
    except OSError:
        pass


def when(t, now=None):
    """Short time for the list: 14:05 today, else Dec 19 14:05."""
    now = time.time() if now is None else now
    if time.strftime("%Y%m%d", time.localtime(t)) == time.strftime("%Y%m%d", time.localtime(now)):
        return time.strftime("%H:%M", time.localtime(t))
    return time.strftime("%b %d %H:%M", time.localtime(t))
