#!/usr/bin/env python3
"""SDR receiver: spectrum and waterfall for an RTL-SDR, with FM, AM, weather-radio, US CB (AM or FM), US ham band
(USB, LSB, AM or FM) and shortwave (AM, USB or LSB) audio. Receive only, nothing here transmits. Keys: Left/Right tune
by the step (1 Hz to 1 MHz, every band), Up/Down change the step, F type a frequency (MHz; kHz on AM; channel 1-7 or
MHz on weather, channel 1-40 or MHz on CB), B next band, S scan (start / stop), T auto tune (to the strongest
signal in view), PgUp/PgDn gain, A auto gain, , and . move the dB range, Esc close a band menu or quit to the
launcher. Mouse: click a signal to tune to it, wheel tunes by the step; the HAM and SW buttons open a menu with one
button per band. The ham and shortwave bands show the whole band (1.92 MHz of it at most) in the picture."""
import json
import os
import signal
import sys
import time

# Old SDRTERM_* settings (from before the BandWagon rename) still work: copy them to the new names.
for _k, _v in list(os.environ.items()):
    if _k.startswith("SDRTERM_"):
        os.environ.setdefault("BANDWAGON_" + _k[8:], _v)

import numpy as np
import pygame

import dongle
import activity
import receiver  # noqa: F401  (also gives the sample rate)
import recorder
import same
import scanner
import sdr_tier
import spectrum

VERSION = "0.6.0"
SQUELCH = [None, -60, -55, -50, -45, -40, -35, -30, -25, -20]     # channel power in dBFS; None = open
FMIN, FMAX = 500_000, 1_750_000_000
STEPS = [1, 10, 100, 500, 1000, 5000, 10000, 12500, 25000, 100000, 200000, 1000000]
# The bands: tuning stays inside them; each remembers its own frequency and step, and every band tunes freely (any
# frequency, any step down to 1 Hz). AM is the US (FCC) broadcast band, 540 to 1700 kHz. Weather is NOAA Weather
# Radio: seven channels 25 kHz apart from 162.400 to 162.550 MHz (WX1 to WX7), narrowband FM; the band edges leave
# room for the channel filter in the view. CB is the US Citizens Band, 40 channels from 26.965 to 27.405 MHz, AM or
# FM. The ham bands are the US amateur bands the dongle can receive (500 kHz to 1.75 GHz; the 2200 m and 630 m bands
# are below that), each with USB, LSB, AM or FM. A band with "modes" remembers which one was used last.
BANDS = {
    "fm": {"label": "FM", "lo": 76_000_000, "hi": 108_000_000, "freq": 100_000_000, "step": 100000, "grid": None},
    "am": {"label": "AM", "lo": 540_000, "hi": 1_700_000, "freq": 1_010_000, "step": 10000, "grid": None},
    "wx": {"label": "WX", "lo": 162_375_000, "hi": 162_600_000, "freq": 162_550_000, "step": 1000, "grid": None},
    "cb": {"label": "CB", "lo": 26_960_000, "hi": 27_410_000, "freq": 27_185_000, "step": 10000, "grid": None,
           "modes": ("am", "cbfm", "usb", "lsb"), "mode": "am"},
    # FRS / GMRS: the 22 shared channels (1-7 and 15-22 at 462 MHz, 8-14 at 467 MHz) and the GMRS repeater inputs
    # 15R-22R (467.550-467.725 MHz); MURS: its 5 channels. Narrowband FM on all of them.
    "gmrs": {"label": "GMRS", "lo": 462_550_000, "hi": 467_725_000, "freq": 462_562_500, "step": 12500, "grid": None,
             "modes": ("nfm",), "mode": "nfm"},
    "murs": {"label": "MURS", "lo": 151_820_000, "hi": 154_600_000, "freq": 151_820_000, "step": 10000, "grid": None,
             "modes": ("nfm",), "mode": "nfm", "segments": [(151_820_000, 151_940_000), (154_570_000, 154_600_000)]},
    # APRS: the North American APRS channel, narrowband FM; the packets heard are listed under the spectrum
    "aprs": {"label": "APRS", "lo": 144_390_000, "hi": 144_390_000, "freq": 144_390_000, "step": 5000, "grid": None,
             "modes": ("nfm",), "mode": "nfm"},
    # wireless sensors: 315 MHz (tyre pressure, car remotes), 433.92 MHz (weather stations, thermometers, doorbells)
    # and 915 MHz (more weather stations, meters); decoded by rtl_433 and listed under the spectrum
    "sens": {"label": "SENS", "lo": 315_000_000, "hi": 915_000_000, "freq": 433_920_000, "step": 10000, "grid": None,
             "modes": ("ism",), "mode": "ism",
             "segments": [(315_000_000, 315_000_000), (433_920_000, 433_920_000), (915_000_000, 915_000_000)]},
}
# US emergency and calling channels: name, frequency, mode. The EMRG band is only these: a row of buttons picks the
# channel; around it tuning is free (clicks, arrows, wheel; EMERG_WINDOW either side, the whole view) and never jumps
# to another channel. Each channel has its own mode; scanning goes through them.
EMERG_WINDOW = 100_000
EMERG_CHANNELS = [
    ("CB 9", 27_065_000, "am"),             # CB emergency channel
    ("AIRCRAFT", 121_500_000, "am"),        # aviation emergency (guard)
    ("HAM 2M", 146_520_000, "nfm"),         # ham 2 m national simplex calling
    ("SAR", 155_160_000, "nfm"),            # search and rescue
    ("VCALL10", 155_752_500, "nfm"),        # national interoperability calling, VHF
    ("MARINE 16", 156_800_000, "nfm"),      # marine distress, safety and calling
    ("MILITARY", 243_000_000, "am"),        # military aviation emergency (guard)
    ("HAM 70CM", 446_000_000, "nfm"),       # ham 70 cm national simplex calling
    ("UCALL40", 453_212_500, "nfm"),        # national interoperability calling, UHF
    ("FRS 20", 462_675_000, "nfm"),         # FRS / GMRS 20, the common emergency channel
    ("8CALL90", 851_012_500, "nfm"),        # national interoperability calling, 800 MHz
]
EMERG_FREQS = [f for _, f, _ in EMERG_CHANNELS]
BANDS["emerg"] = {"label": "EMRG", "lo": EMERG_FREQS[0], "hi": EMERG_FREQS[-1], "freq": 156_800_000, "step": 5000,
                  "grid": None, "segments": [(f, f) for f in EMERG_FREQS]}
SENSOR_CHANNELS = [315_000_000, 433_920_000, 915_000_000]
SENSOR_NAMES = ["315", "433.92", "915"]
GMRS_CHANNELS = [462_562_500 + 25_000 * i for i in range(7)] + [467_562_500 + 25_000 * i for i in range(7)] + \
    [462_550_000 + 25_000 * i for i in range(8)]                     # channels 1 .. 22
GMRS_INPUTS = [467_550_000 + 25_000 * i for i in range(8)]           # repeater inputs 15R .. 22R
MURS_CHANNELS = [151_820_000, 151_880_000, 151_940_000, 154_570_000, 154_600_000]   # channels 1 .. 5
HAM_MODES = ("usb", "lsb", "am", "nfm")
# key, label, low edge, high edge, where it starts, its first mode, its first step (US, FCC part 97)
HAM_BANDS = [
    ("ham160", "160 m", 1_800_000, 2_000_000, 1_900_000, "lsb", 1000),
    ("ham80", "80 m", 3_500_000, 4_000_000, 3_850_000, "lsb", 1000),
    ("ham60", "60 m", 5_330_500, 5_406_500, 5_357_000, "usb", 1000),
    ("ham40", "40 m", 7_000_000, 7_300_000, 7_200_000, "lsb", 1000),
    ("ham30", "30 m", 10_100_000, 10_150_000, 10_136_000, "usb", 1000),
    ("ham20", "20 m", 14_000_000, 14_350_000, 14_200_000, "usb", 1000),
    ("ham17", "17 m", 18_068_000, 18_168_000, 18_130_000, "usb", 1000),
    ("ham15", "15 m", 21_000_000, 21_450_000, 21_300_000, "usb", 1000),
    ("ham12", "12 m", 24_890_000, 24_990_000, 24_950_000, "usb", 1000),
    ("ham10", "10 m", 28_000_000, 29_700_000, 28_400_000, "usb", 1000),
    ("ham6", "6 m", 50_000_000, 54_000_000, 50_125_000, "usb", 1000),
    ("ham2", "2 m", 144_000_000, 148_000_000, 146_520_000, "nfm", 5000),
    ("ham125", "1.25 m", 222_000_000, 225_000_000, 223_500_000, "nfm", 5000),
    ("ham70", "70 cm", 420_000_000, 450_000_000, 446_000_000, "nfm", 5000),
    ("ham33", "33 cm", 902_000_000, 928_000_000, 927_500_000, "nfm", 5000),
    ("ham23", "23 cm", 1_240_000_000, 1_300_000_000, 1_294_500_000, "nfm", 5000),
]
for _k, _lab, _lo, _hi, _f, _m, _s in HAM_BANDS:
    BANDS[_k] = {"label": _lab, "lo": _lo, "hi": _hi, "freq": _f, "step": _s, "grid": None, "modes": HAM_MODES,
                 "mode": _m, "group": "ham"}
HAM_KEYS = [h[0] for h in HAM_BANDS]
SW_MODES = ("am", "usb", "lsb")
# The shortwave broadcast bands (ITU), plus all of shortwave in one band, 1.7 to 30 MHz, to tune anywhere in it
SW_BANDS = [
    ("sw120", "120 m", 2_300_000, 2_495_000, 2_400_000, "am", 5000),
    ("sw90", "90 m", 3_200_000, 3_400_000, 3_300_000, "am", 5000),
    ("sw75", "75 m", 3_900_000, 4_000_000, 3_950_000, "am", 5000),
    ("sw60", "60 m", 4_750_000, 5_060_000, 4_900_000, "am", 5000),
    ("sw49", "49 m", 5_900_000, 6_200_000, 6_000_000, "am", 5000),
    ("sw41", "41 m", 7_200_000, 7_450_000, 7_350_000, "am", 5000),
    ("sw31", "31 m", 9_400_000, 9_900_000, 9_600_000, "am", 5000),
    ("sw25", "25 m", 11_600_000, 12_100_000, 11_800_000, "am", 5000),
    ("sw22", "22 m", 13_570_000, 13_870_000, 13_700_000, "am", 5000),
    ("sw19", "19 m", 15_100_000, 15_800_000, 15_400_000, "am", 5000),
    ("sw16", "16 m", 17_480_000, 17_900_000, 17_700_000, "am", 5000),
    ("sw15", "15 m", 18_900_000, 19_020_000, 18_950_000, "am", 5000),
    ("sw13", "13 m", 21_450_000, 21_850_000, 21_600_000, "am", 5000),
    ("sw11", "11 m", 25_670_000, 26_100_000, 25_800_000, "am", 5000),
    ("swall", "All SW", 1_700_000, 30_000_000, 9_600_000, "am", 5000),
]
for _k, _lab, _lo, _hi, _f, _m, _s in SW_BANDS:
    BANDS[_k] = {"label": _lab, "lo": _lo, "hi": _hi, "freq": _f, "step": _s, "grid": None, "modes": SW_MODES,
                 "mode": _m, "group": "sw"}
# the band buttons that open a menu: name, menu title, the bands in it, the one used when nothing was saved
GROUPS = {"ham": ("Ham bands (US)", HAM_BANDS, "ham20"), "sw": ("Shortwave broadcast bands", SW_BANDS, "sw31")}
BAND_ORDER = ["fm", "am", "wx", "cb", "gmrs", "murs", "emerg", "ham", "sw", "aprs", "sens"]   # the B key goes round in
# this order (ham / sw: the last one used)
MODE_LABEL = {"am": "AM", "nfm": "FM", "cbfm": "FM", "usb": "USB", "lsb": "LSB", "ism": "Data"}
DATA_BANDS = ("aprs", "sens")      # these show what they decode in place of the waterfall
DATA_ROWS = 7                      # as many as fit the waterfall area
# the part of the view a mode listens to, Hz from the tuned frequency (drawn as two dim lines)
EDGES = {"am": (-5000, 5000), "wx": (-8500, 8500), "nfm": (-8000, 8000), "cbfm": (-5000, 5000),
         "usb": (0, 2700), "lsb": (-2700, 0)}
WX_CHANNELS = [162_400_000 + 25_000 * i for i in range(7)]         # WX1 .. WX7
CB_CHANNELS = [26_965_000, 26_975_000, 26_985_000, 27_005_000, 27_015_000, 27_025_000, 27_035_000, 27_055_000,
               27_065_000, 27_075_000, 27_085_000, 27_105_000, 27_115_000, 27_125_000, 27_135_000, 27_155_000,
               27_165_000, 27_175_000, 27_185_000, 27_205_000, 27_215_000, 27_225_000, 27_255_000, 27_235_000,
               27_245_000, 27_265_000, 27_275_000, 27_285_000, 27_295_000, 27_305_000, 27_315_000, 27_325_000,
               27_335_000, 27_345_000, 27_355_000, 27_365_000, 27_375_000, 27_385_000, 27_395_000, 27_405_000]


def is_ham(band):
    return isinstance(band, str) and BANDS.get(band, {}).get("group") == "ham"


def group_of(band):
    """The band button a band belongs to: "ham" for every ham band, "sw" for shortwave, else the band itself."""
    return BANDS.get(band, {}).get("group") or band if isinstance(band, str) else band


MARGIN = 0.10                   # tuning goes this share of the band's width past each edge (at least MARGIN_MIN)
MARGIN_MIN = 25_000


def segments(band):
    """The stretches tuning covers in a band, each its official edges plus a margin each side, to hear just past them
    (10 % of its width, at least 25 kHz). Most bands are one stretch; MURS is two (channels 1-3 and 4-5, with 2.6 MHz of
    nothing between them, which tuning jumps over). Weather has no margin: its edges already sit 25 kHz past WX1 and
    WX7, and its fixed view ends there."""
    b = BANDS[band]
    out = []
    for lo, hi in b.get("segments") or [(b["lo"], b["hi"])]:
        m = 0 if band == "wx" else EMERG_WINDOW if band == "emerg" else max(int((hi - lo) * MARGIN), MARGIN_MIN)
        out.append((max(lo - m, FMIN), min(hi + m, FMAX)))
    return out


def limits(band):
    """How far tuning goes in a band, lowest to highest (see segments)."""
    s = segments(band)
    return s[0][0], s[-1][1]


def band_edges(band):
    """The band's official edges (drawn dashed). None on the emergency channels (each is its own "band")."""
    if band == "emerg":
        return []
    b = BANDS[band]
    return [e for seg in (b.get("segments") or [(b["lo"], b["hi"])]) for e in seg]


def rx_view(band):
    """The ham and shortwave bands are shown whole (the wide view), margins included. None for the others."""
    return limits(band) if BANDS[band].get("group") in GROUPS else None


def rx_mode(st, band=None):
    """The receiver mode for a band: its chosen mode where it has a choice, the channel's own on the emergency
    channels, else fm, am or wx."""
    band = band or st["band"]
    if band == "emerg":
        f = st["freq"] if band == st["band"] else st["bands"]["emerg"]["freq"]
        return EMERG_CHANNELS[EMERG_FREQS.index(emerg_channel(f))][2]
    return st["modes"][band] if "modes" in BANDS[band] else band


def emerg_channel(hz):
    """The emergency channel a frequency belongs to: the nearest one."""
    return min(EMERG_FREQS, key=lambda f: abs(f - hz))


def group_next(band, hz, cur):
    """Ham and shortwave: tuning past a band's end goes on into the next band of the group (the gap between them
    skipped), and a frequency inside another band of the group goes there. Returns (band, frequency), or None to stay
    in this band. Only when already at the end: a step that crosses it stops at the end first."""
    grp = BANDS.get(band, {}).get("group")
    if grp not in GROUPS or band == "swall":
        return None
    lo, hi = limits(band)
    if lo <= hz <= hi:
        return None
    keys = [k for k, *_ in GROUPS[grp][1] if k != "swall"]
    for k in keys:
        l, h = limits(k)
        if k != band and l <= hz <= h:
            return k, hz
    i = keys.index(band)
    if hz > hi and cur >= hi and i + 1 < len(keys):
        return keys[i + 1], limits(keys[i + 1])[0]
    if hz < lo and cur <= lo and i > 0:
        return keys[i - 1], limits(keys[i - 1])[1]
    return None
# the scanner: the smallest step it uses per mode (a finer tuning step is kept for tuning, not for scanning), and the
# part of the spectrum a station fills, (offset from the tuned frequency, half width), Hz
SCAN_STEP_MIN = {"fm": 100_000, "am": 1000, "nfm": 5000, "cbfm": 5000, "usb": 1000, "lsb": 1000, "wx": 5000,
                 "ism": 10000}
SCAN_SHAPE = {"fm": (0, 60_000), "am": (0, 4000), "nfm": (0, 5000), "cbfm": (0, 4000), "wx": (0, 5000),
              "usb": (1500, 1500), "lsb": (-1500, 1500), "ism": (0, 50_000)}
SCAN_STOP_DB = {"fm": 6.0}      # how far above the noise counts as a station (broadcast FM spreads its power wide);
#                                 else scanner.STOP_DB


def scan_list(band, step, mode):
    """What the scanner goes through on a band: its channels where it has them (weather, CB, GMRS with the repeater
    inputs, MURS), else every step across the band's tuning range."""
    chans = sorted(f for _, f in channel_labels(band))
    if chans:
        return chans
    lo, hi = limits(band)
    if band == "fm":                       # US FM stations sit on odd tenths (88.1, 88.3 ... 107.9 MHz): scan those,
        first = -(-(lo - 100_000) // 200_000) * 200_000 + 100_000      # whatever the tuning step is
        return list(range(first, hi + 1, 200_000))
    step = max(int(step), SCAN_STEP_MIN.get(mode, 1000))
    first = -(-lo // step) * step
    return list(range(first, hi + 1, step))

OVERLOAD_PCT = 0.05             # the overload warning: more than this share of samples clipped (a few are harmless)
# Auto gain: walk the manual gain steps until the converter is used well without clipping. Measured on a V4: FM
# broadcast fills it to about 32 (of 127) at 20.7 dB and clips from 28 dB; quiet bands stay under 5 even at full gain,
# so there auto gain goes all the way up.
AGC_CLIP = 0.02                 # % of samples clipped: above this, gain down
AGC_HIGH = 45.0                 # converter level above this: gain down
AGC_LOW = 18.0                  # below this (and nothing clipped): gain up
AGC_DOWN_EVERY = 0.4            # seconds between steps down (overload is fixed fast)
AGC_UP_EVERY = 0.8              # and up (slower, so it settles instead of hunting)


def agc_step(clip_pct, level):
    """How many gain steps auto gain moves now: negative down, positive up, 0 stay."""
    if clip_pct > 1.0:
        return -3
    if clip_pct > AGC_CLIP or level > AGC_HIGH:
        return -1
    if level < AGC_LOW and clip_pct <= AGC_CLIP / 4:
        return 3 if level < AGC_LOW / 3 else 1
    return 0
AUTO_SECONDS = 1.2             # auto tune: how long it averages the spectrum
AUTO_MIN_DB = 8.0               # and how far above the noise a signal must stand to be tuned to
AUTO_DC_GUARD = 5000            # it never picks the dongle's own DC spike (this close to the dongle's center)
AUTO_EDGE = 0.45                # nor the rolled-off edges of the view (beyond this fraction of the rate)


def find_strongest(row_db, center, rate, lo, hi):
    """The strongest signal in one averaged spectrum row (dB bins, lowest frequency first), inside the band lo..hi,
    away from the DC spike and the edges. Returns (frequency Hz, dB above the noise) or None when nothing qualifies.
    The frequency is refined between bins (a parabola through the peak and its neighbours)."""
    row = np.asarray(row_db, dtype=np.float64)
    n = len(row)
    freqs = center + (np.arange(n) - n // 2) * (rate / n)
    ok = (freqs >= lo) & (freqs <= hi) & (np.abs(freqs - center) > max(AUTO_DC_GUARD, 2 * rate / n)) \
        & (np.abs(freqs - center) < AUTO_EDGE * rate)
    if ok.sum() < 3:
        return None
    noise = float(np.percentile(row[ok], 30))
    i = int(np.argmax(np.where(ok, row, -1e9)))
    f = freqs[i]
    if 0 < i < n - 1:
        a, b, c = row[i - 1], row[i], row[i + 1]
        den = a - 2 * b + c
        if den < 0:
            f += 0.5 * (a - c) / den * (rate / n)
    return float(f), float(row[i] - noise)


def auto_target(f, mode):
    """Where to tune for a signal peak at f: broadcast FM on its 100 kHz channel; SSB with the dial 1 kHz off the
    peak (the voice sits above the dial on USB, below it on LSB); the others on the carrier, to 100 Hz."""
    if mode == "fm":
        return round(f / 100_000) * 100_000
    if mode == "usb":
        return round((f - 1000) / 100) * 100
    if mode == "lsb":
        return round((f + 1000) / 100) * 100
    return round(f / 100) * 100


def snap(hz, band, toward=0):
    """Clamp a frequency into the band and, where the band has a channel grid, onto the nearest channel. A frequency
    in the gap between two stretches (MURS) jumps to the next stretch in the direction it was tuned (toward > 0: up),
    landing on that stretch's official edge (MURS: channel 4 going up, channel 3 going down); else the nearer one.
    Emergency channels: a frequency near a channel (EMERG_WINDOW) stays as it is; anything else stays near the
    channel it was tuned from (never a jump to another channel)."""
    b = BANDS[band]
    hz = int(round(hz))
    if band == "emerg":
        if any(abs(hz - f) <= EMERG_WINDOW for f in EMERG_FREQS):
            return hz
        ch = emerg_channel(hz - int(round(toward)))
        return min(max(hz, ch - EMERG_WINDOW), ch + EMERG_WINDOW)
    if b["grid"]:
        hz = int(round(hz / b["grid"])) * b["grid"]
    segs = segments(band)
    hz = min(max(hz, segs[0][0]), segs[-1][1])
    official = b.get("segments") or [(b["lo"], b["hi"])]
    for k in range(len(segs) - 1):
        if segs[k][1] < hz < segs[k + 1][0]:
            up, down = official[k + 1][0], official[k][1]
            if toward > 0:
                return up
            if toward < 0:
                return down
            return down if hz - segs[k][1] <= segs[k + 1][0] - hz else up
    return hz
GAINS = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8,
         33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6]
BG, FG, DIM, GOOD, WARN = (12, 16, 24), (225, 232, 245), (130, 142, 165), (110, 220, 140), (240, 170, 90)
SW, SH = 1280, 720
PX, PW = 50, 1180                 # plot left edge and width
SY0, SY1 = 92, 396                # spectrum plot top and bottom
WY0, WY1 = 426, 650               # waterfall top and bottom (a quarter shorter than it was, the spectrum taller)
PRIO_EVERY = 3                 # while scanning, look at the priority channel this often (seconds)
PRIO_LOOK = 0.5                # for this long (same band and mode)
PRIO_LOOK_FAR = 1.2            # or this long (another band or mode: the dongle has to change more)
FAV_MAX = 16                      # favourites (two rows of eight in their panel)
FAV_NAME_MAX = 16
LOG_SHOWN = 12                    # activity log entries in its panel
HAM_PANEL = pygame.Rect(PX + 30, SY0 + 10, PW - 60, 250)          # the ham band menu


def log(*a):
    print("[sdr %s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def read_first(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def load_state(path):
    st = {"band": "fm", "freq": 100_000_000, "gain": 20.7, "step": 100000, "floor": -80.0, "top": -20.0,
          "volume": 0.7, "muted": False, "squelch": None,
          "bands": {k: {"freq": b["freq"], "step": b["step"]} for k, b in BANDS.items()},
          "modes": {k: b["mode"] for k, b in BANDS.items() if "modes" in b}, "ham": "ham20", "sw": "sw31",
          "favs": [], "autorec": True, "nr": False, "notch": False, "prio": None, "agc": False}
    try:
        with open(path) as f:
            st.update({k: v for k, v in json.load(f).items() if k in st})
    except (OSError, ValueError):
        pass
    if st["band"] not in BANDS:
        st["band"] = "fm"
    st["freq"] = int(min(max(st["freq"], FMIN), FMAX))
    if st["step"] not in STEPS:
        st["step"] = BANDS[st["band"]]["step"]
    # keep the live frequency inside its band, and the other band's remembered values sane
    b = BANDS[st["band"]]
    if not limits(st["band"])[0] <= st["freq"] <= limits(st["band"])[1]:
        st["freq"], st["step"] = b["freq"], b["step"]
    st["freq"] = snap(st["freq"], st["band"])
    if b["grid"]:
        st["step"] = b["step"]                                      # a channel-grid band has one fixed step
    mem = st["bands"] if isinstance(st["bands"], dict) else {}
    st["bands"] = {}
    for k, bb in BANDS.items():
        m = mem.get(k) if isinstance(mem.get(k), dict) else {}
        f, s = m.get("freq"), m.get("step")
        ok = isinstance(f, (int, float)) and limits(k)[0] <= f <= limits(k)[1]
        st["bands"][k] = {"freq": snap(f, k) if ok else bb["freq"],
                          "step": bb["step"] if bb["grid"] or s not in STEPS else s}
    try:
        st["volume"] = min(max(float(st["volume"]), 0.0), 1.0)
    except (TypeError, ValueError):
        st["volume"] = 0.7
    st["muted"] = bool(st["muted"])
    st["agc"] = bool(st["agc"])
    if st["gain"] is None:                              # the dongle's own automatic gain, from before: now auto gain
        st["agc"], st["gain"] = True, 20.7
    try:
        st["gain"] = min(GAINS, key=lambda g: abs(g - float(st["gain"])))
    except (TypeError, ValueError):
        st["gain"] = 20.7
    if st["squelch"] not in SQUELCH:
        st["squelch"] = None
    saved = st["modes"] if isinstance(st["modes"], dict) else {}
    st["modes"] = {k: saved[k] if saved.get(k) in b["modes"] else b["mode"] for k, b in BANDS.items() if "modes" in b}
    for g, (_t, _bands, first) in GROUPS.items():       # the last band used in each menu
        if group_of(st["band"]) == g:
            st[g] = st["band"]
        elif not (isinstance(st[g], str) and group_of(st[g]) == g):
            st[g] = first
    favs = []                                           # favourites: kept only if they still make sense
    for f in st["favs"] if isinstance(st["favs"], list) else []:
        if not isinstance(f, dict) or f.get("band") not in BANDS or not isinstance(f.get("freq"), (int, float)):
            continue
        lo, hi = limits(f["band"])
        if not lo <= f["freq"] <= hi:
            continue
        bm = BANDS[f["band"]].get("modes")
        favs.append({"name": str(f.get("name") or "")[:FAV_NAME_MAX], "band": f["band"], "freq": int(f["freq"]),
                     "mode": (f.get("mode") if f.get("mode") in bm else BANDS[f["band"]]["mode"]) if bm else None})
    st["favs"] = favs[:FAV_MAX]
    st["autorec"] = bool(st["autorec"])
    st["nr"], st["notch"] = bool(st["nr"]), bool(st["notch"])
    p = st["prio"]                                  # the priority channel: one of the favourites
    st["prio"] = None
    if isinstance(p, dict):
        for f in st["favs"]:
            if f["band"] == p.get("band") and f["freq"] == p.get("freq"):
                st["prio"] = {"band": f["band"], "freq": f["freq"], "mode": f["mode"]}
    return st


def save_state(path, st):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, path)
    except OSError as e:
        log("could not save state:", e)


def fmt_mhz(hz):
    return "%.6f" % (hz / 1e6)


def freq_text(hz, am):
    """The big readout: AM in kHz, FM in MHz."""
    return "%g kHz" % (hz / 1e3) if am else fmt_mhz(hz) + " MHz"


def step_text(hz):
    """The tuning step for the screen: 25 kHz, 500 Hz, 1 MHz."""
    return "%d Hz" % hz if hz < 1000 else "%g MHz" % (hz / 1e6) if hz >= 1000000 else "%g kHz" % (hz / 1e3)


def wx_channel(hz):
    """1 to 7 for a weather-radio channel frequency, else None."""
    for i, f in enumerate(WX_CHANNELS):
        if abs(hz - f) < 1:
            return i + 1
    return None


def cb_channel(hz):
    """1 to 40 for a CB channel frequency, else None."""
    for i, f in enumerate(CB_CHANNELS):
        if abs(hz - f) < 1:
            return i + 1
    return None


def channel_labels(band):
    """The channel names and frequencies a band shows above its channels: WX1..WX7, CB 1..40, FRS/GMRS 1..22 and the
    repeater inputs 15R..22R, MURS 1..5. Empty for the other bands."""
    if band == "wx":
        return [("WX%d" % (i + 1), f) for i, f in enumerate(WX_CHANNELS)]
    if band == "sens":
        return list(zip(SENSOR_NAMES, SENSOR_CHANNELS))
    if band == "emerg":
        return [(n, f) for n, f, _ in EMERG_CHANNELS]
    nums = {"cb": CB_CHANNELS, "gmrs": GMRS_CHANNELS, "murs": MURS_CHANNELS}.get(band, [])
    out = [("%d" % (i + 1), f) for i, f in enumerate(nums)]
    if band == "gmrs":
        out += [("%dR" % (i + 15), f) for i, f in enumerate(GMRS_INPUTS)]
    return out


def readout_text(hz, band):
    """The big readout for a band: the channel bands show the channel name too, WX3  162.450 MHz, CH19  27.185 MHz,
    CH5  462.6625 MHz, CH15R  467.5500 MHz."""
    if band == "wx":
        ch = wx_channel(hz)
        return ("WX%d  " % ch if ch else "") + "%.3f MHz" % (hz / 1e6)
    if band in ("cb", "gmrs", "murs"):
        name = next((n for n, f in channel_labels(band) if abs(hz - f) < 1), None)
        fmt = "%.4f MHz" if band == "gmrs" else "%.3f MHz"
        return "CH%s  %s" % (name, fmt % (hz / 1e6)) if name else fmt_mhz(hz) + " MHz"
    if band == "emerg":
        name = EMERG_CHANNELS[EMERG_FREQS.index(emerg_channel(hz))][0]
        return "%s  %.4f MHz" % (name, hz / 1e6)
    return freq_text(hz, band == "am")


CHANNEL_TYPING = {"wx": WX_CHANNELS, "cb": CB_CHANNELS, "gmrs": GMRS_CHANNELS, "murs": MURS_CHANNELS,
                  "sens": SENSOR_CHANNELS, "emerg": EMERG_FREQS}


def parse_typed(text, band):
    """What was typed after F, as Hz: kHz on AM, MHz on FM and the ham bands; on a channel band a channel number
    (weather 1-7, CB 1-40, FRS/GMRS 1-22, MURS 1-5; no decimal point), or MHz. Raises ValueError for text that is not
    a number."""
    v = float(text)
    if band == "am":
        return v * 1e3
    chans = CHANNEL_TYPING.get(band)
    if chans and "." not in text and 1 <= v <= len(chans):
        return float(chans[int(v) - 1])
    return v * 1e6


TYPE_PROMPT = {"fm": "MHz", "am": "kHz", "wx": "channel 1-7 or MHz", "cb": "channel 1-40 or MHz",
               "gmrs": "channel 1-22 or MHz", "murs": "channel 1-5 or MHz",
               "emerg": "channel 1-%d or MHz" % len(EMERG_CHANNELS),
               "sens": "1 = 315, 2 = 433.92, 3 = 915, or MHz"}   # else MHz


def write_alert(path, al, ends):
    """A weather alert for the launcher: its status bar shows it until it expires, also after this app has closed."""
    end = time.strftime("%H:%M", time.localtime(ends))
    text = "%s%s until %s  -  %d area%s  (%s)" % (
        "TEST: " if al["test"] else "", al["event_name"].upper(), end, len(al["areas"]),
        "" if len(al["areas"]) == 1 else "s", "NWS" if al["org"] == "WXR" else al["org_name"])
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"text": text, "expires": ends, "warning": bool(al["warning"]), "test": bool(al["test"]),
                       "header": al["header"]}, f)
        os.replace(tmp, path)
    except OSError as e:
        log("could not write the alert for the launcher:", e)


def ago(t, now):
    """How long ago, short: 12 s, 5 min, 2 h."""
    s = max(0, now - t)
    return "%d s" % s if s < 90 else "%d min" % (s / 60) if s < 5400 else "%d h" % (s / 3600)


def aprs_line(p, now):
    """One APRS station for the list: when, call, what it is, where, and its weather, message or comment."""
    import aprs
    what = aprs.describe(p["symbol"]) or p["kind"]
    where = ""
    if p["lat"] is not None:
        where = "%.4f %s %.4f %s" % (abs(p["lat"]), "N" if p["lat"] >= 0 else "S", abs(p["lon"]),
                                     "E" if p["lon"] >= 0 else "W")
    w = p.get("wx") or {}
    wx = []
    if "temp_f" in w:
        wx.append("%d F" % w["temp_f"])
    if w.get("wind_mph") is not None:
        wx.append("wind %d mph" % w["wind_mph"] + (" from %d deg" % w["wind_dir"] if "wind_dir" in w else ""))
    if "gust_mph" in w:
        wx.append("gust %d" % w["gust_mph"])
    if "humidity" in w:
        wx.append("%d %%" % w["humidity"])
    if "pressure" in w:
        wx.append("%.0f mb" % w["pressure"])
    extra = "  ".join(wx) or p.get("text") or p.get("comment") or ""
    return "%6s   %-10s %-11s %-22s %s%s" % (ago(p["time"], now), p["who"][:10], what[:11], where, extra,
                                            "   (x%d)" % p["count"] if p.get("count", 1) > 1 else "")


def sensor_line(d, now):
    """One sensor for the list: when, model, id / channel, its readings, how often heard, on which frequency."""
    ident = ("id %s" % d["id"] if d["id"] != "" else "") + (" ch %s" % d["channel"] if d["channel"] != "" else "")
    return "%6s   %-22s %-12s %s   (x%d, %s MHz)" % (ago(d["time"], now), d["model"][:22], ident.strip(), d["text"],
                                                    d["count"], ("%.2f" % (d["freq"] / 1e6)).rstrip("0").rstrip(".")
                                                    if d.get("freq") else "?")


def dongle_text(dongles):
    if not dongles:
        return ""
    d = dongles[0]
    return "%s, serial %s%s" % (d.model, d.serial or "-", " (+%d more)" % (len(dongles) - 1) if len(dongles) > 1 else "")


def main():
    data_dir = os.environ.get("BANDWAGON_APP_DATA", "/tmp/sdr-data")
    try:
        os.makedirs(data_dir, exist_ok=True)
    except OSError as e:
        log("data dir not writable:", e)
    state_path = os.path.join(data_dir, "state.json")
    st = load_state(state_path)
    model = sdr_tier.read_model()
    tier, how = sdr_tier.pick(model, data_dir)
    log("start version", VERSION, "model", model, "tier", tier, "(%s)" % how, "cores", os.cpu_count())

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    # Start only the display and fonts. The all-in-one pygame start-up also starts pygame's own audio mixer,
    # which opens the sound card and holds it, so the app's own audio output (aplay) could never open it.
    pygame.display.init()
    pygame.font.init()
    dummy = os.environ.get("SDL_VIDEODRIVER") == "dummy"
    try:
        scr = pygame.display.set_mode((SW, SH), 0 if dummy else pygame.FULLSCREEN | pygame.SCALED)
    except pygame.error as e:
        log("display open failed:", e)
        return 2
    pygame.display.set_caption("SDR Receiver")
    f_big, f_mid, f_sm = pygame.font.Font(None, 60), pygame.font.Font(None, 30), pygame.font.Font(None, 22)
    log("display open", scr.get_size(), "driver", pygame.display.get_driver())

    row_hz = 20 if tier == "full" else 10
    RATE = receiver.RATE if tier == "full" else receiver.RATE_LIGHT      # light tier: half the radio data, same audio
    factory = None
    if os.environ.get("SDR_SIMULATE"):                    # no hardware needed: a built-in looping FM test signal
        import sim
        factory = sim.SimDevice
        log("SIMULATED dongle (SDR_SIMULATE is set)")
    rx = receiver.Receiver(rate=RATE, fft_n=1024, row_hz=row_hz, enable_audio=True, device_factory=factory)
    rx.volume, rx.muted, rx.squelch_db = st["volume"], st["muted"], st["squelch"]
    if rx.aprs is not None:                         # every packet / reading is also kept in a log file
        rx.aprs.log_path = os.path.join(data_dir, "aprs.log")
        rx.sensors.log_path = os.path.join(data_dir, "sensors.log")
    rx.set_mode(rx_mode(st), st["freq"], view=rx_view(st["band"]))
    rx.set_gain(st["gain"])
    rx.start()
    watcher = dongle.Watcher()
    dongles, _ = watcher.poll()
    log("dongle:", dongles[0] if dongles else "none")

    pal = spectrum.make_palette()
    wf = pygame.Surface((PW, WY1 - WY0))
    wf.fill(tuple(int(v) for v in pal[0]))
    row_surf = pygame.Surface((PW, 1))
    disp = None
    center = st["freq"]
    entering = None                                 # text while typing a frequency
    dirty_at = 0.0
    agc_at = 0.0                                    # when auto gain last moved
    last_scan = last_log = time.time()
    t0 = time.time()
    autoquit = float(os.environ.get("SDR_AUTOQUIT", "0") or 0)
    shot = os.environ.get("SDR_SHOT", "")
    frames = 0
    code = None

    def retune(hz, by_scan=False):
        nonlocal dirty_at
        if not by_scan:
            stop_scan()                                                # tuning by hand ends a scan
            nxt = group_next(st["band"], hz, st["freq"])               # ham / SW: on into the next band
            if nxt is not None:
                switch_band(nxt[0], freq=nxt[1])
                return
        st["freq"] = snap(hz, st["band"], hz - st["freq"])            # inside the band, on a channel where it has them
        if st["band"] == "emerg":
            rx.set_mode(rx_mode(st), st["freq"])                       # each emergency channel has its own mode
        else:
            rx.set_freq(st["freq"])
        dirty_at = time.time()

    def switch_band(name, by_scan=False, freq=None):
        nonlocal dirty_at, entering
        if name == st["band"] or name not in BANDS:
            return
        if not by_scan:
            stop_scan()
        st["bands"][st["band"]] = {"freq": st["freq"], "step": st["step"]}       # remember where this band was
        st["band"] = name
        if group_of(name) in GROUPS:
            st[group_of(name)] = name                                 # the B key comes back to this ham / SW band
        mem = st["bands"][name]
        st["freq"], st["step"] = mem["freq"], mem["step"]
        if freq is not None:                                          # tuned on into it: at its edge
            st["freq"] = snap(freq, name)
        entering = None
        rx.set_mode(rx_mode(st), st["freq"], view=rx_view(name))     # mode, frequency and view change together
        log("band", name, "freq", st["freq"], "mode", rx_mode(st))
        dirty_at = time.time()

    def set_band_mode(mode, by_scan=False):
        """USB / LSB / AM / FM on the ham bands, AM / FM on CB."""
        nonlocal dirty_at
        b = st["band"]
        if mode not in BANDS[b].get("modes", ()) or mode == st["modes"][b]:
            return
        if not by_scan:
            stop_scan()
        st["modes"][b] = mode
        rx.set_mode(mode, st["freq"])
        log("mode", mode, "band", b)
        dirty_at = time.time()

    def set_gain(g):
        nonlocal dirty_at
        st["gain"] = g
        rx.set_gain(g)
        dirty_at = time.time()

    def vol_step(d):
        nonlocal dirty_at
        st["volume"] = round(min(max(st["volume"] + 0.05 * d, 0.0), 1.0), 2)
        st["muted"] = False
        rx.volume, rx.muted = st["volume"], False
        dirty_at = time.time()

    def toggle_mute():
        nonlocal dirty_at
        st["muted"] = not st["muted"]
        rx.muted = st["muted"]
        dirty_at = time.time()

    def squelch_step(d):
        nonlocal dirty_at
        i = SQUELCH.index(st["squelch"]) + d
        st["squelch"] = SQUELCH[min(max(i, 0), len(SQUELCH) - 1)]
        rx.squelch_db = st["squelch"]
        dirty_at = time.time()

    scan = None                                     # the Scanner while scanning
    favscan = None                                  # the ListScan while scanning the favourites
    auto = None                                    # {"until": time, "rows": [...], "center", "rate"} while auto tuning
    note = ["", 0.0]                                # a short message over the spectrum: [text, show until]
    menu = None                                     # the panel that is open: None, "ham", "sw", "favs" or "log"
    naming = None                                   # the name being typed for a new favourite
    fav_remove = False                              # favourites panel: a click removes instead of tuning
    activity_path = os.path.join(data_dir, "activity.csv")
    hits = activity.read(activity_path)             # the activity log, newest first
    hit = None                                      # the signal the scan is stopped on now
    rec_dir = os.path.join(data_dir, "recordings")
    rec = recorder.Recorder(rec_dir)
    rx.recorder = rec
    rx.cleaner.nr, rx.cleaner.notch = st["nr"], st["notch"]
    fav_prio = False                                # favourites panel: a click makes that one the priority channel
    prio = None                                     # a look at the priority channel in progress (while scanning)
    prio_next = [0.0]                               # when the next look is due
    alert_shown = [None, None]                      # the alert header on screen, and the one closed
    if os.environ.get("SDR_FAKE_ALERT") and rx.same is not None:   # tests: an alert as if just received
        rx.same.alerts.insert(0, same.describe(os.environ["SDR_FAKE_ALERT"]))
    rec_manual = False                              # the recording now running was started with the Rec button
    rds_seen = [("", "")]                           # the RDS name and text last logged
    tone_seen = [""]                                # the CTCSS/DCS last logged

    def say(text, seconds=8.0):
        note[0], note[1] = text, time.time() + seconds

    def toggle_rec():
        nonlocal rec_manual
        if rec.active:
            got = rec.stop()
            rec_manual = False
            if got:
                say("Recording saved: %s (%.0f s)" % got, 5.0)
                log("recording stopped", got[0], "%.1f s" % got[1])
        else:
            name = rec.start(st["band"], st["freq"])
            rec_manual = name is not None
            say("Recording..." if name else "Cannot write the recording", 3.0)
            log("recording started", name)

    def play(name):
        """Play a recording instead of the radio; the same one again stops it."""
        if rx.player is not None and rx.player.name == name:
            rx.player = None
            log("playback stopped", name)
            return
        try:
            p = recorder.Player(os.path.join(rec_dir, name))
        except (OSError, EOFError, Exception):         # noqa: BLE001 - a deleted or broken file
            say("That recording is gone (the oldest are deleted to save space)", 5.0)
            return
        rx.player = p
        say("Playing %s (%.0f s) - Play again to stop" % (name, p.seconds), min(p.seconds + 1, 600))
        log("playback", name, "%.1f s" % p.seconds)

    def hit_start(level):
        nonlocal hit
        hit_end()
        hit = {"t": time.time(), "band": st["band"], "freq": st["freq"], "level": round(float(level), 1), "rec": ""}
        if st["autorec"] and not (rec.active and rec_manual):          # a scan stop is recorded while it lasts
            hit["rec"] = rec.start(st["band"], st["freq"]) or ""

    def hit_end():
        """The scan has left the signal it stopped on: into the activity log, with how long it lasted."""
        nonlocal hit
        if hit is not None:
            if hit["rec"] and rec.active and rec.name == hit["rec"]:
                rec.stop()
            entry = dict(hit, secs=round(time.time() - hit["t"], 1))
            hits.insert(0, entry)
            del hits[activity.KEEP:]
            activity.append(activity_path, entry)
            log("activity", entry["band"], entry["freq"], "%+.1f dB" % entry["level"], "%.1f s" % entry["secs"],
                "rec", entry["rec"] or "-")
            hit = None

    def go_to(band, freq, mode=None, by_scan=False):
        """Tune to a favourite or a logged signal: its band, its mode (where the band has a choice), its frequency."""
        switch_band(band, by_scan)
        if mode:
            set_band_mode(mode, by_scan)
        retune(freq, by_scan)

    def fav_here():
        mode = st["modes"].get(st["band"])
        return {"name": "", "band": st["band"], "freq": st["freq"], "mode": mode}

    def fav_label(f):
        return f["name"] or readout_text(f["freq"], f["band"]).replace(" MHz", "").replace(" kHz", "")

    def start_favscan():
        nonlocal favscan
        stop_scan()
        if not st["favs"]:
            say("No favourites yet: open FAVS and press Save here", 6.0)
            return
        favscan = scanner.ListScan(len(st["favs"]))
        f = st["favs"][0]
        go_to(f["band"], f["freq"], f["mode"], by_scan=True)
        favscan.tuned(time.time())
        say("Scanning %d favourites..." % len(st["favs"]), 3600.0)
        log("favourite scan start", len(st["favs"]))

    def favscan_row(c, row):
        """Give the favourite scan one spectrum row (the level at the favourite now tuned) and do what it says."""
        mode = rx_mode(st)
        view = rx_view(st["band"])
        here = abs(st["freq"] - c) <= receiver.WIDE_EDGE * rx.row_rate if view else \
            c == receiver.center_for(mode, st["freq"])
        if not here:                                                 # a row from before the last retune
            return
        off, half = SCAN_SHAPE.get(mode, (0, 5000))
        lv = scanner.RowLevels(row, c, rx.row_rate).peak(st["freq"] + off, half)
        act = favscan.feed(lv, time.time(), SCAN_STOP_DB.get(mode, scanner.STOP_DB))
        if act == "hold":
            hit_start(lv)
            f = st["favs"][favscan.i]
            say("Favourite scan stopped on %s (%+.0f dB) - Scan to stop" % (fav_label(f), lv), 3600.0)
            log("favourite hold", fav_label(f), st["freq"], "%+.1f dB" % lv)
        elif act == "next":
            hit_end()
            f = st["favs"][favscan.i]
            go_to(f["band"], f["freq"], f["mode"], by_scan=True)
            favscan.tuned(time.time())
            say("Scanning %d favourites..." % len(st["favs"]), 3600.0)

    def fav_click(name):
        """A button in the favourites panel."""
        nonlocal naming, fav_remove, fav_prio, dirty_at
        if name == "favsave":
            if len(st["favs"]) >= FAV_MAX:
                say("Favourites are full (%d): remove one first" % FAV_MAX, 6.0)
            else:
                naming = ""
        elif name == "favscan":
            close_menu()
            start_favscan()
        elif name == "favdel":
            fav_remove, fav_prio = not fav_remove, False
        elif name == "favprio":
            fav_prio, fav_remove = not fav_prio, False
        elif name.startswith("fav-"):
            i = int(name[4:])
            if i >= len(st["favs"]):
                return
            f = st["favs"][i]
            if fav_remove:
                stop_scan()
                log("favourite removed", fav_label(f))
                if is_prio(f):
                    st["prio"] = None
                del st["favs"][i]
                dirty_at = time.time()
            elif fav_prio:
                st["prio"] = None if is_prio(f) else {"band": f["band"], "freq": f["freq"], "mode": f["mode"]}
                fav_prio = False
                dirty_at = time.time()
                say("Priority channel: %s - checked every %d s while scanning" % (fav_label(f), PRIO_EVERY)
                    if st["prio"] else "No priority channel", 5.0)
                log("priority", fav_label(f) if st["prio"] else "none")
            else:
                f = st["favs"][i]
                close_menu()
                go_to(f["band"], f["freq"], f["mode"])
                log("favourite", fav_label(f), f["band"], f["freq"])

    def save_fav(name):
        nonlocal dirty_at
        stop_scan()
        f = fav_here()
        f["name"] = name.strip()[:FAV_NAME_MAX]
        st["favs"].append(f)
        dirty_at = time.time()
        say("Saved: %s" % fav_label(f), 4.0)
        log("favourite saved", fav_label(f), f["band"], f["freq"], f["mode"])

    def toggle_scan():
        """S / the Scan button: start scanning the band from the frequency after this one, or stop."""
        nonlocal scan
        if scan is not None or favscan is not None:
            stop_scan()
            say("Scan stopped", 3.0)
            return
        band, mode = st["band"], rx_mode(st)
        freqs = scan_list(band, st["step"], mode)
        if not freqs:
            return
        view = rx_view(band)
        if view:
            def where(f, c):
                return receiver.wide_center(f, view, rx.rate, c)
        else:
            def where(f, c):
                return receiver.center_for(mode, f)
        off, half = SCAN_SHAPE.get(mode, (0, 5000))
        scan = scanner.Scanner(freqs, st["freq"], where, half, off, SCAN_STOP_DB.get(mode, scanner.STOP_DB))
        retune(scan.freq, by_scan=True)
        chans = bool(channel_labels(band))
        say("Scanning %d %s..." % (len(freqs), "channels" if chans else "frequencies, %s apart" %
                                   step_text(freqs[1] - freqs[0]) if len(freqs) > 1 else "frequency"), 3600.0)
        log("scan start band", band, "freqs", len(freqs), "from", scan.freq)

    def is_prio(f):
        p = st["prio"]
        return p is not None and f["band"] == p["band"] and f["freq"] == p["freq"]

    def prio_due(now):
        """While scanning: time to look at the priority channel? Then go there for a moment."""
        nonlocal prio
        p = st["prio"]
        if p is None or prio is not None or (scan is None and favscan is None) or now < prio_next[0]:
            return
        prio_next[0] = now + PRIO_EVERY
        if st["band"] == p["band"] and st["freq"] == p["freq"]:
            return
        far = p["band"] != st["band"] or (p["mode"] and p["mode"] != st["modes"].get(p["band"]))
        prio = {"back": (st["band"], st["freq"], st["modes"].get(st["band"])), "busy": False, "last": 0.0,
                "until": now + (PRIO_LOOK_FAR if far else PRIO_LOOK)}
        go_to(p["band"], p["freq"], p["mode"], by_scan=True)

    def prio_row(c, row):
        """A spectrum row while looking at the priority channel: stay while it is busy, else go back to the scan."""
        mode = rx_mode(st)
        view = rx_view(st["band"])
        here = abs(st["freq"] - c) <= receiver.WIDE_EDGE * rx.row_rate if view else \
            c == receiver.center_for(mode, st["freq"])
        if not here:
            return
        now = time.time()
        off, half = SCAN_SHAPE.get(mode, (0, 5000))
        lv = scanner.RowLevels(row, c, rx.row_rate).peak(st["freq"] + off, half)
        stop_db = SCAN_STOP_DB.get(mode, scanner.STOP_DB)
        if lv >= (stop_db - scanner.STOP_DB + scanner.HOLD_DB if prio["busy"] else stop_db):
            if not prio["busy"]:
                prio["busy"] = True
                hit_start(lv)
                say("Priority channel busy: %s (%+.0f dB) - back to the scan when it ends" %
                    (readout_text(st["freq"], st["band"]), lv), 3600.0)
                log("priority hold", st["band"], st["freq"], "%+.1f dB" % lv)
            prio["last"] = now
        elif (prio["busy"] and now - prio["last"] > scanner.HANG_S) or (not prio["busy"] and now >= prio["until"]):
            prio_back(now)

    def prio_back(now):
        nonlocal prio
        p, prio = prio, None
        if p["busy"]:
            hit_end()
        go_to(*p["back"], by_scan=True)
        prio_next[0] = now + PRIO_EVERY
        if favscan is not None:
            favscan.tuned(now)
        say("Scanning...", 3600.0)

    def stop_scan():
        nonlocal scan, favscan, prio
        prio = None
        hit_end()
        if scan is not None or favscan is not None:
            scan = favscan = None
            note[1] = 0.0
            log("scan stop at", st["freq"])

    def scan_row(c, row):
        """Give the scanner one spectrum row and do what it says."""
        act = scan.feed(c, rx.row_rate, row, time.time())
        if act is None:
            return
        retune(act[1], by_scan=True)
        if act[0] == "hold":
            hit_start(act[2])
            say("Scan stopped on %s (%+.0f dB) - goes on when it ends; Scan to stop" %
                (readout_text(act[1], st["band"]), act[2]), 3600.0)
            log("scan hold", act[1], "%+.1f dB" % act[2])
        elif act[0] == "resume":
            hit_end()
            say("Scanning...", 3600.0)
            log("scan resume", act[1])

    def start_auto():
        """Average the spectrum for a moment, then tune to the strongest signal in view (inside the band)."""
        nonlocal auto
        if auto is not None:
            return
        auto = {"until": time.time() + AUTO_SECONDS, "rows": [], "center": None, "rate": None}
        say("Auto tune: looking for the strongest signal...", 30.0)
        log("auto tune start")

    def finish_auto():
        nonlocal auto
        a, auto = auto, None
        if len(a["rows"]) < 3:
            say("No radio data - is the dongle connected?")
            log("auto tune: only", len(a["rows"]), "rows")
            return
        avg = 10.0 * np.log10((10.0 ** (np.asarray(a["rows"], dtype=np.float64) / 10.0)).mean(axis=0))
        b = BANDS[st["band"]]
        found = find_strongest(avg, a["center"], a["rate"], *limits(st["band"]))
        if found is None or found[1] < AUTO_MIN_DB:
            say("No signal found in view" + (" (best %+.0f dB over the noise)" % found[1] if found else ""))
            log("auto tune: nothing", found)
            return
        retune(auto_target(found[0], rx_mode(st)))
        log("auto tune: peak %.0f Hz %+.1f dB -> %d" % (found[0], found[1], st["freq"]))
        say("Tuned to the strongest signal (%+.0f dB over the noise)" % found[1])

    def open_menu(g):
        nonlocal menu
        menu = g
        log("%s menu open" % g)

    def close_menu():
        nonlocal menu
        if menu:
            log("%s menu closed" % menu)
        menu = None

    buttons = {}                                    # name -> Rect, rebuilt every frame by draw_button

    def draw_button(name, rect, label, on=False, font=None, warn=False):
        r = pygame.Rect(rect)
        buttons[name] = r
        pygame.draw.rect(scr, (120, 50, 50) if warn else (70, 100, 140) if on else (34, 44, 62), r, border_radius=4)
        pygame.draw.rect(scr, (96, 116, 148), r, 1, border_radius=4)
        t = (font or f_mid).render(label, True, FG)
        if t.get_width() > r.width - 8 and font is None:    # a label too long for its button: the smaller font
            t = f_sm.render(label, True, FG)
        scr.blit(t, (r.centerx - t.get_width() // 2, r.centery - t.get_height() // 2),
                 pygame.Rect(0, 0, r.width - 6, t.get_height()))

    PANEL_BUTTONS_OPEN = {"band-ham": "ham", "band-sw": "sw", "band-favs": "favs", "log": "log"}   # button -> panel
    PANEL_BUTTONS = tuple(PANEL_BUTTONS_OPEN)

    def click_button(pos):
        nonlocal naming
        if menu:                                    # while a panel is open only its own buttons and the panel
            for name, r in buttons.items():         # buttons work: any other click cannot retune by accident
                if not r.collidepoint(pos):
                    continue
                if menu == "favs" and (name.startswith("fav-") or name in ("favsave", "favscan", "favdel", "favprio")):
                    if naming is None:
                        fav_click(name)
                    return True
                if menu == "log" and name.startswith("logplay-"):
                    play(hits[int(name[8:])]["rec"])
                    return True
                if menu == "log" and name == "logauto":
                    st["autorec"] = not st["autorec"]
                    log("auto-record", st["autorec"])
                    return True
                if menu == "log" and name.startswith("logitem-"):
                    h = hits[int(name[8:])]
                    close_menu()
                    go_to(h["band"], h["freq"])
                    log("from the log", h["band"], h["freq"])
                    return True
                if name.startswith("grpband-") or name == "menuclose" or name in PANEL_BUTTONS:
                    other = PANEL_BUTTONS_OPEN[name] if name in PANEL_BUTTONS else None
                    if name.startswith("grpband-"):
                        switch_band(name[8:])
                    naming = None
                    was = menu
                    close_menu()
                    if other and other != was:
                        open_menu(other)            # another panel's button while one is open: that panel
                    return True
            return True
        for name, r in buttons.items():
            if r.collidepoint(pos):
                if name in PANEL_BUTTONS:
                    open_menu(PANEL_BUTTONS_OPEN[name])
                elif name == "auto":
                    start_auto()
                elif name == "rec":
                    toggle_rec()
                elif name in ("nr", "notch"):
                    st[name] = not st[name]
                    rx.cleaner.nr, rx.cleaner.notch = st["nr"], st["notch"]
                    log(name, st[name])
                elif name == "alert":
                    alert_shown[1] = alert_shown[0]                # closed: stays closed until a new alert
                elif name.startswith("mode-"):
                    set_band_mode(name[5:])
                elif name == "vol-":
                    vol_step(-1)
                elif name == "vol+":
                    vol_step(1)
                elif name == "mute":
                    toggle_mute()
                elif name == "sq-":
                    squelch_step(-1)
                elif name == "sq+":
                    squelch_step(1)
                elif name in ("band-am", "band-fm", "band-wx", "band-cb", "band-gmrs", "band-murs", "band-aprs",
                              "band-sens", "band-emerg"):
                    switch_band(name[5:])
                elif name.startswith("echan-"):                   # an emergency channel button
                    retune(EMERG_FREQS[int(name[6:])])
                    log("emergency channel", EMERG_CHANNELS[int(name[6:])][0], st["freq"], rx_mode(st))
                elif name.startswith("sfreq-"):                   # sensor band: 315 / 433.92 / 915
                    retune(SENSOR_CHANNELS[int(name[6:])])
                    log("sensors on", st["freq"])
                elif name == "scan":
                    toggle_scan()
                elif name in ("step-", "step+"):
                    step_step(1 if name == "step+" else -1)
                elif name in ("gain-", "gain+"):
                    gain_step(1 if name == "gain+" else -1)
                    log("gain", st["gain"])
                elif name == "gainauto":
                    toggle_agc()
                return True
        return False

    def step_step(d):
        st["step"] = STEPS[min(max(STEPS.index(st["step"]) + d, 0), len(STEPS) - 1)]
        log("step", st["step"])

    def gain_step(d, manual=True):
        """One gain step down or up. By hand (- / + buttons, PgUp/PgDn) it also turns auto gain off."""
        nonlocal dirty_at
        if manual and st["agc"]:
            st["agc"] = False
            log("auto gain off")
            dirty_at = time.time()
        if st["gain"] is None:
            i = GAINS.index(20.7)
        else:
            i = min(range(len(GAINS)), key=lambda k: abs(GAINS[k] - st["gain"]))
        set_gain(GAINS[min(max(i + d, 0), len(GAINS) - 1)])

    def toggle_agc():
        nonlocal dirty_at, agc_at
        st["agc"] = not st["agc"]
        agc_at = time.time()
        log("auto gain", "on" if st["agc"] else "off", "at", st["gain"])
        dirty_at = time.time()

    def agc_tick(now):
        """Auto gain: every so often, a step down if the converter clips or is too full, up if it is nearly empty.
        Not up while scanning (a gain change looks like a signal coming or going), only down."""
        nonlocal agc_at
        if not st["agc"] or rx.status != "receiving" or rx.player is not None:
            return
        d = agc_step(rx.stats["clip_pct"], rx.stats["adc_level"])
        if d > 0 and (scan is not None or favscan is not None):
            return
        if d == 0 or now - agc_at < (AGC_DOWN_EVERY if d < 0 else AGC_UP_EVERY):
            return
        before = st["gain"]
        gain_step(d, manual=False)
        agc_at = now
        if st["gain"] != before:
            log("auto gain", before, "->", st["gain"], "clipped %.3f%% level %.1f" % (rx.stats["clip_pct"],
                                                                                   rx.stats["adc_level"]))

    # test hook: SDR_INJECT="f 9 8 . 5 RETURN click:640:300" (space separated) plays those key presses / clicks,
    # one every 0.4 s from 3 s on. Unset in normal use.
    inject = os.environ.get("SDR_INJECT", "").split()
    inj_next = 3.0
    clock = pygame.time.Clock()
    while code is None and not stop["flag"]:
        if inject and time.time() - t0 > inj_next:
            tok = inject.pop(0)
            inj_next += 0.4
            if tok.startswith("click:"):
                _, cx_, cy_ = tok.split(":")
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(cx_), int(cy_))))
            else:
                name = tok
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(name),
                                                     unicode=name if len(name) == 1 else "", mod=0))
            log("inject", tok)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                code = 0
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if naming is not None:                      # typing a favourite's name
                    if k == pygame.K_ESCAPE:
                        naming = None
                    elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        save_fav(naming)
                        naming = None
                    elif k == pygame.K_BACKSPACE:
                        naming = naming[:-1]
                    elif k == pygame.K_SPACE and len(naming) < FAV_NAME_MAX:
                        naming += " "
                    elif ev.unicode and ev.unicode.isprintable() and len(naming) < FAV_NAME_MAX:
                        naming += ev.unicode
                elif entering is not None:
                    if k == pygame.K_ESCAPE:
                        entering = None
                    elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        try:
                            retune(parse_typed(entering, st["band"]))    # AM kHz, FM MHz, weather channel 1-7 or MHz
                        except ValueError:
                            log("bad frequency:", entering)
                        entering = None
                    elif k == pygame.K_BACKSPACE:
                        entering = entering[:-1]
                    elif ev.unicode and ev.unicode in "0123456789." and len(entering) < 12:
                        entering += ev.unicode
                elif k == pygame.K_ESCAPE and menu:
                    close_menu()
                elif k == pygame.K_ESCAPE:
                    code = 0
                elif k == pygame.K_LEFT:
                    retune(st["freq"] - st["step"])
                elif k == pygame.K_RIGHT:
                    retune(st["freq"] + st["step"])
                elif k == pygame.K_UP:
                    st["step"] = STEPS[min(STEPS.index(st["step"]) + 1, len(STEPS) - 1)]
                elif k == pygame.K_DOWN:
                    st["step"] = STEPS[max(STEPS.index(st["step"]) - 1, 0)]
                elif k == pygame.K_PAGEUP:
                    gain_step(1)
                elif k == pygame.K_PAGEDOWN:
                    gain_step(-1)
                elif k == pygame.K_a:
                    toggle_agc()
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    vol_step(1 if k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS) else -1)
                elif k == pygame.K_m:
                    toggle_mute()
                elif k in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    squelch_step(1 if k == pygame.K_RIGHTBRACKET else -1)
                elif k == pygame.K_f:
                    entering = ""
                elif k == pygame.K_b:
                    nxt = BAND_ORDER[(BAND_ORDER.index(group_of(st["band"])) + 1) % len(BAND_ORDER)]
                    switch_band(st[nxt] if nxt in GROUPS else nxt)
                elif k == pygame.K_s:
                    toggle_scan()
                elif k == pygame.K_t:
                    start_auto()
                elif k == pygame.K_r:
                    toggle_rec()
                elif k == pygame.K_COMMA:
                    st["floor"] -= 5; st["top"] -= 5
                elif k == pygame.K_PERIOD:
                    st["floor"] += 5; st["top"] += 5
            elif ev.type == pygame.MOUSEWHEEL and entering is None and not menu:
                retune(st["freq"] + ev.y * st["step"])
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and entering is None and click_button(ev.pos):
                pass
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and PX <= ev.pos[0] < PX + PW \
                    and SY0 <= ev.pos[1] <= WY1:
                vr = rx.row_rate                                        # the sample rate the picture was made at
                f = center - vr / 2 + (ev.pos[0] - PX) / PW * vr
                fine = min(st["step"], 1000)                             # a click lands on the signal, whatever the step
                retune(round(f / fine) * fine)

        if time.time() - last_scan > 1:                 # which dongle: a few small sysfs reads, no subprocess
            dongles, event = watcher.poll()
            if event:
                log("dongle", event, dongles[0] if dongles else "")
            last_scan = time.time()

        prio_due(time.time())
        for c, row in rx.take_rows():
            if c != center:                             # retuned: old picture is for another frequency
                center = c
                wf.fill(tuple(int(v) for v in pal[0]))
                disp = None
            r = spectrum.resample_to_width(row, PW)
            disp = r.copy() if disp is None else 0.55 * disp + 0.45 * r
            idx = spectrum.to_indices(r, st["floor"], st["top"])
            pygame.surfarray.blit_array(row_surf, pal[idx].reshape(PW, 1, 3))
            wf.scroll(0, 1)
            wf.blit(row_surf, (0, 0))
            if prio is not None:
                prio_row(c, row)
            elif scan is not None:
                scan_row(c, row)
            elif favscan is not None:
                favscan_row(c, row)
            if auto is not None:                                  # rows from one view only (a retune starts over)
                if auto["center"] != c or auto["rate"] != rx.row_rate:
                    auto["center"], auto["rate"], auto["rows"] = c, rx.row_rate, []
                auto["rows"].append(row)
        if auto is not None and time.time() >= auto["until"]:
            finish_auto()

        # ---- draw ----
        buttons.clear()                             # only what is drawn this frame can be clicked
        scr.fill(BG)
        band = st["band"]
        am, wx, cb, ham = band == "am", band == "wx", band == "cb", is_ham(band)
        grp = group_of(band) if group_of(band) in GROUPS else None
        mode = rx_mode(st)
        ro = f_big.render(readout_text(st["freq"], band), True, FG)
        if ro.get_width() > 360:                                     # long readouts (CH15R  467.5500 MHz) shrink to fit
            ro = pygame.transform.smoothscale(ro, (360, int(ro.get_height() * 360 / ro.get_width())))
        scr.blit(ro, (50, 18 + (43 - ro.get_height()) // 2))
        stat_col = GOOD if rx.status == "receiving" else WARN
        scr.blit(f_mid.render(rx.status.upper(), True, stat_col), (420, 30))
        draw_button("gain-", (546, 26, 30, 30), "-")
        gt = f_sm.render("Gain %.1f dB" % st["gain"], True, GOOD if st["agc"] else FG)
        scr.blit(gt, (582 + (90 - gt.get_width()) // 2, 41 - gt.get_height() // 2))
        draw_button("gainauto", (674, 26, 44, 30), "Auto", on=st["agc"], font=f_sm)   # auto gain on / off
        draw_button("gain+", (722, 26, 30, 30), "+")
        draw_button("step-", (762, 26, 30, 30), "-")
        scr.blit(f_mid.render("Step " + step_text(st["step"]), True, FG), (798, 30))
        draw_button("step+", (938, 26, 30, 30), "+")
        bc = (978, 1042, 1106, 1170)                                  # three rows of four band buttons; the third
        draw_button("band-am", (bc[0], 4, 58, 26), "AM", on=am)          # column holds the decoding bands
        draw_button("band-fm", (bc[1], 4, 58, 26), "FM", on=band == "fm")
        draw_button("band-aprs", (bc[2], 4, 58, 26), "APRS", on=band == "aprs")
        draw_button("band-wx", (bc[3], 4, 58, 26), "WX", on=wx)
        draw_button("band-sw", (bc[0], 33, 58, 26), "SW", on=grp == "sw" or menu == "sw")
        draw_button("band-cb", (bc[1], 33, 58, 26), "CB", on=cb)
        draw_button("band-sens", (bc[2], 33, 58, 26), "SENS", on=band == "sens")
        draw_button("band-ham", (bc[3], 33, 58, 26), "HAM", on=ham or menu == "ham")
        draw_button("band-favs", (bc[0], 62, 58, 26), "FAVS", on=menu == "favs" or favscan is not None)
        draw_button("band-gmrs", (bc[1], 62, 58, 26), "GMRS", on=band == "gmrs")
        draw_button("band-emerg", (bc[2], 62, 58, 26), "EMRG", on=band == "emerg")
        draw_button("band-murs", (bc[3], 62, 58, 26), "MURS", on=band == "murs")

        pygame.draw.rect(scr, (8, 10, 16), (PX, SY0, PW, SY1 - SY0))
        for db in range(-100, 1, 10):
            y = SY1 - (db - st["floor"]) / max(st["top"] - st["floor"], 1.0) * (SY1 - SY0)
            if SY0 <= y <= SY1:
                pygame.draw.line(scr, (34, 42, 58), (PX, y), (PX + PW, y))
                scr.blit(f_sm.render("%d" % db, True, DIM), (8, y - 8))
        vr = rx.row_rate                                 # sample rate of the picture: 240 kHz, broadcast FM 1.92 MHz
        f0 = center - vr / 2                                         # center is where the dongle is tuned
        grid = 25000 if wx else 20000 if vr <= 250_000 else 250000   # AM labels are kHz, all the others MHz
        t = int(np.ceil(f0 / grid)) * grid
        while t < f0 + vr:
            if t < 0:                                                # near the bottom of AM the view reaches below 0 Hz
                t += grid
                continue
            x = PX + (t - f0) / vr * PW
            pygame.draw.line(scr, (34, 42, 58), (x, SY0), (x, WY1))
            lab = f_sm.render("%d" % round(t / 1e3) if am else "%.3f" % (t / 1e6), True, DIM)
            scr.blit(lab, (x - lab.get_width() / 2, SY1 + 6))
            t += grid
        if disp is not None:
            ys = SY1 - (disp - st["floor"]) / max(st["top"] - st["floor"], 1.0) * (SY1 - SY0)
            ys = np.clip(ys, SY0, SY1)
            pts = list(zip(range(PX, PX + PW), ys.tolist()))
            pygame.draw.lines(scr, (120, 230, 150), False, pts, 1)
        if rx.status != "receiving":                                 # also over an old picture, after an unplug
            if "busy" in rx.status:                                 # opened by another program right now
                txt = "RTL-SDR is busy: another program has it open"
            else:
                txt = "No signal data - plug in an RTL-SDR" if rx.status == "no dongle" else rx.status
            m = f_mid.render(txt, True, WARN)
            scr.blit(m, (PX + PW / 2 - m.get_width() / 2, (SY0 + SY1) / 2))
        cx = PX + (st["freq"] - f0) / vr * PW                         # the station, not the dongle's center
        if mode in EDGES:                                            # the part the receiver listens to (flat part)
            for e in EDGES[mode]:                                    # AM 10 kHz wide, weather about 17 kHz, SSB one side
                ex = PX + (st["freq"] + e - f0) / vr * PW
                pygame.draw.line(scr, (110, 60, 60), (ex, SY0), (ex, WY1))
        for edge in band_edges(band):                                # the band's official edges, dashed amber:
            ex = PX + (edge - f0) / vr * PW                           # tuning goes a little past them
            if PX <= ex <= PX + PW and band != "wx":
                for y in range(SY0, SY1, 12):
                    pygame.draw.line(scr, (200, 150, 60), (ex, y), (ex, y + 6))
        pygame.draw.line(scr, (200, 70, 70), (cx, SY0), (cx, WY1))
        for name, hz in channel_labels(band):                        # WX1..WX7, CB 1..40, GMRS 1..22 and 15R..22R,
            x = PX + (hz - f0) / vr * PW                             # MURS 1..5 above their channels
            if PX + 10 <= x <= PX + PW - 10:                        # a label never hangs over the edge
                lab = f_sm.render(name, True, (250, 230, 120) if hz == st["freq"] else DIM)
                y = SY0 + (82 if name.endswith("R") or (band == "gmrs" and int(name) >= 15) else 64)
                scr.blit(lab, (x - lab.get_width() / 2, y))         # GMRS: 12.5 kHz apart, so two rows
        offv = [(n, hz) for n, hz in channel_labels(band) if not PX + 10 <= PX + (hz - f0) / vr * PW <= PX + PW - 10]
        if offv and band not in ("wx", "emerg"):                     # channels outside the view (MURS 4-5 sit 2.7
            below = [n for n, hz in offv if hz < f0]                 # MHz above 1-3) are named at that edge
            above = [n for n, hz in offv if hz >= f0]
            for names, left in ((below, True), (above, False)):
                if names:
                    shown = " ".join(names[:10]) + (" ..." if len(names) > 10 else "")
                    lab = f_sm.render(("< ch " + shown) if left else ("ch " + shown + " >"), True, (250, 230, 120))
                    scr.blit(lab, (PX + 8 if left else PX + PW - 8 - lab.get_width(), SY0 + 46))
        if band in DATA_BANDS and rx.aprs is not None:               # APRS / sensors: what was decoded, newest first,
            now = time.time()                                        # in place of the waterfall
            pygame.draw.rect(scr, (14, 18, 28), (PX, WY0, PW, WY1 - WY0))
            pygame.draw.rect(scr, (60, 72, 96), (PX, WY0, PW, WY1 - WY0), 1)
            if band == "aprs":
                items = rx.aprs.newest(DATA_ROWS)
                head = "APRS on %.3f MHz:  %d station%s, %d packet%s decoded" % (
                    st["freq"] / 1e6, len(rx.aprs.stations), "" if len(rx.aprs.stations) == 1 else "s",
                    rx.aprs.packets, "" if rx.aprs.packets == 1 else "s")
                lines = [aprs_line(p, now) for p in items]
                empty = "Listening. Stations appear here as their packets are decoded (positions, weather, messages)."
            else:
                items = rx.sensors.newest(DATA_ROWS)
                head = "Sensors on %s MHz:  %s  -  %d device%s, %d reading%s" % (
                    ("%.2f" % (st["freq"] / 1e6)).rstrip("0").rstrip("."), rx.sensors.status,
                    len(rx.sensors.devices), "" if len(rx.sensors.devices) == 1 else "s", rx.sensors.messages,
                    "" if rx.sensors.messages == 1 else "s")
                lines = [sensor_line(d, now) for d in items]
                empty = "Listening. Weather stations, thermometers, tyre sensors and remotes appear here when they send."
            scr.blit(f_mid.render(head, True, (250, 230, 120)), (PX + 14, WY0 + 10))
            if not lines:
                scr.blit(f_mid.render(empty, True, DIM), (PX + 14, WY0 + 50))
            for i, ln in enumerate(lines):
                t = f_sm.render(ln, True, FG if now - items[i]["time"] < 600 else DIM)
                scr.blit(t, (PX + 14, WY0 + 44 + i * 23), pygame.Rect(0, 0, PW - 28, t.get_height()))
        else:
            scr.blit(wf, (PX, WY0))
        # drawn after the plot, which would paint over them: the V4 warning, the typed-frequency box, the scan
        # button and the scan result
        if rx.rds is not None and (rx.rds.ps, rx.rds.rt) != rds_seen[0]:
            rds_seen[0] = (rx.rds.ps, rx.rds.rt)
            if any(rds_seen[0]):
                log("rds", st["freq"], "pi %04X" % (rx.rds.pi or 0), repr(rx.rds.ps), repr(rx.rds.rt))
        tone = rx.tones.code if rx.tones is not None and mode in receiver.TONE_MODES else ""
        if tone != tone_seen[0]:
            tone_seen[0] = tone
            if tone:
                log("tone", st["band"], st["freq"], tone)
        if rx.direct and rx.status == "receiving":                # not a V4: HF comes in by direct sampling
            scr.blit(f_mid.render("HF by direct sampling (HF input)", True, DIM), (PX + 12, SY1 - 28))
        elif tone:                                                # the two-way radio's tone or code
            scr.blit(f_mid.render(tone.replace("DCS ", "DCS D").replace(" Hz", " Hz tone"), True, (250, 230, 120)),
                     (PX + 12, SY1 - 28))
        elif band == "fm" and rx.rds is not None and (rx.rds.ps or rx.rds.rt):     # RDS: the station's name and text
            name = rx.rds.ps or ""
            t = f_mid.render(name, True, (250, 230, 120))
            scr.blit(t, (PX + 12, SY1 - 28))
            extra = "   ".join(x for x in (rx.rds.pty_name, rx.rds.rt) if x)
            if extra:
                e = f_sm.render(extra, True, FG)
                x0 = PX + 12 + (t.get_width() + 16 if name else 0)
                scr.blit(e, (x0, SY1 - 24), pygame.Rect(0, 0, PX + PW - 420 - x0, e.get_height()))
        draw_button("auto", (PX + PW - 136, SY1 - 34, 130, 28), "Tuning..." if auto is not None else "Auto tune",
                    on=auto is not None)
        scanning = scan is not None or favscan is not None
        draw_button("scan", (PX + PW - 252, SY1 - 34, 110, 28), "Stop scan" if scanning else "Scan", on=scanning)
        draw_button("log", (PX + PW - 318, SY1 - 34, 60, 28), "Log", on=menu == "log")
        draw_button("rec", (PX + PW - 410, SY1 - 34, 86, 28),
                    "REC %d s" % (time.time() - rec.started) if rec.active else "Rec", warn=rec.active)
        if mode in receiver.CLEAN_MODES:                             # AM and SSB: noise reduction, notch
            draw_button("nr", (PX + PW - 476, SY1 - 34, 60, 28), "NR", on=st["nr"])
            draw_button("notch", (PX + PW - 562, SY1 - 34, 80, 28),
                        "Notch %d" % len(rx.cleaner.notched) if st["notch"] and rx.cleaner.notched else "Notch",
                        on=st["notch"])
        al = rx.same.latest if rx.same is not None else None         # a NOAA weather alert: a banner
        if al is not None:
            ends = al["received"] + 3600 * al["hours"] + 60 * al["minutes"]
            if al["header"] != alert_shown[0]:
                alert_shown[0] = al["header"]
                log("ALERT", al["event"], al["event_name"], al["org"], " ".join(al["areas"]), al["header"])
                write_alert(os.path.join(data_dir, "alert.json"), al, ends)    # the launcher's menu shows it too
            if alert_shown[1] != al["header"] and time.time() < ends:
                colour = (150, 40, 40) if al["warning"] else (60, 70, 90) if al["test"] else (150, 110, 30)
                wide = len(BANDS[band].get("modes", ())) <= 1                # no mode buttons on the right
                r = pygame.Rect(PX + 6, SY0 + 4, PW - 12 if wide else PW - 300, 40)
                buttons["alert"] = r
                pygame.draw.rect(scr, colour, r, border_radius=6)
                txt = "%s %s  -  %s from %s UTC  -  %d area%s  (%s)  -  tap to close" % (
                    "TEST:" if al["test"] else "ALERT:", al["event_name"].upper(),
                    ("%d h %02d min" % (al["hours"], al["minutes"])) if al["hours"] else "%d min" % al["minutes"],
                    al["hhmm"][:2] + ":" + al["hhmm"][2:], len(al["areas"]), "" if len(al["areas"]) == 1 else "s",
                    "NWS" if al["org"] == "WXR" else al["org_name"])
                t = f_mid.render(txt, True, (255, 255, 255))
                scr.blit(t, (r.x + 12, r.y + 9), pygame.Rect(0, 0, r.width - 24, t.get_height()))
        if len(BANDS[band].get("modes", ())) > 1:                    # ham: USB LSB AM FM; CB: AM FM USB LSB
            ms = BANDS[band]["modes"]
            x = PX + PW - 6 - (len(ms) * 62 + (len(ms) - 1) * 6)
            if grp:
                tag = f_mid.render(("Ham " if ham else "SW ") + BANDS[band]["label"], True, (250, 230, 120))
                scr.blit(tag, (x - 14 - tag.get_width(), SY0 + 10))
            for m in ms:
                draw_button("mode-" + m, (x, SY0 + 6, 62, 28), MODE_LABEL[m], on=m == mode)
                x += 68
        if band == "emerg":                                          # the emergency channels, one click each
            here = emerg_channel(st["freq"])
            for i, (nm, f, _) in enumerate(EMERG_CHANNELS):
                draw_button("echan-%d" % i, (PX + 6 + i * 106, SY0 + 6, 100, 28), nm, on=f == here, font=f_sm)
        if band == "sens":                                           # the three sensor frequencies, one click each
            x = PX + PW - 6 - (3 * 86 + 2 * 6)
            for i, nm in enumerate(SENSOR_NAMES):
                draw_button("sfreq-%d" % i, (x, SY0 + 6, 86, 28), nm, on=st["freq"] == SENSOR_CHANNELS[i])
                x += 92
        if entering is not None:
            pygame.draw.rect(scr, (30, 40, 60), (PX, SY0 + 20, 900, 70))
            scr.blit(f_big.render("Tune to (%s): " % TYPE_PROMPT.get(band, "MHz") + entering + "_", True,
                                  (250, 230, 120)),
                     (PX + 14, SY0 + 32))
        elif note[0] and time.time() < note[1]:
            scr.blit(f_mid.render(note[0], True, (250, 230, 120)), (PX + 12, SY0 + 36))

        temp = read_first("/sys/class/thermal/thermal_zone0/temp")
        temp_c = "%.0f C" % (int(temp) / 1000.0) if temp.isdigit() else "n/a"
        s = rx.stats
        info = "%s   tuner %s   %s   fft %.1f ms  audio %.1f ms   dropped %d/%d   SoC %s   tier %s" % (
            dongle_text(dongles) or "no dongle", rx.tuner or "-", model.replace("Raspberry Pi ", "Pi "),
            s["fft_ms"], s["audio_ms"], s["dropped"], s["audio_dropped"], temp_c, tier)
        scr.blit(f_sm.render(info, True, DIM), (PX, WY1 + 12))
        lead = "Arrows tune/step   F type channel or MHz" if band in CHANNEL_TYPING else \
            "Arrows tune/step   F type %s" % ("kHz" if am else "MHz")
        scr.blit(f_sm.render(lead + "   S scan   R record   T auto tune   B band   PgUp/PgDn gain   A auto gain   -/= volume   M mute   "
                             "[ ] squelch   click to tune   Esc back", True, DIM), (PX, SH - 28))
        if s["clip_pct"] > OVERLOAD_PCT and rx.status == "receiving":
            scr.blit(f_mid.render(("INPUT OVERLOAD (%.2f %% clipped) - auto gain is lowering it" if st["agc"] else
                                   "INPUT OVERLOAD (%.2f %% clipped) - press Gain - or Auto") % s["clip_pct"], True,
                                  (250, 90, 90)), (PX + 12, SY0 + 8))
        # audio row: volume - / + , mute, squelch - / + (all clickable), output state, level meter
        ast = rx.audio_status()
        draw_button("vol-", (50, 62, 38, 26), "-")
        scr.blit(f_mid.render("Vol %d%%" % round(st["volume"] * 100), True, FG), (98, 66))
        draw_button("vol+", (196, 62, 38, 26), "+")
        draw_button("mute", (246, 62, 92, 26), "MUTED" if st["muted"] else "Mute", on=st["muted"])
        scr.blit(f_mid.render("Squelch", True, DIM), (362, 66))
        draw_button("sq-", (452, 62, 38, 26), "-")
        scr.blit(f_mid.render("off" if st["squelch"] is None else "%d dB" % st["squelch"], True, FG), (498, 66))
        draw_button("sq+", (582, 62, 38, 26), "+")
        if ast == "ok":
            sink = rx.audio.sink_name.replace("plughw:CARD=", "").split(",")[0]
            t = f_mid.render("Audio: " + sink, True, GOOD)
            scr.blit(t, (640, 66), pygame.Rect(0, 0, 200, t.get_height()))       # cut short before the meter
        else:
            scr.blit(f_mid.render("NO SOUND OUTPUT" if ast == "no audio device" else "Audio: " + ast, True, WARN),
                     (640, 66))
        pygame.draw.rect(scr, (30, 38, 52), (850, 68, 116, 14))
        lvl = min(max((s["level_db"] + 60.0) / 60.0, 0.0), 1.0) if not st["muted"] else 0.0
        pygame.draw.rect(scr, (110, 220, 140) if s["gate"] else (120, 100, 70), (850, 68, int(116 * lvl), 14))
        if menu:                                                     # a panel over the plot
            pygame.draw.rect(scr, (22, 28, 40), HAM_PANEL, border_radius=8)
            pygame.draw.rect(scr, (96, 116, 148), HAM_PANEL, 1, border_radius=8)
            draw_button("menuclose", (HAM_PANEL.right - 112, HAM_PANEL.y + 10, 100, 32), "Close")
            title = {"favs": "Favourites  %d/%d" % (len(st["favs"]), FAV_MAX),
                     "log": "Activity log: what the scan stopped on, newest first"}.get(menu) or GROUPS[menu][0]
            scr.blit(f_mid.render(title, True, FG), (HAM_PANEL.x + 24, HAM_PANEL.y + 16))
        if menu == "favs":
            r0 = HAM_PANEL.right - 112
            draw_button("favdel", (r0 - 120, HAM_PANEL.y + 10, 110, 32), "Removing" if fav_remove else "Remove",
                        warn=fav_remove)
            draw_button("favprio", (r0 - 240, HAM_PANEL.y + 10, 110, 32), "Pick one" if fav_prio else "Priority",
                        warn=fav_prio)
            draw_button("favscan", (r0 - 380, HAM_PANEL.y + 10, 130, 32), "Scan favs")
            draw_button("favsave", (r0 - 520, HAM_PANEL.y + 10, 130, 32), "Save here", on=naming is not None)
            for i, f in enumerate(st["favs"]):
                bx = HAM_PANEL.x + 29 + (i % 8) * 134
                by = HAM_PANEL.y + 60 + (i // 8) * 92
                draw_button("fav-%d" % i, (bx, by, 124, 50), ("P  " if is_prio(f) else "") + fav_label(f), font=f_sm,
                            warn=fav_remove or fav_prio, on=f["band"] == band and f["freq"] == st["freq"])
                sub = "%s %s" % (BANDS[f["band"]]["label"], ("%.4f" % (f["freq"] / 1e6)).rstrip("0").rstrip("."))
                t = f_sm.render(sub, True, DIM)
                scr.blit(t, (bx + 62 - t.get_width() // 2, by + 56), pygame.Rect(0, 0, 130, t.get_height()))
            if not st["favs"] and naming is None:
                scr.blit(f_mid.render("None yet: tune to something, then Save here", True, DIM),
                         (HAM_PANEL.x + 24, HAM_PANEL.y + 80))
            if naming is not None:
                pygame.draw.rect(scr, (30, 40, 60), (HAM_PANEL.x + 10, HAM_PANEL.bottom - 64, HAM_PANEL.width - 20, 54),
                                 border_radius=6)
                scr.blit(f_mid.render("Name for %s (Enter saves, Esc cancels): %s_" %
                                      (readout_text(st["freq"], band), naming), True, (250, 230, 120)),
                         (HAM_PANEL.x + 24, HAM_PANEL.bottom - 48))
        elif menu == "log":
            if not hits:
                scr.blit(f_mid.render("Nothing yet: whatever the scanner stops on is listed here", True, DIM),
                         (HAM_PANEL.x + 24, HAM_PANEL.y + 80))
            for i, h in enumerate(hits[:LOG_SHOWN]):
                bx = HAM_PANEL.x + 20 + (i // 6) * 550
                by = HAM_PANEL.y + 56 + (i % 6) * 31
                lab = "%s   %s %s   %+.0f dB   %s" % (
                    activity.when(h["t"]), BANDS.get(h["band"], {}).get("label", h["band"]),
                    readout_text(h["freq"], h["band"]) if h["band"] in BANDS else h["freq"], h["level"],
                    "%.0f s" % h["secs"] if h["secs"] < 120 else "%.0f min" % (h["secs"] / 60))
                draw_button("logitem-%d" % i, (bx, by, 476, 28), lab, font=f_sm)
                if h.get("rec"):
                    playing = rx.player is not None and rx.player.name == h["rec"]
                    draw_button("logplay-%d" % i, (bx + 482, by, 58, 28), "Stop" if playing else "Play", font=f_sm,
                                on=playing)
            draw_button("logauto", (HAM_PANEL.right - 330, HAM_PANEL.y + 10, 210, 32),
                        "Auto-record: %s" % ("on" if st["autorec"] else "off"), on=st["autorec"])
        elif menu in GROUPS:
            _title, entries, _first = GROUPS[menu]
            for i, (k, lab, lo, hi, _f, _m, _s) in enumerate(entries):
                bx = HAM_PANEL.x + 29 + (i % 8) * 134
                by = HAM_PANEL.y + 60 + (i // 8) * 92
                draw_button("grpband-" + k, (bx, by, 124, 50), lab, on=k == band)
                rng = "%g-%g MHz" % (lo / 1e6, hi / 1e6)
                t = f_sm.render(rng, True, DIM)
                scr.blit(t, (bx + 62 - t.get_width() // 2, by + 56))
        pygame.display.flip()
        frames += 1

        if dirty_at and time.time() - dirty_at > 1.0:   # save settings shortly after the last change
            save_state(state_path, st)
            dirty_at = 0.0
        if time.time() - last_log > 10:
            log("band", st["band"], "rows", s["rows"], "blocks", s["blocks"], "dropped", s["dropped"], "fft_ms %.1f" % s["fft_ms"],
                "audio_ms %.1f" % s["audio_ms"], "audio_dropped", s["audio_dropped"], "gain", st["gain"],
                "clipped %.3f%%" % s["clip_pct"],
                "fps %.1f" % (frames / (time.time() - last_log)), "status", rx.status, "audio", rx.audio_status())
            frames, last_log = 0, time.time()
        if shot and time.time() - t0 > float(os.environ.get("SDR_SHOT_AT", "4")):
            pygame.image.save(scr, shot)
            log("screenshot saved")
            shot = ""
        if autoquit and time.time() - t0 > autoquit:
            code = 0
        agc_tick(time.time())
        clock.tick(30 if tier == "full" else 20)

    st_final = dict(st)
    save_state(state_path, st_final)
    hit_end()
    rec.stop()
    rx.stop()
    pygame.quit()
    log("exit", code if code is not None else 0)
    return code if code is not None else 0


if __name__ == "__main__":
    sys.exit(main())
