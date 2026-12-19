#!/usr/bin/env python3
"""SDR receiver: spectrum and waterfall for an RTL-SDR, with FM, AM and weather-radio audio. Receive only, nothing here
transmits. Keys: Left/Right tune by the step (1 Hz to 1 MHz, every band), Up/Down change the step, F type a
frequency (MHz; kHz on AM; channel 1-7 or MHz on weather), B next band, S scan the weather channels, PgUp/PgDn gain,
A auto gain, , and . move the dB range, Esc quit to the launcher. Mouse: click a signal to tune to it, wheel tunes by
the step."""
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
import receiver  # noqa: F401  (also gives the sample rate)
import sdr_tier
import spectrum

VERSION = "0.4.0"
SQUELCH = [None, -60, -55, -50, -45, -40, -35, -30, -25, -20]     # channel power in dBFS; None = open
FMIN, FMAX = 500_000, 1_750_000_000
STEPS = [1, 10, 100, 500, 1000, 5000, 10000, 12500, 25000, 100000, 200000, 1000000]
# the three bands: tuning stays inside them; each remembers its own frequency and step.
# AM is the US (FCC) band: channels every 10 kHz from 540 to 1700 kHz, so tuning snaps to those channels and the
# step is fixed at 10 kHz. Weather is NOAA Weather Radio: seven channels 25 kHz apart from 162.400 to 162.550 MHz
# (WX1 to WX7), narrowband FM. Weather tunes freely (any frequency, any step down to 100 Hz) so a station that is a
# little off its nominal channel can be fine tuned; the band edges leave room for the channel filter in the view.
BANDS = {
    "fm": {"label": "FM", "lo": 76_000_000, "hi": 108_000_000, "freq": 100_000_000, "step": 100000, "grid": None},
    "am": {"label": "AM", "lo": 540_000, "hi": 1_700_000, "freq": 1_010_000, "step": 10000, "grid": None},
    "wx": {"label": "WX", "lo": 162_375_000, "hi": 162_600_000, "freq": 162_550_000, "step": 1000, "grid": None},
}
BAND_ORDER = list(BANDS)                                           # the B key goes round in this order
WX_CHANNELS = [162_400_000 + 25_000 * i for i in range(7)]         # WX1 .. WX7
SCAN_MIN_DB = 6.0               # a weather channel counts as received when it stands this far above the noise
SCAN_SECONDS = 1.6              # how long a scan averages the spectrum


def snap(hz, band):
    """Clamp a frequency into the band and, where the band has a channel grid, onto the nearest channel."""
    b = BANDS[band]
    hz = int(round(hz))
    if b["grid"]:
        hz = int(round(hz / b["grid"])) * b["grid"]
    return min(max(hz, b["lo"]), b["hi"])
GAINS = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8,
         33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6]
BG, FG, DIM, GOOD, WARN = (12, 16, 24), (225, 232, 245), (130, 142, 165), (110, 220, 140), (240, 170, 90)
SW, SH = 1280, 720
PX, PW = 50, 1180                 # plot left edge and width
SY0, SY1 = 92, 322                # spectrum plot top and bottom
WY0, WY1 = 352, 650               # waterfall top and bottom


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
          "bands": {k: {"freq": b["freq"], "step": b["step"]} for k, b in BANDS.items()}}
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
    if not b["lo"] <= st["freq"] <= b["hi"]:
        st["freq"], st["step"] = b["freq"], b["step"]
    st["freq"] = snap(st["freq"], st["band"])
    if b["grid"]:
        st["step"] = b["step"]                                      # a channel-grid band has one fixed step
    mem = st["bands"] if isinstance(st["bands"], dict) else {}
    st["bands"] = {}
    for k, bb in BANDS.items():
        m = mem.get(k) if isinstance(mem.get(k), dict) else {}
        f, s = m.get("freq"), m.get("step")
        ok = isinstance(f, (int, float)) and bb["lo"] <= f <= bb["hi"]
        st["bands"][k] = {"freq": snap(f, k) if ok else bb["freq"],
                          "step": bb["step"] if bb["grid"] or s not in STEPS else s}
    try:
        st["volume"] = min(max(float(st["volume"]), 0.0), 1.0)
    except (TypeError, ValueError):
        st["volume"] = 0.7
    st["muted"] = bool(st["muted"])
    if st["squelch"] not in SQUELCH:
        st["squelch"] = None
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


def readout_text(hz, band):
    """The big readout for a band: weather shows the channel name too, WX3  162.450 MHz."""
    if band == "wx":
        ch = wx_channel(hz)
        return ("WX%d  " % ch if ch else "") + "%.3f MHz" % (hz / 1e6)
    return freq_text(hz, band == "am")


def parse_typed(text, band):
    """What was typed after F, as Hz: kHz on AM, MHz on FM; on weather a channel number 1 to 7 (no decimal point) or
    MHz. Raises ValueError for text that is not a number."""
    v = float(text)
    if band == "am":
        return v * 1e3
    if band == "wx" and "." not in text and 1 <= v <= len(WX_CHANNELS):
        return float(WX_CHANNELS[int(v) - 1])
    return v * 1e6


TYPE_PROMPT = {"fm": "MHz", "am": "kHz", "wx": "channel 1-7 or MHz"}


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
    rx.set_mode(st["band"], st["freq"])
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
    last_scan = last_log = time.time()
    t0 = time.time()
    autoquit = float(os.environ.get("SDR_AUTOQUIT", "0") or 0)
    shot = os.environ.get("SDR_SHOT", "")
    frames = 0
    code = None

    def retune(hz):
        nonlocal dirty_at
        st["freq"] = snap(hz, st["band"])                              # inside the band, on a channel where it has them
        rx.set_freq(st["freq"])
        dirty_at = time.time()

    def switch_band(name):
        nonlocal dirty_at, entering
        if name == st["band"] or name not in BANDS:
            return
        st["bands"][st["band"]] = {"freq": st["freq"], "step": st["step"]}       # remember where this band was
        st["band"] = name
        mem = st["bands"][name]
        st["freq"], st["step"] = mem["freq"], mem["step"]
        entering = None
        rx.set_mode(name, st["freq"])                                 # mode and frequency change together
        log("band", name, "freq", st["freq"])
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

    wxscan = None                                   # {"until": time, "rows": [...]} while a weather scan is averaging
    note = ["", 0.0]                                # a short message over the spectrum: [text, show until]

    def say(text, seconds=8.0):
        note[0], note[1] = text, time.time() + seconds

    def start_scan():
        """Average the spectrum for a moment, then tune to the strongest of the 7 weather channels. They all sit in the
        one view the dongle already has, so no retuning is needed."""
        nonlocal wxscan
        if st["band"] != "wx" or wxscan is not None:
            return
        wxscan = {"until": time.time() + SCAN_SECONDS, "rows": []}
        say("Scanning the 7 weather channels...", 30.0)
        log("wx scan start")

    def finish_scan():
        nonlocal wxscan
        rows, wxscan = wxscan["rows"], None
        if len(rows) < 3:
            say("No radio data to scan - is the dongle connected?")
            log("wx scan: only", len(rows), "rows")
            return
        avg = 10.0 * np.log10((10.0 ** (np.asarray(rows, dtype=np.float64) / 10.0)).mean(axis=0))
        levels, noise = spectrum.channel_levels(avg, receiver.WX_CENTER, receiver.WX_RATE, WX_CHANNELS)
        best = int(np.argmax(levels))
        log("wx scan", " ".join("WX%d:%+.1f" % (i + 1, v) for i, v in enumerate(levels)), "noise %.1f dB" % noise)
        if levels[best] >= SCAN_MIN_DB:
            retune(WX_CHANNELS[best])
            say("Strongest: WX%d  %.3f MHz  (%+.0f dB over the noise)" % (best + 1, WX_CHANNELS[best] / 1e6, levels[best]))
        else:
            say("No weather signal found (best: WX%d, %+.0f dB)" % (best + 1, levels[best]))

    buttons = {}                                    # name -> Rect, rebuilt every frame by draw_button

    def draw_button(name, rect, label, on=False):
        r = pygame.Rect(rect)
        buttons[name] = r
        pygame.draw.rect(scr, (70, 100, 140) if on else (34, 44, 62), r, border_radius=4)
        pygame.draw.rect(scr, (96, 116, 148), r, 1, border_radius=4)
        t = f_mid.render(label, True, FG)
        scr.blit(t, (r.centerx - t.get_width() // 2, r.centery - t.get_height() // 2))

    def click_button(pos):
        for name, r in buttons.items():
            if r.collidepoint(pos):
                if name == "vol-":
                    vol_step(-1)
                elif name == "vol+":
                    vol_step(1)
                elif name == "mute":
                    toggle_mute()
                elif name == "sq-":
                    squelch_step(-1)
                elif name == "sq+":
                    squelch_step(1)
                elif name in ("band-am", "band-fm", "band-wx"):
                    switch_band(name[5:])
                elif name == "scan":
                    start_scan()
                elif name in ("step-", "step+"):
                    step_step(1 if name == "step+" else -1)
                return True
        return False

    def step_step(d):
        st["step"] = STEPS[min(max(STEPS.index(st["step"]) + d, 0), len(STEPS) - 1)]
        log("step", st["step"])

    def gain_step(d):
        if st["gain"] is None:
            i = GAINS.index(20.7)
        else:
            i = min(range(len(GAINS)), key=lambda k: abs(GAINS[k] - st["gain"]))
        set_gain(GAINS[min(max(i + d, 0), len(GAINS) - 1)])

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
                if entering is not None:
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
                    set_gain(None)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    vol_step(1 if k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS) else -1)
                elif k == pygame.K_m:
                    toggle_mute()
                elif k in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    squelch_step(1 if k == pygame.K_RIGHTBRACKET else -1)
                elif k == pygame.K_f:
                    entering = ""
                elif k == pygame.K_b:
                    switch_band(BAND_ORDER[(BAND_ORDER.index(st["band"]) + 1) % len(BAND_ORDER)])
                elif k == pygame.K_s:
                    start_scan()
                elif k == pygame.K_COMMA:
                    st["floor"] -= 5; st["top"] -= 5
                elif k == pygame.K_PERIOD:
                    st["floor"] += 5; st["top"] += 5
            elif ev.type == pygame.MOUSEWHEEL and entering is None:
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
            if wxscan is not None and c == receiver.WX_CENTER:     # rows from the weather view only
                wxscan["rows"].append(row)
        if wxscan is not None:
            if st["band"] != "wx":                                  # left the band mid-scan: drop it
                wxscan = None
            elif time.time() >= wxscan["until"]:
                finish_scan()

        # ---- draw ----
        scr.fill(BG)
        band = st["band"]
        am, wx = band == "am", band == "wx"
        scr.blit(f_big.render(readout_text(st["freq"], band), True, FG), (50, 18))
        stat_col = GOOD if rx.status == "receiving" else WARN
        scr.blit(f_mid.render(rx.status.upper(), True, stat_col), (440, 30))
        gtxt = "AUTO" if st["gain"] is None else "%.1f dB" % st["gain"]
        scr.blit(f_mid.render("Gain %s" % gtxt, True, FG), (600, 30))
        draw_button("step-", (752, 26, 30, 30), "-")
        scr.blit(f_mid.render("Step " + step_text(st["step"]), True, FG), (790, 30))
        draw_button("step+", (930, 26, 30, 30), "+")
        draw_button("band-am", (978, 16, 74, 40), "AM", on=am)
        draw_button("band-fm", (1062, 16, 74, 40), "FM", on=band == "fm")
        draw_button("band-wx", (1146, 16, 74, 40), "WX", on=wx)

        pygame.draw.rect(scr, (8, 10, 16), (PX, SY0, PW, SY1 - SY0))
        for db in range(-100, 1, 10):
            y = SY1 - (db - st["floor"]) / max(st["top"] - st["floor"], 1.0) * (SY1 - SY0)
            if SY0 <= y <= SY1:
                pygame.draw.line(scr, (34, 42, 58), (PX, y), (PX + PW, y))
                scr.blit(f_sm.render("%d" % db, True, DIM), (8, y - 8))
        vr = rx.row_rate                                             # sample rate of the picture: AM, WX 240 kHz, FM 1.92 MHz
        f0 = center - vr / 2                                         # center is where the dongle is tuned
        grid = 20000 if am else 25000 if wx else 250000              # AM labels are kHz, FM and weather labels MHz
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
        elif rx.status != "receiving":
            m = f_mid.render("No signal data - plug in an RTL-SDR" if rx.status == "no dongle" else rx.status,
                             True, WARN)
            scr.blit(m, (PX + PW / 2 - m.get_width() / 2, (SY0 + SY1) / 2))
        cx = PX + (st["freq"] - f0) / vr * PW                         # the station, not the dongle's center
        if am or wx:                                                 # the channel the receiver listens to (flat part)
            half = 5000 if am else 8500                              # AM: 10 kHz wide; weather: about 17 kHz
            for e in (-half, half):
                ex = PX + (st["freq"] + e - f0) / vr * PW
                pygame.draw.line(scr, (110, 60, 60), (ex, SY0), (ex, WY1))
        pygame.draw.line(scr, (200, 70, 70), (cx, SY0), (cx, WY1))
        if wx:                                                       # WX1 .. WX7 above their channels
            for i, hz in enumerate(WX_CHANNELS):
                x = PX + (hz - f0) / vr * PW
                if PX <= x <= PX + PW:
                    lab = f_sm.render("WX%d" % (i + 1), True, (250, 230, 120) if hz == st["freq"] else DIM)
                    scr.blit(lab, (x - lab.get_width() / 2, SY0 + 64))
        scr.blit(wf, (PX, WY0))
        # drawn after the plot, which would paint over them: the V4 warning, the typed-frequency box, the scan
        # button and the scan result
        if am and dongles and "V4" not in dongles[0].model:       # only the V4 has an HF input
            scr.blit(f_mid.render("AM band needs an RTL-SDR Blog V4 (HF input)", True, WARN), (PX + 12, SY0 + 36))
        if wx:
            draw_button("scan", (PX + PW - 96, SY0 + 6, 90, 28), "Scanning" if wxscan is not None else "Scan",
                        on=wxscan is not None)
        else:
            buttons.pop("scan", None)
        if entering is not None:
            pygame.draw.rect(scr, (30, 40, 60), (PX, SY0 + 20, 900, 70))
            scr.blit(f_big.render("Tune to (%s): " % TYPE_PROMPT[band] + entering + "_", True, (250, 230, 120)),
                     (PX + 14, SY0 + 32))
        elif note[0] and time.time() < note[1] and (wx or wxscan is not None):
            scr.blit(f_mid.render(note[0], True, (250, 230, 120)), (PX + 12, SY0 + 36))

        temp = read_first("/sys/class/thermal/thermal_zone0/temp")
        temp_c = "%.0f C" % (int(temp) / 1000.0) if temp.isdigit() else "n/a"
        s = rx.stats
        info = "%s   tuner %s   %s   fft %.1f ms  audio %.1f ms   dropped %d/%d   SoC %s   tier %s" % (
            dongle_text(dongles) or "no dongle", rx.tuner or "-", model.replace("Raspberry Pi ", "Pi "),
            s["fft_ms"], s["audio_ms"], s["dropped"], s["audio_dropped"], temp_c, tier)
        scr.blit(f_sm.render(info, True, DIM), (PX, WY1 + 12))
        lead = "Arrows tune/step   F type channel or MHz   S scan" if wx else \
            "Arrows tune/step   F type %s" % ("kHz" if am else "MHz")
        scr.blit(f_sm.render(lead + "   B band   PgUp/PgDn gain   A auto   -/= volume   M mute   [ ] squelch   "
                             "click to tune   Esc back", True, DIM), (PX, SH - 28))
        if s["max_abs"] > 0.97:
            scr.blit(f_mid.render("INPUT OVERLOAD - lower the gain", True, (250, 90, 90)), (PX + 12, SY0 + 8))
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
            scr.blit(f_mid.render("Audio: " + sink, True, GOOD), (640, 66))
        else:
            scr.blit(f_mid.render("NO SOUND OUTPUT" if ast == "no audio device" else "Audio: " + ast, True, WARN),
                     (640, 66))
        pygame.draw.rect(scr, (30, 38, 52), (1000, 68, 230, 14))
        lvl = min(max((s["level_db"] + 60.0) / 60.0, 0.0), 1.0) if not st["muted"] else 0.0
        pygame.draw.rect(scr, (110, 220, 140) if s["gate"] else (120, 100, 70), (1000, 68, int(230 * lvl), 14))
        pygame.display.flip()
        frames += 1

        if dirty_at and time.time() - dirty_at > 1.0:   # save settings shortly after the last change
            save_state(state_path, st)
            dirty_at = 0.0
        if time.time() - last_log > 10:
            log("band", st["band"], "rows", s["rows"], "blocks", s["blocks"], "dropped", s["dropped"], "fft_ms %.1f" % s["fft_ms"],
                "audio_ms %.1f" % s["audio_ms"], "audio_dropped", s["audio_dropped"],
                "fps %.1f" % (frames / (time.time() - last_log)), "status", rx.status, "audio", rx.audio_status())
            frames, last_log = 0, time.time()
        if shot and time.time() - t0 > float(os.environ.get("SDR_SHOT_AT", "4")):
            pygame.image.save(scr, shot)
            log("screenshot saved")
            shot = ""
        if autoquit and time.time() - t0 > autoquit:
            code = 0
        clock.tick(30 if tier == "full" else 20)

    st_final = dict(st)
    save_state(state_path, st_final)
    rx.stop()
    pygame.quit()
    log("exit", code if code is not None else 0)
    return code if code is not None else 0


if __name__ == "__main__":
    sys.exit(main())
