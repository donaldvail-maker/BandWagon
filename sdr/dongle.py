"""RTL-SDR dongle discovery by USB id and USB strings, read from sysfs (no lsusb, no root needed).
The dongle's EEPROM strings tell the models apart: an RTL-SDR Blog V4 reports product "Blog V4" (checked on real
hardware). A V3 is expected to report "Blog V3" (verify when a V3 is on hand). Anything else is a generic RTL-SDR."""
import os

SYSFS = "/sys/bus/usb/devices"
RTL_IDS = {("0bda", "2832"), ("0bda", "2838")}      # RTL2832U with and without the "DVB-T" id
# serials of dongles that belong to another program (the ADS-B decoder writes its stick here); one per line, # comments
RESERVED_FILE = "/etc/bandwagon/reserved-dongles"
OLD_RESERVED_FILE = "/etc/sdrterm/reserved-dongles"      # before the rename; still read until the installers moved it


def reserved_serials(path=RESERVED_FILE):
    """Serials listed in the reserved file (written by another app's installer). The SDR app does NOT skip them: it
    uses whatever dongle is plugged in. Empty when the file is missing."""
    if path == RESERVED_FILE and not os.path.exists(path) and os.path.exists(OLD_RESERVED_FILE):
        path = OLD_RESERVED_FILE
    try:
        with open(path) as f:
            return {ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")}
    except OSError:
        return set()


class Dongle:
    def __init__(self, path, vid, pid, manufacturer, product, serial):
        self.path, self.vid, self.pid = path, vid, pid
        self.manufacturer, self.product, self.serial = manufacturer, product, serial
        self.model = model_name(manufacturer, product)

    def key(self):
        """Identity used to notice plug / unplug / swap: where it is plugged in plus its serial."""
        return (self.path, self.serial)

    def __repr__(self):
        return "Dongle(%s, serial=%s, usb=%s)" % (self.model, self.serial or "-", self.path)


def model_name(manufacturer, product):
    m, p = (manufacturer or "").lower(), (product or "").lower()
    if "blog v4" in p:
        return "RTL-SDR Blog V4"
    if "blog v3" in p:
        return "RTL-SDR Blog V3"
    if "rtlsdrblog" in m or "blog" in p:
        return "RTL-SDR Blog (version unknown)"
    return "Generic RTL-SDR"


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def scan(sysfs=SYSFS, reserved=None):
    """All RTL-SDR dongles currently plugged in, in a stable order. The SDR app uses whatever dongle is plugged in
    (the launcher runs one app at a time), so nothing is reserved by default; pass a set of serials to leave out."""
    if reserved is None:
        reserved = ()
    found = []
    try:
        names = sorted(os.listdir(sysfs))
    except OSError:
        return found
    for name in names:
        d = os.path.join(sysfs, name)
        vid, pid = _read(os.path.join(d, "idVendor")).lower(), _read(os.path.join(d, "idProduct")).lower()
        if (vid, pid) in RTL_IDS and _read(os.path.join(d, "serial")) not in reserved:
            found.append(Dongle(name, vid, pid, _read(os.path.join(d, "manufacturer")),
                                _read(os.path.join(d, "product")), _read(os.path.join(d, "serial"))))
    return found


class Watcher:
    """Call poll() about once a second. It returns (dongles, event) where event is None, 'plugged' or 'unplugged'
    (or 'changed' when one dongle was swapped for another between two polls)."""

    def __init__(self, sysfs=SYSFS):
        self.sysfs = sysfs
        self.keys = None            # None until the first poll, so the first result is reported as an event too

    def poll(self):
        dongles = scan(self.sysfs)
        keys = [d.key() for d in dongles]
        event = None
        if self.keys is None:                       # first poll: report a dongle that is already there
            event = "plugged" if keys else None
        elif keys != self.keys:
            if keys and not self.keys:
                event = "plugged"
            elif self.keys and not keys:
                event = "unplugged"
            else:
                event = "changed"
        self.keys = keys
        return dongles, event
