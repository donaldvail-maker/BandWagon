"""Pick the performance tier from the Pi model. Light: Zero 2 W, 3 B, 3 B+. Full: 4, 5, 400, 500.
A user override ("light" or "full") in settings.json in the app data folder wins over auto detection."""
import json
import os

LIGHT_MODELS = ("zero 2", "pi 3 model b")
FULL_MODELS = ("pi 4", "pi 400", "pi 5", "pi 500")


def read_model():
    try:
        with open("/proc/device-tree/model", "rb") as f:
            return f.read().replace(b"\x00", b"").decode("utf-8", "replace").strip()
    except OSError:
        return "unknown"


def tier_for_model(model):
    m = model.lower()
    for key in FULL_MODELS:
        if key in m:
            return "full"
    for key in LIGHT_MODELS:
        if key in m:
            return "light"
    return "light"  # unknown boards get the safe tier


def load_override(data_dir):
    try:
        with open(os.path.join(data_dir, "settings.json")) as f:
            v = json.load(f).get("tier", "auto")
    except (OSError, ValueError):
        return "auto"
    return v if v in ("auto", "light", "full") else "auto"


def pick(model, data_dir):
    """Return (tier, how) where how is 'auto' or 'override'."""
    ov = load_override(data_dir)
    if ov in ("light", "full"):
        return ov, "override"
    return tier_for_model(model), "auto"
