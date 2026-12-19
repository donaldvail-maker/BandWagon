#!/usr/bin/env python3
"""Problem reports for BandWagon apps: gather logs and system details into one text file and send it to the developer.

Nothing private is included: no passwords, keys or tokens (lines that look like secrets are blanked).

  python3 tools/report.py save [--app ID] [--note TEXT]    write the report file and print its path
  python3 tools/report.py send [--app ID] [--note TEXT]    send it (falls back to saving when no URL is set)

Where it is sent: the same private report topic MeshHop uses. The URL is read from $BANDWAGON_REPORT_URL, then
/etc/bandwagon/report-url, then /opt/meshhop/report-url (installed with MeshHop). Never commit it. A collector on the
owner's machine copies each report to the shared Google Drive folder (MeshHop/reports).
An app can also `import report; report.build(app_id, note)` and show the text itself.
"""
import argparse
import datetime
import glob
import os
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.request

# Old SDRTERM_* settings (from before the BandWagon rename) still work: copy them to the new names.
for _k, _v in list(os.environ.items()):
    if _k.startswith("SDRTERM_"):
        os.environ.setdefault("BANDWAGON_" + _k[8:], _v)

DATA = os.environ.get("BANDWAGON_DATA", "/var/lib/bandwagon")
if "BANDWAGON_DATA" not in os.environ and not os.path.isdir(DATA) and os.path.isdir("/var/lib/sdrterm"):
    DATA = "/var/lib/sdrterm"        # launcher not migrated yet
URL_FILES = ("/etc/bandwagon/report-url", "/opt/meshhop/report-url", "/etc/sdrterm/report-url", "/opt/meshterm/report-url")
SECRET = re.compile(r"^(\s*\S*(pass|password|key|secret|token)\S*\s*[=:]).*$", re.I | re.M)


def _read(path, tail=None):
    try:
        with open(path, errors="replace") as f:
            data = f.read()
    except OSError as e:
        return "(%s)" % e.strerror
    return "\n".join(data.splitlines()[-tail:]) if tail else data


def _run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return ((r.stdout + (r.stderr if r.returncode else "")).strip()) or "(no output)"
    except Exception as e:
        return "(%s)" % e


def report_url():
    u = os.environ.get("BANDWAGON_REPORT_URL", "").strip()
    if u:
        return u
    for f in URL_FILES:
        if os.path.exists(f):
            return _read(f).strip()
    return ""


def build(app_id="", note=""):
    """Return the report text."""
    now = datetime.datetime.now().astimezone()
    pw = _run(["vcgencmd", "get_throttled"])
    out = ["===== Summary =====", "BandWagon problem report - manual",
           "Time:      %s" % now.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "Host:      %s" % socket.gethostname(),
           "App:       %s" % (app_id or "(not given)"),
           "App version: %s" % _read(os.path.join(os.environ.get("BANDWAGON_APP_DIR", "."), "VERSION")).strip(),
           "Model:     %s" % _read("/proc/device-tree/model").strip("\x00 \n"),
           "OS:        %s" % (_read("/etc/os-release").split("PRETTY_NAME=")[-1].split("\n")[0].strip('"')),
           "Kernel:    %s" % platform.release(),
           "Uptime:    %s s" % _read("/proc/uptime").split()[0],
           "Power:     %s  (0x0 = OK; 0x50005 etc = under-voltage)" % pw,
           "Note:      %s" % (note or "(none)"), ""]
    log_dir = os.path.join(DATA, "logs")
    sections = [("App log (last 600 lines)", _read(os.path.join(log_dir, app_id + ".log"), 600) if app_id else "(no app given)"),
                ("Launcher log (last 200 lines)", _read(os.path.join(log_dir, "launcher.log"), 200)),
                ("Service log, this boot", _run(["journalctl", "-b", "-u", "bandwagon-launcher", "-u", "sdrterm-launcher", "--no-pager", "-n", "200"], 20)),
                ("Kernel messages, this boot (USB, power, errors)", _run(["sh", "-c", "dmesg -T 2>/dev/null | grep -iE 'usb|voltage|under|rtl|error|fail|throttl' | tail -n 80"], 20)),
                ("USB devices", _run(["lsusb"])),
                ("Radio/SDR devices", "\n".join(glob.glob("/dev/bus/usb/*/*")[:40]) or "(none)"),
                ("CPU governor and frequency", _run(["sh", "-c", "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>&1"])),
                ("Temperature", _run(["vcgencmd", "measure_temp"])),
                ("Memory / disk", _run(["sh", "-c", "free -m; df -h / /var/lib 2>/dev/null"])),
                ("Processes using most CPU", _run(["sh", "-c", "ps -eo pid,pcpu,pmem,etime,args --sort=-pcpu | head -n 12"]))]
    for title, body in sections:
        out += ["===== %s =====" % title, body, ""]
    return SECRET.sub(r"\1 (hidden)", "\n".join(out))


def save(text, app_id=""):
    d = os.path.join(os.environ.get("BANDWAGON_APP_DATA", os.path.join(DATA, "apps", app_id or "reports")), "reports")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        d = "/tmp"
    p = os.path.join(d, time.strftime("bandwagon-report-%s-%%Y%%m%%d-%%H%%M%%S.txt" % socket.gethostname()))
    with open(p, "w") as f:
        f.write(text)
    return p


def send(text, app_id=""):
    url = report_url()
    if not url:
        return False, save(text, app_id)
    name = time.strftime("bandwagon-report-%s-%%Y%%m%%d-%%H%%M%%S.txt" % socket.gethostname())
    req = urllib.request.Request(url, data=text.encode(), method="PUT", headers={
        "Filename": name, "Title": "Problem report from %s (BandWagon)" % socket.gethostname(), "Tags": "warning"})
    try:
        with urllib.request.urlopen(req, timeout=40):
            return True, name
    except Exception as e:
        return False, "%s (saved to %s)" % (e, save(text, app_id))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("save", "send"))
    ap.add_argument("--app", default=os.environ.get("BANDWAGON_APP_ID", ""))
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    text = build(a.app, a.note)
    if a.action == "save":
        print(save(text, a.app))
        return 0
    ok, what = send(text, a.app)
    print(("Report sent: " if ok else "Report NOT sent: ") + what)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
