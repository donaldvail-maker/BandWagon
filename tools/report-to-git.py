#!/usr/bin/env python3
"""Copy problem reports / feature requests into the private repo, trimmed and scrubbed, so the other developer's Claude
can read them without any Drive access. Runs on the owner's test Pi (called by the report collector after each report).

  report-to-git.py [--kind reports|requests] FILE...

Keeps the useful sections only (summary, log tails, kernel errors, USB, memory, settings, updates), cuts them to the
last N lines, and scrubs IP addresses, MAC addresses, coordinates, Wi-Fi names, device serials, node keys, passwords,
URLs and e-mail addresses. Screenshots are never copied. Output: reports/<name>.txt (or requests/) in the repo, one tiny
commit per file pushed to main. Never fails the caller: errors are printed and the exit code is 0.
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sync

KEEP = {  # section title starts with -> max lines kept (tail)
    "Summary": 40, "MeshTerm log": 300, "MeshHop log": 300, "Service log": 60, "Previous boot": 150, "Kernel messages, this boot": 80,
    "Boots": 20, "Radio ports": 20, "USB devices": 30, "Memory / disk": 20, "Temperature": 20, "Settings": 80,
    "Updates": 40,
}
RULES = [
    (re.compile(r"(?i)(password|passwd|passphrase|psk|token|secret|api[_-]?key)(\S*\s*[=:]\s*)\S+"), r"\1\2<hidden>"),
    (re.compile(r"(?i)(ssid\W{0,6})(\S+)"), r"\1<ssid>"),
    (re.compile(r"(?i)\b(adv_)?(lat|lon|lng|latitude|longitude)(\W{0,4})-?\d+\.\d+"), r"\1\2\3<coord>"),
    (re.compile(r"https?://\S+"), "<url>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "x.x.x.x"),
    (re.compile(r"(?i)\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b"), "<mac>"),
    (re.compile(r"(?i)\b(?:[0-9a-f]{0,4}:){3,7}[0-9a-f]{0,4}\b"), "<ipv6>"),
    (re.compile(r"\b[0-9a-fA-F]{64}\b"), "<key>"),
    (re.compile(r"(?<=_)[0-9A-Fa-f]{12,16}\b"), "<serial>"),
    (re.compile(r"/home/[^/\s]+"), "/home/user"),
]


def scrub(line):
    if re.search(r"NetworkManager|wpa_supplicant|wlan\d|ssid", line, re.I):
        line = re.sub(r"'[^']*'", "'<x>'", line)          # Wi-Fi names and connection names are quoted in these lines
        line = re.sub(r'"[^"]*"', '"<x>"', line)
        line = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "<uuid>", line)
    for rx, rep in RULES:
        line = rx.sub(rep, line)
    return line


def trim(text):
    out, sec, buf = [], None, []

    def flush():
        if sec is None:
            return
        for k, n in KEEP.items():
            if sec.startswith(k):
                out.append("===== %s =====" % sec)
                out.extend(buf[-n:])
                out.append("")
                break

    for ln in text.splitlines():
        m = re.match(r"^===== (.*?) =====\s*$", ln)
        if m:
            flush()
            sec, buf = m.group(1), []
        else:
            buf.append(scrub(ln))
    flush()
    return "\n".join(out) + "\n"


def one(path, kind):
    name = os.path.basename(path)
    if not name.lower().endswith(".txt") or name.endswith(".info.txt"):
        return
    text = open(path, errors="replace").read()
    body = trim(text) if "=====" in text else "\n".join(scrub(l) for l in text.splitlines()[:200]) + "\n"
    sync.ensure_repo()
    sync.git("pull", "--rebase", "-q", check=False)
    d = os.path.join(sync.REPO, kind)
    os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, name)
    if os.path.exists(dest):
        return
    open(dest, "w").write(body)
    sync.git_push("%s: %s" % (kind, name[:60]), path=kind)
    print("copied %s -> %s/ (%d KB scrubbed)" % (name, kind, len(body) // 1024))


def main():
    a = sys.argv[1:]
    kind = "reports"
    if a[:1] == ["--kind"]:
        kind, a = a[1], a[2:]
    for p in a:
        try:
            one(p, kind)
        except SystemExit as e:
            print("report-to-git: %s" % e)
        except Exception as e:
            print("report-to-git failed: %r" % (e,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
