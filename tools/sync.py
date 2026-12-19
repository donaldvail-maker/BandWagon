#!/usr/bin/env python3
"""Shared task log so two Claudes (or a Claude and the owner) never step on each other.

Everything lives in the `sync/` folder of this (private) git repo, as small immutable files: nothing is ever edited or
deleted, each writer only ADDS files, so there are no clashes. The tool keeps its OWN clone of the repo in
~/.cache/bandwagon-sync/repo, so your working copy and unfinished commits are never touched or pushed. Every write is a
tiny commit pushed to `main`. (Old mode: set $BANDWAGON_SYNC_REMOTE to an rclone folder to use Drive instead.)

  sync.py check [--area a,b]          what is open / recently done / recent notes; exit 2 if an area overlaps another's open claim
  sync.py claim "goal" [--project P] [--area a,b] [--hours 4]     start a task; prints its id
  sync.py renew ID [--hours 4]        keep a long task open (claims expire after --hours unless renewed)
  sync.py done ID "summary" [--commit H]    finish a task
  sync.py abandon ID "reason"         give up on a task
  sync.py note "text" [--project P]   a lasting decision or gotcha for the other side to know
  sync.py log                         rebuild sync/LOG.md (also printed)
  sync.py whoami                      show the sync name and the git identity your sync commits will use

Who you are: $BANDWAGON_SYNC_WHO, else the file ~/.bandwagon/who, else claude@<host>. Use a clear name (for example the
owner's name or a nickname) so the other side can tell whose work it is.

Git identity of the sync commits: $BANDWAGON_GIT_NAME / $BANDWAGON_GIT_EMAIL, else the user.name / user.email of the
clone this script runs from (which includes your global git config), else "<who>" <<who>@bandwagon.invalid>. There is
no shared identity any more: each person's commits show their own handle. See docs/GIT-IDENTITY.md.
"""
import argparse, datetime as dt, glob, json, os, re, socket, subprocess, sys, tempfile

# Old SDRTERM_* settings (from before the BandWagon rename) still work: copy them to the new names.
for _k, _v in list(os.environ.items()):
    if _k.startswith("SDRTERM_"):
        os.environ.setdefault("BANDWAGON_" + _k[8:], _v)

REMOTE = os.environ.get("BANDWAGON_SYNC_REMOTE", "")          # empty = git mode
GIT = not REMOTE
CACHE = os.path.expanduser("~/.cache/bandwagon-sync")
REPO = os.path.join(CACHE, "repo")
UTC = dt.timezone.utc


def now():
    return dt.datetime.now(UTC)


def stamp(t=None):
    return (t or now()).strftime("%Y%m%dT%H%M%SZ")


def parse(s):
    return dt.datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def who():
    w = os.environ.get("BANDWAGON_SYNC_WHO", "").strip()
    if not w:
        try:
            w = open(os.path.expanduser("~/.bandwagon/who")).read().strip()
        except OSError:
            try:
                w = open(os.path.expanduser("~/.sdrterm/who")).read().strip()      # before the rename
            except OSError:
                w = "claude@" + socket.gethostname()
    return re.sub(r"[^A-Za-z0-9@._-]", "-", w)


def _cfg(key):
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["git", "-C", here, "config", "--get", key], capture_output=True, text=True)
    return r.stdout.strip()


def identity():
    """(name, email) for sync commits: env, else the user's own git config, else a per-person placeholder."""
    name = os.environ.get("BANDWAGON_GIT_NAME", "").strip() or _cfg("user.name")
    email = os.environ.get("BANDWAGON_GIT_EMAIL", "").strip() or _cfg("user.email")
    if not name or name in SHARED_NAMES:
        name = who()
    if not email or email in SHARED_EMAILS:
        email = who() + "@bandwagon.invalid"
    return name, email


SHARED_NAMES = ("BandWagon Dev", "MeshHop Dev", "SDRTerm Dev", "MeshTerm Dev")
SHARED_EMAILS = ("bandwagon@users.noreply.github.com", "meshhop@users.noreply.github.com",
                 "sdrterm@users.noreply.github.com", "meshterm@users.noreply.github.com")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "task"


def rclone(*a, inp=None, timeout=90):
    r = subprocess.run(["timeout", str(timeout), "rclone", *a], input=inp, capture_output=True, text=True)
    if r.returncode:
        sys.exit("rclone failed (%s): %s" % (" ".join(a[:2]), r.stderr.strip()[-300:] or "no output; is the gdrive remote set up?"))
    return r.stdout


def git(*a, check=True):
    r = subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=120)
    if check and r.returncode:
        sys.exit("git %s failed: %s" % (a[0], (r.stderr or r.stdout).strip()[-300:] or "no output"))
    return r


def set_identity():
    name, email = identity()
    git("config", "user.name", name)
    git("config", "user.email", email)


def ensure_repo():
    if os.path.isdir(os.path.join(REPO, ".git")):
        set_identity()                       # every run, so an old cache stops using the shared identity
        return
    url = os.environ.get("BANDWAGON_SYNC_GIT", "").strip()
    if not url:
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run(["git", "-C", here, "remote", "get-url", "origin"], capture_output=True, text=True)
        url = r.stdout.strip()
    if not url:
        sys.exit("no git remote found; run this from the BandWagon clone or set BANDWAGON_SYNC_GIT")
    os.makedirs(CACHE, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    ssh = subprocess.run(["git", "-C", here, "config", "--get", "core.sshCommand"], capture_output=True, text=True).stdout.strip()
    pre = ["-c", "core.sshCommand=" + ssh] if ssh else []          # the same deploy key / ssh options as your clone
    r = subprocess.run(["git", *pre, "clone", "-q", "-b", "main", url, REPO], capture_output=True, text=True, timeout=180)
    if r.returncode:
        sys.exit("could not clone %s: %s" % (url, r.stderr.strip()[-300:]))
    if ssh:
        git("config", "core.sshCommand", ssh)
    set_identity()


def folder_dir(folder):
    return os.path.join(REPO, "sync", folder) if GIT else os.path.join(CACHE, folder)


def git_push(msg, path="sync"):
    git("add", path)
    if not git("status", "--porcelain", path).stdout.strip():
        return
    git("commit", "-q", "-m", msg)
    err = ""
    for _ in range(4):                       # someone else may have pushed a moment ago: rebase and try again
        git("pull", "--rebase", "-q", check=False)
        r = git("push", "-q", "origin", "HEAD:main", check=False)
        if not r.returncode:
            return
        err = r.stderr.strip()[-200:]
    sys.exit("could not push the sync file: " + err)


def put(folder, name, text):
    d = folder_dir(folder)
    if GIT:
        ensure_repo()
        git("pull", "--rebase", "-q", check=False)
    else:
        rclone("rcat", "%s/%s/%s" % (REMOTE, folder, name), inp=text)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name), "w").write(text)
    if GIT:
        git_push("sync: " + name[:60])


def pull():
    if GIT:
        ensure_repo()
        r = git("pull", "--rebase", "-q", check=False)
        if r.returncode:
            sys.exit("could not read the sync folder: " + r.stderr.strip()[-300:])
        return
    for folder in ("claims", "notes"):
        d = os.path.join(CACHE, folder)
        os.makedirs(d, exist_ok=True)
        # copy only adds/updates; never deletes anything on either side
        r = subprocess.run(["timeout", "90", "rclone", "copy", "%s/%s" % (REMOTE, folder), d], capture_output=True, text=True)
        if r.returncode and "directory not found" not in r.stderr:
            sys.exit("could not read %s/%s: %s" % (REMOTE, folder, r.stderr.strip()[-300:]))


def load(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder_dir(folder), "*.json"))):
        try:
            out.append(json.load(open(p)))
        except (OSError, ValueError):
            pass
    return out


def tasks():
    """Fold the claim/renew/done/abandon files into one record per task id."""
    t = {}
    for e in sorted(load("claims"), key=lambda e: e["time"]):
        cur = t.setdefault(e["id"], {"id": e["id"]})
        if e["kind"] == "claim":
            cur.update(e, expires=e["expires"])
        elif e["kind"] == "renew" and "who" in cur:
            cur["expires"] = e["expires"]
        elif e["kind"] in ("done", "abandon"):
            cur["end"] = e
    out = []
    for c in t.values():
        if "who" not in c:
            continue
        if "end" in c:
            c["state"] = "done" if c["end"]["kind"] == "done" else "abandoned"
        else:
            c["state"] = "open" if parse(c["expires"]) > now() else "stale"
        out.append(c)
    return sorted(out, key=lambda c: c["time"])


def overlap(a, b):
    a = {x.strip().lower() for x in a if x.strip()}
    b = {x.strip().lower() for x in b if x.strip()}
    return sorted(a & b)


def age(ts):
    s = int((now() - parse(ts)).total_seconds())
    return "%dm ago" % (s // 60) if s < 3600 else "%dh ago" % (s // 3600) if s < 172800 else "%dd ago" % (s // 86400)


def by(e):
    """'who' plus the git author when it says something more (older entries have no author)."""
    a = e.get("author", "")
    return "%s (%s)" % (e["who"], a) if a and a != e["who"] else e["who"]


def render():
    ts = tasks()
    lines = ["# Shared task log (generated %s)" % now().strftime("%Y-%m-%d %H:%M UTC"), ""]
    for title, states in (("OPEN (someone is working on these - do not overlap)", ("open",)), ("STALE (expired, never finished: ask before assuming it is abandoned)", ("stale",))):
        rows = [c for c in ts if c["state"] in states]
        lines += ["## " + title] + (["- none"] if not rows else
            ["- `%s` %s [%s] %s - areas: %s - started %s, expires %s" % (c["id"], by(c), c.get("project", ""), c["goal"], ", ".join(c.get("areas", [])) or "-", age(c["time"]), c["expires"]) for c in rows]) + [""]
    lines += ["## Recently finished"]
    for c in [c for c in ts if c["state"] in ("done", "abandoned")][-12:][::-1]:
        e = c["end"]
        commit = " commit %s%s" % (e["commit"], " by " + e["commit_author"] if e.get("commit_author") else "") if e.get("commit") else ""
        lines.append("- %s %s %s [%s]: %s -> %s%s (%s)" % (c["state"].upper(), c["id"], by(e), c.get("project", ""), c["goal"], e.get("summary", ""), commit, age(e["time"])))
    lines += ["", "## Recent notes"]
    for n in sorted(load("notes"), key=lambda n: n["time"])[-8:][::-1]:
        lines.append("- %s %s [%s]: %s" % (age(n["time"]), by(n), n.get("project", ""), n["text"]))
    return "\n".join(lines) + "\n"


def cmd_check(a):
    pull()
    mine = [x.strip() for x in (a.area or "").split(",")]
    print(render())
    bad = [c for c in tasks() if c["state"] in ("open", "stale") and c["who"] != who() and overlap(c.get("areas", []), mine)]
    for c in bad:
        print("WARNING: %s task %s by %s touches %s. Pick other work or ask the owner." % (c["state"], c["id"], c["who"], ", ".join(overlap(c.get("areas", []), mine))))
    return 2 if bad else 0


def cmd_claim(a):
    pull()
    areas = [x.strip() for x in (a.area or "").split(",") if x.strip()]
    clash = [c for c in tasks() if c["state"] in ("open", "stale") and c["who"] != who() and overlap(c.get("areas", []), areas)]
    if clash and not a.force:
        for c in clash:
            print("BLOCKED: %s task %s by %s (%s) touches %s" % (c["state"], c["id"], c["who"], c["goal"], ", ".join(overlap(c.get("areas", []), areas))))
        print("Pick other work or ask the owner (use --force only if the owner says so).")
        return 2
    t = now()
    tid = "%s-%s-%s" % (stamp(t), slug(who()), slug(a.goal))
    rec = {"kind": "claim", "id": tid, "who": who(), "author": identity()[0], "project": a.project or "", "goal": a.goal, "areas": areas, "time": stamp(t),
           "expires": stamp(t + dt.timedelta(hours=a.hours))}
    put("claims", tid + ".claim.json", json.dumps(rec))
    print(tid)
    return 0


def _end(kind, a, text):
    pull()
    if a.id not in {c["id"] for c in tasks()}:
        sys.exit("unknown task id " + a.id)
    rec = {"kind": kind, "id": a.id, "who": who(), "author": identity()[0], "time": stamp(), "summary": text}
    if getattr(a, "commit", None):
        info = commit_info(a.commit)
        if not info and not a.force:
            sys.exit("commit %s is not on origin/main yet: push it first (or use --force)" % a.commit)
        rec["commit"] = info["hash"] if info else a.commit
        if info:
            rec["commit_author"] = info["author"]
    put("claims", "%s.%s.%s.json" % (a.id, kind, stamp()), json.dumps(rec))
    print("%s recorded for %s" % (kind, a.id))
    return 0


def commit_info(h):
    """Short hash and author name of commit h if it is on origin/main, else None (git mode only)."""
    if not GIT:
        return {"hash": h, "author": ""}
    git("fetch", "-q", "origin", "main", check=False)
    r = git("log", "-1", "--format=%h%x00%an", h, "--", check=False)
    if r.returncode or "\0" not in r.stdout:
        return None
    short, author = r.stdout.strip().split("\0", 1)
    if git("merge-base", "--is-ancestor", h, "origin/main", check=False).returncode:
        return None
    return {"hash": short, "author": author}


def cmd_renew(a):
    pull()
    t = now()
    put("claims", "%s.renew.%s.json" % (a.id, stamp(t)), json.dumps({"kind": "renew", "id": a.id, "who": who(), "author": identity()[0], "time": stamp(t), "expires": stamp(t + dt.timedelta(hours=a.hours))}))
    print("renewed %s for %s h" % (a.id, a.hours))
    return 0


def cmd_note(a):
    t = now()
    put("notes", "%s-%s-%s.json" % (stamp(t), slug(who()), slug(a.text)), json.dumps({"who": who(), "author": identity()[0], "project": a.project or "", "time": stamp(t), "text": a.text}))
    print("note saved")
    return 0


def cmd_log(a):
    pull()
    text = render()
    if GIT:
        os.makedirs(os.path.join(REPO, "sync"), exist_ok=True)
        open(os.path.join(REPO, "sync", "LOG.md"), "w").write(text)
        git_push("sync: LOG.md")
    else:
        rclone("rcat", REMOTE + "/LOG.md", inp=text)
    print(text)
    return 0


def cmd_whoami(a):
    name, email = identity()
    print("sync name:    %s" % who())
    print("git identity: %s <%s>" % (name, email))
    if email.endswith("@bandwagon.invalid"):
        print("(placeholder email: set user.email, see docs/GIT-IDENTITY.md)")
    return 0


def cmd_repo(a):
    """Bring the sync clone up to date and print its path (used by check-reports.sh to read the reports/ folder)."""
    pull()
    print(REPO)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("check"); c.add_argument("--area"); c.set_defaults(f=cmd_check)
    c = s.add_parser("claim"); c.add_argument("goal"); c.add_argument("--project"); c.add_argument("--area"); c.add_argument("--hours", type=float, default=4); c.add_argument("--force", action="store_true"); c.set_defaults(f=cmd_claim)
    c = s.add_parser("renew"); c.add_argument("id"); c.add_argument("--hours", type=float, default=4); c.set_defaults(f=cmd_renew)
    c = s.add_parser("done"); c.add_argument("id"); c.add_argument("summary"); c.add_argument("--commit"); c.add_argument("--force", action="store_true"); c.set_defaults(f=lambda a: _end("done", a, a.summary))
    c = s.add_parser("abandon"); c.add_argument("id"); c.add_argument("summary"); c.set_defaults(f=lambda a: _end("abandon", a, a.summary))
    c = s.add_parser("note"); c.add_argument("text"); c.add_argument("--project"); c.set_defaults(f=cmd_note)
    c = s.add_parser("log"); c.set_defaults(f=cmd_log)
    c = s.add_parser("whoami"); c.set_defaults(f=cmd_whoami)
    c = s.add_parser("repo"); c.set_defaults(f=cmd_repo)
    a = p.parse_args()
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
