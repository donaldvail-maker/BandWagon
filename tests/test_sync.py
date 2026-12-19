"""tools/sync.py: per-person git identity, and done --commit records who wrote the commit."""
import json, os, subprocess, sys, tempfile, unittest

SYNC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "sync.py")


def sh(*a, cwd=None, env=None):
    return subprocess.run(a, cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout.strip()


class SyncIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.bare = os.path.join(t, "origin.git")
        sh("git", "init", "-q", "--bare", "-b", "main", self.bare)
        self.work = os.path.join(t, "work")
        sh("git", "clone", "-q", self.bare, self.work)
        base = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "BANDWAGON_"))}
        self.env = dict(base, HOME=os.path.join(t, "home"), GIT_CONFIG_GLOBAL=os.path.join(t, "gitconfig"),
                        GIT_CONFIG_NOSYSTEM="1", BANDWAGON_SYNC_GIT=self.bare)
        os.makedirs(self.env["HOME"])
        self.commit("bob-handle", "first")

    def tearDown(self):
        self.tmp.cleanup()

    def commit(self, name, msg, push=True):
        e = dict(self.env, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=name + "@example.invalid",
                 GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=name + "@example.invalid")
        subprocess.run(["git", "pull", "-q", "--rebase", "origin", "main"], cwd=self.work, env=e, capture_output=True)
        with open(os.path.join(self.work, msg), "w") as f:
            f.write(msg)
        sh("git", "add", msg, cwd=self.work, env=e)
        sh("git", "commit", "-q", "-m", msg, cwd=self.work, env=e)
        if push:
            sh("git", "push", "-q", "origin", "HEAD:main", cwd=self.work, env=e)
        return sh("git", "rev-parse", "HEAD", cwd=self.work)

    def sync(self, *a, who="partner-claude", name="partner", email="partner@example.invalid", check=True):
        e = dict(self.env, BANDWAGON_SYNC_WHO=who, BANDWAGON_GIT_NAME=name, BANDWAGON_GIT_EMAIL=email)
        return subprocess.run([sys.executable, SYNC, *a], env=e, capture_output=True, text=True, check=check)

    def cache(self):
        return os.path.join(self.env["HOME"], ".cache", "bandwagon-sync", "repo")

    def test_sync_commits_use_own_identity(self):
        tid = self.sync("claim", "do a thing", "--area", "x").stdout.strip()
        self.sync("note", "hello", who="owner-claude", name="owner", email="owner@example.invalid")
        log = sh("git", "log", "--format=%an <%ae>", cwd=self.cache())
        self.assertIn("partner <partner@example.invalid>", log)
        self.assertIn("owner <owner@example.invalid>", log)
        self.assertNotIn("BandWagon Dev", log)
        with open(os.path.join(self.cache(), "sync", "claims", tid + ".claim.json")) as f:
            claim = json.load(f)
        self.assertEqual(claim["author"], "partner")

    def test_shared_identity_is_replaced(self):
        out = self.sync("whoami", name="BandWagon Dev", email="bandwagon@users.noreply.github.com").stdout
        self.assertIn("git identity: partner-claude <partner-claude@bandwagon.invalid>", out)

    def test_done_records_commit_author(self):
        tid = self.sync("claim", "feature", "--area", "y").stdout.strip()
        h = self.commit("bryan-handle", "feature")
        self.sync("done", tid, "finished", "--commit", h)
        log = self.sync("log").stdout
        self.assertIn("commit %s by bryan-handle" % h[:7], log)
        self.assertIn("partner-claude (partner)", log)

    def test_done_refuses_unpushed_commit(self):
        tid = self.sync("claim", "feature", "--area", "z").stdout.strip()
        h = self.commit("bryan-handle", "local-only", push=False)
        r = self.sync("done", tid, "finished", "--commit", h, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not on origin/main", r.stderr)


if __name__ == "__main__":
    unittest.main()
