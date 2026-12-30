"""Exercise the CLI against disposable refs, archives and hooks."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
TIP, OTHER, BASE, ZERO = (char * 40 for char in "abc0")
CHECKER = """import json
from pathlib import Path
import sys
print(json.dumps([Path('idef/index.json').read_text(), *sys.argv[1:]]))
sys.exit(Path('idef/index.json').read_text() == 'broken')
"""


class PrePushTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "checkout with spaces"
        self.hook = self.root / ".git/hooks/pre-push"
        self.hook.parent.mkdir(parents=True)
        self.previous = self.hook.with_name("pre-push.before-idef")
        (self.root / ".git/config").write_text("[core]\n")
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.cli = scripts / "architecture_pre_push.py"
        shutil.copyfile(SCRIPTS / self.cli.name, self.cli)
        (scripts / "architecture_map.py").write_text(CHECKER)
        (self.root / "idef").mkdir()
        (self.root / "idef/index.json").write_text("local fix")
        for revision in (TIP, OTHER):
            source = self.root / revision
            (source / "idef").mkdir(parents=True)
            (source / "idef/index.json").write_text(revision)
            (source / "scripts").mkdir()
            (source / "scripts/architecture_map.py").write_text(CHECKER)
        sl = self.root / "sl"
        sl.write_text(f"#!{sys.executable}\n" + r"""
from pathlib import Path
import shutil
import sys

args = sys.argv[1:]
if 'root' in args:
    print(Path.cwd())
elif 'config' in args and '--config' not in args:
    sys.exit(1)
elif 'log' in args:
    print(args[args.index('--rev') + 1])
elif 'archive' in args:
    if '--include' not in args or args[args.index('--include') + 1] != 'glob:**':
        sys.exit('Expected an explicit set of files to archive')
    shutil.copytree(args[args.index('--rev') + 1], args[-1])
elif 'status' in args:
    if 'd' * 40 in args:
        sys.exit(1)
    sys.stdout.buffer.write(b'old.rs\0new name.rs\0')
else:
    sys.exit(2)
""")
        sl.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.env.update(HOME=str(self.root), XDG_CONFIG_HOME=str(self.root / ".config"),
                        PATH=f"{self.root}:{os.environ['PATH']}")

    def invoke(self, *args, data=b"", code=0):
        command = [sys.executable, "-B", self.cli, *args] if args else [self.hook, "origin", "remote url"]
        result = subprocess.run(command, cwd=self.root, env=self.env, input=data,
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout + result.stderr

    def test_multiple_refs_and_deletions(self):
        data = (f"HEAD {TIP} refs/heads/a {BASE}\n"
                f"HEAD {TIP} refs/heads/b {ZERO}\n"
                f"HEAD {OTHER} refs/heads/c {ZERO}\n"
                f"(delete) {ZERO} refs/heads/d {BASE}\n").encode()
        result = self.invoke("hook", "--", self.hook, "origin", "url", data=data)
        self.assertEqual(result.count(TIP.encode()), 1)
        self.assertEqual(result.count(OTHER.encode()), 1)
        self.assertIn(json.dumps([TIP, "--changed", "new name.rs", "--changed", "old.rs"]).encode(), result)
        self.assertIn(json.dumps([OTHER]).encode(), result)

    def test_missing_base_still_checks_tip(self):
        data = f"HEAD {TIP} refs/heads/a {'d' * 40}\n".encode()
        self.assertIn(json.dumps([TIP]).encode(), self.invoke("hook", self.hook, "origin", "url", data=data))

    def test_dirty_checkout_cannot_repair_broken_tip(self):
        (self.root / TIP / "idef/index.json").write_text("broken")
        self.invoke("check", TIP, code=1)
        (self.root / TIP / "idef/index.json").write_text("fixed")
        (self.root / TIP / "scripts/architecture_map.py").unlink()
        self.invoke("check", TIP, code=1)
        for revision in (TIP[:12], "HEAD", ZERO):
            self.invoke("check", revision, code=1)

    def test_invalid_ref_fails_before_chaining(self):
        self.invoke("hook", self.hook, "origin", "url", data=b"bad ref\n", code=1)
        self.invoke("hook", self.hook, "origin", "url", data=f"HEAD {TIP} x abc\n".encode(), code=1)

    def test_disposable_hook_chain_and_restore(self):
        original = b'#!/bin/sh\nprintf "%s\\n" "$@" > arguments\ncat > updates\nexit 7\n'
        self.hook.write_bytes(original)
        self.hook.chmod(0o700)
        self.invoke("install")
        self.invoke("install")
        data = f"(delete) {ZERO} refs/heads/a {BASE}\n".encode()
        self.invoke(data=data, code=7)
        self.assertEqual((self.root / "arguments").read_text(), "origin\nremote url\n")
        self.assertEqual((self.root / "updates").read_bytes(), data)
        (self.root / TIP / "idef/index.json").write_text("broken")
        self.invoke(data=f"HEAD {TIP} refs/heads/a {BASE}\n".encode(), code=1)
        self.assertEqual((self.root / "updates").read_bytes(), data)
        self.invoke("uninstall")
        self.assertEqual(self.hook.read_bytes(), original)
        self.assertEqual(self.hook.stat().st_mode & 0o777, 0o700)
        self.assertFalse(self.previous.exists())

    def test_missing_backup_blocks_chain_and_uninstall(self):
        self.hook.write_text("#!/bin/sh\nexit 0\n")
        self.hook.chmod(0o700)
        self.invoke("install")
        self.previous.unlink()
        self.invoke(code=1)
        self.invoke("uninstall", code=1)
        self.assertTrue(self.hook.exists())

    def test_reject_conflicts_and_foreign_hooks(self):
        self.previous.write_text("reserved")
        self.invoke("install", code=1)
        self.previous.unlink()
        self.hook.symlink_to("missing")
        self.invoke("install", code=1)
        self.hook.unlink()
        self.invoke("install")
        self.invoke("uninstall")
        self.assertFalse(self.hook.exists())
        self.hook.write_text("foreign")
        self.invoke("uninstall", code=1)
        self.assertEqual(self.hook.read_text(), "foreign")
        self.hook.unlink()
        (self.root / ".git/config").write_text("[core]\n hooksPath = /other\n")
        self.invoke("install", code=1)
