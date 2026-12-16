import importlib.util
import os
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_cli_bundle.py"
SPEC = importlib.util.spec_from_file_location("build_cli_bundle", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@unittest.skipUnless(os.name == "posix", "release bundle link publication uses POSIX symlinks")
class CliBundleTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="mforge-cli-bundle-test-")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.native = self.root / "native"
        self.media = self.root / "media"
        self.destination = self.root / "target/cli-bundle"
        self.native.write_bytes(b"native v1")
        self.media.write_bytes(b"media v1")
        for executable in (self.native, self.media):
            executable.chmod(0o755)

    def test_complete_bundle_replaces_generated_pointer_without_removing_old_pair(self):
        MODULE.publish(self.native, self.media, self.destination)
        previous = self.destination.resolve()
        self.assertEqual((previous / "mforge").read_bytes(), b"native v1")
        self.assertEqual((previous / "mforge-media").read_bytes(), b"media v1")

        self.native.write_bytes(b"native v2")
        self.media.write_bytes(b"media v2")
        MODULE.publish(self.native, self.media, self.destination)
        self.assertNotEqual(self.destination.resolve(), previous)
        self.assertEqual((self.destination / "mforge").read_bytes(), b"native v2")
        self.assertEqual((self.destination / "mforge-media").read_bytes(), b"media v2")
        self.assertEqual((previous / "mforge").read_bytes(), b"native v1")
        self.assertEqual((previous / "mforge-media").read_bytes(), b"media v1")

    def test_unmanaged_destination_is_preserved(self):
        elsewhere = self.root / "external"
        elsewhere.mkdir()
        self.destination.parent.mkdir()
        self.destination.symlink_to(elsewhere)
        with self.assertRaises(FileExistsError):
            MODULE.publish(self.native, self.media, self.destination)
        self.assertEqual(self.destination.resolve(), elsewhere.resolve())
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_failed_copy_keeps_previous_pair_published(self):
        MODULE.publish(self.native, self.media, self.destination)
        previous = self.destination.resolve()
        self.media.unlink()
        self.native.write_bytes(b"unpaired native")
        with self.assertRaises(FileNotFoundError):
            MODULE.publish(self.native, self.media, self.destination)
        self.assertEqual(self.destination.resolve(), previous)
        self.assertEqual((self.destination / "mforge").read_bytes(), b"native v1")
        self.assertEqual((self.destination / "mforge-media").read_bytes(), b"media v1")


if __name__ == "__main__":
    unittest.main()
