"""Offline contracts for deterministic review hints."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/review_lint.py"


class ReviewLintTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def source(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return name

    def lint(self, *args, stdin="", status=1):
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *args], cwd=self.root, input=stdin,
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, status, result.stderr + result.stdout)
        return result.stdout.splitlines()

    def test_sorted_unique_findings_from_files_and_stdin(self):
        first = self.source("a file.rs", "let x = result.unwrap();\n")
        last = self.source("z.rs", "let x = 1;\nstd::mem::forget(x);\n")
        lines = self.lint(last, "--files-from=-", stdin=f"{first}\n{last}\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith(f"{first}:1 ERR-1 "))
        self.assertTrue(lines[1].startswith(f"{last}:2 LCY-1 "))
        self.assertEqual(lines, self.lint(first, last))

    def test_ignores_nested_comments_and_multiline_literals(self):
        name = self.source("case.rs", r'''
/// panic!()
/* unsafe { /* debug_assert!(f()); */ } */
let label = r##"x.unwrap()
"#![allow(warnings)]"##;
let text = "hello
x.unwrap()";
let c = '/';
fn borrow<'a>(s: &'a str) -> &'a str { s }
let url = "https://example.test/"; result.unwrap();
''')
        lines = self.lint(name)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(f"{name}:10 ERR-1 "))

    def test_context_is_local_to_the_operation(self):
        name = self.source("session.rs", """
// SAFETY: the owner holds a unique borrow.
unsafe { access() }
unsafe { read() }
let guard = state.lock()?;
work().await;
drop(guard);
work().await;
debug_assert!(stream.advance());
""")
        lines = self.lint(name)
        self.assertEqual([line.split()[1] for line in lines], ["FFI-1", "THR-1", "LCY-2"])

    def test_framework_opt_in_and_documented_contract(self):
        name = self.source("api.rs", """
pub struct Missing;
pub unsafe fn read(ptr: *const u8) {}
/// Read one byte.
/// # Safety
/// The pointer must be valid.
pub unsafe fn checked(ptr: *const u8) {}
""")
        self.assertEqual(self.lint(name, status=0), [])
        lines = self.lint("--framework", name)
        self.assertEqual([line.split()[1] for line in lines], ["API-1", "API-1", "FFI-2"])

    def test_neutral_and_application_boundaries(self):
        neutral = self.source("crates/fx/effect.rs", "use wgpu::Queue;\nqueue.submit(work);\n")
        consumer = self.source("examples/demo.rs", "use fluxen_gpu::Pass;\n")
        facade = self.source("crates/fluxen/lib.rs", "pub use fluxen_gpu::Pass;\n")
        lines = self.lint(consumer, facade, neutral)
        self.assertEqual([line.split()[1] for line in lines], ["DEP-1", "MDL-1", "DEP-2"])

    def test_shader_binding_and_guard_checks(self):
        shader = self.source("pass.wgsl", """
@binding(1) @group(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
fn main() { textureStore(dst, id, value); }
""")
        metal = self.source("pass.metal", "threadgroup_barrier(mem_flags::mem_none);\n")
        lines = self.lint(shader, metal)
        self.assertEqual([line.split()[1] for line in lines], ["THR-2", "MDL-2", "MDL-3"])

    def test_patterns_and_context_in_one_file(self):
        name = self.source("worker.rs", """
let _ = writer.flush();
let bytes = std::fs::read(path)?;
let first = map.keys().next();
let handle = tokio::spawn(job);
let size = width * height;
let _ = size as u32;
for frame in frames {
    let pattern = Regex::new(expr)?;
}
let pattern = Regex::new(expr)?;
""")
        lines = self.lint(name)
        self.assertEqual([line.split()[1] for line in lines],
                         ["ERR-8", "ERR-9", "PRF-1", "THR-3", "VAL-3", "VAL-1", "PRF-2"])

    def test_invalid_or_empty_input_fails_without_partial_output(self):
        name = self.source("case.rs", "value.unwrap();")
        self.source("notes.md", "text")
        (self.root / "bad.rs").write_bytes(b"\xff")
        for args in [(), ("--files-from=-",), (name, "absent.rs"), ("notes.md",),
                     ("bad.rs",), ("--unknown", name)]:
            with self.subTest(args=args):
                self.assertEqual(self.lint(*args, status=2), [])

    def test_working_copy_handles_spaces_deletions_and_empty_scope(self):
        sys.path.insert(0, str(SCRIPT.parent))
        self.addCleanup(sys.path.remove, str(SCRIPT.parent))
        from review_lint import changed_sources

        changes = b"M a file.rs\0? new.metal\0! absent.rs\0R removed.wgsl\0A notes.md\0"
        self.assertEqual(changed_sources(changes), {"a file.rs", "new.metal"})
        self.assertEqual(changed_sources(b"M README.md\0"), set())
        with self.assertRaises(ValueError):
            changed_sources(b"unknown")
