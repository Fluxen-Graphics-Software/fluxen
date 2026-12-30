#!/usr/bin/env python3
"""Read-only review hints for explicit Rust, WGSL and Metal files.

Print FILE:LINE RULE MESSAGE. Exit 0 for no hints, 1 for hints, 2 for input errors.
These lexical checks identify investigation sites for independent reviewers.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

from select_affected_checks import parse_status


SOURCE_SUFFIXES = {".rs", ".wgsl", ".metal"}


def rules(entries):
    return [(key, re.compile(pattern), message) for key, pattern, message in entries]


RUST = rules([
    ("ERR-1", r"\.unwrap\s*\(", "Trace failure paths before unwrapping."),
    ("ERR-2", r"\.expect\s*\(", "Verify the invariant or propagate a typed error."),
    ("ERR-3", r"\bpanic!\s*\(", "Check whether caller input can reach this panic."),
    ("ERR-4", r"\b(?:todo|unimplemented)!", "Check reachability on supported configurations."),
    ("ERR-5", r"\bunreachable!", "Prove the branch is unreachable for imported data."),
    ("ERR-6", r"\.ok\s*\(\s*\)", "Check for loss of the original error."),
    ("ERR-7", r"\.flatten\s*\(\s*\)", "Check whether flattening discards failed records."),
    ("ERR-8", r"\blet\s+_\s*=.*\.(?:write|write_all|flush|sync_all|finish|close|join)\s*\(",
     "Check for a discarded completion error."),
    ("ERR-9", r"\b(?:fs::read(?:_to_string)?|read_to_(?:end|string))\s*\(",
     "Verify a bound on imported bytes."),
    ("ERR-10", r"\.write\s*\([^;]*\)\s*\?\s*;", "Check for a short write."),
    ("ERR-11", r"\b(?:assert|assert_eq|assert_ne)!", "Check whether invalid input should return an error."),
    ("ERR-12", r"\bBox\s*<\s*dyn\s+(?:[\w:]+::)?Error\b", "Check whether callers need typed errors."),
    ("LCY-1", r"\b(?:mem::forget|Box::leak|ManuallyDrop::new)\s*\(", "Trace release on every exit."),
    ("LCY-2", r"\bdebug_assert(?:_eq|_ne)?!\s*\([^;]*(?:\w+\s*\(|\+=|-=)",
     "Check for a required side effect in a debug assertion."),
    ("LCY-3", r"\b(?:Box|Arc|Rc|CString)::into_raw\s*\(", "Identify the matching owner and release."),
    ("LCY-4", r"\b(?:Box|Arc|Rc|CString)::from_raw\s*\(", "Verify provenance and unique reclamation."),
    ("LCY-5", r"\b(?:Vec|HashMap|VecDeque)::with_capacity\s*\(", "Verify allocation limits and overflow."),
    ("LCY-6", r"\b(?:static\s+mut|thread_local!)", "Review lifetime, isolation and teardown."),
    ("LCY-7", r"\b(?:mem::zeroed|MaybeUninit::uninit|assume_init)\s*\(",
     "Prove initialization and validity before access."),
    ("LCY-8", r"\.set_len\s*\(", "Verify initialized elements and capacity."),
    ("LCY-9", r"\b(?:Arc|Rc)::new_cyclic\s*\(", "Check strong cycles and teardown."),
    ("LCY-10", r"\b(?:mpsc|crossbeam_channel|flume)::(?:unbounded|channel)\s*\(",
     "Bound outstanding items or justify backpressure."),
    ("FFI-3", r"\b(?:slice::from_raw_parts(?:_mut)?|CStr::from_ptr)\s*\(",
     "Trace pointer, alignment, length, aliasing and lifetime."),
    ("FFI-4", r"\b(?:mem::transmute|transmute_copy)\b", "Verify layout and validity on both sides."),
    ("FFI-5", r"\bunsafe\s+impl(?:\s*<[^>]*>)?\s+(?:Send|Sync)\b",
     "Prove thread and device ownership invariants."),
    ("FFI-6", r"\b(?:get_unchecked(?:_mut)?|unwrap_unchecked)\s*\(",
     "Prove preconditions for each path."),
    ("FFI-7", r"\b(?:read_unaligned|write_unaligned|copy_nonoverlapping)\s*\(",
     "Verify byte ranges, alignment and overlap."),
    ("FFI-8", r"\b(?:as\s+\*(?:const|mut)\b|\.cast::<)", "Check pointer provenance and target layout."),
    ("THR-3", r"\b(?:thread|tokio|rayon|task)::spawn\s*\(", "Trace cancellation, join and error delivery."),
    ("THR-4", r"\bOrdering::Relaxed\b", "Check whether a memory ordering guarantee is needed."),
    ("THR-5", r"\b(?:thread::park|Condvar::wait|\.wait)\s*\(", "Check wakeup, predicate and timeout paths."),
    ("THR-6", r"\b(?:block_on|block_in_place)\s*\(", "Check executor reentry and blocking progress."),
    ("THR-7", r"\.(?:try_lock|try_read|try_write)\s*\(", "Distinguish contention from failure."),
    ("TMO-1", r"\bthread::sleep\s*\(", "Check whether progress depends on timing."),
    ("TMO-2", r"\bDuration::from_secs_f(?:32|64)\s*\(", "Validate finite, nonnegative duration and range."),
    ("PRF-1", r"\.(?:keys|values|iter)\s*\(\s*\)\s*\.next\s*\(",
     "Verify deterministic selection and tie breaking."),
    ("PRF-3", r"\.(?:clone|to_owned|to_vec)\s*\(\s*\)", "Inspect payload size and repeated copies."),
    ("PRF-4", r"\.collect\s*::\s*<\s*Vec\b", "Check whether the collection is bounded or consumable as a stream."),
    ("PRF-5", r"\.sort_unstable(?:_by(?:_key)?)?\s*\(", "Check ties and frame ordering."),
    ("PRF-6", r"\.remove\s*\(\s*0\s*\)", "Check repeated front removal cost."),
    ("PRF-7", r"\.nth\s*\(", "Check repeated traversal and iterator consumption."),
    ("PRF-8", r"\.drain\s*\(", "Verify invalidation and cleanup on early exit."),
    ("PRF-9", r"\b(?:HashMap|HashSet)::(?:new|default)\s*\(", "Check iteration order in observable output."),
    ("PRF-10", r"\b(?:println|eprintln|dbg)!", "Check hot paths and diagnostic data exposure."),
    ("VAL-1", r"\bas\s+(?:u8|u16|u32|usize|i8|i16|i32|isize)\b",
     "Check narrowing, signedness and non-finite inputs."),
    ("VAL-2", r"\b(?:wrapping|saturating)_(?:add|sub|mul)\s*\(", "Verify boundary policy for sizes and offsets."),
    ("VAL-3", r"\b(?:width|height|depth|stride|pitch|count|length|len)\s*\*",
     "Check overflow before indexing or allocation."),
    ("VAL-4", r"\b(?:f32|f64)::EPSILON\b", "Verify an operation-specific tolerance and units."),
    ("VAL-5", r"\b(?:partial_cmp|total_cmp)\s*\(", "Check NaN, signed zero and tie policy."),
    ("VAL-6", r"\b(?:to_ne_bytes|from_ne_bytes)\s*\(", "Check byte order for persistent formats."),
    ("VAL-7", r"\b(?:div_ceil|next_multiple_of|next_power_of_two)\s*\(",
     "Check zero divisors and rounding overflow."),
    ("CND-1", r"#\s*!?\s*\[\s*(?:allow|expect)\s*\(", "Check the scope and reason for lint suppression."),
    ("CND-2", r"#\s*\[\s*ignore\b", "Verify the skip condition and required-resource coverage."),
    ("CND-3", r"\bcfg!\s*\(", "Check compilation and behavior of both branches."),
    ("CND-4", r"\b(?:option_env|env)!\s*\(", "Check the build input and packaged fallback."),
    ("API-2", r"\bpub\s+fn\s+get_\w+", "Check accessor naming against the facade."),
    ("API-3", r"\bpub\s+static\s+mut\b", "Review mutable global state in the public contract."),
    ("API-4", r"\bpub\s+use\s+[\w:]+::\*", "Check unintended exports and namespace collisions."),
    ("API-5", r"\bpub\s+fn\s+\w+\s*\([^)]*:\s*bool\b", "Check whether named options clarify the call."),
    ("API-6", r"\bpub\s+fn\s+\w+\s*\([^)]*\)\s*->\s*impl\s+Iterator\b",
     "Check lifetime, ordering and evaluation guarantees."),
    ("DEP-3", r"\b(?:std::mem::uninitialized|std::error::Error::description|std::env::home_dir)\b",
     "Verify deprecated API use and supported replacements."),
    ("DEP-4", r"\bstd::sync::ONCE_INIT\b", "Check initialization and failure recovery."),
    ("MDL-4", r"\b(?:TextureId|BufferId|PassId|ViewId)\s*\(", "Verify the logical ID belongs to this graph."),
    ("MDL-5", r"\b(?:import_history_texture|history_textures)\b", "Trace read-only history and reset semantics."),
    ("MDL-6", r"\b(?:cache_key|cache_insert|insert_cached)\s*\(", "Review invalidation and backend capabilities."),
    ("MDL-7", r"\b(?:map_async|unmap|readback)\s*\(", "Trace submission completion and buffer reuse."),
])

FRAMEWORK = rules([
    ("API-7", r"\bpub\s+(?:async\s+)?fn\s+\w+\s*\([^)]*(?:wgpu|ort|ffmpeg_next)::",
     "Check for backend types in the public signature."),
    ("API-8", r"\bpub\s+(?:struct|enum|trait|fn|type)\s+\w+.*\bfluxen_\w+::",
     "Verify reachability through the public facade."),
    ("API-9", r"\bpub\s+enum\s+\w+", "Check exhaustiveness, defaults and migration impact."),
    ("API-10", r"\bpub\s+fn\s+\w+\s*\([^)]*\)\s*->\s*Result\b", "Check documented error variants."),
    ("FFI-9", r"\b(?:extern\s+(?:fn|\{)|no_mangle\b|export_name\b)", "Check symbol visibility, ABI and unwind policy."),
    ("FFI-10", r"#\s*\[\s*repr\s*\(", "Verify layout and padding against native consumers."),
    ("CND-5", r"#\s*\[\s*cfg\s*\(", "Check feature parity across exports, examples and docs."),
])

SHADER = rules([
    ("THR-2", r"\b(?:threadgroup_barrier|workgroupBarrier|storageBarrier)\s*\(",
     "Check uniform participation and memory visibility."),
    ("THR-8", r"\batomic\w*\s*\(", "Check contention, overflow and execution order."),
    ("VAL-8", r"\b(?:bitcast|as_type)\s*<", "Match packed parameters to host layout."),
    ("VAL-9", r"\b(?:f16|half[234]?)\b", "Verify precision and device feature support."),
    ("MDL-8", r"\b(?:textureSample|sample)\s*\(", "Check filtering, coordinates and border policy."),
    ("MDL-9", r"\b(?:discard|return)\b.*\b(?:threadgroup_barrier|workgroupBarrier)\b",
     "Check early exits before synchronization."),
])

TOKENS = re.compile(
    r'//[^\n]*|/\*|(?P<raw>r(?P<hash>#{0,255})"[\s\S]*?"(?P=hash))'
    r'|"(?:\\[\s\S]|[^"\\])*"|\'(?:\\.|[^\'\\\n])\''
)


def code_lines(source):
    """Mask comments and literals while preserving line positions and scope braces."""
    pieces = []
    end = 0
    while True:
        token = TOKENS.search(source, end)
        if token is None:
            break
        pieces.append(source[end:token.start()])
        end = token.end()
        if token.group() == "/*":
            depth = 1
            while depth and end < len(source):
                if source.startswith("/*", end):
                    depth += 1
                    end += 2
                elif source.startswith("*/", end):
                    depth -= 1
                    end += 2
                else:
                    end += 1
        pieces.append(re.sub(r"[^\n]", " ", source[token.start():end]))
    pieces.append(source[end:])
    return "".join(pieces).split("\n")


def rust_context(path, lines, source, framework):
    parts = Path(path).parts
    crate = next((name for parent, name in zip(parts, parts[1:]) if parent == "crates"), None)
    neutral = crate in {"algorithms", "core", "gpu", "fx", "science"}
    consumer = crate == "cli" or (crate == "fluxen" and "tests" in parts)
    consumer |= crate is None and any(part in {"examples", "benchmarks", "tests"} for part in parts)
    effect = crate == "fx"
    guards = {}
    loops = set()
    depth = 0
    docs = []
    for index, line in enumerate(lines):
        raw = source[index].strip()
        if raw.startswith("///"):
            docs.append(raw)
            continue
        if not line.strip() or line.lstrip().startswith("#["):
            continue
        if neutral and re.search(r"\b(?:wgpu|fluxen_wgpu|fluxen_metal|ffmpeg_next|ort)::", line):
            yield index, "DEP-1", "Check backend dependency in a neutral crate."
        if consumer and re.search(r"\bfluxen_\w+::", line):
            yield index, "DEP-2", "Use application imports through fluxen."
        if effect and re.search(r"\.submit\s*\(", line):
            yield index, "MDL-1", "Effects declare work for the executor."
        if re.search(r"\bunsafe\s*\{", line):
            previous = source[index - 1].strip() if index else ""
            if not previous.startswith("// SAFETY:") and "// SAFETY:" not in raw:
                yield index, "FFI-1", "Check for a local safety justification."
        if framework and re.search(r"^\s*pub\s+(?:unsafe\s+)?(?:fn|struct|trait|enum|type|const|mod)\b", line):
            if not docs:
                yield index, "API-1", "Check public contract documentation."
            if re.search(r"\bunsafe\s+fn\b", line) and not any("# Safety" in doc for doc in docs):
                yield index, "FFI-2", "Document caller obligations in a Safety section."
        docs.clear()
        if re.search(r"\b(?:for|while|loop)\b.*\{", line):
            loops.add(depth + 1)
        if loops and re.search(r"\bRegex(?:Set)?::new\s*\(", line):
            yield index, "PRF-2", "Check repeated pattern compilation."
        if loops and re.search(r"\.(?:push|push_back|insert|extend)\s*\(", line):
            yield index, "LCY-11", "Verify growth limit and eviction."
        guard = re.search(r"\blet\s+(?:mut\s+)?(\w+)\s*=.*\.(?:lock|read|write)\s*\(\s*\)", line)
        if guard:
            guards[guard[1]] = depth
        for name in re.findall(r"\bdrop\s*\(\s*(\w+)\s*\)", line):
            guards.pop(name, None)
        if guards and re.search(r"\.await\b", line):
            yield index, "THR-1", "Check whether a guard survives suspension."
        depth += line.count("{") - line.count("}")
        if "}" in line:
            guards = {name: scope for name, scope in guards.items() if scope <= depth}
            loops = {scope for scope in loops if scope <= depth}


def shader_context(lines):
    bindings = set()
    guarded = False
    for index, line in enumerate(lines):
        if re.search(r"\bfn\s+\w+|\bkernel\s+", line):
            guarded = False
        group = re.search(r"@group\s*\(\s*(\d+)\s*\)", line)
        binding = re.search(r"@binding\s*\(\s*(\d+)\s*\)", line)
        if group and binding:
            key = (int(group[1]), int(binding[1]))
            if key in bindings:
                yield index, "MDL-2", "Check duplicate shader binding."
            bindings.add(key)
        if re.search(r"\bif\b.*(?:>=|<=|>|<)", line):
            guarded = True
        if not guarded and re.search(r"\btextureStore\s*\(|\.write\s*\(", line):
            yield index, "MDL-3", "Verify bounds for partial workgroups."


def scan_file(filepath, framework=False):
    """Return location, rule and message tuples for one supported UTF-8 source."""
    path = Path(filepath)
    if path.suffix not in SOURCE_SUFFIXES:
        raise ValueError(f"{path}: expected .rs, .wgsl or .metal")
    source = path.read_text(encoding="utf-8")
    lines = code_lines(source)
    rust = path.suffix == ".rs"
    active = RUST if rust else SHADER
    if rust and framework:
        active = active + FRAMEWORK
    hints = set()
    for index, line in enumerate(lines):
        for key, pattern, message in active:
            if pattern.search(line):
                hints.add((index, key, message))
    context = (rust_context(filepath, lines, source.split("\n"), framework)
               if rust else shader_context(lines))
    hints.update(context)
    return [(filepath, index + 1, key, message) for index, key, message in sorted(hints)]


def changed_sources(status):
    """Select present Rust and shader files from NUL-delimited Sapling status."""
    paths = parse_status(status)
    records = [record for record in status.split(b"\0") if record]
    return {path for record, path in zip(records, paths)
            if record[:1] in (b"M", b"A", b"?") and Path(path).suffix in SOURCE_SUFFIXES}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--framework", action="store_true", help="include public API and ABI checks")
    parser.add_argument("--files-from", choices=["-"], help="read one path per line from stdin")
    parser.add_argument("--working-copy", action="store_true", help="select changed sources at the checkout root")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    paths = set(args.files)
    if args.files_from:
        paths.update(line.rstrip("\r\n") for line in sys.stdin if line.strip())
    if args.working_copy and (paths or args.files_from):
        parser.error("--working-copy requires an implicit file selection")
    if not paths and not args.working_copy:
        parser.error("no input files specified")
    findings = []
    try:
        if args.working_copy:
            status = subprocess.run(
                ["sl", "status", "-0", "--root-relative"], check=True,
                stdout=subprocess.PIPE, timeout=30,
            )
            paths = changed_sources(status.stdout)
        for path in sorted(paths):
            findings.extend(scan_file(path, args.framework))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    if args.working_copy:
        print(f"Review lint: {len(paths)} changed source files, {len(findings)} hints", file=sys.stderr)
    for path, line, key, message in findings:
        print(f"{path}:{line} {key} {message}")
    return int(bool(findings))


if __name__ == "__main__":
    sys.exit(main())
