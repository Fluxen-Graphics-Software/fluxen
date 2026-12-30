"""Check Fluxen's IDEF map and trace changed paths to affected callers."""

import argparse
from graphlib import CycleError, TopologicalSorter
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CHECKER = "scripts/architecture_map.py"
QUICK = "systems/cli/quick-commands.json"
PROGRESS = "systems/cli/progress-phases.json"


def _fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in value:
        raise ValueError(f"Expected repository-relative path: {value!r}")
    return path.as_posix()


def _source(root, path):
    source = (root / _path(path)).resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError(f"Missing or external file: {path}")
    return source


def load_records(root=ROOT):
    """Read index.json and every map record using paths relative to idef/."""
    root = Path(root).resolve()
    directory = root / "idef"
    records = {}
    for path in sorted(directory.rglob("*.json")):
        name = path.relative_to(directory).as_posix()
        source = _source(root, f"idef/{name}")
        try:
            records[name] = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_fields)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    if "index.json" not in records:
        raise ValueError("Missing idef/index.json")
    return records


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    _require(isinstance(value, str) and value.strip(), f"Expected nonempty text: {value!r}")


def _list(values, required=False):
    _require(isinstance(values, list) and (values or not required), "Expected list")
    return values


def _shape(record, fields):
    _require(isinstance(record, dict) and record.keys() == set(fields.split()),
             f"Expected fields {fields}, got {record!r}")


def _anchor(root, evidence):
    _shape(evidence, "source symbol")
    path = _source(root, evidence["source"])
    symbol = evidence["symbol"]
    _require(re.fullmatch(r"[a-zA-Z_]\w*", symbol), f"Invalid symbol: {symbol}")
    declaration = rf"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+|async\s+)?(?:fn|struct|trait|enum|mod)\s+{symbol}\b"
    _require(re.search(declaration, path.read_text(encoding="utf-8")), f"{path}: missing {symbol}")


def _link(records, target, kind=None):
    _require(target in records and target != "index.json", f"Missing record: {target}")
    if kind:
        _require(records[target]["kind"] == kind, f"{target}: expected {kind}")
    return target


def _step(root, records, step):
    _text(step["action"])
    if "process" in step:
        _shape(step, "action process")
        return [_link(records, step["process"], "process")]
    owner = _link(records, step["system"], "system")
    if "contract" not in step:
        _shape(step, "action system evidence")
        _anchor(root, step["evidence"])
        return [owner]
    _shape(step, "action system contract message")
    contract = _link(records, step["contract"], "contract")
    _require(contract in records[owner]["contracts"], f"{owner} does not own {contract}")
    _require(step["message"] in records[contract]["routes"], f"{contract}: unknown message in routes")
    return [owner, contract]


def _links(root, records, name, record):
    kind = record["kind"]
    if kind == "contract":
        _shape(record, "kind source entrypoint check routes unknown controls")
        _anchor(root, {"source": record["source"], "symbol": record["entrypoint"]})
        _source(root, record["check"])
        for path in _list(record["controls"]):
            _source(root, path)
        return []
    _text(record["name"])
    _text(record["scope"])
    if kind == "system":
        _shape(record, "kind name scope evidence subsystems contracts")
        _anchor(root, record["evidence"])
        return [_link(records, link, target_kind)
                for field, target_kind in (("subsystems", "system"), ("contracts", "contract"))
                for link in _list(record[field])]
    _require(kind == "process", f"{name}: unknown kind {kind}")
    fields = "kind name scope inputs controls outputs steps checks"
    if "watch" in record:
        fields += " watch"
        for path in _list(record["watch"], required=True):
            directory = (root / _path(path)).resolve()
            _require(directory.is_relative_to(root) and directory.is_dir(), f"Invalid watch path: {path}")
    _shape(record, fields)
    for field in ("inputs", "outputs"):
        for value in _list(record[field], required=True):
            _text(value)
    for path in _list(record["controls"], required=True):
        _source(root, path)
    for check in _list(record["checks"], required=True):
        _anchor(root, check)
    return [link for step in _list(record["steps"], required=True)
            for link in _step(root, records, step)]


def _acyclic(graph):
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        raise ValueError("Decomposition cycle: " + " -> ".join(error.args[1])) from error


def _structure(root, records):
    index = records["index.json"]
    _shape(index, "system processes lookup")
    pending = [_link(records, index["system"], "system")]
    pending.extend(_link(records, path, "process") for path in _list(index["processes"], True))
    targets = set()
    for entry in _list(index["lookup"]):
        _shape(entry, "when record")
        _text(entry["when"])
        target = _link(records, entry["record"])
        _require(target not in targets, f"Duplicate lookup: {target}")
        targets.add(target)
    pending.extend(targets)
    visited = {"index.json"}
    graph = {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        record = records[name]
        try:
            links = _links(root, records, name, record)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{name}: {error}") from error
        pending.extend(links)
        graph[name] = [link for link in links if records[link]["kind"] == record["kind"]]
    _require(visited == set(records), f"Unindexed records: {sorted(set(records) - visited)}")
    _acyclic(graph)
    owners = [link for name in visited - {"index.json"} for link in records[name].get("contracts", [])]
    contracts = {name for name in visited - {"index.json"} if records[name]["kind"] == "contract"}
    _require(set(owners) == contracts and len(owners) == len(contracts),
             "Every contract needs exactly one owning system")


def _block(source, header):
    matches = re.findall(rf"(?ms)^{header}\s*\{{(.*?)^\}}", source)
    _require(len(matches) == 1, f"Unsupported dispatcher shape: {header}")
    return matches[0]


def _arms(body, pattern):
    routes = {}
    while body.strip():
        arm = re.match(pattern, body)
        _require(arm, "Unsupported route shape")
        name, effect = arm.groups()
        _require(name not in routes, f"Repeated route: {name}")
        routes[name] = effect
        body = body[arm.end():]
    return routes


def quick_routes(source):
    """Verify the quick-command token guard, parsed variant, payload and fallback."""
    guard = _block(source, r"pub\(crate\) fn matches\(arguments: &\[OsString\]\) -> bool")
    tokens = re.fullmatch(
        r'\s*matches!\(\s*arguments\.get\(1\)\.and_then\(\|argument\| argument\.to_str\(\)\),'
        r'\s*Some\(("[a-z]+"(?:\s*\|\s*"[a-z]+")*)\)\s*\)\s*', guard)
    _require(tokens, "Unsupported quick-command guard")
    names = re.findall(r'"([a-z]+)"', tokens.group(1))
    dispatch = _block(source, r"pub\(crate\) fn run\(arguments: Vec<OsString>\) -> Result<\(\)>")
    match = re.fullmatch(
        r'\s*let arguments = if arguments\.get\(1\)\.and_then\(\|argument\| argument\.to_str\(\)\)'
        r'\s*== Some\("process"\) \{\s*normalize_graph_option_tokens\(arguments\)\s*\}'
        r'\s*else \{\s*arguments\s*\};\s*match Cli::parse_from\(arguments\)\.command \{'
        r'(.*?)\s*_ => unreachable!\("quick command dispatch checks the subcommand token"\),\s*\}\s*',
        dispatch, re.DOTALL)
    _require(match, "Unsupported quick-command dispatch or fallback")
    routes = _arms(match.group(1), r"\s*Command::(\w+)\(args\) => (\w+)\(args\),")
    _require(sorted(names) == sorted(name.lower() for name in routes), "Token and variant mismatch")
    for name, effect in routes.items():
        _require(name.lower() == effect and re.search(rf"(?m)^fn {effect}\(args: {name}Args\)", source),
                 f"Invalid handler for {name}")
    return routes


def progress_routes(source):
    """Compare every declared render phase with its first human-readable label."""
    phases = _block(source, r"pub\(crate\) enum RenderPhase")
    names = re.findall(r"(?m)^\s*(\w+),", phases)
    _require(re.fullmatch(r"(?:\s*(?:#\[default\]\s*)?\w+,)+\s*", phases),
             "Unsupported phase declaration")
    labels = _block(source, r"impl RenderPhase")
    match = re.fullmatch(r"\s*fn label\(self\) -> &'static str \{\s*match self \{(.*?)\}\s*\}\s*",
                         labels, re.DOTALL)
    _require(match, "Unsupported phase dispatcher")
    routes = _arms(match.group(1), r'\s*Self::(\w+) => "([^"]+)",')
    _require(sorted(names) == sorted(routes), "Phase and label mismatch")
    return routes


def _contracts(root, records):
    checks = {
        QUICK: ("crates/cli/quick_commands.rs", "run", "unreachable", quick_routes),
        PROGRESS: ("crates/cli/headless_progress.rs", "label", "exhaustive", progress_routes),
    }
    names = {path for path, record in records.items() if record.get("kind") == "contract"}
    _require(names == checks.keys(), "Contract records and registered checks differ")
    for path, (source, symbol, fallback, check) in checks.items():
        record = records[path]
        _require((record["source"], record["entrypoint"], record["check"]) == (source, symbol, CHECKER),
                 f"{path}: incorrect dispatcher or checker")
        _require(record["unknown"] == fallback, f"{path}: incorrect unknown behavior")
        _require(record["routes"] == check(_source(root, source).read_text(encoding="utf-8")),
                 f"{path}: routes differ from dispatcher")


def validate(records, root=ROOT):
    """Reject malformed, disconnected or stale records and unsupported dispatcher shapes."""
    root = Path(root).resolve()
    try:
        _structure(root, records)
        _contracts(root, records)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed architecture map: {error}") from error


def _evidence_paths(record):
    paths = set(record.get("controls", []))
    paths.update(record[field] for field in ("source", "check") if field in record)
    if "evidence" in record:
        paths.add(record["evidence"]["source"])
    for evidence in (*record.get("steps", []), *record.get("checks", [])):
        paths.update(_evidence_paths(evidence))
    return paths


def _affected(records, changed):
    paths = {_path(path) for path in changed}
    if paths & {"idef/index.json", CHECKER, "Cargo.toml"}:
        return set(records)
    affected = {name for name, record in records.items()
                if f"idef/{name}" in paths or _evidence_paths(record) & paths}
    for name, record in records.items():
        prefixes = tuple(_path(path) + "/" for path in record.get("watch", []))
        if prefixes and any(path.startswith(prefixes) for path in paths):
            affected.add(name)
    return affected


def affected_contracts(records, changed):
    """Return sorted contract paths affected by repository-relative changes."""
    return sorted(path for path in _affected(records, changed)
                  if records.get(path, {}).get("kind") == "contract")


def affected_processes(records, changed):
    """Return sorted affected processes and transitive callers, including deleted sources."""
    affected = _affected(records, changed)
    processes = {path: {step[key] for step in record["steps"]
                        for key in ("system", "contract", "process") if key in step}
                 for path, record in records.items() if record.get("kind") == "process"}
    while True:
        callers = {path for path, links in processes.items() if links & affected}
        if callers <= affected:
            return sorted(affected.intersection(processes))
        affected.update(callers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed", action="append", default=[], metavar="PATH")
    args = parser.parse_args()
    try:
        records = load_records()
        for path in affected_processes(records, args.changed):
            print(f"Affected process: {path}")
        validate(records)
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(f"Architecture map: {error}", file=sys.stderr)
        return 1
    print(f"Architecture map: {len(records) - 1} records checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
