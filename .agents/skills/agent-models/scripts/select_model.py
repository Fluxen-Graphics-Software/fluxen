"""Resolve local role preferences against the active dispatcher's stable catalog."""

import argparse
import json
from pathlib import Path
import re
import tempfile


FAMILIES = {
    "plus": ("luna", "terra", "sol"),
    "pro": ("terra", "sol", "astra"),
    "unknown": ("terra", "sol"),
}
ALL_FAMILIES = FAMILIES["plus"] + ("astra",)
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")
PROFILES = {
    "evidence": ("luna low", "terra low"),
    "visual": ("terra high", "terra high"),
    "engineering": ("terra medium", "sol medium"),
    "scout": ("sol medium", "sol medium"),
    "judgment": ("sol high", "sol high"),
    "critical": ("sol high", "astra high"),
    "deep": ("sol high", "astra persistent"),
}
ROUTINE_EFFORTS = {
    "evidence": ("minimal", "low", "medium"),
    "engineering": ("medium",),
    "scout": ("medium",),
}


def preference(tier, profile):
    """Choose an intended family and mode, using only common families for unknown tiers."""
    plus, pro = PROFILES[profile]
    family, mode = (pro if tier == "pro" else plus).split()
    if family not in FAMILIES[tier]:
        family = FAMILIES[tier][0]
    return family, mode


def _latest_id(catalog, family):
    candidates = []
    for name, options in catalog.items():
        match = re.fullmatch(r"gpt-([0-9]+(?:\.[0-9]+)*)-" + family, name)
        if not match:
            continue
        if not isinstance(options, dict):
            raise ValueError(f"Invalid capabilities for {name}")
        if options.get("hidden") or options.get("preview"):
            continue
        version = tuple(int(part) for part in match[1].split("."))
        candidates.append((version, name))
    return max(candidates)[1] if candidates else None


def _latest(catalog, family):
    name = _latest_id(catalog, family)
    if name is None:
        return None
    options = catalog[name]
    if options.get("available") is False:
        return None
    if not isinstance(options.get("efforts"), list):
        raise ValueError(f"Invalid efforts for {name}")
    return name, options


def refresh_catalog(previous, current):
    """Apply a host snapshot while retaining the latest stable release seen per family."""
    catalog = dict(current)
    for family in ALL_FAMILIES:
        known = _latest_id(previous, family)
        if known is None:
            continue
        candidates = dict(current)
        candidates[known] = previous[known]
        if _latest_id(candidates, family) != known:
            continue
        observed = current.get(known)
        if observed is None or observed.get("hidden") or observed.get("preview"):
            catalog[known] = {"available": False}
    return catalog


def _read_catalog(path):
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or any(not isinstance(options, dict) for options in catalog.values()):
        raise ValueError(f"Expected a model catalog object in {path}")
    for name, options in catalog.items():
        for flag in ("available", "hidden", "preview", "persistent"):
            if flag in options and not isinstance(options[flag], bool):
                raise ValueError(f"Expected a boolean {flag} flag for {name}")
    return catalog


def _write_catalog(path, catalog):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def select(tier, profile, catalog):
    """Return a dispatch proposal, never a claim that a model actually ran."""
    family, target = preference(tier, profile)
    result = {"requested": f"{family} {target}", "model": None, "mode": None}
    allowed = FAMILIES[tier]
    position = allowed.index(family)
    order = sorted(allowed, key=lambda f: (abs(allowed.index(f) - position), -allowed.index(f)))
    releases = {candidate: _latest(catalog, candidate) for candidate in order}
    routine = ROUTINE_EFFORTS.get(profile)
    effort_sets = (routine, EFFORTS) if routine else (EFFORTS,)
    for efforts in effort_sets:
        for candidate, release in releases.items():
            if not release:
                continue
            name, options = release
            levels = [level for level in efforts if level in options["efforts"]]
            persistent = target == "persistent" and candidate == "astra" and options.get("persistent") is True
            if persistent:
                mode = "persistent"
            elif not levels:
                continue
            elif target == "persistent" and candidate == "astra":
                mode = levels[-1]
            else:
                desired = "high" if target == "persistent" else target
                mode = min(levels, key=lambda level: abs(EFFORTS.index(level) - EFFORTS.index(desired)))
            result.update(model=name, mode=mode, fallback=(candidate, mode) != (family, target))
            if routine and efforts == EFFORTS:
                result["reason"] = "No selectable in-tier model with routine effort"
            return result
    return dict(result, fallback=True, reason="No usable latest stable release in tier")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--roles", type=Path, help="Active pipeline's models.json")
    source.add_argument("--profile", choices=PROFILES, help="One additional specialist profile")
    parser.add_argument("--catalog", required=True, type=Path, help="Dispatcher catalog snapshot")
    parser.add_argument("--refresh", type=Path, help="Update the task catalog from a separate dispatcher snapshot")
    parser.add_argument("--inherited-model", help="Verify the exact effective model ID for one profile")
    parser.add_argument("--inherited-effort", choices=(*EFFORTS, "persistent"),
                        help="Also verify the host-reported effort for that inherited model")
    parser.add_argument("--tier", choices=FAMILIES, help="Use confirmed host tier, default unknown")
    args = parser.parse_args()
    try:
        roles = json.loads(args.roles.read_text()) if args.roles else {"specialist": args.profile}
        if not isinstance(roles, dict) or not roles:
            raise ValueError("Expected a nonempty role map")
        if args.inherited_model is not None and (not args.inherited_model.strip() or args.roles):
            raise ValueError("Verify a nonempty inherited model ID for one --profile at a time")
        if args.inherited_effort and args.inherited_model is None:
            raise ValueError("--inherited-effort requires --inherited-model")
        if args.refresh:
            if args.refresh.resolve() == args.catalog.resolve():
                raise ValueError("Refresh from a separate snapshot to preserve catalog history")
            previous = _read_catalog(args.catalog) if args.catalog.exists() else {}
            catalog = refresh_catalog(previous, _read_catalog(args.refresh))
            for family in ALL_FAMILIES:
                _latest(catalog, family)
            _write_catalog(args.catalog, catalog)
        else:
            catalog = _read_catalog(args.catalog)
        tier = args.tier or "unknown"
        choices = {role: select(tier, profile, catalog) for role, profile in roles.items()}
        if args.inherited_model is not None:
            choice = choices["specialist"]
            if args.inherited_model != choice["model"]:
                raise ValueError("Inherited model does not match the latest eligible model for this profile")
            if args.inherited_effort and args.inherited_effort != choice["mode"]:
                raise ValueError("Inherited effort does not match the selected mode")
        print(json.dumps({"tier": tier, "preferences": choices}, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Cannot resolve agent models: {error}\n")
