#!/usr/bin/env python3
"""Summarize one set of already paired benchmark observations."""

import argparse
import json
import math
from pathlib import Path
from statistics import median, median_high, median_low


def read_run(record, label):
    run = record.get(label)
    if not isinstance(run, dict) or not isinstance(run.get("build"), str) or not run["build"].strip():
        raise ValueError(f"Missing {label} build identifier")
    samples = run.get("samples")
    if not isinstance(samples, list) or len(samples) < 3 or any(
        type(sample) not in (int, float) or not math.isfinite(sample) or sample <= 0
        for sample in samples
    ):
        raise ValueError(f"Expected at least three positive finite {label} samples")
    return run["build"], samples


def finite_median(samples):
    result = median(samples)
    if math.isfinite(result):
        return result
    return median_low(samples) / 2 + median_high(samples) / 2


def summarize(record):
    """Summarize matched pairs without making a performance or parity verdict."""
    if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
        raise ValueError("Expected a version 1 measurement object")
    for key in ("candidate", "metric", "unit", "workload", "environment", "command"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing {key}")
    direction = record.get("better")
    if direction not in ("lower", "higher"):
        raise ValueError("Specify lower or higher")

    baseline, before = read_run(record, "before")
    candidate, after = read_run(record, "after")
    if len(before) != len(after) or baseline == candidate:
        raise ValueError("Use equal sample counts and distinct build identifiers")

    sign = 1 if direction == "higher" else -1
    improvements = [sign * (change - base) / base * 100 for base, change in zip(before, after)]
    if not all(math.isfinite(change) for change in improvements):
        raise ValueError("Percent changes must be finite")
    center = finite_median(improvements)
    return {
        "candidate": record["candidate"],
        "metric": record["metric"],
        "unit": record["unit"],
        "better": direction,
        "pairs": len(before),
        "evidence_scope": "rejection-pilot" if len(before) < 5 else "descriptive",
        "before_median": finite_median(before),
        "after_median": finite_median(after),
        "median_paired_improvement_pct": center,
        "paired_mad_pct_points": finite_median([abs(change - center) for change in improvements]),
        "improved_pairs": sum(change > 0 for change in improvements),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    try:
        record = json.loads(args.measurement.read_text(encoding="utf-8"))
        print(json.dumps(summarize(record), allow_nan=False))
    except (ValueError, OSError, OverflowError) as error:
        parser.exit(1, f"Invalid measurement: {error}\n")
