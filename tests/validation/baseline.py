"""Review a candidate or activate it after interactive owner confirmation."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from cases import digest
from compare import compare

STORE = Path(__file__).resolve().parent / "reference"


def version_path(name):
    if not re.fullmatch(r"v[1-9][0-9]*", name):
        raise ValueError("Expected a version such as v2")
    path = STORE / name
    if path.is_symlink():
        raise ValueError("Version directories cannot be symlinks")
    return path


def current():
    path = version_path((STORE / "CURRENT").read_text().strip())
    stamp = digest(path / "manifest.json")
    history = (STORE / "CHANGELOG.md").read_text()
    entries = re.findall(r"^## (v[0-9]+)$", history, re.MULTILINE)
    if (not entries or entries[-1] != path.name or
            not history.rstrip().endswith(f"Manifest SHA-256 `{stamp}`")):
        raise ValueError("CURRENT disagrees with the last approved manifest")
    return path


def read_manifest(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if not manifest["cases"] or manifest["cases"].keys() != manifest["checksums"].keys():
        raise ValueError(f"Incomplete reference {path}")
    for key, expected in manifest["checksums"].items():
        if not re.fullmatch(r"[BP][0-9]+", key) or digest(path / f"{key}.npz") != expected:
            raise ValueError(f"Invalid reference file {path}/{key}")
    return manifest


def record_target(arg):
    path = version_path(arg.name)
    if arg != Path(arg.name) and arg.absolute() != path:
        raise ValueError("Record inside reference/ using a name such as v2")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    if int(path.name[1:]) <= int(current().name[1:]):
        raise ValueError("Use a higher version number")
    return path


def review(candidate):
    old = current()
    before, after = read_manifest(old), read_manifest(candidate)
    parent = digest(old / "manifest.json")
    stamp = digest(candidate / "manifest.json")
    if int(candidate.name[1:]) <= int(old.name[1:]):
        raise ValueError("Only newer candidates can be promoted")
    if after.get("parent") != dict(version=old.name, sha256=parent):
        raise ValueError("Stale candidate. Record against CURRENT.")
    if before["inputs"] != after["inputs"]:
        raise ValueError("Input catalogs changed. Restore the fixed inputs.")
    print(f"{old.name} -> {candidate.name}   SHA-256 {stamp}")
    changes = {}
    for key in sorted(before["cases"].keys() | after["cases"].keys()):
        if before["cases"].get(key) != after["cases"].get(key):
            changes[key] = "case added, removed or reconfigured"
            print(key, changes[key])
            continue
        with np.load(old / f"{key}.npz") as a, np.load(candidate / f"{key}.npz") as b:
            errors, peak = compare(dict(b), dict(a))
            print(key, f"scaled diff {peak:.5g}", *errors, sep="  ")
            if errors:
                changes[key] = errors
            for field in sorted(set(a.files) & set(b.files)):
                x, y = a[field], b[field]
                if x.shape != y.shape or np.array_equal(x, y):
                    continue
                delta = np.abs(y - x)
                mask = x != 0
                rel = delta[mask] / np.abs(x[mask])
                if rel.size:
                    print(f"  {field} relative max {rel.max():.5%}, mean {rel.mean():.5%}")
                if np.any(~mask):
                    print(f"  {field} at old zeros, max absolute {delta[~mask].max():.6g}")
                print("  absolute changes by bin", delta.tolist())
                relative = np.full(delta.shape, None, dtype=object)
                relative[mask] = rel * 100
                print("  relative changes (%) by bin", relative.tolist())
    print("Beyond tolerance or changed configuration:", ", ".join(changes) or "none")
    return old, parent, stamp, after, changes


def check_report(report, path, stamp, manifest):
    data = json.loads(report.read_text())
    rows = data["measurements"]
    if (data.get("mode") != "validate" or data["failures"] or
            data["reference"] != str(path) or data["reference_sha256"] != stamp or
            rows.keys() != manifest["cases"].keys() or
            any(r["errors"] or r["max_scaled_diff"] is None for r in rows.values()) or
            any(data["metadata"][k] != manifest[k] for k in ("inputs", "cases", "source"))):
        raise ValueError("Need a passing full --reference run for this candidate and source")


def replace(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=STORE, delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def promote(candidate, report, reason, evidence):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Promotion requires an interactive terminal")
    if any(not s.strip() or len(s.splitlines()) != 1 for s in (reason, evidence)):
        raise ValueError("Provide a one-line reason and independent validation evidence")
    old, parent, stamp, manifest, changes = review(candidate)
    check_report(report, candidate, stamp, manifest)
    print("Reason:", reason, "\nEvidence:", evidence)
    phrase = f"PROMOTE {old.name} TO {candidate.name} {stamp[:12]}"
    if input(f"Type '{phrase}' to change CURRENT: ") != phrase:
        raise ValueError("Cancelled. CURRENT unchanged.")
    with (STORE / ".promotion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (current() != old or digest(old / "manifest.json") != parent or
                digest(candidate / "manifest.json") != stamp):
            raise ValueError("Reference changed during review")
        read_manifest(old)
        read_manifest(candidate)
        check_report(report, candidate, stamp, manifest)
        history = STORE / "CHANGELOG.md"
        prev = history.read_text()
        entry = (f"\n## {candidate.name}\n\n{datetime.now(timezone.utc).isoformat()} "
                 f"from {old.name}, commit `{manifest['commit'] or 'unknown'}`\n\n"
                 f"Reason — {reason}\n\nEvidence — {evidence}\n\n"
                 f"Changed cases beyond tolerance or configuration — {', '.join(changes) or 'none'}\n\n"
                 f"Validation report SHA-256 `{digest(report)}`\n\nManifest SHA-256 `{stamp}`\n")
        replace(history, prev + entry)
        try:
            replace(STORE / "CURRENT", candidate.name + "\n")
        except BaseException:
            replace(history, prev)
            raise
    print("Active reference", candidate.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("review").add_argument("version")
    p = commands.add_parser("promote")
    p.add_argument("version")
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--reason", required=True)
    p.add_argument("--evidence", required=True)
    args = parser.parse_args()
    try:
        path = version_path(args.version)
        if args.command == "review":
            review(path)
        else:
            promote(path, args.report, args.reason, args.evidence)
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.exit(1, f"{error}\n")
