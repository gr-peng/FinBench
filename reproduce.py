"""Rebuild from local public snapshots and captured model replies; no network calls."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    steps = [
        ["build_data.py"],
        ["q4_data.py"],
        ["audit.py"],
        ["run.py", "rules"],
        ["run.py", "replay"],
        ["run.py", "replay", "--model", "gpt-4o"],
        ["score.py"],
        ["ablate.py"],
        ["sql_experiment.py", "score"],
        ["plot_results.py"],
        ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
    ]
    for step in steps:
        print(" ".join([sys.executable, *step]), flush=True)
        subprocess.run([sys.executable, *step], cwd=HERE, check=True)
    folders = ("data", "results")
    products = sorted(
        p
        for directory in folders
        for p in (HERE / directory).iterdir()
        if p.is_file() and p.name != "reproduction.json"
    )
    hashes = {
        str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in products
    }
    manifest = {"python": sys.version.split()[0], "offline_steps": steps, "sha256": hashes}
    (HERE / "results" / "reproduction.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
