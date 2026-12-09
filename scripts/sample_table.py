from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

# Allow running directly via `python scripts\sample_table.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import author_stats, biggest_commit_stats, read_commits


def _force_remove(func, path, exc_info):
    """Clear read-only bits so shutil.rmtree can remove .git folders on Windows."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _overall_span_days(commits) -> float:
    if len(commits) < 2:
        return 0.0
    dates = [datetime.fromisoformat(c.date.replace("Z", "+00:00")) for c in commits]
    return round((max(dates) - min(dates)).total_seconds() / 86400, 1)


def analyze_bundle(bundle_path: Path) -> dict:
    temp_dir = tempfile.mkdtemp(prefix="sample_table_")
    repo_dir = Path(temp_dir) / bundle_path.stem
    try:
        subprocess.run(
            ["git", "clone", "--quiet", str(bundle_path), str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        commits = read_commits(str(repo_dir))
        stats = author_stats(commits)
        big = biggest_commit_stats(commits)
        return {
            "candidate": bundle_path.parent.parent.name,
            "repo": bundle_path.stem,
            "commits": len(commits),
            "authors": len(stats),
            "span_days": _overall_span_days(commits),
            "biggest_lines": big["biggest_lines"],
            "total_lines": big["total_lines_changed"],
            "biggest_share": big["biggest_share"],
        }
    finally:
        shutil.rmtree(temp_dir, onerror=_force_remove)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts\\sample_table.py <path-to-starter-kit-candidates>")
        sys.exit(1)

    candidates_root = Path(sys.argv[1])
    bundles = sorted(candidates_root.rglob("*.bundle"))
    if not bundles:
        print(f"No .bundle files found under {candidates_root}")
        sys.exit(1)

    rows = [analyze_bundle(b) for b in bundles]
    rows.sort(key=lambda r: (r["biggest_share"], r["repo"]))

    print("| Candidate | Repo | Commits | Authors | Span (days) | Biggest commit | Share |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['candidate']} | {r['repo']} | {r['commits']} | {r['authors']} | "
            f"{r['span_days']} | {r['biggest_lines']}/{r['total_lines']} | "
            f"{r['biggest_share'] * 100:.1f}% |"
        )


if __name__ == "__main__":
    main()