from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import re
import subprocess
import sys
from typing import Optional

@dataclass
class Commit:
    hash: str
    author_email: str
    date: str
    subject: str
    lines_changed: int
    files: list[str]


def _run_git(repo_path: str, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", repo_path, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout


def _new_path(raw_path: str) -> str:
    """Turn git --numstat -M rename paths into just the destination path."""
    if " => " not in raw_path:
        return raw_path
    if re.search(r"\{[^{}]* => [^{}]*\}", raw_path):
        cleaned = re.sub(r"\{[^{}]* => ([^{}]*)\}", r"\1", raw_path)
        return re.sub(r"/+", "/", cleaned).strip("/")
    return raw_path.split(" => ", 1)[1]


def read_commits(repo_path: str) -> list[Commit]:
    """Read git log with rename detection (-M) and changed line/file counts."""
    raw = _run_git(
        repo_path,
        "log",
        "-M",
        "--numstat",
        "--format=%x1e%H%x1f%ae%x1f%aI%x1f%s",
    )

    commits: list[Commit] = []
    for chunk in raw.split("\x1e"):
        chunk = chunk.strip("\r\n")
        if not chunk:
            continue

        lines = chunk.splitlines()
        header = lines[0].split("\x1f")
        if len(header) != 4:
            continue
        commit_hash, author_email, date_str, subject = header

        lines_changed = 0
        files: list[str] = []
        for stat_line in lines[1:]:
            if not stat_line.strip():
                continue
            parts = stat_line.split("\t", 2)
            if len(parts) < 3:
                continue
            added, deleted, filepath = parts
            if added.isdigit():
                lines_changed += int(added)
            if deleted.isdigit():
                lines_changed += int(deleted)
            files.append(_new_path(filepath))

        commits.append(
            Commit(
                hash=commit_hash,
                author_email=author_email.strip().lower(),
                date=date_str.strip(),
                subject=subject,
                lines_changed=lines_changed,
                files=sorted(files),
            )
        )

    return commits


def author_stats(commits: list[Commit]) -> dict[str, dict]:
    """Per-author commit count, first/last timestamp, and time span."""
    by_author: dict[str, list[Commit]] = defaultdict(list)
    for commit in commits:
        by_author[commit.author_email].append(commit)

    stats: dict[str, dict] = {}
    for email, author_commits in by_author.items():
        parsed = [
            (datetime.fromisoformat(c.date.replace("Z", "+00:00")), c.date)
            for c in author_commits
        ]
        first_dt, first_str = min(parsed, key=lambda item: item[0])
        last_dt, last_str = max(parsed, key=lambda item: item[0])
        span_seconds = int((last_dt - first_dt).total_seconds())

        stats[email] = {
            "count": len(author_commits),
            "first_date": first_str,
            "last_date": last_str,
            "span_minutes": round(span_seconds / 60, 1),
            "span_days": round(span_seconds / 86400, 1),
        }

    return dict(sorted(stats.items(), key=lambda kv: (-kv[1]["count"], kv[0])))


def biggest_commit_stats(commits: list[Commit]) -> dict:
    """Return the largest commit by lines_changed and its share of all changed lines."""
    if not commits:
        return {
            "total_lines_changed": 0,
            "biggest_hash": None,
            "biggest_subject": None,
            "biggest_author": None,
            "biggest_lines": 0,
            "biggest_share": 0.0,
        }

    total_lines = sum(c.lines_changed for c in commits)
    # Deterministic tie-break: most lines changed, then earliest commit (higher index in git log)
    biggest = max(
        enumerate(commits),
        key=lambda item: (item[1].lines_changed, item[0]),
    )[1]

    share = round(biggest.lines_changed / total_lines, 3) if total_lines > 0 else 0.0
    return {
        "total_lines_changed": total_lines,
        "biggest_hash": biggest.hash,
        "biggest_subject": biggest.subject,
        "biggest_author": biggest.author_email,
        "biggest_lines": biggest.lines_changed,
        "biggest_share": share,
    }
def extract_urls(resume_text: str) -> list[str]:
    """Extract URL-like strings from resume text regardless of host or protocol."""
    pattern = r"(?:https?://)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}/[^\s,;|)\]>\"']+"
    return [m.group(0).rstrip(".,;:)") for m in re.finditer(pattern, resume_text)]


def _email_to_handle(email: str) -> str:
    """Derive a handle from a git author email, including GitHub noreply addresses."""
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        return cleaned
    local_part, domain = cleaned.split("@", 1)
    if "+" in local_part:
        before_plus, after_plus = local_part.split("+", 1)
        if "noreply" in domain or before_plus.isdigit():
            return after_plus
    return local_part


def match_candidate_email(resume_text: str, author_emails: list[str]) -> Optional[str]:
    """Match the candidate's git email by counting /<handle> occurrences in resume URLs.

    Returns the email with the highest match count, or None if no email matches
    or if multiple emails tie for the top count.
    """
    urls = extract_urls(resume_text)
    unique_emails = sorted({e.strip().lower() for e in author_emails if e.strip()})
    if not urls or not unique_emails:
        return None

    scores: list[tuple[int, str]] = []
    for email in unique_emails:
        handle = _email_to_handle(email)
        if not handle:
            continue
        seg_pattern = re.compile(
            r"/" + re.escape(handle) + r"(?:/|$|[?#])",
            re.IGNORECASE,
        )
        count = sum(1 for url in urls if seg_pattern.search(url))
        if count > 0:
            scores.append((count, email))

    if not scores:
        return None

    best_count = max(score for score, _ in scores)
    top_emails = [email for score, email in scores if score == best_count]
    if len(top_emails) != 1:
        return None
    return top_emails[0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.analysis <repo_path> [resume_text_or_file]")
        sys.exit(1)

    repo = sys.argv[1]
    commits = read_commits(repo)
    stats = author_stats(commits)
    big = biggest_commit_stats(commits)

    short_hash = big["biggest_hash"][:7] if big["biggest_hash"] else "None"
    print(f"Total commits: {len(commits)} | Total changed lines: {big['total_lines_changed']}")
    print(
        f"Biggest commit: {short_hash} "
        f"({big['biggest_lines']} lines, {big['biggest_share'] * 100:.1f}%) - {big['biggest_subject']}"
    )
    for email, info in stats.items():
        print(
            f"  {email:<40} | count={info['count']:<3} | "
            f"{info['first_date']} -> {info['last_date']} | "
            f"span={info['span_minutes']} min ({info['span_days']} days)"
        )

    if len(sys.argv) > 2:
        arg = sys.argv[2]
        resume_text = open(arg, encoding="utf-8").read() if arg.endswith(".txt") else arg
        matched = match_candidate_email(resume_text, list(stats.keys()))
        print(f"Matched candidate email: {matched or 'None (Inconclusive)'}")