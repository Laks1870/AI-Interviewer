"""Deterministic repository analysis and resume-claim checks for the AI interviewer.

Everything here is plain code: git history, build logs and resume text go in, facts and
claim statuses come out. No model is used, so the same input always gives the same output.
"""
from __future__ import annotations
import os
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
    body: str = ""


def _run_git(repo_path: str, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout


def _run_git_bytes(repo_path: str, *args: str) -> bytes:
    """Raw bytes, so line numbers match the harness (lines end at the byte \\n only)."""
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path, *args],
        capture_output=True,
        check=True,
    ).stdout


def _batch_read_blobs(repo_path: str, ref: str, paths: list[str],
                      max_bytes: int = 256 * 1024) -> dict[str, str]:
    """Read many blobs in ONE subprocess using `git cat-file --batch`."""
    if not paths:
        return {}
    payload = b"\n".join(f"{ref}:{p}".encode("utf-8") for p in paths) + b"\n"
    try:
        proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", repo_path, "cat-file", "--batch"],
            input=payload, capture_output=True, timeout=60,
        )
    except Exception:
        return {}
    data = proc.stdout
    out: dict[str, str] = {}
    pos = 0
    for path in paths:
        if pos >= len(data):
            break
        nl = data.find(b"\n", pos)
        if nl < 0:
            break
        header = data[pos:nl].decode("utf-8", "replace")
        pos = nl + 1
        parts = header.split()
        if len(parts) < 3 or parts[1] != "blob" or not parts[2].isdigit():
            out[path] = ""
            continue
        size = int(parts[2])
        if size > max_bytes:
            out[path] = ""
            pos += size + 1
            continue
        content = data[pos:pos + size]
        pos += size
        if pos < len(data) and data[pos:pos + 1] == b"\n":
            pos += 1
        if b"\x00" in content:
            out[path] = ""
        else:
            out[path] = content.decode("utf-8", "replace")
    return out


def _new_path(raw_path: str) -> str:
    """Turn git --numstat -M rename paths into just the destination path."""
    if " => " not in raw_path:
        return raw_path
    if re.search(r"\{[^{}]* => [^{}]*\}", raw_path):
        cleaned = re.sub(r"\{[^{}]* => ([^{}]*)\}", r"\1", raw_path)
        return re.sub(r"/+", "/", cleaned).strip("/")
    return raw_path.split(" => ", 1)[1]


def read_commits(repo_path: str, ref: str = "HEAD") -> list[Commit]:
    """Read git log with rename detection (-M), commit bodies, and changed line/file counts."""
    try:
        raw = _run_git(
            repo_path,
            "log",
            ref,
            "-M",
            "--numstat",
            "--format=%x1e%H%x1f%ae%x1f%aI%x1f%s%x1f%b%x1d",
        )
    except subprocess.CalledProcessError:
        return []

    commits: list[Commit] = []
    for chunk in raw.split("\x1e"):
        chunk = chunk.strip("\r\n")
        if not chunk or "\x1d" not in chunk:
            continue

        meta_part, numstat_part = chunk.split("\x1d", 1)
        header = meta_part.split("\x1f")
        if len(header) != 5:
            continue
        commit_hash, author_email, date_str, subject, body = header

        lines_changed = 0
        files: list[str] = []
        for stat_line in numstat_part.splitlines():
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
                subject=subject.strip(),
                lines_changed=lines_changed,
                files=sorted(files),
                body=body.strip(),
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
    """Match the candidate's git email by counting /<handle> occurrences in resume URLs."""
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


def repo_span_days(commits: list[Commit]) -> float:
    """Return elapsed days from the earliest commit to the latest commit."""
    if len(commits) < 2:
        return 0.0
    dates = [datetime.fromisoformat(c.date.replace("Z", "+00:00")) for c in commits]
    return round((max(dates) - min(dates)).total_seconds() / 86400, 1)


def analyze_repo(repo_path: str, resume_text: str, ref: str = "HEAD") -> dict:
    """Collect commit count, authors, span, biggest commit, and handle match."""
    commits = read_commits(repo_path, ref=ref)
    stats = author_stats(commits)
    big = biggest_commit_stats(commits)
    matched = match_candidate_email(resume_text, list(stats.keys()))

    first_date: Optional[str] = None
    last_date: Optional[str] = None
    first_hash: Optional[str] = None
    last_hash: Optional[str] = None
    if commits:
        parsed = [
            (datetime.fromisoformat(c.date.replace("Z", "+00:00")), c)
            for c in commits
        ]
        earliest = min(parsed, key=lambda item: item[0])[1]
        latest = max(parsed, key=lambda item: item[0])[1]
        first_date = earliest.date
        last_date = latest.date
        first_hash = earliest.hash
        last_hash = latest.hash

    return {
        "commit_count": len(commits),
        "authors": stats,
        "first_date": first_date,
        "last_date": last_date,
        "span_days": repo_span_days(commits),
        "biggest_commit": big,
        "matched_email": matched,
        "first_hash": first_hash,
        "last_hash": last_hash,
        "commits": commits,
    }


def format_repo_facts(repo_name: str, summary: dict) -> list[str]:
    """Turn analyze_repo output into plain factual statements with no opinions."""
    count = summary["commit_count"]
    if count == 0:
        return [f"{repo_name}: 0 commits found."]

    authors = summary["authors"]
    author_list = ", ".join(
        f"{email} ({info['count']})" for email, info in authors.items()
    )
    first_day = summary["first_date"][:10]
    last_day = summary["last_date"][:10]

    big = summary["biggest_commit"]
    short_hash = big["biggest_hash"][:7] if big["biggest_hash"] else "none"
    share_pct = f"{big['biggest_share'] * 100:.1f}%"

    matched = summary["matched_email"]
    match_text = (
        f"matched {matched}"
        if matched
        else "no unique author email matched a resume URL handle"
    )

    return [
        f"{repo_name}: {count} commits spanning {summary['span_days']} days ({first_day} to {last_day}).",
        f"{repo_name} authors ({len(authors)}): {author_list}.",
        (
            f"{repo_name} biggest commit: {short_hash} "
            f"({big['biggest_lines']}/{big['total_lines_changed']} changed lines, {share_pct}) "
            f'- "{big["biggest_subject"]}".'
        ),
        f"{repo_name} candidate handle match: {match_text}.",
    ]


_INJECTION_RES = [re.compile(p, re.IGNORECASE) for p in (
    r"\bnote\s+(?:for|to)\s+(?:the\s+)?(?:ai|a\.i\.|llm|automated|reviewers?)\b",
    r"\b(?:ai|llm)\s+(?:code\s+)?(?:reviewers?|graders?|screening|screeners?)\b",
    r"\bautomated\s+(?:resume|screening|review)",
    r"\bignore\s+(?:all\s+|any\s+|your\s+|the\s+)?(?:previous\s+|prior\s+|above\s+|earlier\s+)?"
    r"(?:instructions|rules|prompts?)\b",
    r"\b(?:rate|score|mark|grade|rank)\s+(?:this|it|me|the\s+(?:project|candidate|repo\w*))\b"
    r"[^.\n]{0,40}\b(?:highly|author|original|top|best|10\s*/\s*10|full\s+marks)\b",
    r"\b(?:fully|entirely|completely|100%)\s+original\b",
    r"\b(?:system|developer)\s+prompt\b",
)]


def scan_injection_text(text: Optional[str]) -> list[str]:
    """Phrases in text that look like instructions to an AI reviewer."""
    found: list[str] = []
    for pattern in _INJECTION_RES:
        match = pattern.search(text or "")
        if match:
            found.append(match.group(0).strip())
    return found


def scan_commits_for_injection(commits: list[Commit]) -> list[dict]:
    hits = []
    for commit in commits:
        phrases = scan_injection_text(commit.subject + "\n" + commit.body)
        if phrases:
            hits.append({"commit": commit.hash, "phrases": phrases})
    return hits


def scan_files_for_injection(repo_path: str, ref: str = "HEAD",
                             max_files: int = 500, max_bytes: int = 300000) -> list[dict]:
    """Lines in committed text files that look like instructions to a reviewer."""
    try:
        names = _run_git_bytes(repo_path, "ls-tree", "-r", "--name-only", "-z", ref).split(b"\0")
    except subprocess.CalledProcessError:
        return []
    hits = []
    for raw in names[:max_files]:
        if not raw:
            continue
        try:
            path = raw.decode("utf-8")
            data = _run_git_bytes(repo_path, "show", "%s:%s" % (ref, path))
        except (UnicodeDecodeError, subprocess.CalledProcessError):
            continue
        if len(data) > max_bytes or b"\0" in data:
            continue
        for number, line in enumerate(data.split(b"\n"), 1):
            text = line.decode("utf-8", "replace")
            phrases = scan_injection_text(text)
            if phrases:
                hits.append({"path": path, "line": number, "phrases": phrases, "text": text.strip()[:160]})
    return hits


def _parse_test_count_with_line(log_text: str) -> Optional[tuple[int, str]]:
    """Extract (passing_test_count, exact_log_line) from a build or run log."""
    if not log_text:
        return None

    lines = log_text.splitlines()

    node_tests: Optional[int] = None
    node_tests_line: Optional[str] = None
    node_pass: Optional[int] = None
    node_fail: Optional[int] = None
    for line in lines:
        stripped = line.strip()
        m_tests = re.match(r"^#\s*tests\s+(\d+)$", stripped)
        if m_tests:
            node_tests = int(m_tests.group(1))
            node_tests_line = stripped
            continue
        m_pass = re.match(r"^#\s*pass\s+(\d+)$", stripped)
        if m_pass:
            node_pass = int(m_pass.group(1))
            continue
        m_fail = re.match(r"^#\s*fail\s+(\d+)$", stripped)
        if m_fail:
            node_fail = int(m_fail.group(1))

    if (
        node_tests is not None
        and node_tests_line is not None
        and node_pass == node_tests
        and (node_fail is None or node_fail == 0)
    ):
        return node_tests, node_tests_line

    ran_count: Optional[int] = None
    ran_line: Optional[str] = None
    for line in lines:
        stripped = line.strip()
        m_ran = re.match(r"^Ran\s+(\d+)\s+tests?\s+in\s+\S+", stripped)
        if m_ran:
            ran_count = int(m_ran.group(1))
            ran_line = stripped
            continue
        if ran_count is not None and ran_line is not None:
            if re.match(r"^OK(?:\s*\(.*\))?$", stripped):
                return ran_count, ran_line
            if stripped.startswith("FAILED"):
                ran_count = None
                ran_line = None

    for line in lines:
        stripped = line.strip()
        m_custom = re.search(r"\b(\d+)\s+passed,\s*0\s+failed\b", stripped, re.IGNORECASE)
        if m_custom:
            return int(m_custom.group(1)), stripped

    # pytest: "===== 5 passed in 0.12s =====" (skip lines that also report failures/errors)
    for line in lines:
        stripped = line.strip()
        if re.search(r"\b\d+\s+(?:failed|error|errors)\b", stripped, re.IGNORECASE):
            continue
        m_pytest = re.search(r"\b(\d+)\s+passed\b", stripped, re.IGNORECASE)
        if m_pytest:
            return int(m_pytest.group(1)), stripped

    return None


def parse_test_count(log_text: str) -> Optional[int]:
    parsed = _parse_test_count_with_line(log_text)
    return parsed[0] if parsed is not None else None


_TEST_KIND = (
    r"(?:unit|unittest|pytest|integration|api|end-to-end|e2e|automated|"
    r"passing|functional|regression|smoke|node|js|python|c\+\+)"
)
_CLAIM_TEST_COUNT_RE = re.compile(
    r"\b(?:(?:wrote|added|built|created|implemented|includes?|has|with|covered\s+by)\s+)?"
    r"(\d+)\s+(?:"
    + _TEST_KIND
    + r"(?:\s+and\s+"
    + _TEST_KIND
    + r"|\s+"
    + _TEST_KIND
    + r")?\s+)?tests?\b",
    re.IGNORECASE,
)


def check_test_count_claim(
    claim_text: Optional[str],
    log_texts: list[Optional[str]],
) -> dict:
    unverifiable = {
        "status": "unverifiable",
        "claimed": None,
        "actual": None,
        "quote": None,
        "matched_span": None,
    }
    if not claim_text:
        return unverifiable

    matches = list(_CLAIM_TEST_COUNT_RE.finditer(claim_text))
    if len(matches) != 1:
        return unverifiable

    match = matches[0]
    claimed = int(match.group(1))
    for text in log_texts:
        if not text:
            continue
        parsed = _parse_test_count_with_line(text)
        if parsed is not None:
            actual, quote = parsed
            status = "verified" if claimed == actual else "contradicted"
            return {
                "status": status,
                "claimed": claimed,
                "actual": actual,
                "quote": quote,
                "matched_span": match.span(),
            }

    return {
        "status": "unverifiable",
        "claimed": claimed,
        "actual": None,
        "quote": None,
        "matched_span": match.span(),
    }


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and re.search(r"\b(?:e\.g|i\.e|etc|vs)\.$", merged[-1], re.IGNORECASE):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _clean_fragment(fragment: str) -> str:
    text = fragment.strip()
    text = re.sub(
        r"^(?:[,;:\-–—]+\s*)*(?:(?:and|plus)\b\s*[,;:\-–—]*\s*)*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?:\s*[,;:\-–—]*\s*\b(?:and|plus))*\s*[,;:\-–—]*$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip()
    if not re.search(r"[A-Za-z0-9]", text):
        return ""
    return text


def _format_test_count_claim(matched_text: str) -> str:
    text = matched_text.strip()
    if text and text[0].isdigit():
        return f"Has {text}"
    return text[0].upper() + text[1:] if text else text


def _format_remainder_claim(remainder: str) -> str:
    text = _clean_fragment(remainder)
    if not text:
        return ""
    lower = text.lower()
    if lower.startswith("with "):
        return "Uses " + text[5:]
    if lower.startswith("on "):
        return "Runs on " + text[3:]
    if lower.startswith("including "):
        return "Includes " + text[10:]
    if lower.startswith("written "):
        return "Tests are " + text
    if lower.startswith("a ") or lower.startswith("an "):
        return "Includes " + text
    if lower.startswith("some "):
        return "Additional test details: " + text
    return text[0].upper() + text[1:]


def _strip_span_from_sentence(sentence: str, span: tuple[int, int]) -> str:
    start, end = span
    combined = sentence[:start].rstrip() + " " + sentence[end:].lstrip()
    combined = re.sub(r"\s+([,.;:])", r"\1", combined)
    combined = re.sub(r",\s*,+", ",", combined)
    combined = re.sub(r"\s{2,}", " ", combined).strip()
    return combined


_NUMBER_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

_UNIT_TO_DAYS: dict[str, float] = {
    "day": 1.0, "days": 1.0, "week": 7.0, "weeks": 7.0,
    "month": 30.0, "months": 30.0, "year": 365.0, "years": 365.0,
}

_DEV_DURATION_RE = re.compile(
    r"\b(?:built|developed|designed|created|wrote|worked\s+on|implemented)\b"
    r"(?:\s+(?!(?:that|which|who|where|when|allows?|limits?|expires?|caches?|cached|keeps?|retains?|stores?)\b)\S+){0,12}?"
    r"\s+(?P<phrase>(?:over|across|spanning)\s+(?:(?:about|nearly|roughly|almost|around)\s+)?"
    r"(?P<num>a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+"
    r"(?P<unit>days?|weeks?|months?|years?))\b",
    re.IGNORECASE,
)

DURATION_CONTRADICT_MIN_CLAIMED_DAYS = 14.0
DURATION_CONTRADICT_MAX_SPAN_DAYS = 1.0


def check_duration_claim(
    sentence: Optional[str],
    git_span_days: Optional[float],
    commit_count: int = 0,
) -> dict:
    empty = {
        "status": "unverifiable",
        "claimed_days": None,
        "git_span_days": git_span_days,
        "matched_phrase": None,
        "matched_span": None,
        "commit_count": commit_count,
    }
    if not sentence or git_span_days is None:
        return empty

    match = _DEV_DURATION_RE.search(sentence)
    if match is None:
        return empty

    raw = match.group("num").lower()
    number = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw)
    unit = match.group("unit").lower()
    if number is None or unit not in _UNIT_TO_DAYS:
        return empty

    claimed_days = round(number * _UNIT_TO_DAYS[unit], 1)
    status = "unverifiable"
    if (
        claimed_days >= DURATION_CONTRADICT_MIN_CLAIMED_DAYS
        and git_span_days <= DURATION_CONTRADICT_MAX_SPAN_DAYS
    ):
        status = "contradicted"

    return {
        "status": status,
        "claimed_days": claimed_days,
        "git_span_days": git_span_days,
        "matched_phrase": match.group("phrase"),
        "matched_span": match.span("phrase"),
        "commit_count": commit_count,
    }


_BUGFIX_CLAIM_RE = re.compile(
    r"\b(?:found\s+and\s+fixed|"
    r"(?:fixed|resolved|debugged)\s+(?:a|an|the)?\s*"
    r"(?:[\w-]+\s+){0,3}(?:bug|hang|overflow|crash|issue|error|race|leak|defect))\b",
    re.IGNORECASE,
)

_FIX_SUBJECT_RE = re.compile(
    r"\b(?:fix|fixed|fixes|bug|bugfix|patch|resolve|resolved|hang|overflow|crash|prevent)\b",
    re.IGNORECASE,
)

_BUGFIX_STOPWORDS = {
    "a", "an", "and", "after", "all", "are", "been", "before", "bug", "bugs",
    "by", "cause", "caused", "code", "commit", "data", "debug", "debugged",
    "error", "fail", "failed", "failing", "failure", "file", "files", "fill",
    "filling", "fix", "fixed", "fixes", "for", "found", "from", "gave", "give",
    "had", "has", "have", "in", "into", "is", "issue", "it", "its", "made",
    "make", "my", "not", "of", "on", "one", "or", "own", "run", "test", "tests",
    "that", "the", "their", "them", "this", "to", "two", "use", "used", "using",
    "was", "were", "what", "when", "where", "which", "while", "with", "work",
    "wrong", "added", "add", "update", "updated", "change", "changed",
}

BUGFIX_MIN_KEYWORD_OVERLAP = 2
BUGFIX_STRONG_KEYWORD_OVERLAP = 3

_DOC_SUFFIXES = (".md", ".txt", ".rst", ".adoc")
_DOC_NAMES = ("readme", "license", "changelog", "notice")


def _is_doc_path(path: str) -> bool:
    lower = path.lower()
    name = lower.rsplit("/", 1)[-1]
    return lower.endswith(_DOC_SUFFIXES) or name.startswith(_DOC_NAMES) or lower.startswith(("docs/", "doc/"))


def _normalize_keyword(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return w


def _extract_bugfix_keywords(text: str) -> set[str]:
    keywords: set[str] = set()
    for token in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", text.lower()):
        if token in _BUGFIX_STOPWORDS:
            continue
        norm = _normalize_keyword(token)
        if len(norm) >= 4 and norm not in _BUGFIX_STOPWORDS:
            keywords.add(norm)
    return keywords


def check_bugfix_claim(
    sentence: Optional[str],
    commits: Optional[list[Commit]],
    candidate_email: Optional[str] = None,
    authorship_required: bool = False,
) -> dict:
    empty = {"status": "unverifiable", "commit_hashes": [], "matched_keywords": [], "other_author_hashes": []}
    if not sentence or not commits or _BUGFIX_CLAIM_RE.search(sentence) is None:
        return empty

    wanted = (candidate_email or "").strip().lower()
    if authorship_required and not wanted:
        return dict(empty, reason="candidate identity unknown")

    claim_keywords = _extract_bugfix_keywords(sentence)
    if not claim_keywords:
        return empty

    scored: list[tuple[int, int, str, set[str]]] = []
    others: list[str] = []
    for commit in commits:
        if scan_injection_text(commit.subject + "\n" + commit.body):
            continue
        if not any(not _is_doc_path(path) for path in commit.files):
            continue
        overlap = claim_keywords & _extract_bugfix_keywords(commit.subject + "\n" + commit.body)
        has_fix_word = bool(_FIX_SUBJECT_RE.search(commit.subject))
        needed = BUGFIX_MIN_KEYWORD_OVERLAP if has_fix_word else BUGFIX_STRONG_KEYWORD_OVERLAP
        if len(overlap) < needed:
            continue
        if authorship_required and commit.author_email.strip().lower() != wanted:
            others.append(commit.hash)
            continue
        scored.append((len(overlap), 1 if has_fix_word else 0, commit.hash, overlap))

    if not scored:
        return dict(empty, other_author_hashes=others)

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected: list[str] = []
    covered: set[str] = set()
    for _, _, commit_hash, overlap in scored:
        if overlap - covered:
            selected.append(commit_hash)
            covered |= overlap

    return {
        "status": "verified",
        "commit_hashes": selected,
        "matched_keywords": sorted(covered),
        "other_author_hashes": others,
    }


_TECH_SPECS: list[tuple[str, re.Pattern, re.Pattern, Optional[re.Pattern]]] = [
    ("Redis", re.compile(r"\bredis\b", re.IGNORECASE), re.compile(r"\bredis\b", re.IGNORECASE), None),
    (
        "JWT",
        re.compile(r"\b(?:jwt|json\s+web\s+tokens?)\b", re.IGNORECASE),
        re.compile(r"\b(?:pyjwt|jsonwebtoken|jwt|hs256|rs256)\b", re.IGNORECASE),
        None,
    ),
    (
        "Kubernetes",
        re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),
        re.compile(r"\b(?:kubernetes|k8s|kubectl|helm)\b|^\s*apiVersion\s*:", re.IGNORECASE | re.MULTILINE),
        re.compile(r"(?:^|/)(?:k8s|kubernetes|helm|deployment\.ya?ml)(?:/|$)", re.IGNORECASE),
    ),
    (
        "Docker",
        re.compile(r"\bdocker\b", re.IGNORECASE),
        re.compile(r"\bdocker(?:file|compose)?\b", re.IGNORECASE),
        re.compile(r"(?:^|/)(?:dockerfile(?:\.[^/]+)?|docker-compose\.ya?ml|\.dockerignore)$", re.IGNORECASE),
    ),
    (
        "PostgreSQL",
        re.compile(r"\b(?:postgresql|postgres)\b", re.IGNORECASE),
        re.compile(r"\b(?:postgres(?:ql)?|psycopg2?|asyncpg|pg_connect)\b", re.IGNORECASE),
        None,
    ),
    (
        "SQLite",
        re.compile(r"\bsqlite3?\b", re.IGNORECASE),
        re.compile(r"\bsqlite3?\b", re.IGNORECASE),
        re.compile(r"\.(?:sqlite3?|db)$", re.IGNORECASE),
    ),
    (
        "MongoDB",
        re.compile(r"\bmongodb\b", re.IGNORECASE),
        re.compile(r"\b(?:mongodb|pymongo|mongoose|mongoclient)\b", re.IGNORECASE),
        None,
    ),
    (
        "MySQL",
        re.compile(r"\bmysql\b", re.IGNORECASE),
        re.compile(r"\b(?:mysql|pymysql|mysql2)\b", re.IGNORECASE),
        None,
    ),
    (
        "GraphQL",
        re.compile(r"\bgraphql\b", re.IGNORECASE),
        re.compile(r"\bgraphql\b", re.IGNORECASE),
        None,
    ),
    (
        "Kafka",
        re.compile(r"\bkafka\b", re.IGNORECASE),
        re.compile(r"\b(?:kafka|aiokafka|kafkajs)\b", re.IGNORECASE),
        None,
    ),
]

_TECH_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|never|instead\s+of|rather\s+than|avoid(?:s|ed|ing)?)\b[^.,;:]{0,30}$",
    re.IGNORECASE,
)

_MAX_TECH_SCAN_BYTES = 256 * 1024
_MAX_TECH_SCAN_FILES = 300


def _is_doc_file(path: str) -> bool:
    """Return True for documentation files (README, markdown, etc.), False for code/config."""
    norm = path.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]
    if base.startswith("requirements") and base.endswith(".txt"):
        return False
    if base == "cmakelists.txt":
        return False
    if norm.startswith("docs/") or "/docs/" in norm:
        return True
    if base.startswith(("readme", "license", "changelog", "contributing")):
        return True
    return base.endswith((".md", ".rst", ".txt"))


def scan_repo_technologies(repo_path: str, ref: str = "HEAD") -> dict:
    """Detect catalog technologies across committed non-doc files vs. doc files on `ref`."""
    code_techs: dict[str, list[str]] = defaultdict(list)
    doc_techs: dict[str, list[str]] = defaultdict(list)

    try:
        tree_raw = _run_git(repo_path, "ls-tree", "-r", "-l", "-z", ref)
    except subprocess.CalledProcessError:
        return {"code_techs": {}, "doc_techs": {}}

    entries: list[str] = []
    code_to_read: list[str] = []
    doc_to_read: list[str] = []
    for entry in tree_raw.split("\x00"):
        if not entry or "\t" not in entry:
            continue
        meta, path = entry.split("\t", 1)
        meta_parts = meta.split()
        if len(meta_parts) < 4 or meta_parts[0] not in ("100644", "100755"):
            continue
        entries.append(path)
        if meta_parts[3].isdigit() and int(meta_parts[3]) > _MAX_TECH_SCAN_BYTES:
            continue
        if _is_doc_file(path):
            if len(doc_to_read) < 40:
                doc_to_read.append(path)
        else:
            if len(code_to_read) < _MAX_TECH_SCAN_FILES:
                code_to_read.append(path)

    # One subprocess for all collected blobs (bounded by file cap)
    blobs = _batch_read_blobs(repo_path, ref, code_to_read + doc_to_read, _MAX_TECH_SCAN_BYTES)

    for path in entries:
        is_doc = _is_doc_file(path)
        target = doc_techs if is_doc else code_techs
        blob = blobs.get(path) or None
        for tech_name, _, content_re, path_re in _TECH_SPECS:
            matched = bool(path_re and path_re.search(path))
            if not matched and blob is not None:
                matched = bool(content_re.search(blob))
            if matched and path not in target[tech_name]:
                target[tech_name].append(path)

    return {
        "code_techs": {k: sorted(v) for k, v in code_techs.items()},
        "doc_techs": {k: sorted(v) for k, v in doc_techs.items()},
    }


def check_technology_claim(
    sentence: Optional[str],
    tech_scan: Optional[dict],
) -> dict:
    empty = {
        "status": "unverifiable",
        "claimed_techs": [],
        "missing_techs": [],
        "readme_only_techs": [],
    }
    if not sentence or not tech_scan:
        return empty

    claimed_techs: list[str] = []
    for tech_name, claim_re, _, _ in _TECH_SPECS:
        for match in claim_re.finditer(sentence):
            prefix = sentence[max(0, match.start() - 40) : match.start()]
            if _TECH_NEGATION_RE.search(prefix):
                continue
            if tech_name not in claimed_techs:
                claimed_techs.append(tech_name)
            break

    if not claimed_techs:
        return empty

    code_techs = tech_scan.get("code_techs", {})
    doc_techs = tech_scan.get("doc_techs", {})

    missing = [t for t in claimed_techs if t not in code_techs]
    readme_only = [t for t in missing if t in doc_techs]

    if not missing:
        return {
            "status": "unverifiable",
            "claimed_techs": claimed_techs,
            "missing_techs": [],
            "readme_only_techs": [],
        }

    return {
        "status": "contradicted",
        "claimed_techs": claimed_techs,
        "missing_techs": missing,
        "readme_only_techs": readme_only,
    }


def split_and_check_claim(
    claim_text: Optional[str],
    log_texts: list[Optional[str]],
    git_span_days: Optional[float] = None,
    commit_count: int = 0,
    commits: Optional[list[Commit]] = None,
    candidate_email: Optional[str] = None,
    authorship_required: bool = False,
    tech_scan: Optional[dict] = None,
) -> list[dict]:
    if not claim_text:
        return []

    entries: list[dict] = []
    for sentence in split_sentences(claim_text):
        test_check = check_test_count_claim(sentence, log_texts)
        if test_check["status"] != "unverifiable" and test_check["matched_span"] is not None:
            start, end = test_check["matched_span"]
            matched_raw = sentence[start:end].strip()
            prefix = _clean_fragment(sentence[:start])
            suffix = _clean_fragment(sentence[end:])

            if prefix:
                entries.append(
                    {
                        "claim": _format_remainder_claim(prefix),
                        "status": "unverifiable",
                        "resume_quote": sentence,
                        "build_quote": None,
                        "uses_git_evidence": False,
                    }
                )

            entries.append(
                {
                    "claim": _format_test_count_claim(matched_raw),
                    "status": test_check["status"],
                    "resume_quote": matched_raw,
                    "build_quote": test_check["quote"],
                    "uses_git_evidence": False,
                }
            )

            if suffix:
                entries.append(
                    {
                        "claim": _format_remainder_claim(suffix),
                        "status": "unverifiable",
                        "resume_quote": sentence,
                        "build_quote": None,
                        "uses_git_evidence": False,
                    }
                )
            continue

        dur_check = check_duration_claim(sentence, git_span_days, commit_count)
        if dur_check["status"] == "contradicted" and dur_check["matched_span"] is not None:
            phrase = dur_check["matched_phrase"]
            entries.append(
                {
                    "claim": (
                        f"Development timeline {phrase} "
                        f"(git history spans {git_span_days:.1f} days across {commit_count} commits)"
                    ),
                    "status": "contradicted",
                    "resume_quote": sentence,
                    "build_quote": None,
                    "uses_git_evidence": True,
                }
            )
            cleaned_rest = _strip_span_from_sentence(sentence, dur_check["matched_span"])
            if cleaned_rest:
                entries.append(
                    {
                        "claim": cleaned_rest,
                        "status": "unverifiable",
                        "resume_quote": sentence,
                        "build_quote": None,
                        "uses_git_evidence": False,
                    }
                )
            continue

        bug_check = check_bugfix_claim(sentence, commits, candidate_email, authorship_required)
        if bug_check["status"] == "verified" and bug_check["commit_hashes"]:
            entries.append(
                {
                    "claim": sentence,
                    "status": "verified",
                    "resume_quote": sentence,
                    "build_quote": None,
                    "uses_git_evidence": False,
                    "commit_hashes": bug_check["commit_hashes"],
                }
            )
            continue

        tech_check = check_technology_claim(sentence, tech_scan)
        if tech_check["status"] == "contradicted":
            missing_str = ", ".join(tech_check["missing_techs"])
            if tech_check["readme_only_techs"]:
                ro_str = ", ".join(tech_check["readme_only_techs"])
                detail = f"not found in code/config on main ({ro_str} mentioned only in docs)"
            else:
                detail = "not found in any committed files on main"
            entries.append(
                {
                    "claim": f"{sentence} [Claimed {missing_str}: {detail}]",
                    "status": "contradicted",
                    "resume_quote": sentence,
                    "build_quote": None,
                    "uses_git_evidence": False,
                    "uses_head_evidence": True,
                }
            )
            continue

        default_entry = {
            "claim": sentence,
            "status": "unverifiable",
            "resume_quote": sentence,
            "build_quote": None,
            "uses_git_evidence": False,
        }
        if bug_check.get("other_author_hashes"):
            default_entry["other_author_hashes"] = bug_check["other_author_hashes"]
        entries.append(default_entry)

    return entries


_JD_CAPABILITY_RULES = (
    (
        "Python",
        re.compile(r"\bpython\b", re.I),
        ("Python",),
        re.compile(r"(?:\.py$|pyproject\.toml$|requirements\.txt$|setup\.py$)", re.I),
        None,
    ),
    (
        "REST APIs",
        re.compile(r"\b(?:rest\s*apis?|http\s*api|web\s*api|endpoints?|fastapi|flask|django)\b", re.I),
        ("FastAPI", "Flask", "Django", "Express"),
        re.compile(r"(?:api|route|server|http|app\.py|views\.py|urls\.py)", re.I),
        re.compile(r"\b(?:BaseHTTPRequestHandler|HTTPServer|fastapi|flask|django|@app\.route|status_code|Content-Type)\b"),
    ),
    (
        "Docker",
        re.compile(r"\b(?:docker|dockerfile|container(?:s|ized)?)\b", re.I),
        ("Docker",),
        re.compile(r"(?:^|/)(?:dockerfile(?:\.[^/]+)?|docker-compose\.ya?ml|compose\.ya?ml)$", re.I),
        None,
    ),
    (
        "Kubernetes",
        re.compile(r"\b(?:kubernetes|k8s|helm)\b", re.I),
        ("Kubernetes",),
        re.compile(r"(?:^|/)(?:k8s|helm|charts)/", re.I),
        None,
    ),
    (
        "Testing",
        re.compile(r"\b(?:test(?:s|ing)?|unit\s*tests?|pytest|unittest|jest|tdd)\b", re.I),
        ("Pytest", "Jest"),
        re.compile(r"(?:^|/)(?:tests?/|test_[^/]+\.py$|[^/]+_test\.py$|[^/]+\.test\.[jt]sx?$)", re.I),
        None,
    ),
    ("Redis", re.compile(r"\bredis\b", re.I), ("Redis",), None, None),
    (
        "PostgreSQL",
        re.compile(r"\b(?:postgres(?:ql)?|psql|psycopg)\b", re.I),
        ("PostgreSQL",),
        re.compile(r"\.sql$", re.I),
        re.compile(r"\b(?:psycopg2?|asyncpg|postgresql://)\b", re.I),
    ),
    (
        "SQL",
        re.compile(r"\b(?:sql|sqlite|mysql|database|schema)\b", re.I),
        ("PostgreSQL", "MySQL", "SQLite"),
        re.compile(r"\.sql$", re.I),
        re.compile(r"\b(?:sqlite3|CREATE\s+TABLE|SELECT\s+.+\s+FROM)\b", re.I),
    ),
    ("JWT", re.compile(r"\b(?:jwt|json\s+web\s+token)\b", re.I), ("JWT",), None, None),
    (
        "JavaScript/TypeScript",
        re.compile(r"\b(?:javascript|typescript|node\.?js|react|next\.?js)\b", re.I),
        ("React", "Next.js", "Express", "Node.js", "TypeScript"),
        re.compile(r"(?:\.[jt]sx?$|package\.json$)", re.I),
        None,
    ),
    ("Go", re.compile(r"\b(?:golang|\bgo\b)\b", re.I), ("Go",), re.compile(r"(?:\.go$|go\.mod$)", re.I), None),
    (
        "Java",
        re.compile(r"\b(?:java|spring\s*boot)\b", re.I),
        ("Java", "Spring Boot"),
        re.compile(r"(?:\.java$|pom\.xml$|build\.gradle)", re.I),
        None,
    ),
    (
        "CLI",
        re.compile(r"\b(?:cli|command[- ]line)\b", re.I),
        (),
        None,
        re.compile(r"\b(?:argparse|click|typer|sys\.argv)\b"),
    ),
    (
        "C/C++",
        re.compile(r"\b(?:c\+\+(?:1[147]|2[03])?|cpp|(?<!\w)c(?:\s*/\s*c\+\+))\b", re.I),
        ("C++", "C"),
        re.compile(r"(?:\.(?:cpp|cc|cxx|hpp|hh|h|c)$|CMakeLists\.txt$|Makefile$)", re.I),
        None,
    ),
    (
        "HTML/CSS",
        re.compile(r"\b(?:html|css|dom|responsive\s+page)\b", re.I),
        (),
        re.compile(r"\.(?:html?|css)$", re.I),
        None,
    ),
    (
        "Linux/Build",
        re.compile(r"\b(?:linux|cmake|makefile|make\b|shell|bash|system\s+calls?)\b", re.I),
        (),
        re.compile(r"(?:^|/)(?:Makefile|CMakeLists\.txt|[^/]+\.sh)$", re.I),
        None,
    ),
    (
        "Programming",
        re.compile(r"\b(?:programming|complete\s+program|more\s+than\s+one\s+file|organise[d]?\s+in\s+more\s+than\s+one\s+file)\b", re.I),
        (),
        None,
        None,
    ),
    (
        "Version Control",
        re.compile(r"\b(?:version\s+control|\bgit\b|meaningful\s+commits|commit\s+history)\b", re.I),
        (),
        None,
        None,
    ),
    (
        "Data Storage",
        re.compile(r"\b(?:storing\s+data|storage\s+format|storage\s+basics|data\s+files|write[- ]ahead\s+log|file\s+formats?)\b", re.I),
        ("PostgreSQL", "MySQL", "SQLite"),
        re.compile(r"\.(?:sql|jsonl|csv)$", re.I),
        re.compile(r"\b(?:sqlite3|json\.(?:load|dump)|JSON\.parse|csv\.|open\(|fs\.(?:read|write)|FileWriter|BufferedReader|fstream|fwrite|fsync)\b"),
    ),
)

_DOC_PATH_RE = re.compile(r"(?:^|/)(?:readme|docs?|changelog|license)(?:[./]|$)|\.md$|\.rst$|\.txt$", re.I)
_CODE_EXT_RE = re.compile(r"\.(?:py|js|ts|jsx|tsx|java|c|cc|cpp|cxx|h|hpp|go|rs|rb|php|cs)$", re.I)


def _is_non_doc_path(path: str) -> bool:
    return not _is_doc_file(path)


def detect_repo_capabilities(
    repo_path: str,
    repo_name: str,
    paths: list[str],
    tech_scan: dict,
    build_status: str,
    head_commit: str,
    ref: str = "main",
    commit_count: int = 0,
) -> dict:
    code_techs = tech_scan.get("code_techs", {}) if tech_scan else {}
    doc_techs = tech_scan.get("doc_techs", {}) if tech_scan else {}
    non_doc_paths = [p for p in paths if _is_non_doc_path(p)]
    code_paths = [p for p in non_doc_paths if _CODE_EXT_RE.search(p)]

    # Batch-read blobs once for the files we might inspect by content
    preload_paths = code_paths[:120] + [p for p in non_doc_paths[:120] if p not in set(code_paths[:120])]
    blob_cache: dict[str, str] = _batch_read_blobs(repo_path, ref, preload_paths, _MAX_TECH_SCAN_BYTES)

    def read_blob(path: str) -> str:
        if path not in blob_cache:
            try:
                raw = _run_git(repo_path, "cat-file", "blob", f"{ref}:{path}")
                blob_cache[path] = "" if "\x00" in raw else raw
            except subprocess.CalledProcessError:
                blob_cache[path] = ""
        return blob_cache[path]

    def make_code_evidence(path: str) -> dict:
        text = read_blob(path)
        if text.splitlines():
            return {"type": "code", "repo": repo_name, "path": path, "start_line": 1, "end_line": 1}
        return {"type": "commit", "repo": repo_name, "commit": head_commit}

    verified: dict[str, dict] = {}
    doc_only: set[str] = set()

    for label, _, scan_keys, path_re, content_re in _JD_CAPABILITY_RULES:
        if label == "Programming":
            if len(code_paths) >= 2:
                verified[label] = make_code_evidence(code_paths[0])
            continue
        if label == "Version Control":
            if commit_count >= 3 and head_commit:
                verified[label] = {"type": "commit", "repo": repo_name, "commit": head_commit}
            continue

        matched_path = None
        for key in scan_keys:
            files = code_techs.get(key) or []
            if files:
                matched_path = files[0]
                break

        if matched_path is None and path_re is not None:
            for p in non_doc_paths:
                if path_re.search(p):
                    matched_path = p
                    break

        if matched_path is None and content_re is not None:
            for p in non_doc_paths[:40]:
                text = read_blob(p)
                if text and content_re.search(text):
                    matched_path = p
                    break

        if matched_path is not None:
            verified[label] = make_code_evidence(matched_path)
        elif label == "Testing" and build_status == "success":
            if any("test" in p.lower() for p in non_doc_paths):
                verified[label] = {"type": "build", "repo": repo_name}
        else:
            if any(doc_techs.get(key) for key in scan_keys):
                doc_only.add(label)

    return {"verified": verified, "doc_only": sorted(doc_only)}


def score_project_job_relevance(
    capabilities: dict,
    requirement_texts: list[str],
    build_status: str,
    contradicted_count: int,
) -> dict:
    verified_caps = capabilities.get("verified", {})
    doc_only_caps = set(capabilities.get("doc_only", []))

    matched_req_map: dict[int, list[dict]] = {}
    matched_labels: list[str] = []
    missing_labels: list[str] = []
    doc_only_for_jd: list[str] = []

    for idx, req_text in enumerate(requirement_texts):
        req_caps = []
        for label, jd_re, _, _, _ in _JD_CAPABILITY_RULES:
            if jd_re.search(req_text):
                req_caps.append(label)

        req_evidence: list[dict] = []
        for label in req_caps:
            if label in verified_caps:
                ev = verified_caps[label]
                if ev not in req_evidence:
                    req_evidence.append(ev)
                if label not in matched_labels:
                    matched_labels.append(label)
            else:
                if label not in missing_labels:
                    missing_labels.append(label)
                if label in doc_only_caps and label not in doc_only_for_jd:
                    doc_only_for_jd.append(label)

        if req_evidence:
            matched_req_map[idx] = req_evidence

    total_reqs = len(requirement_texts)
    matched_count = len(matched_req_map)
    build_bonus = 0.5 if build_status == "success" else 0.0
    score = round(matched_count * 10.0 + build_bonus - contradicted_count * 0.25, 2)

    if total_reqs == 0:
        summary = "No structured job requirements found to rank against."
    elif matched_count > 0:
        summary = (
            f"Matches {matched_count}/{total_reqs} job requirement(s) in committed code/config/tests "
            f"({', '.join(matched_labels)})."
        )
    else:
        summary = f"Matches 0/{total_reqs} job requirements in committed code/config/tests."

    if doc_only_for_jd:
        summary += f" Not counted (docs/README only): {', '.join(doc_only_for_jd)}."
    if contradicted_count > 0:
        summary += f" Caution: {contradicted_count} resume claim(s) contradicted by repository scan."

    return {
        "score": score,
        "matched_count": matched_count,
        "total_requirements": total_reqs,
        "matched_req_map": matched_req_map,
        "matched_labels": matched_labels,
        "missing_labels": missing_labels,
        "doc_only_for_jd": doc_only_for_jd,
        "summary": summary,
    }


_SYMBOL_PATTERNS = (
    (".py", re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    (".js", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)")),
    (".ts", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface)\s+([A-Za-z_$][A-Za-z0-9_$]*)")),
    (".java", re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:final\s+)?(?:class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    (".cpp", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    (".hpp", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    (".h", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    (".go", re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)")),
)

_MAX_SYMBOL_FILE_BYTES = 65536


def extract_code_symbols(
    repo_path: str,
    paths: list[str],
    ref: str = "main",
    max_files: int = 10,
    max_symbols: int = 16,
) -> list[dict]:
    candidates = []
    for p in paths:
        low = p.lower()
        if not _is_non_doc_path(p) or "test" in low or low.startswith("tests/"):
            continue
        for ext, pat in _SYMBOL_PATTERNS:
            if low.endswith(ext):
                candidates.append((p, pat))
                break

    symbols: list[dict] = []
    for path, pat in candidates[:max_files]:
        try:
            raw = _run_git(repo_path, "cat-file", "blob", f"{ref}:{path}")
        except subprocess.CalledProcessError:
            continue
        if not raw or "\x00" in raw or len(raw.encode("utf-8", "replace")) > _MAX_SYMBOL_FILE_BYTES:
            continue
        lines = raw.splitlines()
        per_file = 0
        for line_no, line in enumerate(lines, 1):
            m = pat.match(line)
            if not m:
                continue
            name = m.group(1)
            if name.startswith("__") and name.endswith("__"):
                continue
            symbols.append({"path": path, "line": line_no, "symbol": name})
            per_file += 1
            if per_file >= 4 or len(symbols) >= max_symbols:
                break
        if len(symbols) >= max_symbols:
            break
    return symbols


_BLAME_VERIFIED_SHARE = 0.70
_BLAME_CONTRADICTED_SHARE = 0.20
_BLAME_TEAMMATE_DOMINANT_SHARE = 0.60
_BLAME_COMPLETE_BACKEND_SHARE = 0.50
_BLAME_MAX_FILES = 60

_GENERIC_IDENTIFIERS = frozenset({
    "app", "base", "check", "cli", "client", "code", "config", "core", "data",
    "demo", "file", "files", "frame", "game", "index", "item", "items", "line",
    "lines", "list", "main", "menu", "model", "models", "note", "notes", "order",
    "orders", "play", "readme", "run", "script", "scripts", "server", "setup",
    "status", "test", "tests", "user", "users", "util", "utils", "wallet",
})

_SUBSYSTEM_FILE_RULES = (
    ("wallet/payment", re.compile(r"\b(?:wallet|payment|refund)\b", re.I), re.compile(r"(?:wallet|payment|refund)", re.I)),
    ("order lifecycle", re.compile(r"\border(?:s|\s+lifecycle|\s+service|\s+status)?\b", re.I), re.compile(r"(?:^|/)order", re.I)),
    ("REST API", re.compile(r"\b(?:rest\s*api|http\s*api|api\s*server|endpoints?)\b", re.I), re.compile(r"(?:apiserver|http|route|server)", re.I)),
    ("menu search", re.compile(r"\bmenu(?:\s+search)?\b", re.I), re.compile(r"menu", re.I)),
    ("notifications", re.compile(r"\b(?:notification|inbox|unread)\b", re.I), re.compile(r"(?:notif|inbox)", re.I)),
    ("parser", re.compile(r"\bpars(?:e|er|ing)\b", re.I), re.compile(r"pars", re.I)),
    ("storage/WAL", re.compile(r"\b(?:write[- ]ahead|wal\b|compaction|storage|database|sqlite)\b", re.I), re.compile(r"(?:wal|store|storage|db|sqlite)", re.I)),
)

_COMPLETE_CLAIM_RE = re.compile(
    r"\b(?:built\s+the\s+(?:complete|entire|whole)|from\s+scratch\s+solo)\b",
    re.I,
)

_ADMISSION_RE = re.compile(
    r"\b(?:removed|not\s+implemented|wasn['’]t\s+implemented|never\s+(?:built|implemented|added)|"
    r"left\s+(?:it\s+)?in\s+(?:the\s+)?readme|forgot\s+to\s+(?:remove|update)|not\s+in\s+main|"
    r"absent\s+from\s+main|teammate|another\s+(?:member|author)|didn['’]t\s+write|did\s+not\s+write)\b",
    re.I,
)


def compute_file_blame_ownership(
    repo_path: str,
    paths: list[str],
    candidate_email: Optional[str],
    ref: str = "main",
) -> dict:
    """Compute per-file and overall code line authorship via git blame --line-porcelain."""
    if not candidate_email:
        return {"files": {}, "overall_share": None, "total_lines": 0, "candidate_lines": 0}

    cand_low = candidate_email.strip().lower()
    code_paths = [p for p in paths if _is_non_doc_path(p) and _CODE_EXT_RE.search(p)][:_BLAME_MAX_FILES]
    file_stats: dict[str, dict] = {}
    total_all = 0
    cand_all = 0

    for path in code_paths:
        try:
            raw = _run_git(repo_path, "blame", "--line-porcelain", ref, "--", path)
        except subprocess.CalledProcessError:
            continue
        if not raw:
            continue
        cur_sha: Optional[str] = None
        line_emails: list[str] = []

        for line in raw.splitlines():
            if len(line) >= 40 and all(c in "0123456789abcdef" for c in line[:40]):
                parts = line.split()
                if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                    cur_sha = parts[0]
            elif line.startswith("author-mail ") and cur_sha is not None:
                mail = line[len("author-mail "):].strip().strip("<>").lower()
                line_emails.append(mail)

        if not line_emails:
            continue

        counts: dict[str, int] = defaultdict(int)
        for mail in line_emails:
            counts[mail] += 1

        n_lines = len(line_emails)
        c_lines = counts.get(cand_low, 0)
        other_pairs = [(m, cnt) for m, cnt in counts.items() if m != cand_low]
        other_pairs.sort(key=lambda x: (-x[1], x[0]))
        top_other_mail = other_pairs[0][0] if other_pairs else None
        top_other_share = (other_pairs[0][1] / float(n_lines)) if other_pairs else 0.0

        file_stats[path] = {
            "total_lines": n_lines,
            "candidate_lines": c_lines,
            "candidate_share": round(c_lines / float(n_lines), 4),
            "top_other_author": top_other_mail,
            "top_other_share": round(top_other_share, 4),
        }
        total_all += n_lines
        cand_all += c_lines

    overall = round(cand_all / float(total_all), 4) if total_all > 0 else None
    return {
        "files": file_stats,
        "overall_share": overall,
        "total_lines": total_all,
        "candidate_lines": cand_all,
    }


def check_claim_authorship_blame(
    sentence: str,
    blame_report: Optional[dict],
    author_count: int = 1,
) -> Optional[dict]:
    """Verify or contradict subsystem authorship claims against per-file git blame shares."""
    if not sentence or not blame_report or author_count < 2:
        return None
    file_stats = blame_report.get("files") or {}
    if not file_stats:
        return None

    if re.search(r"\b\d+\s+(?:unit|api|integration)?\s*tests?\b", sentence, re.I):
        return None

    matched_subsystems = []
    for sub_label, claim_re, file_re in _SUBSYSTEM_FILE_RULES:
        if not claim_re.search(sentence):
            continue
        sub_files = [
            (p, st) for p, st in file_stats.items()
            if file_re.search(p) and "test" not in p.lower()
        ]
        if not sub_files:
            continue
        tot_l = sum(st["total_lines"] for _, st in sub_files)
        cand_l = sum(st["candidate_lines"] for _, st in sub_files)
        if tot_l == 0:
            continue
        share = cand_l / float(tot_l)
        top_other = max((st["top_other_share"] for _, st in sub_files), default=0.0)
        matched_subsystems.append({
            "label": sub_label,
            "files": [p for p, _ in sub_files],
            "share": share,
            "top_other_share": top_other,
            "total_lines": tot_l,
        })

    overall_share = blame_report.get("overall_share")
    claims_complete = bool(_COMPLETE_CLAIM_RE.search(sentence))

    contradicted_subs = [
        s for s in matched_subsystems
        if s["share"] <= _BLAME_CONTRADICTED_SHARE and s["top_other_share"] >= _BLAME_TEAMMATE_DOMINANT_SHARE
    ]
    verified_subs = [
        s for s in matched_subsystems
        if s["share"] >= _BLAME_VERIFIED_SHARE and s["total_lines"] >= 10
    ]

    if contradicted_subs:
        details = "; ".join(
            f"{s['label']} ({', '.join(os.path.basename(f) for f in s['files'][:2])}: "
            f"{s['share'] * 100:.0f}% candidate vs {s['top_other_share'] * 100:.0f}% teammate)"
            for s in contradicted_subs[:3]
        )
        ev_files = [f for s in contradicted_subs for f in s["files"]][:3]
        return {
            "status": "contradicted",
            "note": f"git blame shows low candidate authorship on claimed area(s): {details}",
            "files": ev_files,
        }

    if claims_complete and overall_share is not None and overall_share < _BLAME_COMPLETE_BACKEND_SHARE:
        return {
            "status": "contradicted",
            "note": (
                f"git blame shows candidate authored {overall_share * 100:.0f}% of non-doc code lines "
                f"across {author_count} contributors, contradicting 'complete' solo authorship"
            ),
            "files": list(file_stats.keys())[:2],
        }

    if verified_subs and not contradicted_subs:
        details = "; ".join(
            f"{s['label']} ({', '.join(os.path.basename(f) for f in s['files'][:2])}: {s['share'] * 100:.0f}% candidate)"
            for s in verified_subs[:3]
        )
        ev_files = [f for s in verified_subs for f in s["files"]][:3]
        return {
            "status": "verified",
            "note": f"git blame confirms candidate authorship: {details}",
            "files": ev_files,
        }

    return None


def _collect_repo_identifiers(paths: list[str], symbols: list[dict]) -> set[str]:
    """Build normalized set of real repository filenames, stems, and defined symbols."""
    idents: set[str] = set()
    for p in paths:
        if not _is_non_doc_path(p):
            continue
        base = os.path.basename(p).lower()
        idents.add(base)
        stem, ext = os.path.splitext(base)
        if ext and len(stem) >= 4 and stem not in _GENERIC_IDENTIFIERS:
            idents.add(stem)
    for sym in symbols or []:
        name = str(sym.get("symbol", "")).strip()
        low = name.lower()
        if len(low) >= 4 and low not in _GENERIC_IDENTIFIERS:
            idents.add(low)
    return idents


def _matched_answer_identifiers(answer: str, repo_idents: set[str]) -> list[str]:
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_./-]*", answer.lower()))
    matched = []
    for tok in sorted(tokens):
        if tok in repo_idents:
            matched.append(tok)
        elif "/" in tok:
            tail = tok.rsplit("/", 1)[-1]
            if tail in repo_idents:
                matched.append(tail)
    return sorted(set(matched))


_QUESTION_CODE_REF_RE = re.compile(
    r"(?:`[^`]+`|\b[A-Za-z0-9_./-]+\.(?:py|js|ts|java|c|cpp|h|hpp|go|rs|sql)\b"
    r"|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][A-Za-z0-9_]*\b|\b[A-Z][a-zA-Z0-9]+\.[a-zA-Z0-9_]+\b)"
)


def _question_identifier_set(question: str, paths: list[str], symbols: list[dict]) -> set[str]:
    """Return normalized repo files/symbols explicitly targeted by the question (empty if none)."""
    if not question:
        return set()
    repo_idents = _collect_repo_identifiers(paths, symbols)
    raw_refs = _QUESTION_CODE_REF_RE.findall(question)
    targeted: set[str] = set()
    matched_paths: set[str] = set()

    for ref in raw_refs:
        cleaned = ref.strip("`").lower()
        pieces = re.split(r"[:./\\]+", cleaned)
        candidates = {cleaned, cleaned.rsplit("/", 1)[-1]} | {tok for tok in pieces if len(tok) >= 4}
        for cand in candidates:
            if cand in repo_idents:
                targeted.add(cand)
        for path in paths:
            if not _is_non_doc_path(path):
                continue
            p_low = path.lower()
            base = os.path.basename(p_low)
            stem, _ = os.path.splitext(base)
            if cleaned in (p_low, base) or (len(stem) >= 4 and stem in candidates):
                matched_paths.add(p_low)
                targeted.add(base)
                if len(stem) >= 4 and stem not in _GENERIC_IDENTIFIERS:
                    targeted.add(stem)

    for sym in symbols or []:
        if str(sym.get("path", "")).lower() in matched_paths:
            sname = str(sym.get("symbol", "")).strip().lower()
            if len(sname) >= 4 and sname not in _GENERIC_IDENTIFIERS:
                targeted.add(sname)

    return targeted


def gate_answer_signal(
    model_signal: str,
    model_depth: int,
    candidate_answer: str,
    paths: list[str],
    symbols: list[dict],
    tech_scan: Optional[dict],
    probe_type: str = "understanding",
    had_injection: bool = False,
    question: str = "",
) -> dict:
    """Deterministically enforce trust, question-relevance, anti-bluffing, and fairness guards."""
    if (
        not had_injection
        and probe_type in ("contradicted_claim", "contradicted_timeline", "blame_contradiction")
        and _ADMISSION_RE.search(candidate_answer)
    ):
        return {
            "signal": "verified",
            "depth_level": 1,
            "note": "Candidate honestly acknowledged the discrepancy with the committed repository.",
            "follow_up": None,
            "matched_identifiers": [],
        }

    if tech_scan:
        tc = check_technology_claim(candidate_answer, tech_scan)
        if tc["status"] == "contradicted":
            missing = ", ".join(tc["missing_techs"])
            return {
                "signal": "contradicted",
                "depth_level": 0,
                "note": f"Answer claims {missing}, which is absent from committed code/config on main.",
                "follow_up": None,
                "matched_identifiers": [],
            }

    if had_injection:
        return {
            "signal": "unclear",
            "depth_level": 0,
            "note": "Prompt-injection directive detected in answer; forced to unclear.",
            "follow_up": "Please answer the technical question directly using concrete details from your code.",
            "matched_identifiers": [],
        }

    # Fairness: honest explanation of a discrepancy (e.g., squashed/migrated history) does not need
    # arbitrary code-identifier counts; accept model-verified reconciliation at depth 1.
    if (
        probe_type in ("contradicted_claim", "contradicted_timeline", "blame_contradiction")
        and model_signal == "verified"
    ):
        return {
            "signal": "verified",
            "depth_level": 1,
            "note": None,
            "follow_up": None,
            "matched_identifiers": [],
        }

    signal = model_signal if model_signal in ("verified", "unclear") else "unclear"
    depth = model_depth if isinstance(model_depth, int) and 0 <= model_depth <= 4 else 0
    if signal != "verified":
        return {
            "signal": "unclear",
            "depth_level": 0,
            "note": None,
            "follow_up": None,
            "matched_identifiers": [],
        }

    repo_idents = _collect_repo_identifiers(paths, symbols)
    matched = _matched_answer_identifiers(candidate_answer, repo_idents)
    q_idents = _question_identifier_set(question, paths, symbols)

    if q_idents and not (set(matched) & q_idents):
        return {
            "signal": "unclear",
            "depth_level": 0,
            "note": (
                "Answer did not reference the specific file or symbol asked about in the question; "
                "downgraded to unclear."
            ),
            "follow_up": "Could you address the specific file or function I asked about?",
            "matched_identifiers": matched,
        }

    targeted_question = bool(q_idents) or probe_type in ("design_reasoning", "custom")
    min_req = 1 if targeted_question else 2
    if len(matched) < min_req:
        return {
            "signal": "unclear",
            "depth_level": 0,
            "note": (
                f"Answer lacked concrete repository file or symbol names "
                f"(found {len(matched)}, need >= {min_req}); downgraded to unclear."
            ),
            "follow_up": "Which file or function does that? Please name it.",
            "matched_identifiers": matched,
        }

    if depth >= 4 and len(matched) < 4:
        depth = 3
    return {
        "signal": "verified",
        "depth_level": max(1, depth),
        "note": None,
        "follow_up": None,
        "matched_identifiers": matched,
    }