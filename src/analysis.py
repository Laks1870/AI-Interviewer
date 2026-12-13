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
    raw = _run_git(
        repo_path,
        "log",
        ref,
        "-M",
        "--numstat",
        "--format=%x1e%H%x1f%ae%x1f%aI%x1f%s%x1f%b%x1d",
    )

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


def _parse_test_count_with_line(log_text: str) -> Optional[tuple[int, str]]:
    """Extract (passing_test_count, exact_log_line) from a build or run log."""
    if not log_text:
        return None

    lines = log_text.splitlines()

    # 1. Node test runner: requires both "# tests N" and "# pass N" (and no failures)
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

    # 2. Python unittest: "Ran N tests in ..." followed by "OK"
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

    # 3. Custom runner: "N passed, 0 failed"
    for line in lines:
        stripped = line.strip()
        m_custom = re.search(r"\b(\d+)\s+passed,\s*0\s+failed\b", stripped, re.IGNORECASE)
        if m_custom:
            return int(m_custom.group(1)), stripped

    return None


def parse_test_count(log_text: str) -> Optional[int]:
    """Return the passing test count parsed from log_text, or None if not found."""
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

_NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

_UNIT_TO_DAYS: dict[str, float] = {
    "day": 1.0,
    "days": 1.0,
    "week": 7.0,
    "weeks": 7.0,
    "month": 30.0,
    "months": 30.0,
    "year": 365.0,
    "years": 365.0,
}

_DURATION_CLAIM_RE = re.compile(
    r"\b(?:over|for|across|spanning)\s+"
    r"(?:(?:about|nearly|roughly|almost|around)\s+)?"
    r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+"
    r"(days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)

# Conservative duration contradiction thresholds (documented in doc/heuristics.md)
DURATION_CONTRADICT_MIN_CLAIMED_DAYS = 14.0
DURATION_CONTRADICT_MAX_SPAN_DAYS = 1.0
DURATION_VERIFY_MIN_RATIO = 0.5

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split a resume bullet into sentences without breaking dotted tokens like Node.js."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    # Rejoin if a sentence ended with a common abbreviation like "e.g." or "i.e."
    merged: list[str] = []
    for part in parts:
        if merged and re.search(r"\b(?:e\.g|i\.e|etc|vs)\.$", merged[-1], re.IGNORECASE):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _clean_fragment(fragment: str) -> str:
    """Trim leading/trailing punctuation and conjunctions."""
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
    """Turn a matched test-count phrase into a clean, readable claim phrase."""
    text = matched_text.strip()
    if text and text[0].isdigit():
        return f"Has {text}"
    return text[0].upper() + text[1:] if text else text


def _format_remainder_claim(remainder: str) -> str:
    """Rewrite a dangling remainder clause into a clean standalone claim phrase."""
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


def check_duration_claim(
    sentence: Optional[str],
    git_span_days: Optional[float],
    commit_count: int = 0,
) -> dict:
    """Compare a claimed duration ('over three months') against the repository's git span."""
    empty = {
        "status": "unverifiable",
        "claimed_days": None,
        "git_span_days": git_span_days,
        "matched_phrase": None,
        "matched_span": None,
    }
    if not sentence or git_span_days is None:
        return empty

    match = _DURATION_CLAIM_RE.search(sentence)
    if match is None:
        return empty

    raw_num = match.group(1).lower()
    unit = match.group(2).lower()
    num = int(raw_num) if raw_num.isdigit() else _NUMBER_WORDS.get(raw_num)
    if num is None or unit not in _UNIT_TO_DAYS:
        return empty

    claimed_days = round(num * _UNIT_TO_DAYS[unit], 1)
    status = "unverifiable"
    if (
        claimed_days >= DURATION_CONTRADICT_MIN_CLAIMED_DAYS
        and git_span_days <= DURATION_CONTRADICT_MAX_SPAN_DAYS
    ):
        status = "contradicted"
    elif claimed_days > 0 and git_span_days >= claimed_days * DURATION_VERIFY_MIN_RATIO:
        status = "verified"

    return {
        "status": status,
        "claimed_days": claimed_days,
        "git_span_days": git_span_days,
        "matched_phrase": match.group(0),
        "matched_span": match.span(),
        "commit_count": commit_count,
    }


def _strip_span_from_sentence(sentence: str, span: tuple[int, int]) -> str:
    """Remove a matched phrase from a sentence and clean leftover double spaces/commas."""
    start, end = span
    combined = sentence[:start].rstrip() + " " + sentence[end:].lstrip()
    combined = re.sub(r"\s+([,.;:])", r"\1", combined)
    combined = re.sub(r",\s*,+", ",", combined)
    combined = re.sub(r"\s{2,}", " ", combined).strip()
    return combined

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


def _normalize_keyword(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return w


def _extract_bugfix_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", text.lower())
    keywords: set[str] = set()
    for token in tokens:
        if token in _BUGFIX_STOPWORDS:
            continue
        norm = _normalize_keyword(token)
        if len(norm) >= 4 and norm not in _BUGFIX_STOPWORDS:
            keywords.add(norm)
    return keywords


def check_bugfix_claim(
    sentence: Optional[str],
    commits: Optional[list[Commit]],
) -> dict:
    """Match a 'found and fixed' bug claim against commit subjects via keyword overlap."""
    empty = {"status": "unverifiable", "commit_hashes": [], "matched_keywords": []}
    if not sentence or not commits or _BUGFIX_CLAIM_RE.search(sentence) is None:
        return empty

    claim_keywords = _extract_bugfix_keywords(sentence)
    if not claim_keywords:
        return empty
    
    scored: list[tuple[int, int, str, set[str]]] = []
    for commit in commits:
        subj_keywords = _extract_bugfix_keywords(commit.subject)
        full_keywords = _extract_bugfix_keywords(f"{commit.subject}\n{commit.body}")
        overlap = claim_keywords & full_keywords
        if not overlap:
            continue
        has_fix_word = 1 if _FIX_SUBJECT_RE.search(commit.subject) else 0
        subj_overlap = claim_keywords & subj_keywords
        if (has_fix_word and len(overlap) >= 1) or len(subj_overlap) >= 2:
            scored.append((len(overlap), has_fix_word, commit.hash, overlap))
    if not scored:
        return empty

    # Greedy set cover: pick best matching commits covering distinct bug keywords
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected_hashes: list[str] = []
    covered: set[str] = set()

    for _, has_fix_word, commit_hash, overlap in scored:
        new_terms = overlap - covered
        if not new_terms:
            continue
        if (has_fix_word and len(new_terms) >= 1) or len(new_terms) >= 2:
            selected_hashes.append(commit_hash)
            covered.update(overlap)

    if not selected_hashes:
        return empty

    return {
        "status": "verified",
        "commit_hashes": selected_hashes,
        "matched_keywords": sorted(covered),
    }
def split_and_check_claim(
    claim_text: Optional[str],
    log_texts: list[Optional[str]],
    git_span_days: Optional[float] = None,
    commit_count: int = 0,
    commits: Optional[list[Commit]] = None,
) -> list[dict]:
    """Split a resume bullet into sentences first, then check test-count, duration, and bug-fix claims.

    Every returned `resume_quote` is an exact verbatim substring of `claim_text`.
    """
    if not claim_text:
        return []

    entries: list[dict] = []
    for sentence in split_sentences(claim_text):
        # 1. Test-count check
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

        # 2. Duration check against git history span
        dur_check = check_duration_claim(sentence, git_span_days, commit_count)
        if dur_check["status"] != "unverifiable" and dur_check["matched_span"] is not None:
            phrase = dur_check["matched_phrase"]
            entries.append(
                {
                    "claim": (
                        f"Development timeline {phrase} "
                        f"(git history spans {git_span_days:.1f} days across {commit_count} commits)"
                    ),
                    "status": dur_check["status"],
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

        # 3. Bug-fix claim matched against commit subjects
        bug_check = check_bugfix_claim(sentence, commits)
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

        # 4. Default: keep complete sentence intact
        entries.append(
            {
                "claim": sentence,
                "status": "unverifiable",
                "resume_quote": sentence,
                "build_quote": None,
                "uses_git_evidence": False,
            }
        )

    return entries


def check_test_count_claim(
    claim_text: Optional[str],
    log_texts: list[Optional[str]],
) -> dict:
    """Compare a claimed test count against build/run logs."""
    if not claim_text:
        return {
            "status": "unverifiable",
            "claimed": None,
            "actual": None,
            "quote": None,
            "matched_span": None,
        }

    matches = list(_CLAIM_TEST_COUNT_RE.finditer(claim_text))
    if len(matches) != 1:
        return {
            "status": "unverifiable",
            "claimed": None,
            "actual": None,
            "quote": None,
            "matched_span": None,
        }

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