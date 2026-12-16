#!/usr/bin/env python3
"""Bonus pipeline: vague-JD detection -> public GitHub search -> deterministic repo verification.

Run separately from the interview harness (may use the internet):
    python3 scripts/bonus_pipeline.py path/to/job_description.md --out doc/bonus-result.json
    python3 scripts/bonus_pipeline.py path/to/job_description.md --no-verify
    python3 scripts/bonus_pipeline.py path/to/job_description.md --verbose --max-verify 10

Uses only public GitHub REST API data and shallow `git clone` of public repositories.
Honors the unauthenticated GitHub search rate limit (10 requests/minute).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat 
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (
    _JD_CAPABILITY_RULES,
    detect_repo_capabilities,
    scan_repo_technologies,
)

GITHUB_API = "https://api.github.com"
USER_AGENT = "ai-interviewer-bonus/1.0"

# Verification tuning
CLONE_DEPTH = 15            # enough history for Version Control capability + owner-commit fallback
MAX_REPO_SIZE_KB = 100_000  # skip repos > ~100 MB (clone too slow to be worth it)
SEARCH_LOOKBACK_DAYS = 180  # only consider repos pushed in the last 6 months
CLONE_TIMEOUT_S = 45

STAR_MIN = 5
STAR_MAX = 500

# --------------------------------------------------------------------------- JD parsing
_BULLET_RE = re.compile(r"^\s*[-*\u2022]\s+(.+)$")
_HEADING_RE = re.compile(r"^(#+)\s+(.+)$")
_MUST_MARKERS = re.compile(
    r"\b(?:must(?:\s+have)?|required|requirement|essential|minimum|need\s+to\s+have|"
    r"have\s+to|should\s+have|strong\s+experience)\b",
    re.I,
)
_GOOD_MARKERS = re.compile(
    r"\b(?:nice\s+to\s+have|bonus|plus|preferred|advantage(?:ous)?|helpful|"
    r"would\s+be\s+great|optional|good\s+to\s+have|extra|desired|ideally)\b",
    re.I,
)

_VAGUE_MIN_WORDS = 40
_VAGUE_MIN_BULLETS = 2
_VAGUE_MIN_CAP_HITS = 1

def _force_remove(func, path, _exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass
def _extract_bullets(text: str) -> list[tuple[str, str]]:
    """Return [(section_heading, bullet_text), ...] from markdown-ish JD text."""
    section = ""
    out: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        h = _HEADING_RE.match(line.strip())
        if h:
            section = h.group(2).strip().lower()
            continue
        m = _BULLET_RE.match(line)
        if m:
            out.append((section, m.group(1).strip()))
    return out


def _capability_hits(text: str) -> list[str]:
    hits: list[str] = []
    for label, jd_re, _, _, _ in _JD_CAPABILITY_RULES:
        if jd_re.search(text) and label not in hits:
            hits.append(label)
    return hits


def _classify_bullet(sec: str, bullet: str) -> str:
    """Return 'must' or 'good' — bullet-level markers win over section-level markers."""
    if _GOOD_MARKERS.search(bullet):
        return "good"
    if _MUST_MARKERS.search(bullet):
        return "must"
    if _GOOD_MARKERS.search(sec):
        return "good"
    if _MUST_MARKERS.search(sec):
        return "must"
    return "must"


def assess_jd(jd_text: str) -> dict:
    """Refuse vague JDs, otherwise split into must-have and good-to-have."""
    words = re.findall(r"[A-Za-z0-9]+", jd_text)
    if len(words) < _VAGUE_MIN_WORDS:
        return {
            "verdict": "too_vague",
            "reason": "Job description is too short (< %d words); cannot extract concrete requirements." % _VAGUE_MIN_WORDS,
            "must_have": [], "good_to_have": [],
            "must_have_capabilities": [], "good_to_have_capabilities": [],
        }
    bullets = _extract_bullets(jd_text)
    if len(bullets) < _VAGUE_MIN_BULLETS:
        return {
            "verdict": "too_vague",
            "reason": "Fewer than %d bulleted requirements found; not enough structure to split must-have vs good-to-have." % _VAGUE_MIN_BULLETS,
            "must_have": [], "good_to_have": [],
            "must_have_capabilities": [], "good_to_have_capabilities": [],
        }
    all_cap_hits: list[str] = []
    for _, b in bullets:
        all_cap_hits.extend(_capability_hits(b))
    if len(set(all_cap_hits)) < _VAGUE_MIN_CAP_HITS:
        return {
            "verdict": "too_vague",
            "reason": "No concrete technologies, tools, or platforms recognized in requirement bullets.",
            "must_have": [], "good_to_have": [],
            "must_have_capabilities": [], "good_to_have_capabilities": [],
        }

    must_have: list[str] = []
    good_to_have: list[str] = []
    for sec, b in bullets:
        kind = _classify_bullet(sec, b)
        (good_to_have if kind == "good" else must_have).append(b)

    must_caps: list[str] = []
    for b in must_have:
        for c in _capability_hits(b):
            if c not in must_caps:
                must_caps.append(c)
    good_caps: list[str] = []
    for b in good_to_have:
        for c in _capability_hits(b):
            if c not in good_caps and c not in must_caps:
                good_caps.append(c)

    return {
        "verdict": "ok",
        "reason": "Extracted %d must-have and %d good-to-have requirement(s)." % (len(must_have), len(good_to_have)),
        "must_have": must_have, "good_to_have": good_to_have,
        "must_have_capabilities": must_caps, "good_to_have_capabilities": good_caps,
    }


# --------------------------------------------------------------------------- GitHub search
_LANG_BY_CAP = {
    "Python": ["Python"],
    "JavaScript/TypeScript": ["JavaScript", "TypeScript"],
    "Go": ["Go"],
    "Java": ["Java"],
    "C/C++": ["C++", "C"],
    "HTML/CSS": ["HTML"],
}
_TOPIC_BY_CAP = {
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes"],
    "Redis": ["redis"],
    "PostgreSQL": ["postgresql"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb"],
    "GraphQL": ["graphql"],
    "Kafka": ["kafka"],
    "JWT": ["jwt"],
    "REST APIs": ["rest-api", "fastapi"],
}


def _gh_get(path: str, params: dict | None = None):
    url = GITHUB_API + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json",
    })
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def _search_queries(must_caps: list[str]) -> list[str]:
    """Build GitHub search qualifiers from must-have capabilities (topics first)."""
    topic_qs: list[str] = []
    lang_qs: list[str] = []
    for cap in must_caps:
        for topic in _TOPIC_BY_CAP.get(cap, []):
            topic_qs.append("topic:" + topic)
        for lang in _LANG_BY_CAP.get(cap, []):
            lang_qs.append("language:" + lang)
    seen = set()
    out: list[str] = []
    for q in topic_qs + lang_qs:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out[:5]


def search_repos(must_caps: list[str], per_page: int = 15) -> list[dict]:
    """Search public non-fork user-owned repos, sorted by push recency."""
    queries = _search_queries(must_caps)
    if not queries:
        print("[search] No searchable language/topic for must-have capabilities; skipping.", file=sys.stderr)
        return []
    cutoff = (datetime.utcnow() - timedelta(days=SEARCH_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    repos: list[dict] = []
    for i, query in enumerate(queries):
        full_q = "%s fork:false stars:%d..%d pushed:>%s" % (query, STAR_MIN, STAR_MAX, cutoff)
        try:
            data = _gh_get("/search/repositories", {
                "q": full_q, "sort": "pushed", "order": "desc", "per_page": per_page,
            })
        except urllib.error.HTTPError as exc:
            print("[search] %r HTTP %s" % (full_q, exc.code), file=sys.stderr)
            continue
        except Exception as exc:
            print("[search] %r failed: %s" % (full_q, exc), file=sys.stderr)
            continue
        items = data.get("items", []) if isinstance(data, dict) else []
        for item in items:
            if item.get("fork"):
                continue
            owner = item.get("owner") or {}
            if owner.get("type") != "User":
                continue
            repos.append(item)
        if i < len(queries) - 1:
            time.sleep(10.0)  # stay under 10/min unauth search rate limit
    seen = set()
    uniq: list[dict] = []
    for r in repos:
        fn = r.get("full_name")
        if fn and fn not in seen:
            seen.add(fn)
            uniq.append(r)
    return uniq


# --------------------------------------------------------------------------- verification
def _clone_shallow(repo_url: str, dst: str, depth: int = CLONE_DEPTH) -> bool:
    """Clone with enough depth to see meaningful git history; never blocks on credentials."""
    try:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_ASKPASS"] = "echo"
        subprocess.run(
            ["git", "clone", "--depth", str(depth), "--quiet", "--single-branch",
             "--no-tags", repo_url, dst],
            check=True, capture_output=True, text=True,
            timeout=CLONE_TIMEOUT_S, env=env,
        )
        return True
    except Exception:
        return False


def _owner_commits_api(owner: str, repo: str, login: str) -> int:
    """Count commits by the repo owner via the GitHub API (up to 30)."""
    try:
        data = _gh_get("/repos/%s/%s/commits" % (owner, repo),
                       {"author": login, "per_page": 30})
        return len(data) if isinstance(data, list) else 0
    except Exception:
        return 0


def _local_owner_commits(dst: str, ref: str, owner_login: str) -> int:
    """Count commits in the local shallow clone attributable to the owner (email or name)."""
    try:
        raw = subprocess.run(
            ["git", "-C", dst, "log", "--format=%ae%x1f%an", ref],
            capture_output=True, text=True, timeout=15,
        ).stdout
    except Exception:
        return 0
    needle = owner_login.lower()
    count = 0
    for line in raw.splitlines():
        parts = line.split("\x1f")
        email = parts[0].lower() if parts else ""
        name = parts[1].lower() if len(parts) > 1 else ""
        if needle in email or needle in name:
            count += 1
    return count


def _expected_languages(must_caps: list[str]) -> set[str]:
    """Lowercased primary-language names implied by must-have language capabilities."""
    langs: set[str] = set()
    for cap in must_caps:
        for lang in _LANG_BY_CAP.get(cap, []):
            langs.add(lang.lower())
    return langs


def verify_repo(repo: dict, must_caps: list[str]) -> dict:
    """Clone public repo, run deterministic capability checks, delete afterwards."""
    owner = repo["owner"]["login"]
    if repo["owner"].get("type") != "User":
        return {"verified": False, "reason": "not_user_owned"}
    if repo.get("fork"):
        return {"verified": False, "reason": "fork"}
    size_kb = repo.get("size") or 0
    if size_kb > MAX_REPO_SIZE_KB:
        return {"verified": False, "reason": "repo_too_large"}

    tmp = tempfile.mkdtemp(prefix="bonus_verify_")
    try:
        dst = os.path.join(tmp, "repo")
        if not _clone_shallow(repo["clone_url"], dst):
            return {"verified": False, "reason": "clone_failed"}
        ref = "HEAD"
        head = subprocess.run(["git", "-C", dst, "rev-parse", ref],
                              capture_output=True, text=True).stdout.strip()
        paths = subprocess.run(["git", "-C", dst, "ls-tree", "-r", "--name-only", ref],
                               capture_output=True, text=True).stdout.splitlines()
        commit_count_raw = subprocess.run(["git", "-C", dst, "rev-list", "--count", ref],
                                          capture_output=True, text=True).stdout.strip()
        commit_count = int(commit_count_raw or 0)
        tech_scan = scan_repo_technologies(dst, ref)
        caps = detect_repo_capabilities(
            dst, repo["name"], paths, tech_scan, "unknown", head,
            ref=ref, commit_count=commit_count,
        )
        verified_caps = set(caps["verified"].keys())
        matched_caps = [c for c in must_caps if c in verified_caps]

        # Soundness threshold: require at least half of the must-haves in committed code,
        # and at least 2 when the JD lists multiple must-haves.
        min_needed = max(2, ceil(len(must_caps) / 2)) if len(must_caps) >= 2 else 1

        primary_language = (repo.get("language") or "").strip()
        expected_langs = _expected_languages(must_caps)
        language_matches_primary = (
            (not expected_langs)
            or primary_language.lower() in expected_langs
        )
        if not language_matches_primary and len(must_caps) >= 2:
            min_needed = min(len(must_caps), min_needed + 1)

        # Count owner commits locally first to avoid burning GitHub API quota
        owner_commits = _local_owner_commits(dst, ref, owner)
        if owner_commits == 0:
            owner_commits = _owner_commits_api(owner, repo["name"], owner)

        passed = (
            len(matched_caps) >= min_needed
            and owner_commits > 0
        )
        if not passed and len(matched_caps) < min_needed:
            return {
                "verified": False, "reason": "below_threshold",
                "matched_caps": matched_caps, "must_have_count": len(must_caps),
                "min_needed": min_needed,
            }
        if owner_commits == 0:
            return {
                "verified": False, "reason": "owner_not_author",
                "matched_caps": matched_caps, "must_have_count": len(must_caps),
            }
        return {
            "verified": True,
            "matched_caps": matched_caps,
            "must_have_count": len(must_caps),
            "min_needed": min_needed,
            "all_verified_caps": sorted(verified_caps),
            "owner_login": owner,
            "owner_commits": owner_commits,
            "commit_count": commit_count,
            "primary_language": primary_language,
            "language_matches_primary": language_matches_primary,
            "tech_in_code": sorted(tech_scan["code_techs"].keys()),
        }
    finally:
        shutil.rmtree(tmp, onerror=_force_remove)


# --------------------------------------------------------------------------- pipeline
def run_pipeline(jd_path: str, max_candidates: int = 5,
                 verify: bool = True, verbose: bool = False,
                 max_verify: int = 10) -> dict:
    jd_text = Path(jd_path).read_text(encoding="utf-8", errors="replace")
    assessment = assess_jd(jd_text)
    result: dict = {
        "jd": assessment,
        "candidates": [],
        "searched": 0,
        "verification_summary": {},
    }
    if assessment["verdict"] == "too_vague":
        return result
    must_caps = assessment.get("must_have_capabilities") or []
    if not must_caps:
        result["jd"]["verdict"] = "too_vague"
        result["jd"]["reason"] = "Must-have requirements contained no recognized technology/platform to search on."
        return result

    repos = search_repos(must_caps)
    result["searched"] = len(repos)
    if verbose:
        print("[pipeline] searched %d candidate repo(s)" % len(repos), file=sys.stderr)

    if not verify:
        expected_langs = _expected_languages(must_caps)
        preview = [
            {
                "github": r["owner"]["login"],
                "profile": r["owner"]["html_url"],
                "repo": r["html_url"],
                "description": r.get("description") or "",
                "primary_language": r.get("language") or "",
                "stars": r.get("stargazers_count", 0),
                "pushed_at": r.get("pushed_at"),
                "unverified": True,
            }
            for r in repos[:max_candidates * 2]
        ]
        preview.sort(
            key=lambda c: (
                -(1 if expected_langs and c["primary_language"].lower() in expected_langs else 0),
                -c["stars"],
                c["repo"],
            )
        )
        result["candidates"] = preview
        return result

    # Pre-sort so matching-language, higher-star repos are verified first and we stop early.
    expected_langs = _expected_languages(must_caps)
    repos_sorted = sorted(
        repos,
        key=lambda r: (
            0 if expected_langs and (r.get("language") or "").lower() in expected_langs else 1,
            -(r.get("stargazers_count") or 0),
            r.get("full_name") or "",
        ),
    )

    candidates: list[dict] = []
    rejection_counts: dict[str, int] = {}
    attempts = 0
    max_attempts = min(max_verify, len(repos_sorted))

    for r in repos_sorted:
        if len(candidates) >= max_candidates or attempts >= max_verify:
            break
        attempts += 1
        if verbose:
            print("[verify] %d/%d trying %s (%s, %s stars)" % (
                attempts, max_attempts,
                r.get("full_name"), r.get("language") or "?", r.get("stargazers_count", 0),
            ), file=sys.stderr)
        v = verify_repo(r, must_caps)
        if not v.get("verified"):
            reason = v.get("reason", "unknown")
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            if verbose:
                print("[verify] skip %s — %s" % (r.get("full_name"), reason), file=sys.stderr)
            continue
        candidates.append({
            "github": v["owner_login"],
            "profile": r["owner"]["html_url"],
            "repo": r["html_url"],
            "description": r.get("description") or "",
            "primary_language": v["primary_language"],
            "language_matches_primary": v["language_matches_primary"],
            "stars": r.get("stargazers_count", 0),
            "pushed_at": r.get("pushed_at"),
            "matched_capabilities": v["matched_caps"],
            "must_have_count": v["must_have_count"],
            "min_needed": v["min_needed"],
            "verified_caps": v["all_verified_caps"],
            "owner_commits": v["owner_commits"],
            "commit_count": v["commit_count"],
            "reason": (
                "Verified %d/%d must-have capabilities in committed code (%s); "
                "primary language %s%s; %d owner-authored commit(s); profile %s."
                % (
                    len(v["matched_caps"]), v["must_have_count"],
                    ", ".join(v["matched_caps"]),
                    v["primary_language"] or "unknown",
                    "" if v["language_matches_primary"] else " (does not match JD languages)",
                    v["owner_commits"], r["owner"]["html_url"],
                )
            ),
        })

    candidates.sort(key=lambda c: (
        -(1 if c["language_matches_primary"] else 0),
        -len(c["matched_capabilities"]),
        -c["owner_commits"],
        -c["stars"],
        c["repo"],
    ))
    result["candidates"] = candidates
    result["verification_summary"] = {
        "searched": len(repos),
        "attempted": attempts,
        "verified": len(candidates),
        "rejected": sum(rejection_counts.values()),
        "rejection_reasons": rejection_counts,
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job_description", help="Path to a job description markdown file")
    ap.add_argument("--max-candidates", type=int, default=5)
    ap.add_argument("--max-verify", type=int, default=10,
                    help="Cap how many repos are cloned and verified (default 10)")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    ap.add_argument("--no-verify", action="store_true",
                    help="Skip repo cloning; return search hits only")
    ap.add_argument("--verbose", action="store_true",
                    help="Print per-repo verification progress/skips to stderr")
    args = ap.parse_args()
    result = run_pipeline(
        args.job_description, args.max_candidates,
        verify=not args.no_verify, verbose=args.verbose,
        max_verify=args.max_verify,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())