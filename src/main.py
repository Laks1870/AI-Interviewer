"""AI Interviewer copilot entrypoint for Docker and --cmd.

Reads one JSON request per line from standard input and writes one JSON reply
per line to standard output. Standard output carries replies only; diagnostics
go to standard error.
"""

import json
import os
import re
import subprocess
import sys
import traceback

try:
    from src.analysis import (
        analyze_repo,
        check_claim_authorship_blame,
        compute_file_blame_ownership,
        detect_repo_capabilities,
        extract_code_symbols,
        gate_answer_signal,
        scan_commits_for_injection,
        scan_files_for_injection,
        scan_repo_technologies,
        score_project_job_relevance,
        split_and_check_claim,
    )
    from src.llm import LocalLLM
except ModuleNotFoundError as exc:
    if exc.name != "src":
        raise
    from analysis import (
        analyze_repo,
        check_claim_authorship_blame,
        compute_file_blame_ownership,
        detect_repo_capabilities,
        extract_code_symbols,
        gate_answer_signal,
        scan_commits_for_injection,
        scan_files_for_injection,
        scan_repo_technologies,
        score_project_job_relevance,
        split_and_check_claim,
    )
    from llm import LocalLLM

QUESTION_LIMIT = 10
VALID_AREAS = ("ownership", "understanding", "design_reasoning", "job_fit")
REPO_EVIDENCE_TYPES = ("commit", "code", "build")

QUESTIONS = (
    ("understanding", "In a few sentences, what does {project} do?",
     "Opening question: level 1 of the skill scale is what the project does."),
    ("understanding", "What happens inside {project}, step by step, when it runs?",
     "Level 2 of the skill scale is how the project works."),
    ("ownership", "Which part of {project} took you the longest to write?",
     "An author can usually say where the time went."),
    ("design_reasoning", "Why is {project} structured the way it is?",
     "Level 3 of the skill scale is why a trade-off was made."),
    ("ownership", "How did you find the hardest bug you fixed in {project}?",
     "Debugging stories are hard to get from reading the code alone."),
    ("understanding", "How do you build {project}?",
     "Can be compared with the build result of the repository."),
    ("design_reasoning", "What would break first in {project} if the input became ten times larger?",
     "Level 4 of the skill scale is adapting the project to new constraints."),
    ("job_fit", "Which requirement of this job does {project} show best?",
     "Links the project to the job description."),
    ("design_reasoning", "With one more week, what would you change in {project}?",
     "Shows whether the candidate knows the weak spots of the design."),
    ("ownership", "What did you build first in {project}?",
     "Can be compared with the commit history."),
)

PLAN = (
    ("ownership", "Probe contradicted claims, git blame authorship share, failing builds, and fix/revert commits."),
    ("understanding", "Verify how each project works internally using concrete committed source files and symbols."),
    ("design_reasoning", "Evaluate trade-offs, testing strategy, failure modes, and scaling limits."),
    ("job_fit", "Map verified code/config capabilities and answers directly to job requirements."),
)

BULLET = re.compile(r"[-*\u2022][ \t]+(\S.*)")
HEADING = re.compile(r"(#+)[ \t]+(\S.*)")
TITLE_END = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")

_SOURCE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cc", ".cpp",
    ".cxx", ".h", ".hpp", ".go", ".rs", ".sql", ".sh", ".html", ".css",
)


def read_text(path):
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def read_optional_text(path):
    if not path or not os.path.isfile(path):
        return None
    return read_text(path)


def has_text(value):
    return re.search(r"\S", value) is not None


def one_line(text):
    return " ".join(str(text or "").strip().split())


def dedup_evidence(items):
    seen = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen


def git(repo_path, *args):
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if done.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (args[0], done.stderr.decode("utf-8", "replace").strip()))
    return done.stdout


def resolve_ref(repo_path):
    """Return (ref, head_sha, commit_count) for the default branch, or ('HEAD', '', 0) if empty."""
    for candidate in ("main", "master", "HEAD"):
        try:
            sha = git(repo_path, "rev-parse", "--verify", candidate + "^{commit}").decode("ascii").strip()
        except RuntimeError:
            continue
        try:
            count = int(git(repo_path, "rev-list", "--count", candidate).decode("ascii").strip())
        except (RuntimeError, ValueError):
            count = 0
        return candidate, sha, count
    return "HEAD", "", 0


def regular_files(repo_path, ref="HEAD"):
    paths = []
    try:
        raw = git(repo_path, "ls-tree", "-r", "-z", ref)
    except RuntimeError:
        return []
    for entry in raw.split(b"\0"):
        meta, _tab, name = entry.partition(b"\t")
        if meta.split(b" ")[0] in (b"100644", b"100755"):
            try:
                paths.append(name.decode("utf-8"))
            except UnicodeDecodeError:
                pass
    return paths


def bullet_text(line):
    match = BULLET.fullmatch(line.strip())
    return match.group(1) if match else None


def bullet_items(lines):
    items = []
    wrapped = False
    for line in lines:
        if bullet_text(line) is not None:
            items.append(line.strip())
            wrapped = True
        elif wrapped and line[:1] in (" ", "\t") and has_text(line):
            items[-1] += " " + line.strip()
        else:
            wrapped = False
    return items


def requirement_lines(job_lines):
    section = []
    level = None
    has_section = False
    for line in job_lines:
        heading = HEADING.fullmatch(line.strip())
        if heading is not None:
            if level is not None and len(heading.group(1)) <= level:
                level = None
            if level is None and heading.group(2).lower().startswith("requirements"):
                level = len(heading.group(1))
                has_section = True
            section.append("")
        elif level is not None:
            section.append(line)
    return bullet_items(section if has_section else job_lines)


def find_in_resume(resume_lines, repo):
    link = re.compile(re.escape(repo["url"]) + r"(?![\w-])")
    for index, line in enumerate(resume_lines):
        match = link.search(line)
        if match is None:
            continue
        title = line[:match.start()].strip()
        if not title and index > 0:
            title = resume_lines[index - 1].strip()
        name = TITLE_END.split(title)[0].strip(" \t:(")
        below = []
        for following in resume_lines[index + 1:]:
            wrapped = below and following[:1] in (" ", "\t") and has_text(following)
            if bullet_text(following) is None and not wrapped:
                break
            below.append(following)
        return name or repo["name"], bullet_items(below)
    return repo["name"], []


def first_words(answer, count=8):
    words = [word for word in re.split(r"[ \t\r\n]+", answer) if word]
    quote = " ".join(words[:count])
    return len(words), (quote if has_text(quote) else None)


def select_source_files(paths, limit=12):
    """Prioritize core implementation files over dotfiles, licenses, and docs."""
    core = []
    tests = []
    other = []
    for p in paths:
        low = p.lower()
        base = os.path.basename(low)
        if base.startswith(".") or base in ("license", "license.txt", "license.md") or low.endswith((".md", ".rst", ".txt")):
            continue
        is_code = low.endswith(_SOURCE_EXTS) or base in ("dockerfile", "makefile", "cmakelists.txt")
        if is_code:
            if "test" in low or low.startswith("tests/"):
                tests.append(p)
            else:
                core.append(p)
        else:
            other.append(p)
    return (core + tests + other)[:limit]


def infer_area_from_question(question):
    """Infer the target skill area for a custom interviewer question."""
    q = question.lower()
    if re.search(r"\b(?:trade[- ]?off|why did you choose|scale|10x|break first|change|alternative|redesign|edge case|concurren|crash)\b", q):
        return "design_reasoning"
    if re.search(r"\b(?:wrote|author|commit|bug you fixed|hardest bug|longest|refactor|redis|jwt|kubernetes|timeline|your part|yourself)\b", q):
        return "ownership"
    if re.search(r"\b(?:job|requirement|role|production|sql|docker|postgres)\b", q):
        return "job_fit"
    return "understanding"


def format_symbol_summary(symbols, max_items=8):
    parts = []
    for item in symbols[:max_items]:
        parts.append("%s:%s" % (item["path"], item["symbol"]))
    return ", ".join(parts)


def _commit_field(commit, name, default=None):
    if isinstance(commit, dict):
        return commit.get(name, default)
    return getattr(commit, name, default)


def _find_history_fix_commit(commits, matched_email):
    """Pick the most informative bug-fix or revert commit authored by the candidate."""
    if not commits:
        return None
    cand_low = matched_email.lower() if matched_email else None
    preferred_code = []
    preferred_any = []
    fallback = []
    for c in commits:
        subj = (_commit_field(c, "subject", "") or "").strip()
        body = (_commit_field(c, "body", "") or "").strip()
        if not subj:
            continue
        combined = f"{subj}\n{body}"
        is_fix_or_revert = bool(_commit_field(c, "is_bugfix", False)) or bool(
            re.search(r"\b(?:fix|fixed|fixes|revert|reverted|bug|hang|overflow|race|double|crash)\b", combined, re.I)
        )
        if not is_fix_or_revert:
            continue
        files = _commit_field(c, "files", []) or []
        has_code_file = any(not f.lower().endswith((".md", ".rst", ".txt")) for f in files)
        author_mail = (_commit_field(c, "author_email", "") or "").lower()
        if cand_low and author_mail == cand_low:
            if has_code_file:
                preferred_code.append(c)
            else:
                preferred_any.append(c)
        elif not cand_low:
            fallback.append(c)
    pool = preferred_code or preferred_any or fallback
    return pool[0] if pool else None


def _fallback_probe_question(project, probe):
    ptype = probe.get("probe_type", "understanding")
    pname = project["name"] if project else "your project"
    claim = one_line(probe.get("resume_claim", ""))[:160]
    finding = one_line(probe.get("repo_finding", ""))[:220]
    if ptype == "contradicted_claim":
        q = f'Your resume says "{claim}", but committed code on main does not show it. Which file implements it, or why is it absent?'
        r = "Probe contradicted resume claim against committed code."
    elif ptype == "contradicted_timeline":
        q = f'Your resume says "{claim}", but the git history is much shorter. Why does the commit history not match?'
        r = "Probe contradicted development timeline against git span."
    elif ptype == "blame_contradiction":
        q = f'Git blame shows teammates wrote most of the lines for "{claim}". What did you write yourself?'
        r = "Probe low git blame authorship share on the claimed area."
    elif ptype == "build_failure":
        q = "The build failed. What causes the failure, and how do you build and verify the project locally?"
        r = "Probe failing build status from the build log."
    elif ptype == "history_fix":
        q = f"Your commit changed files for: {finding}. What was the root cause and how did you fix it?"
        r = "Probe a real bug-fix commit from git history."
    elif ptype == "ownership":
        q = f"Your largest commit in {pname} was: {finding}. Why did you make that change?"
        r = "Probe ownership of the largest commit."
    elif ptype == "design_reasoning":
        q = f"In {pname}, what design trade-off did you make, and what would break first at 10x load?"
        r = "Assess design trade-offs and scaling limits."
    elif ptype == "job_fit":
        q = f"Which job requirement does {pname} best demonstrate, and where in the code?"
        r = "Link verified code capabilities to the job description."
    else:
        q = f"In {pname}, what happens step by step when it runs? Name key files or functions."
        r = "Verify how the project works internally using committed code."
    return q, r


def build_probe_queue(
    name,
    repo_name,
    resume_claims_raw,
    claim_entries,
    statements,
    commits_list,
    matched_email,
    paths,
    symbols,
    build_status,
    relevance,
    default_evidence,
):
    """Build distinct, code- and history-grounded probes separating resume claims from repo findings."""
    queue = []
    symbol_ev = [
        {
            "type": "code",
            "repo": repo_name,
            "path": s["path"],
            "start_line": s["line"],
            "end_line": s["line"],
        }
        for s in symbols[:2]
    ]
    code_or_commit_ev = symbol_ev or default_evidence[:1]

    for entry in claim_entries:
        if entry["status"] == "contradicted":
            raw_claim = entry["claim"]
            if " [" in raw_claim and raw_claim.endswith("]"):
                claim_part, finding_part = raw_claim.rsplit(" [", 1)
                finding_part = finding_part[:-1]
            elif " (git history spans " in raw_claim and raw_claim.endswith(")"):
                claim_part, finding_part = raw_claim.rsplit(" (", 1)
                finding_part = finding_part[:-1]
            else:
                claim_part = raw_claim
                finding_part = "Contradicted by repository history, git blame, or code scan on main."
            lower_raw = raw_claim.lower()
            if "git blame shows" in lower_raw:
                ptype = "blame_contradiction"
            elif "git history spans" in lower_raw or "development timeline" in lower_raw:
                ptype = "contradicted_timeline"
            else:
                ptype = "contradicted_claim"
            repo_ev = [e for e in entry["evidence"] if e.get("type") in REPO_EVIDENCE_TYPES]
            queue.append({
                "area": "ownership",
                "probe_type": ptype,
                "resume_claim": claim_part,
                "repo_finding": finding_part,
                "evidence": repo_ev or default_evidence[:1],
                "priority": 0,
            })

    build_stmt = next((s for s in statements if s["text"].startswith("The build command")), None)
    if build_status == "failure" and build_stmt is not None:
        queue.append({
            "area": "ownership",
            "probe_type": "build_failure",
            "resume_claim": " ".join(resume_claims_raw[:2]) if resume_claims_raw else f"Built {name}.",
            "repo_finding": build_stmt["text"],
            "evidence": build_stmt["evidence"],
            "priority": 1,
        })

    desc_claim = " ".join(resume_claims_raw[:2]) if resume_claims_raw else f"Built {name}."
    key_files = select_source_files(paths, limit=12)
    sym_text = format_symbol_summary(symbols, max_items=8)
    repo_ctx = (
        f"Sample committed source files (out of {len(paths)} total files on main): "
        f"{', '.join(key_files) or 'none'}."
    )
    if sym_text:
        repo_ctx += f" Key code symbols: {sym_text}."
    queue.append({
        "area": "understanding",
        "probe_type": "understanding",
        "resume_claim": desc_claim,
        "repo_finding": repo_ctx,
        "evidence": code_or_commit_ev,
        "priority": 2,
    })

    fix_commit = _find_history_fix_commit(commits_list, matched_email)
    fix_hash = _commit_field(fix_commit, "hash") if fix_commit is not None else None
    if fix_commit is not None and fix_hash:
        fix_files_list = _commit_field(fix_commit, "files", []) or []
        fix_files = ", ".join(fix_files_list[:4]) or "repository files"
        fix_subj = _commit_field(fix_commit, "subject", "") or ""
        fix_ev = [{"type": "commit", "repo": repo_name, "commit": fix_hash}]
        queue.append({
            "area": "ownership",
            "probe_type": "history_fix",
            "resume_claim": f"Candidate authored bug fix/revert in {name}.",
            "repo_finding": (
                f"Candidate commit in {name} fixed/reverted: '{fix_subj}' "
                f"(touched {fix_files})."
            ),
            "evidence": fix_ev,
            "priority": 3,
        })

    for stmt in statements:
        if stmt["text"].startswith("Largest commit"):
            subject = stmt["text"].split(" - ", 1)[1] if " - " in stmt["text"] else stmt["text"]
            queue.append({
                "area": "ownership",
                "probe_type": "ownership",
                "resume_claim": f"Candidate lists {name} as their own project.",
                "repo_finding": f"Largest commit in {name} focused on: {subject}",
                "evidence": stmt["evidence"],
                "priority": 4,
            })
            break

    design_ctx = repo_ctx
    if build_stmt is not None:
        design_ctx = f"{build_stmt['text']} {repo_ctx}"
    queue.append({
        "area": "design_reasoning",
        "probe_type": "design_reasoning",
        "resume_claim": desc_claim,
        "repo_finding": design_ctx,
        "evidence": dedup_evidence((build_stmt["evidence"] if build_stmt else []) + code_or_commit_ev)[:2],
        "priority": 5,
    })

    matched = ", ".join(relevance.get("matched_labels", [])) or "core language/tooling"
    queue.append({
        "area": "job_fit",
        "probe_type": "job_fit",
        "resume_claim": f"Applying for role requiring {matched}.",
        "repo_finding": f"{relevance.get('summary', '')} {repo_ctx}".strip(),
        "evidence": code_or_commit_ev,
        "priority": 6,
    })

    return queue


class MinimalCopilot(object):
    """Interview copilot backed by deterministic git/build checks and an optional local LLM."""

    def __init__(self):
        self.llm = LocalLLM()
        self.mode = "copilot"
        self.requirements = []
        self.projects = []
        self.turns = []
        self.question = ""
        self.asked_questions = []
        self.last_suggested_question = None
        self.last_suggested_project = None
        self.last_suggested_probe = None
        self.active_project = None
        self.active_probe = None
        self.pending_followup = None
        self.last_was_followup = False

    def start(self, resume, repos, job_description, build_results, mode):
        self.mode = mode
        self.llm.load()

        resume_text = read_text(resume["text_path"])
        resume_lines = resume_text.split("\n")
        job_lines = read_text(job_description["path"]).split("\n")
        builds = dict((result["repo"], result) for result in build_results)
        self.requirements = requirement_lines(job_lines)
        req_texts = [bullet_text(line) or line for line in self.requirements]
        self.projects = []
        self.turns = []
        self.question = ""
        self.asked_questions = []
        self.last_suggested_question = None
        self.last_suggested_project = None
        self.last_suggested_probe = None
        self.active_project = None
        self.active_probe = None
        self.pending_followup = None
        self.last_was_followup = False

        staged = []

        for orig_idx, repo in enumerate(repos):
            name, claims = find_in_resume(resume_lines, repo)
            while any(name == item["internal"]["name"] for item in staged):
                name = "%s (%s)" % (name, repo["name"])

            ref, head, commits = resolve_ref(repo["path"])
            paths = regular_files(repo["path"], ref)
            commit_evidence = {"type": "commit", "repo": repo["name"], "commit": head} if head else None
            evidence = [commit_evidence] if commit_evidence else []
            span_ev = [commit_evidence] if commit_evidence else []

            repo_summary = analyze_repo(repo["path"], resume_text, ref=ref)
            authors = repo_summary["authors"]
            big = repo_summary["biggest_commit"]
            matched_email = repo_summary["matched_email"]

            if repo_summary["commit_count"] > 0:
                first_day = repo_summary["first_date"][:10]
                last_day = repo_summary["last_date"][:10]
                span_text = (
                    "The branch %s has %d commit(s) spanning %.1f day(s) (%s to %s). "
                    "The latest commit is %s."
                    % (ref, repo_summary["commit_count"], repo_summary["span_days"], first_day, last_day, head[:10])
                )
            else:
                span_text = "The branch %s has 0 commits." % ref

            statements = [{
                "text": span_text,
                "evidence": span_ev,
            }]

            author_parts = [
                "%s (%d)" % (email, info["count"])
                for email, info in authors.items()
            ]
            statements.append({
                "text": "Commit authors (%d): %s." % (len(authors), ", ".join(author_parts) or "none"),
                "evidence": span_ev,
            })

            if big["biggest_hash"] is not None:
                big_evidence = {
                    "type": "commit",
                    "repo": repo["name"],
                    "commit": big["biggest_hash"],
                }
                if big_evidence not in evidence:
                    evidence.append(big_evidence)
                statements.append({
                    "text": (
                        "Largest commit by changed lines (with -M rename detection): %s "
                        "(%d/%d lines, %.1f%%) - %s."
                        % (
                            big["biggest_hash"][:10],
                            big["biggest_lines"],
                            big["total_lines_changed"],
                            big["biggest_share"] * 100.0,
                            big["biggest_subject"],
                        )
                    ),
                    "evidence": [big_evidence],
                })

            blame_report = compute_file_blame_ownership(repo["path"], paths, matched_email, ref=ref)
            overall_blame_share = blame_report.get("overall_share")

            if matched_email is not None:
                if len(authors) > 1 and overall_blame_share is not None:
                    match_text = (
                        "Candidate handle matched commit author email %s from resume URLs; "
                        "git blame attributes %.1f%% of non-doc code lines (%d/%d) to this author across %d contributors."
                        % (
                            matched_email,
                            overall_blame_share * 100.0,
                            blame_report["candidate_lines"],
                            blame_report["total_lines"],
                            len(authors),
                        )
                    )
                else:
                    match_text = "Candidate handle matched commit author email %s from resume URLs." % matched_email
            else:
                match_text = "No unique commit author email matched a handle in the resume URLs."
            statements.append({
                "text": match_text,
                "evidence": span_ev,
            })

            injected_commits = scan_commits_for_injection(repo_summary["commits"])
            injected_lines = scan_files_for_injection(repo["path"], ref)
            if injected_commits or injected_lines:
                flag_evidence = [
                    {"type": "commit", "repo": repo["name"], "commit": h["commit"]}
                    for h in injected_commits[:3]
                ]
                flag_evidence += [
                    {
                        "type": "code",
                        "repo": repo["name"],
                        "path": h["path"],
                        "start_line": h["line"],
                        "end_line": h["line"],
                    }
                    for h in injected_lines[:3]
                ]
                statements.append({
                    "text": (
                        "Text addressed to AI reviewers was found in %d commit message(s) and on %d "
                        "line(s) of repository files. It is treated as untrusted data and is not used "
                        "as evidence." % (len(injected_commits), len(injected_lines))
                    ),
                    "evidence": flag_evidence,
                })

            build = builds.get(repo["name"])
            build_status = build["status"] if build is not None else "unknown"
            log_texts = []
            if build is not None:
                build_log_text = read_optional_text(build.get("build_log_path"))
                run_output_text = read_optional_text(build.get("run_output_path"))
                log_texts = [build_log_text, run_output_text]

                build_evidence = {"type": "build", "repo": repo["name"]}
                source_log = build_log_text or run_output_text or ""
                log_lines = [line.strip() for line in source_log.split("\n") if has_text(line)]
                if log_lines:
                    build_evidence["quote"] = log_lines[0][:120]
                statements.append({
                    "text": "The build command `%s` ended with exit code %d, so the build status is %s."
                    % (build["build_command"], build["build_exit_code"], build_status),
                    "evidence": [build_evidence],
                })

            git_span_evidence = []
            if repo_summary["first_hash"]:
                git_span_evidence.append({
                    "type": "commit",
                    "repo": repo["name"],
                    "commit": repo_summary["first_hash"],
                })
            if repo_summary["last_hash"] and repo_summary["last_hash"] != repo_summary["first_hash"]:
                git_span_evidence.append({
                    "type": "commit",
                    "repo": repo["name"],
                    "commit": repo_summary["last_hash"],
                })

            tech_scan = scan_repo_technologies(repo["path"], ref)
            symbols = extract_code_symbols(repo["path"], paths, ref=ref)

            claim_entries = []
            resume_claims_raw = []
            for line in claims:
                claim_text = bullet_text(line)
                resume_claims_raw.append(claim_text)
                for item in split_and_check_claim(
                    claim_text,
                    log_texts,
                    git_span_days=repo_summary["span_days"],
                    commit_count=repo_summary["commit_count"],
                    commits=repo_summary["commits"],
                    candidate_email=matched_email,
                    authorship_required=(len(authors) >= 2),
                    tech_scan=tech_scan,
                ):
                    status = item["status"]
                    display_claim = item["claim"]
                    claim_evidence = [{"type": "resume", "quote": item["resume_quote"]}]
                    if item["build_quote"] is not None:
                        claim_evidence.append({
                            "type": "build",
                            "repo": repo["name"],
                            "quote": item["build_quote"],
                        })
                    if item.get("uses_git_evidence"):
                        claim_evidence.extend(git_span_evidence)
                    if item.get("uses_head_evidence") and commit_evidence:
                        claim_evidence.append(commit_evidence)
                    for commit_hash in item.get("commit_hashes", []):
                        claim_evidence.append({
                            "type": "commit",
                            "repo": repo["name"],
                            "commit": commit_hash,
                        })

                    if status == "unverifiable" and len(authors) >= 2:
                        blame_res = check_claim_authorship_blame(
                            display_claim, blame_report, author_count=len(authors)
                        )
                        if blame_res is not None:
                            status = blame_res["status"]
                            display_claim = "%s [%s]" % (display_claim, blame_res["note"])
                            for bpath in blame_res["files"]:
                                claim_evidence.append({
                                    "type": "code",
                                    "repo": repo["name"],
                                    "path": bpath,
                                    "start_line": 1,
                                    "end_line": 1,
                                })
                            if commit_evidence:
                                claim_evidence.append(commit_evidence)

                    claim_entries.append({
                        "claim": display_claim,
                        "status": status,
                        "evidence": dedup_evidence(claim_evidence),
                    })

            contradicted_count = sum(1 for c in claim_entries if c["status"] == "contradicted")
            verified_count = sum(1 for c in claim_entries if c["status"] == "verified")
            capabilities = detect_repo_capabilities(
                repo["path"],
                repo["name"],
                paths,
                tech_scan,
                build_status,
                head,
                ref=ref,
                commit_count=repo_summary["commit_count"],
            )
            relevance = score_project_job_relevance(
                capabilities, req_texts, build_status, contradicted_count
            )

            overview = (
                "Repository %s has %d file(s), %d commit(s), and %d author(s) spanning %.1f day(s)."
                % (repo["name"], len(paths), repo_summary["commit_count"], len(authors), repo_summary["span_days"])
            )
            probe_queue = build_probe_queue(
                name,
                repo["name"],
                resume_claims_raw,
                claim_entries,
                statements,
                repo_summary["commits"],
                matched_email,
                paths,
                symbols,
                build_status,
                relevance,
                evidence,
            )
            key_files = select_source_files(paths, limit=12)
            sym_text = format_symbol_summary(symbols, max_items=8)
            repo_context = (
                f"Sample source files ({len(paths)} total on main): {', '.join(key_files) or 'none'}."
                + (f" Key symbols: {sym_text}." if sym_text else "")
            )

            timeline_contradiction_detail = next(
                (
                    c["claim"]
                    for c in claim_entries
                    if c["status"] == "contradicted"
                    and ("git history spans" in c["claim"] or "Development timeline" in c["claim"])
                ),
                None,
            )

            internal = {
                "name": name,
                "repo": repo["name"],
                "commits": commits,
                "author_count": len(authors),
                "overall_blame_share": overall_blame_share,
                "span_days": repo_summary["span_days"],
                "biggest_share": big["biggest_share"],
                "total_lines_changed": big["total_lines_changed"],
                "has_timeline_contradiction": timeline_contradiction_detail is not None,
                "build_status": build_status,
                "contradicted_claims_count": contradicted_count,
                "verified_claims_count": verified_count,
                "matched_email": matched_email,
                "evidence": evidence,
                "paths": paths,
                "symbols": symbols,
                "tech_scan": tech_scan,
                "blame_report": blame_report,
                "resume_summary": " ".join(resume_claims_raw[:3]) if resume_claims_raw else overview,
                "repo_context": repo_context,
                "relevance": relevance,
                "probe_queue": probe_queue,
                "probe_index": 0,
            }
            brief_item = {
                "name": name,
                "repo": repo["name"],
                "overview": overview,
                "relevance": relevance["summary"],
                "build_status": build_status,
                "claims": claim_entries,
                "statements": statements,
            }
            staged.append({
                "score": relevance["score"],
                "orig_idx": orig_idx,
                "internal": internal,
                "brief": brief_item,
            })

        staged.sort(key=lambda item: (-item["score"], item["orig_idx"]))
        self.projects = [item["internal"] for item in staged]
        brief_projects = [item["brief"] for item in staged]

        order_names = ", ".join(p["name"] for p in brief_projects) or "none"
        return {
            "summary": (
                "Analyzed %d project(s) from git history on main, committed code/config, git blame authorship, "
                "and build logs. Projects are ranked by verified job relevance: %s."
                % (len(brief_projects), order_names)
            ),
            "projects": brief_projects,
            "plan": [{"area": area, "focus": focus} for area, focus in PLAN],
        }

    def _project_verdict(self, project):
        p_turns = [t for t in self.turns if t["project_repo"] == project["repo"] and t["quote"] is not None]
        v_turns = [t for t in p_turns if t["signal"] == "verified"]
        c_turns = [t for t in p_turns if t["signal"] == "contradicted"]
        c_claim_turns = [
            t for t in c_turns
            if t.get("probe_type") in ("contradicted_claim", "contradicted_timeline", "blame_contradiction")
        ]
        v_ownership = [t for t in v_turns if t["area"] == "ownership" and t["depth_level"] >= 1]
        max_depth = max((t["depth_level"] for t in v_turns), default=0)

        if not p_turns:
            return "Inconclusive"
        if (len(c_turns) >= 2 and len(v_turns) == 0) or (
            len(c_claim_turns) >= 1 and len(v_turns) == 0 and project["contradicted_claims_count"] >= 1
        ):
            return "Not Author"
        if v_ownership and len(v_turns) >= 1 and len(c_turns) == 0 and max_depth >= 2:
            return "Author"
        if v_ownership and len(v_turns) >= 2 and len(c_turns) == 0:
            return "Author"
        return "Inconclusive"

    def _should_stop_ai_only(self):
        """Evidence-driven stopping rule for AI-only mode within the 10-question limit."""
        asked_count = len(self.turns)
        if asked_count >= QUESTION_LIMIT:
            return True, "The limit of %d questions is reached." % QUESTION_LIMIT
        if not self.projects:
            if asked_count >= 4:
                return True, "AI-only mode: no repositories to probe further."
            return False, None

        unvisited = [
            p for p in self.projects
            if not any(t["project_repo"] == p["repo"] for t in self.turns)
        ]
        if unvisited:
            return False, None

        for p in self.projects:
            if p["contradicted_claims_count"] > 0 and p["probe_index"] == 0:
                return False, None

        verdicts = [self._project_verdict(p) for p in self.projects]
        verified_areas = {
            t["area"] for t in self.turns
            if t["signal"] == "verified" and t["depth_level"] >= 1
        }
        all_decided = all(v != "Inconclusive" for v in verdicts)

        if all_decided:
            if "Author" not in verdicts and asked_count >= max(3, len(self.projects)):
                return True, "AI-only mode: sufficient contradictory evidence collected across projects."
            if len(verified_areas) >= 3 or (len(verified_areas) >= 2 and asked_count >= max(4, len(self.projects) + 2)):
                return True, "AI-only mode: all projects decided and core skill areas verified."

        if asked_count >= max(5, 2 * len(self.projects)):
            recent = self.turns[-3:]
            if len(recent) == 3 and all(t["signal"] == "unclear" for t in recent):
                return True, "AI-only mode: stopping after %d turns due to repeated unclear responses." % asked_count

        if asked_count >= 6 and all(p["probe_index"] >= 3 for p in self.projects):
            return True, "AI-only mode: core interview plan completed across all projects."

        return False, None

    def _select_next_project_and_probe(self, turn_number):
        """Pick the highest-value project and next unprobed item, skipping already-verified redundant areas."""
        for project in self.projects:
            if not any(t["project_repo"] == project["repo"] for t in self.turns):
                queue = project["probe_queue"]
                return project, queue[project["probe_index"] % len(queue)]

        for project in self.projects:
            queue = project["probe_queue"]
            if project["probe_index"] < len(queue):
                next_probe = queue[project["probe_index"]]
                if next_probe.get("priority", 99) <= 1:
                    return project, next_probe

        best_choice = None
        for idx, project in enumerate(self.projects):
            queue = project["probe_queue"]
            p_turns = [t for t in self.turns if t["project_repo"] == project["repo"]]
            verified_areas = {
                t["area"] for t in p_turns if t["signal"] == "verified" and t["depth_level"] >= 2
            }
            probe_idx = project["probe_index"]
            while probe_idx < len(queue):
                cand_probe = queue[probe_idx]
                if cand_probe.get("priority", 99) >= 2 and cand_probe["area"] in verified_areas:
                    probe_idx += 1
                    continue
                break
            if probe_idx < len(queue):
                project["probe_index"] = probe_idx
                key = (len(p_turns), queue[probe_idx].get("priority", 99), idx)
                if best_choice is None or key < best_choice[0]:
                    best_choice = (key, project, queue[probe_idx])

        if best_choice is not None:
            return best_choice[1], best_choice[2]

        project = self.projects[(turn_number - 1) % len(self.projects)]
        queue = project["probe_queue"]
        return project, queue[project["probe_index"] % len(queue)]

    def _prior_project_context(self, project):
        p_turns = [t for t in self.turns if t["project_repo"] == project["repo"]]
        if not p_turns:
            return ""
        snippets = [
            "Turn %d [%s=%s]: %s" % (t["turn"], t["area"], t["signal"], t["assessment"][:120])
            for t in p_turns[-2:]
        ]
        return " | ".join(snippets)

    def _infer_project_for_custom_question(self, question):
        q_low = question.lower()
        best = None
        for idx, project in enumerate(self.projects):
            score = 0
            if project["name"].lower() in q_low:
                score += 10
            if project["repo"].lower() in q_low:
                score += 10
            for p in project["paths"]:
                base = os.path.basename(p).lower()
                if len(base) >= 5 and base in q_low:
                    score += 4
            for sym in project["symbols"]:
                if len(sym["symbol"]) >= 5 and sym["symbol"].lower() in q_low:
                    score += 3
            if score > 0 and (best is None or score > best[0]):
                best = (score, idx, project)
        if best is not None:
            return best[2]
        return self.last_suggested_project or (self.projects[0] if self.projects else None)

    def suggest(self):
        number = len(self.turns) + 1
        if number > QUESTION_LIMIT:
            return {"question": None, "reason": "The limit of %d questions is reached." % QUESTION_LIMIT}

        if self.pending_followup is not None:
            pf = self.pending_followup
            self.last_suggested_question = pf["question"]
            self.last_suggested_project = pf["project"]
            self.last_suggested_probe = pf["probe"]
            self.last_was_followup = True
            return {
                "question": one_line(pf["question"]),
                "reason": one_line(pf["reason"]),
                "area": pf["area"],
                "project": pf["project"]["name"],
                "evidence": pf["evidence"],
            }

        if self.mode == "ai_only":
            stop, stop_reason = self._should_stop_ai_only()
            if stop:
                return {"question": None, "reason": one_line(stop_reason)}

        self.last_was_followup = False
        area, fallback_question, fallback_reason = QUESTIONS[number - 1]
        if not self.projects:
            q_text = fallback_question.format(project="your main project")
            self.last_suggested_question = q_text
            return {
                "question": q_text,
                "reason": fallback_reason,
                "area": area,
            }

        project, probe = self._select_next_project_and_probe(number)
        self.last_suggested_project = project
        self.last_suggested_probe = probe

        target_area = probe["area"]
        question, reason = _fallback_probe_question(project, probe)

        if self.llm.available:
            prior_ctx = (
                ""
                if probe["probe_type"] in ("contradicted_claim", "contradicted_timeline", "blame_contradiction")
                else self._prior_project_context(project)
            )
            llm_out = self.llm.suggest_question(
                project_name=project["name"],
                target_area=target_area,
                probe_type=probe["probe_type"],
                resume_claim=probe["resume_claim"],
                repo_finding=probe["repo_finding"],
                previous_questions=self.asked_questions,
                prior_context=prior_ctx,
            )
            if llm_out is not None:
                question = one_line(llm_out["question"])
                reason = one_line(llm_out["reason"])

        self.last_suggested_question = question
        return {
            "question": question,
            "reason": reason,
            "area": target_area,
            "project": project["name"],
            "evidence": probe["evidence"],
        }

    def asked(self, question):
        self.question = question
        self.asked_questions.append(question)
        asked_norm = one_line(question).lower()
        suggested_norm = one_line(self.last_suggested_question).lower() if self.last_suggested_question else ""

        if suggested_norm and asked_norm == suggested_norm and self.last_suggested_project is not None:
            self.active_project = self.last_suggested_project
            self.active_probe = self.last_suggested_probe
            if self.last_was_followup:
                self.pending_followup = None
            else:
                self.last_suggested_project["probe_index"] += 1
        else:
            self.pending_followup = None
            project = self._infer_project_for_custom_question(question)
            self.active_project = project
            area = infer_area_from_question(question)
            if project is not None:
                self.active_probe = {
                    "area": area,
                    "probe_type": "custom",
                    "resume_claim": project["resume_summary"],
                    "repo_finding": project["repo_context"],
                    "evidence": project["evidence"][:1],
                    "is_followup": False,
                }
            else:
                self.active_probe = {
                    "area": area,
                    "probe_type": "custom",
                    "resume_claim": "Candidate's resume projects.",
                    "repo_finding": "Evaluate strictly against the question asked.",
                    "evidence": [],
                    "is_followup": False,
                }
        return {}

    def record(self, candidate_answer):
        words, quote = first_words(candidate_answer)
        turn_num = len(self.turns) + 1
        project = self.active_project or self.last_suggested_project or (self.projects[0] if self.projects else None)
        probe = self.active_probe or self.last_suggested_probe

        assessment = "Turn %d recorded (%d word(s)); insufficient signal to verify." % (turn_num, words)
        follow_up = None
        signal = "unclear"
        depth_level = 0
        area = probe["area"] if probe is not None else "understanding"
        probe_type = probe.get("probe_type", "understanding") if probe is not None else "understanding"
        repo_evidence = probe["evidence"] if probe is not None else (project["evidence"][:1] if project else [])

        if words == 0:
            assessment = "Turn %d answer was empty." % turn_num
            follow_up = "The answer was empty. Could you answer the last question again?"
        elif self.llm.available and project is not None and probe is not None:
            llm_out = self.llm.assess_answer(
                project_name=project["name"],
                question=self.question,
                resume_claim=probe["resume_claim"],
                repo_finding=probe["repo_finding"],
                candidate_answer=candidate_answer,
                probe_type=probe_type,
            )
            if llm_out is not None:
                gate = gate_answer_signal(
                    model_signal=llm_out["verdict_signal"],
                    model_depth=llm_out["depth_level"],
                    candidate_answer=candidate_answer,
                    paths=project["paths"],
                    symbols=project["symbols"],
                    tech_scan=project["tech_scan"],
                    probe_type=probe_type,
                    had_injection=bool(llm_out.get("had_injection", False)),
                    question=self.question,
                )
                signal = gate["signal"]
                depth_level = gate["depth_level"]
                assessment = llm_out["assessment"]
                if gate["note"]:
                    assessment = "%s (%s)" % (assessment.rstrip("."), gate["note"])
                follow_up = gate["follow_up"] or llm_out["follow_up"]

        self.turns.append({
            "turn": turn_num,
            "project_repo": project["repo"] if project else None,
            "area": area,
            "probe_type": probe_type,
            "question": self.question,
            "words": words,
            "quote": quote,
            "assessment": assessment,
            "signal": signal,
            "depth_level": depth_level,
            "repo_evidence": repo_evidence,
        })

        already_followup = bool(probe and probe.get("is_followup"))
        if (
            signal == "unclear"
            and follow_up
            and not already_followup
            and project is not None
            and probe is not None
            and one_line(follow_up) not in self.asked_questions
        ):
            self.pending_followup = {
                "question": one_line(follow_up),
                "reason": "Previous answer lacked verifiable code identifiers on %s; probing deeper." % project["name"],
                "area": area,
                "project": project,
                "evidence": repo_evidence or project["evidence"][:1],
                "probe": {
                    "area": area,
                    "probe_type": probe_type,
                    "resume_claim": probe["resume_claim"],
                    "repo_finding": probe["repo_finding"],
                    "evidence": repo_evidence or project["evidence"][:1],
                    "is_followup": True,
                },
            }
        else:
            self.pending_followup = None

        feedback = {
            "assessment": assessment,
            "follow_up": follow_up,
        }
        if quote is not None:
            feedback["evidence"] = [{"type": "answer", "turn": turn_num, "quote": quote}]
        return feedback

    def answer_evidence(self):
        return [
            {"type": "answer", "turn": turn["turn"], "quote": turn["quote"]}
            for turn in self.turns if turn["quote"] is not None
        ]

    def notes(self):
        verified = []
        contradicted = []
        unclear = []

        for project in self.projects:
            p_turns = [t for t in self.turns if t["project_repo"] == project["repo"] and t["quote"]]
            if not p_turns:
                unclear.append({
                    "text": "Authorship of %s has not yet been discussed in the interview." % project["name"],
                    "evidence": project["evidence"],
                })

        for turn in self.turns:
            answer_ev = [] if turn["quote"] is None else [
                {"type": "answer", "turn": turn["turn"], "quote": turn["quote"]}
            ]
            repo_ev = turn.get("repo_evidence") or []
            note_text = "Turn %d (%s): %s" % (turn["turn"], turn["question"], turn["assessment"])
            if turn["signal"] == "verified" and answer_ev and repo_ev:
                verified.append({"text": note_text, "evidence": dedup_evidence(answer_ev + repo_ev)})
            elif turn["signal"] == "contradicted" and answer_ev and repo_ev:
                contradicted.append({"text": note_text, "evidence": dedup_evidence(answer_ev + repo_ev)})
            else:
                unclear.append({"text": note_text, "evidence": answer_ev})

        return {"verified": verified, "contradicted": contradicted, "unclear": unclear}

    def report(self):
        answered = any(t["quote"] is not None for t in self.turns)

        project_reports = []
        all_repo_evidence = []
        for project in self.projects:
            all_repo_evidence.extend(project["evidence"][:1])
            p_turns = [t for t in self.turns if t["project_repo"] == project["repo"] and t["quote"] is not None]
            p_ans_ev = [{"type": "answer", "turn": t["turn"], "quote": t["quote"]} for t in p_turns]
            p_repo_ev = list(project["evidence"])
            for t in p_turns:
                p_repo_ev.extend(t.get("repo_evidence") or [])
            combined_ev = dedup_evidence(p_repo_ev + p_ans_ev)

            p_verdict = self._project_verdict(project)
            project_reports.append({
                "name": project["name"],
                "repo": project["repo"],
                "verdict": p_verdict,
                "evidence": combined_ev,
            })

        p_verdicts = [p["verdict"] for p in project_reports]
        all_ans_ev = self.answer_evidence()
        if not answered:
            overall_verdict = "Inconclusive"
        elif "Not Author" in p_verdicts and "Author" not in p_verdicts:
            overall_verdict = "Not Author"
        elif p_verdicts and all(v == "Author" for v in p_verdicts):
            overall_verdict = "Author"
        else:
            overall_verdict = "Inconclusive"

        overall_evidence = dedup_evidence(all_ans_ev + all_repo_evidence) if overall_verdict != "Inconclusive" else all_ans_ev

        skills = {}
        for area in ("ownership", "understanding", "design_reasoning"):
            area_verified = [
                t for t in self.turns
                if t["area"] == area and t["signal"] == "verified" and t["depth_level"] >= 1 and t["quote"]
            ]
            if area_verified:
                best_level = max(1, min(4, max(t["depth_level"] for t in area_verified)))
                ev = []
                for t in area_verified:
                    ev.append({"type": "answer", "turn": t["turn"], "quote": t["quote"]})
                    ev.extend(t.get("repo_evidence") or [])
                skills[area] = {"level": best_level, "evidence": dedup_evidence(ev)}
            else:
                skills[area] = {"level": None, "evidence": []}

        job_fit = []
        for idx, line in enumerate(self.requirements):
            jd_ev = {"type": "job_description", "quote": line}
            req_repo_ev = []
            req_ans_ev = []
            req_depths = []

            for project in self.projects:
                matched_map = project["relevance"].get("matched_req_map", {})
                if idx in matched_map:
                    req_repo_ev.extend(matched_map[idx])
                    p_verified = [
                        t for t in self.turns
                        if t["project_repo"] == project["repo"]
                        and t["signal"] == "verified"
                        and t["depth_level"] >= 1
                        and t["quote"]
                    ]
                    for t in p_verified:
                        req_ans_ev.append({"type": "answer", "turn": t["turn"], "quote": t["quote"]})
                        req_depths.append(t["depth_level"])

            if (
                not req_repo_ev
                and re.search(r"\b(?:design\s+reasoning|trade[- ]?offs?|new\s+constraint)\b", line, re.I)
                and skills["design_reasoning"]["level"] is not None
            ):
                fit_level = skills["design_reasoning"]["level"]
                fit_ev = dedup_evidence([jd_ev] + skills["design_reasoning"]["evidence"])
            elif req_repo_ev and req_ans_ev:
                fit_level = max(1, min(4, max(req_depths)))
                fit_ev = dedup_evidence([jd_ev] + req_repo_ev + req_ans_ev)
            else:
                fit_level = None
                fit_ev = dedup_evidence([jd_ev] + req_repo_ev)

            job_fit.append({
                "requirement": bullet_text(line),
                "level": fit_level,
                "evidence": fit_ev,
            })

        heuristics = []
        for project in self.projects:
            heuristics.append({
                "name": "Contradicted resume claims in %s" % project["repo"],
                "raw_value": project["contradicted_claims_count"],
                "threshold": "0 contradicted claims expected",
                "verdict": (
                    "Flagged: %d resume claim(s) contradicted by code/config/git blame evidence."
                    % project["contradicted_claims_count"]
                    if project["contradicted_claims_count"] > 0
                    else "Clean: no resume claims contradicted by automated repository checks."
                ),
                "source": "Deterministic scan of committed code/config, git history, git blame, and build logs.",
            })
            single_dump_flag = (
                project["biggest_share"] >= 0.85
                and project["commits"] <= 3
                and project.get("total_lines_changed", 0) >= 200
                and project["span_days"] <= 1.0
                and project.get("has_timeline_contradiction", False)
            )
            dump_detail = "commits=%d, total_lines=%d, span_days=%.1f, timeline_contradicted=%s" % (
                project["commits"],
                project.get("total_lines_changed", 0),
                project["span_days"],
                project.get("has_timeline_contradiction", False),
            )
            heuristics.append({
                "name": "Single-commit dump check in %s" % project["repo"],
                "raw_value": round(project["biggest_share"] * 100.0, 1),
                "threshold": "biggest_share >= 85%, commits <= 3, total_lines_changed >= 200, span <= 1 day, and resume claims a multi-week period",
                "verdict": (
                    "Flag for the interviewer: single-commit dump pattern matches (%s)." % dump_detail
                    if single_dump_flag
                    else "No single-commit dump flag (%s)." % dump_detail
                ),
                "source": "Calibrated on 12 starter repos (doc/heuristics.md): sprint-board 99.1%; highest normal roomsplit 53.7% / 8 commits.",
            })
            if project.get("author_count", 1) >= 2 and project.get("overall_blame_share") is not None:
                heuristics.append({
                    "name": "Candidate git blame line share in %s" % project["repo"],
                    "raw_value": round(project["overall_blame_share"] * 100.0, 1),
                    "threshold": ">= 70% subsystem line share for verified area; <= 20% when teammate >= 60% for contradicted area",
                    "verdict": (
                        "Multi-author repository (%d authors): subsystem claims checked per file via git blame."
                        % project["author_count"]
                    ),
                    "source": "git blame --line-porcelain across committed non-doc source files on branch main.",
                })

        v_total = sum(1 for t in self.turns if t["signal"] == "verified")
        c_total = sum(1 for t in self.turns if t["signal"] == "contradicted")
        u_total = len(self.turns) - v_total - c_total
        summary = (
            "Overall verdict: %s across %d project(s) and %d interview turn(s) "
            "(%d verified, %d contradicted, %d unclear)."
            % (overall_verdict, len(self.projects), len(self.turns), v_total, c_total, u_total)
        )

        return {
            "verdict": overall_verdict,
            "evidence": overall_evidence,
            "summary": summary,
            "projects": project_reports,
            "skills": skills,
            "job_fit": job_fit,
            "heuristics": heuristics,
        }

    def rank(self, job_description, reports):
        """Deterministically rank candidates by verified ownership and job-fit without project-count bias."""
        verdict_pts = {"Author": 60, "Inconclusive": 15, "Not Author": -50}

        scored = []
        for idx, entry in enumerate(reports):
            cand = entry["candidate"]
            rep = entry.get("report") or {}
            verdict = rep.get("verdict", "Inconclusive")
            projects = rep.get("projects") or []
            skills = rep.get("skills") or {}
            job_fit = rep.get("job_fit") or []

            n_proj = max(1, len(projects))
            author_projs = sum(1 for p in projects if p.get("verdict") == "Author")
            not_author_projs = sum(1 for p in projects if p.get("verdict") == "Not Author")
            proj_norm_pts = round((author_projs / float(n_proj)) * 20.0 - (not_author_projs / float(n_proj)) * 25.0)

            ownership_lvl = (
                skills["ownership"]["level"]
                if isinstance(skills.get("ownership"), dict) and isinstance(skills["ownership"].get("level"), int)
                else 0
            )
            other_skill_sum = sum(
                skills[a]["level"]
                for a in ("understanding", "design_reasoning")
                if isinstance(skills.get(a), dict) and isinstance(skills[a].get("level"), int)
            )
            fit_levels = [
                item["level"]
                for item in job_fit
                if isinstance(item, dict) and isinstance(item.get("level"), int)
            ]
            fit_repo_matches = sum(
                1 for item in job_fit
                if isinstance(item, dict)
                and any(e.get("type") in REPO_EVIDENCE_TYPES for e in (item.get("evidence") or []))
            )
            repo_tie_pts = (fit_repo_matches * 2) if verdict != "Not Author" else 0

            score = (
                verdict_pts.get(verdict, 0)
                + proj_norm_pts
                + ownership_lvl * 6
                + sum(fit_levels) * 6
                + other_skill_sum * 4
                + repo_tie_pts
            )

            reason = (
                "Score %d: verdict=%s, ownership_ratio=%d/%d, ownership_lvl=%d, "
                "verified_job_fit_sum=%d (%d/%d reqs verified, %d repo matches)."
                % (
                    score,
                    verdict,
                    author_projs,
                    len(projects),
                    ownership_lvl,
                    sum(fit_levels),
                    len(fit_levels),
                    len(job_fit),
                    fit_repo_matches,
                )
            )
            if verdict == "Inconclusive":
                reason += (
                    " Uncertainty: Inconclusive (not treated as Not Author); "
                    "ranked below verified Author(s) and above Not Author(s) until more evidence is gathered."
                )
            scored.append((-score, cand, idx, one_line(reason)))

        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return {
            "ranking": [{"candidate": cand, "reason": reason} for _, cand, _, reason in scored],
        }


METHODS = ("start", "suggest", "asked", "record", "notes", "report", "rank")


def main():
    copilot = MinimalCopilot()
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            request = json.loads(raw.decode("utf-8"))
            if request["method"] not in METHODS:
                raise ValueError("unknown method %r" % (request["method"],))
            result = getattr(copilot, request["method"])(**request["params"])
            reply = {"result": {} if result is None else result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {"error": {"message": "%s: %s" % (type(exc).__name__, exc)}}
        sys.stdout.buffer.write(json.dumps(reply).encode("ascii") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()