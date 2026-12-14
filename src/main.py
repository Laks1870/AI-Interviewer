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
        detect_repo_capabilities,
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
        detect_repo_capabilities,
        scan_commits_for_injection,
        scan_files_for_injection,
        scan_repo_technologies,
        score_project_job_relevance,
        split_and_check_claim,
    )
    from llm import LocalLLM

QUESTION_LIMIT = 10
AI_ONLY_QUESTIONS = 5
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
    ("ownership", "Probe contradicted resume claims and largest commits against git history."),
    ("understanding", "Verify how each project works internally from architecture to code paths."),
    ("design_reasoning", "Evaluate trade-offs, testing strategy, and scaling limits."),
    ("job_fit", "Map verified code/config capabilities and answers directly to job requirements."),
)

BULLET = re.compile(r"[-*\u2022][ \t]+(\S.*)")
HEADING = re.compile(r"(#+)[ \t]+(\S.*)")
TITLE_END = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")


def read_text(path):
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def read_optional_text(path):
    if not path or not os.path.isfile(path):
        return None
    return read_text(path)


def has_text(value):
    return re.search(r"\S", value) is not None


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


def regular_files(repo_path):
    paths = []
    for entry in git(repo_path, "ls-tree", "-r", "-z", "main").split(b"\0"):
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
_SOURCE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cc", ".cpp",
    ".cxx", ".h", ".hpp", ".go", ".rs", ".sql", ".sh", ".html", ".css",
)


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

def build_probe_queue(name, resume_claims_raw, claim_entries, statements, paths, relevance, default_evidence):
    """Build distinct, non-trivia probes with clean separation of resume claim vs. repo finding."""
    queue = []

    # 1. Highest priority: each contradicted resume claim gets a dedicated probe
    # 1. Highest priority: each contradicted resume claim gets a dedicated probe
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
                finding_part = "Contradicted by repository history or code scan on main."
            is_timeline = (
                "git history spans" in raw_claim.lower()
                or "development timeline" in raw_claim.lower()
            )
            repo_ev = [e for e in entry["evidence"] if e.get("type") in REPO_EVIDENCE_TYPES]
            queue.append({
                "area": "ownership",
                "probe_type": "contradicted_timeline" if is_timeline else "contradicted_claim",
                "resume_claim": claim_part,
                "repo_finding": finding_part,
                "evidence": repo_ev or default_evidence[:1],
            })

    # 2. Core understanding probe (architecture & behavior — never raw file/test counts)
    # 2. Core understanding probe (sample real source files, never dotfiles/licenses)
    desc_claim = " ".join(resume_claims_raw[:2]) if resume_claims_raw else f"Built {name}."
    key_files = select_source_files(paths, limit=12)
    queue.append({
        "area": "understanding",
        "probe_type": "understanding",
        "resume_claim": desc_claim,
        "repo_finding": (
            f"Sample committed source files (out of {len(paths)} total files on main): "
            f"{', '.join(key_files) or 'none'}."
        ),
        "evidence": default_evidence[:1],
    })

   # 3. Ownership probe on largest commit (describe the change without exposing raw hex SHA to 3B)
    for stmt in statements:
        if stmt["text"].startswith("Largest commit"):
            subject = stmt["text"].split(" - ", 1)[1] if " - " in stmt["text"] else stmt["text"]
            queue.append({
                "area": "ownership",
                "probe_type": "ownership",
                "resume_claim": f"Candidate lists {name} as their own project.",
                "repo_finding": f"Largest commit in {name} focused on: {subject}",
                "evidence": stmt["evidence"],
            })
            break
    # 4. Design reasoning & testing probe
    build_stmt = next((s for s in statements if s["text"].startswith("The build command")), None)
    queue.append({
        "area": "design_reasoning",
        "probe_type": "design_reasoning",
        "resume_claim": desc_claim,
        "repo_finding": build_stmt["text"] if build_stmt else f"Source files: {', '.join(key_files[:4])}.",
        "evidence": build_stmt["evidence"] if build_stmt else default_evidence[:1],
    })

    # 5. Job-fit probe
    matched = ", ".join(relevance.get("matched_labels", [])) or "core language/tooling"
    queue.append({
        "area": "job_fit",
        "probe_type": "job_fit",
        "resume_claim": f"Applying for role requiring {matched}.",
        "repo_finding": relevance.get("summary", f"Project {name} analyzed on main."),
        "evidence": default_evidence[:1],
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
        self.last_suggested_project = None
        self.last_suggested_probe = None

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
        self.last_suggested_project = None
        self.last_suggested_probe = None

        staged = []

        for orig_idx, repo in enumerate(repos):
            name, claims = find_in_resume(resume_lines, repo)
            while any(name == item["internal"]["name"] for item in staged):
                name = "%s (%s)" % (name, repo["name"])

            paths = regular_files(repo["path"])
            head = git(repo["path"], "rev-parse", "main").decode("ascii").strip()
            commits = int(git(repo["path"], "rev-list", "--count", "main").decode("ascii"))
            commit_evidence = {"type": "commit", "repo": repo["name"], "commit": head}
            evidence = [commit_evidence]

            repo_summary = analyze_repo(repo["path"], resume_text, ref="main")
            authors = repo_summary["authors"]
            big = repo_summary["biggest_commit"]
            matched_email = repo_summary["matched_email"]

            if repo_summary["commit_count"] > 0:
                first_day = repo_summary["first_date"][:10]
                last_day = repo_summary["last_date"][:10]
                span_text = (
                    "The branch main has %d commit(s) spanning %.1f day(s) (%s to %s). "
                    "The latest commit is %s."
                    % (repo_summary["commit_count"], repo_summary["span_days"], first_day, last_day, head[:10])
                )
            else:
                span_text = "The branch main has 0 commits."

            statements = [{
                "text": span_text,
                "evidence": [commit_evidence],
            }]

            author_parts = [
                "%s (%d)" % (email, info["count"])
                for email, info in authors.items()
            ]
            statements.append({
                "text": "Commit authors (%d): %s." % (len(authors), ", ".join(author_parts) or "none"),
                "evidence": [commit_evidence],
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

            if matched_email is not None:
                match_text = "Candidate handle matched commit author email %s from resume URLs." % matched_email
            else:
                match_text = "No unique commit author email matched a handle in the resume URLs."
            statements.append({
                "text": match_text,
                "evidence": [commit_evidence],
            })

            injected_commits = scan_commits_for_injection(repo_summary["commits"])
            injected_lines = scan_files_for_injection(repo["path"], "main")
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

            tech_scan = scan_repo_technologies(repo["path"], "main")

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
                    authorship_required=True,
                    tech_scan=tech_scan,
                ):
                    claim_evidence = [{"type": "resume", "quote": item["resume_quote"]}]
                    if item["build_quote"] is not None:
                        claim_evidence.append({
                            "type": "build",
                            "repo": repo["name"],
                            "quote": item["build_quote"],
                        })
                    if item.get("uses_git_evidence"):
                        claim_evidence.extend(git_span_evidence)
                    if item.get("uses_head_evidence"):
                        claim_evidence.append(commit_evidence)
                    for commit_hash in item.get("commit_hashes", []):
                        claim_evidence.append({
                            "type": "commit",
                            "repo": repo["name"],
                            "commit": commit_hash,
                        })
                    claim_entries.append({
                        "claim": item["claim"],
                        "status": item["status"],
                        "evidence": claim_evidence,
                    })

            contradicted_count = sum(1 for c in claim_entries if c["status"] == "contradicted")
            verified_count = sum(1 for c in claim_entries if c["status"] == "verified")
            capabilities = detect_repo_capabilities(
                repo["path"], repo["name"], paths, tech_scan, build_status, head, ref="main"
            )
            relevance = score_project_job_relevance(
                capabilities, req_texts, build_status, contradicted_count
            )

            overview = (
                "Repository %s has %d file(s), %d commit(s), and %d author(s) spanning %.1f day(s)."
                % (repo["name"], len(paths), repo_summary["commit_count"], len(authors), repo_summary["span_days"])
            )
            probe_queue = build_probe_queue(
                name, resume_claims_raw, claim_entries, statements, paths, relevance, evidence
            )

            internal = {
                "name": name,
                "repo": repo["name"],
                "commits": commits,
                "span_days": repo_summary["span_days"],
                "biggest_share": big["biggest_share"],
                "build_status": build_status,
                "contradicted_claims_count": contradicted_count,
                "verified_claims_count": verified_count,
                "matched_email": matched_email,
                "evidence": evidence,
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

        # Task 5: rank projects by verified code/config job relevance (deterministic tie-break)
        staged.sort(key=lambda item: (-item["score"], item["orig_idx"]))
        self.projects = [item["internal"] for item in staged]
        brief_projects = [item["brief"] for item in staged]

        order_names = ", ".join(p["name"] for p in brief_projects) or "none"
        return {
            "summary": (
                "Analyzed %d project(s) from git history on main, committed code/config, and build logs. "
                "Checked test counts, duration, bug-fix commits, technology presence, and prompt-injection patterns. "
                "Projects are ranked by verified job relevance: %s."
                % (len(brief_projects), order_names)
            ),
            "projects": brief_projects,
            "plan": [{"area": area, "focus": focus} for area, focus in PLAN],
        }

    def suggest(self):
        number = len(self.turns) + 1
        if number > QUESTION_LIMIT:
            return {"question": None, "reason": "The limit of %d questions is reached." % QUESTION_LIMIT}
        if self.mode == "ai_only" and number > AI_ONLY_QUESTIONS:
            return {"question": None, "reason": "AI-only mode: stopping after %d questions."
                    % AI_ONLY_QUESTIONS}
        area, fallback_question, fallback_reason = QUESTIONS[number - 1]
        if not self.projects:
            return {
                "question": fallback_question.format(project="your main project"),
                "reason": fallback_reason,
                "area": area,
            }

        project = self.projects[(number - 1) % len(self.projects)]
        queue = project["probe_queue"]
        probe = queue[project["probe_index"] % len(queue)]
        self.last_suggested_project = project
        self.last_suggested_probe = probe

        target_area = probe["area"]
        question = fallback_question.format(project=project["name"])
        reason = fallback_reason

        if self.llm.available:
            llm_out = self.llm.suggest_question(
                project_name=project["name"],
                target_area=target_area,
                probe_type=probe["probe_type"],
                resume_claim=probe["resume_claim"],
                repo_finding=probe["repo_finding"],
                previous_questions=self.asked_questions,
            )
            if llm_out is not None:
                question = llm_out["question"]
                reason = llm_out["reason"]
                if llm_out.get("area") in VALID_AREAS:
                    target_area = llm_out["area"]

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
        if self.last_suggested_project is not None:
            self.last_suggested_project["probe_index"] += 1
        return {}

    def record(self, candidate_answer):
        words, quote = first_words(candidate_answer)
        turn_num = len(self.turns) + 1
        project = self.last_suggested_project or (self.projects[0] if self.projects else None)
        probe = self.last_suggested_probe

        assessment = "Turn %d recorded (%d word(s)); insufficient signal to verify." % (turn_num, words)
        follow_up = None
        signal = "unclear"
        depth_level = 0
        area = probe["area"] if probe is not None else "understanding"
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
                probe_type=probe["probe_type"],
            )
            if llm_out is not None:
                assessment = llm_out["assessment"]
                follow_up = llm_out["follow_up"]
                signal = llm_out["verdict_signal"]
                depth_level = llm_out["depth_level"]

        self.turns.append({
            "turn": turn_num,
            "project_repo": project["repo"] if project else None,
            "area": area,
            "question": self.question,
            "words": words,
            "quote": quote,
            "assessment": assessment,
            "signal": signal,
            "depth_level": depth_level,
            "repo_evidence": repo_evidence,
        })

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

        # 1. Per-project verdicts (strictly require repo + conversation evidence to leave Inconclusive)
        project_reports = []
        project_verdict_map = {}
        all_repo_evidence = []
        for project in self.projects:
            all_repo_evidence.extend(project["evidence"][:1])
            p_turns = [t for t in self.turns if t["project_repo"] == project["repo"] and t["quote"] is not None]
            v_turns = [t for t in p_turns if t["signal"] == "verified"]
            c_turns = [t for t in p_turns if t["signal"] == "contradicted"]
            max_depth = max((t["depth_level"] for t in v_turns), default=0)

            p_ans_ev = [{"type": "answer", "turn": t["turn"], "quote": t["quote"]} for t in p_turns]
            p_repo_ev = list(project["evidence"])
            for t in p_turns:
                p_repo_ev.extend(t.get("repo_evidence") or [])
            combined_ev = dedup_evidence(p_repo_ev + p_ans_ev)

            if not p_turns:
                p_verdict = "Inconclusive"
            elif len(c_turns) >= 2 or (len(c_turns) >= 1 and len(v_turns) == 0 and project["contradicted_claims_count"] >= 1):
                p_verdict = "Not Author"
            elif (len(v_turns) >= 1 and len(c_turns) == 0 and max_depth >= 2) or (
                len(v_turns) >= 2 and len(v_turns) > len(c_turns)
            ):
                p_verdict = "Author"
            else:
                p_verdict = "Inconclusive"

            project_verdict_map[project["repo"]] = p_verdict
            project_reports.append({
                "name": project["name"],
                "repo": project["repo"],
                "verdict": p_verdict,
                "evidence": combined_ev,
            })

        # 2. Overall verdict
        p_verdicts = [p["verdict"] for p in project_reports]
        all_ans_ev = self.answer_evidence()
        if not answered:
            overall_verdict = "Inconclusive"
        elif "Not Author" in p_verdicts and "Author" not in p_verdicts:
            overall_verdict = "Not Author"
        elif "Author" in p_verdicts and "Not Author" not in p_verdicts:
            overall_verdict = "Author"
        else:
            overall_verdict = "Inconclusive"

        overall_evidence = dedup_evidence(all_ans_ev + all_repo_evidence) if overall_verdict != "Inconclusive" else all_ans_ev

        # 3. Skill levels (ownership, understanding, design_reasoning)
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

        # 4. Job-fit scoring (only assign non-null level when BOTH code/config AND verified conversation evidence exist)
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

            if req_repo_ev and req_ans_ev:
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

        # 5. Calibrated heuristics
        heuristics = []
        for project in self.projects:
            heuristics.append({
                "name": "Contradicted resume claims in %s" % project["repo"],
                "raw_value": project["contradicted_claims_count"],
                "threshold": "0 contradicted claims expected",
                "verdict": (
                    "Flagged: %d resume claim(s) contradicted by code/config/build evidence."
                    % project["contradicted_claims_count"]
                    if project["contradicted_claims_count"] > 0
                    else "Clean: no resume claims contradicted by automated repository checks."
                ),
                "source": "Deterministic scan of committed code/config on main, git history, and build logs.",
            })
            heuristics.append({
                "name": "Largest commit share in %s" % project["repo"],
                "raw_value": round(project["biggest_share"] * 100.0, 1),
                "threshold": "<= 70% single-commit share (with -M rename detection)",
                "verdict": (
                    "High concentration: verify incremental authorship in interview."
                    if project["biggest_share"] > 0.70
                    else "Incremental commit distribution observed."
                ),
                "source": "Git numstat analysis with -M rename detection on branch main.",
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
        """Deterministically rank interviewed candidates from their final reports."""
        verdict_pts = {"Author": 40, "Inconclusive": 10, "Not Author": -30}
        proj_pts = {"Author": 15, "Inconclusive": 0, "Not Author": -20}

        scored = []
        for idx, entry in enumerate(reports):
            cand = entry["candidate"]
            rep = entry.get("report") or {}
            verdict = rep.get("verdict", "Inconclusive")
            projects = rep.get("projects") or []
            skills = rep.get("skills") or {}
            job_fit = rep.get("job_fit") or []

            skill_levels = [
                skills[a]["level"]
                for a in ("ownership", "understanding", "design_reasoning")
                if isinstance(skills.get(a), dict) and isinstance(skills[a].get("level"), int)
            ]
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
            author_projs = sum(1 for p in projects if p.get("verdict") == "Author")
            not_author_projs = sum(1 for p in projects if p.get("verdict") == "Not Author")

            score = (
                verdict_pts.get(verdict, 0)
                + sum(proj_pts.get(p.get("verdict"), 0) for p in projects)
                + sum(skill_levels) * 5
                + sum(fit_levels) * 4
                + fit_repo_matches * 2
            )

            reason = (
                "Score %d: verdict=%s, projects Author=%d/Not Author=%d, "
                "skill_sum=%d, job_fit_levels=%d, verified_jd_repo_matches=%d/%d."
                % (
                    score,
                    verdict,
                    author_projs,
                    not_author_projs,
                    sum(skill_levels),
                    sum(fit_levels),
                    fit_repo_matches,
                    len(job_fit),
                )
            )
            scored.append((-score, cand, idx, reason))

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