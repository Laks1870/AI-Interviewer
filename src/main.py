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
    from src.analysis import analyze_repo, split_and_check_claim
except ModuleNotFoundError as exc:
    if exc.name != "src":
        raise
    from analysis import analyze_repo, split_and_check_claim
QUESTION_LIMIT = 10
# In AI-only mode this ends the interview itself after this many questions.
AI_ONLY_QUESTIONS = 5

# One generic question per turn: (area, question, reason). {project} becomes the project name.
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
    ("ownership", "Ask which parts the candidate wrote and compare with the commit history."),
    ("understanding", "Ask what each project does and how it works."),
    ("design_reasoning", "Ask why the project is built the way it is."),
    ("job_fit", "Ask how each project relates to the requirements of the job."),
)

BULLET = re.compile(r"[-*\u2022][ \t]+(\S.*)")
HEADING = re.compile(r"(#+)[ \t]+(\S.*)")
# A project title ends at the first dash or bar that stands alone: "Name - what it is | dates".
TITLE_END = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")


def read_text(path):
    """Read a file the way the harness does: UTF-8, with invalid bytes replaced."""
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def read_optional_text(path):
    """Read a file if the path is set and exists on disk; otherwise return None."""
    if not path or not os.path.isfile(path):
        return None
    return read_text(path)


def has_text(value):
    return re.search(r"\S", value) is not None


def git(repo_path, *args):
    """Run git in a repository and return its standard output as bytes."""
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path] + list(args),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if done.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (args[0], done.stderr.decode("utf-8", "replace").strip()))
    return done.stdout


def regular_files(repo_path):
    """Paths of the regular files committed on main, in the order git lists them."""
    paths = []
    for entry in git(repo_path, "ls-tree", "-r", "-z", "main").split(b"\0"):
        meta, _tab, name = entry.partition(b"\t")
        if meta.split(b" ")[0] in (b"100644", b"100755"):
            try:
                paths.append(name.decode("utf-8"))
            except UnicodeDecodeError:
                pass  # such a path cannot be written in JSON, so it is never cited
    return paths


def bullet_text(line):
    """The text of a bulleted line, or None when the line is not a bullet."""
    match = BULLET.fullmatch(line.strip())
    return match.group(1) if match else None


def bullet_items(lines):
    """The bulleted items among some lines, each as one line of text."""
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
    """The bulleted items of the "Requirements" section of a job description."""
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
    """Project name and claim bullets for a repository, found through its link in the resume."""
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
    """A quote from an answer: its first words, split as the harness splits quotes."""
    words = [word for word in re.split(r"[ \t\r\n]+", answer) if word]
    quote = " ".join(words[:count])
    return len(words), (quote if has_text(quote) else None)


class MinimalCopilot(object):
    """Interview copilot backed by deterministic git and build-log checks."""

    def start(self, resume, repos, job_description, build_results, mode):
        self.mode = mode
        resume_text = read_text(resume["text_path"])
        resume_lines = resume_text.split("\n")
        job_lines = read_text(job_description["path"]).split("\n")
        builds = dict((result["repo"], result) for result in build_results)
        self.requirements = requirement_lines(job_lines)
        self.projects = []
        self.turns = []
        self.question = ""
        brief_projects = []

        for repo in repos:
            name, claims = find_in_resume(resume_lines, repo)
            while any(name == project["name"] for project in self.projects):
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
            build = builds.get(repo["name"])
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
                    % (build["build_command"], build["build_exit_code"], build["status"]),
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

            claim_entries = []
            for line in claims:
                claim_text = bullet_text(line)
                for item in split_and_check_claim(
                    claim_text,
                    log_texts,
                    git_span_days=repo_summary["span_days"],
                    commit_count=repo_summary["commit_count"],
                    commits=repo_summary["commits"],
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
           
            self.projects.append({
                "name": name, "repo": repo["name"], "commits": commits, "evidence": evidence,
            })
            brief_projects.append({
                "name": name,
                "repo": repo["name"],
                "overview": (
                    "Repository %s has %d file(s), %d commit(s), and %d author(s) spanning %.1f day(s)."
                    % (repo["name"], len(paths), repo_summary["commit_count"], len(authors), repo_summary["span_days"])
                ),
                "relevance": "Not yet ranked against the job description.",
                "build_status": build["status"] if build is not None else "unknown",
                "claims": claim_entries,
                "statements": statements,
            })

        return {
            "summary": (
                "Analyzed %d project(s) matched from resume links using git history on main "
                "and build/run logs. Test-count claims were checked against build and run output; "
                "projects are currently in resume order pending job-relevance ranking."
                % len(brief_projects)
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
        area, question, reason = QUESTIONS[number - 1]
        if not self.projects:
            return {"question": question.format(project="your main project"), "reason": reason, "area": area}
        project = self.projects[(number - 1) % len(self.projects)]
        return {
            "question": question.format(project=project["name"]),
            "reason": reason,
            "area": area,
            "project": project["name"],
            "evidence": project["evidence"],
        }

    def asked(self, question):
        self.question = question
        return {}

    def record(self, candidate_answer):
        words, quote = first_words(candidate_answer)
        self.turns.append({"question": self.question, "words": words, "quote": quote})
        feedback = {
            "assessment": "Turn %d is recorded. The answer has %d word(s). Answer grading is not yet enabled."
            % (len(self.turns), words),
            "follow_up": None,
        }
        if words == 0:
            feedback["follow_up"] = "The answer was empty. Could you answer the last question again?"
        if quote is not None:
            feedback["evidence"] = [{"type": "answer", "turn": len(self.turns), "quote": quote}]
        return feedback

    def answer_evidence(self):
        return [
            {"type": "answer", "turn": number, "quote": turn["quote"]}
            for number, turn in enumerate(self.turns, 1) if turn["quote"] is not None
        ]

    def notes(self):
        unclear = [
            {"text": "Whether the candidate wrote %s is not yet judged." % project["name"],
             "evidence": project["evidence"]}
            for project in self.projects
        ]
        for number, turn in enumerate(self.turns, 1):
            unclear.append({
                "text": "Turn %d: the answer to \"%s\" has %d word(s) and was not judged."
                % (number, turn["question"], turn["words"]),
                "evidence": [] if turn["quote"] is None
                else [{"type": "answer", "turn": number, "quote": turn["quote"]}],
            })
        return {"verified": [], "contradicted": [], "unclear": unclear}

    def report(self):
        no_level = {"level": None, "evidence": []}
        return {
            "verdict": "Inconclusive",
            "evidence": self.answer_evidence(),
            "summary": "Interview grading is not yet enabled, so the verdict is Inconclusive and "
            "every level is null (not assessed). %d answer(s) were recorded." % len(self.turns),
            "projects": [
                {"name": project["name"], "repo": project["repo"], "verdict": "Inconclusive",
                 "evidence": project["evidence"]}
                for project in self.projects
            ],
            "skills": {
                "ownership": dict(no_level),
                "understanding": dict(no_level),
                "design_reasoning": dict(no_level),
            },
            "job_fit": [
                {"requirement": bullet_text(line), "level": None,
                 "evidence": [{"type": "job_description", "quote": line}]}
                for line in self.requirements
            ],
            "heuristics": [
                {"name": "Number of commits on main in %s" % project["repo"],
                 "raw_value": project["commits"],
                 "threshold": "none",
                 "verdict": "No conclusion is drawn from this number.",
                 "source": "No threshold is set. The entry only shows the format of a heuristic."}
                for project in self.projects
            ],
        }

    def rank(self, job_description, reports):
        return {
            "ranking": [
                {"candidate": entry["candidate"],
                 "reason": "Ranking is not yet enabled: the order given is kept."}
                for entry in reports
            ],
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
        # json.dumps writes ASCII only (other characters as \u escapes), so any text can be sent.
        sys.stdout.buffer.write(json.dumps(reply).encode("ascii") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()