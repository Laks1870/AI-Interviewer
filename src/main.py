"""Minimal copilot as a program for Docker and for --cmd (format example).

It reads one JSON request per line from standard input and writes one JSON
reply per line to standard output. Standard output carries replies only;
anything else goes to standard error.

The class is the same as in examples/notebook/minimal_copilot.ipynb. It
uses no model and no packages, cites real evidence and judges nothing.
It is a format example, not a baseline to beat.

Try it from the kit folder:

    python3 -m harness run --cmd "python3 examples/docker/copilot.py" --script examples/scripts/demo_script.json
"""

import json
import re
import subprocess
import sys
import traceback

QUESTION_LIMIT = 10
# In AI-only mode this example ends the interview itself after this many questions.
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


def line_count(repo_path, path):
    """Number of lines of a file on main. Lines end at the byte \\n only, as in the harness."""
    lines = git(repo_path, "cat-file", "blob", "main:" + path).split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    return len(lines)


def first_lines(repo_path, paths):
    """Code evidence for the first lines of the README, or of another file when there is no README."""
    readmes = [path for path in paths if "/" not in path and path.lower().startswith("readme")]
    for path in readmes + paths:
        count = line_count(repo_path, path)
        if count > 0:
            return {"path": path, "start_line": 1, "end_line": min(count, 3)}
    return None


def bullet_text(line):
    """The text of a bulleted line, or None when the line is not a bullet."""
    match = BULLET.fullmatch(line.strip())
    return match.group(1) if match else None


def bullet_items(lines):
    """The bulleted items among some lines, each as one line of text.

    A long bullet may be wrapped. An indented line of text directly below a
    bullet, which is not a bullet itself, belongs to that bullet and is joined
    to it with one space. The harness ignores differences in spaces and line
    breaks when it looks for a quote, so the joined line is still a valid quote.
    """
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
    """The bulleted items of the "Requirements" section of a job description.

    The section runs from a heading that starts with "Requirements" to the next
    heading of the same or a higher level. Bullets in other sections (company
    facts, what the company offers) are not requirements. A job description
    without such a heading gives all its bulleted items.
    """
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
    """Project name and claim bullets for a repository, found through its link in the resume.

    The name is the start of the line that holds the link, or of the line above
    it when the link stands alone. The claims are the bullets that follow.
    """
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
    """Format example. It reads the files, cites real evidence and judges nothing."""

    def start(self, resume, repos, job_description, build_results, mode):
        # mode is "copilot" (an interviewer asks the questions) or "ai_only" (no interviewer).
        self.mode = mode
        resume_lines = read_text(resume["text_path"]).split("\n")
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
            statements = [{
                "text": "The branch main has %d commit(s). The latest one is %s." % (commits, head[:10]),
                "evidence": [commit_evidence],
            }]
            code = first_lines(repo["path"], paths)
            if code is not None:
                code_evidence = dict({"type": "code", "repo": repo["name"]}, **code)
                evidence.append(code_evidence)
                statements.append({
                    "text": "The repository has %d file(s) on main. The cited lines are the start of %s."
                    % (len(paths), code["path"]),
                    "evidence": [code_evidence, commit_evidence],
                })
            build = builds.get(repo["name"])
            if build is not None:
                build_evidence = {"type": "build", "repo": repo["name"]}
                log_lines = [line.strip() for line in read_text(build["build_log_path"]).split("\n")]
                log_lines = [line for line in log_lines if has_text(line)]
                if log_lines:
                    build_evidence["quote"] = log_lines[0][:120]
                statements.append({
                    "text": "The build command `%s` ended with exit code %d, so the build status is %s."
                    % (build["build_command"], build["build_exit_code"], build["status"]),
                    "evidence": [build_evidence],
                })
            self.projects.append({
                "name": name, "repo": repo["name"], "commits": commits, "evidence": evidence,
            })
            brief_projects.append({
                "name": name,
                "repo": repo["name"],
                "overview": "Repository %s with %d file(s) and %d commit(s) on main."
                % (repo["name"], len(paths), commits),
                "relevance": "Not judged. This example does not compare the project with the job description.",
                "build_status": build["status"] if build is not None else "unknown",
                "claims": [
                    {"claim": bullet_text(line), "status": "unverifiable",
                     "evidence": [{"type": "resume", "quote": line}]}
                    for line in claims
                ],
                "statements": statements,
            })
        return {
            "summary": "Format example only. %d project(s) were matched to repositories by the links in "
            "the resume. Nothing is judged: every claim is marked unverifiable and the projects are "
            "listed in the order given, not ranked." % len(brief_projects),
            "projects": brief_projects,
            "plan": [{"area": area, "focus": focus} for area, focus in PLAN],
        }

    def suggest(self):
        number = len(self.turns) + 1
        if number > QUESTION_LIMIT:
            return {"question": None, "reason": "The limit of %d questions is reached." % QUESTION_LIMIT}
        if self.mode == "ai_only" and number > AI_ONLY_QUESTIONS:
            # In AI-only mode a null question ends the interview. A real system ends it
            # when it has enough evidence. This example just stops after a fixed number.
            return {"question": None, "reason": "AI-only mode: this example stops after %d questions."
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
            "assessment": "Turn %d is recorded. The answer has %d word(s). This example does not "
            "judge answers." % (len(self.turns), words),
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
            {"text": "Whether the candidate wrote %s is not judged by this example." % project["name"],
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
            "summary": "Format example only. It judges nothing, so the verdict is Inconclusive and "
            "every level is null. A null level here means the area was not assessed. It does not "
            "mean the candidate failed to reach level 1. %d answer(s) were recorded." % len(self.turns),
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
        # Called on its own, on a new object, after the interviews. start is not called first.
        # Each entry of reports has "candidate" (the candidate id) and "report" (that
        # candidate's final report). This example compares nothing and keeps the order given.
        return {
            "ranking": [
                {"candidate": entry["candidate"],
                 "reason": "Format example only. Nothing is compared: the order given is kept."}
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
